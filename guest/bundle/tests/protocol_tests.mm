/*
 * protocol_tests: the shell check of the Metal protocol members the bundle's classes answer
 * beyond their slices' own (built into shell_tests, which calls rgfxProtocolTests()). Each
 * member with behaviour is driven here: the state getters' answers, the members on the wire
 * (their ops, read back off the rings as the host decoder reads them), and the members the
 * device does not support (nil, an NSError, or nothing done, and logged once:
 * RgfxUnsupported.h).
 *
 * Our own ObjC++; built on the Mac's native arch with the NSObject-based wrappers.
 */

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#import "RgfxArgumentEncoder.h"
#import "RgfxBuffer.h"
#import "RgfxCommandObjects.h"
#import "RgfxComputePipelineState.h"
#import "RgfxDepthStencilState.h"
#import "RgfxEvent.h"
#import "RgfxFence.h"
#import "RgfxFunction.h"
#import "RgfxFunctionTable.h"
#import "RgfxHeap.h"
#import "RgfxIndirectCommandBuffer.h"
#import "RgfxIOSurface.h"
#import "RgfxInterop.h"
#import "RgfxBlockCall.h"
#import "RgfxLibrary.h"
#import "RgfxMetalPrivate.h" // MTLSharedTextureHandle (RgfxPrivate)
#import "RgfxRasterizationRateMap.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxResource.h"
#import "RgfxSampler.h"
#import "RgfxSharedEvent.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include "RgfxDoorbellPage.hpp"
#include "RgfxHeapSizes.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxUploads.h"
#include "rgfx_argument_reply.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK, g_checks, TestRing, expectMessage
#import "rgfx_test_sdk_compat.hpp" // the macOS 27 SDK's names on an older SDK
#include "../../kext/src/RgfxQueuePublish.hpp"
#include "../../kext/src/RgfxSharedTextureNames.hpp" // rgfxShtexKextWord

void rgfxProtocolTests(const char *self);
int rgfxProtocolFairShareCase(const char *name);
void drainRing(TestRing &ring); // shell_tests.mm

namespace {

// One op of a command buffer's stream: its tag and body.
struct Op {
	uint16_t tag;
	std::vector<uint8_t> body;
	template <typename T> T as() const
	{
		T v;
		CHECK(body.size() >= sizeof(T));
		std::memcpy(&v, body.data(), sizeof(T));
		return v;
	}
	// The `i`th element of `T` after a `Head` (an array-tailed op's elements).
	template <typename Head, typename T> T elem(size_t i) const
	{
		T v;
		CHECK(body.size() >= sizeof(Head) + (i + 1) * sizeof(T));
		std::memcpy(&v, body.data() + sizeof(Head) + i * sizeof(T), sizeof(T));
		return v;
	}
};

// OUTLIVING QUEUES. A test's queue can outlive the test: the block that runs a command buffer's
// record on the queue's completion queue holds the queue until it returns, which can be after the
// test's wait woke on the record and the test returned. The queue's end then posts its barrier
// fences' destroys through its serialiser and gives its blocks back to its region, so what a
// test's queue borrows (its rings, id space, serialiser and region) is never freed, as the device
// never frees its serialiser. Freed with the test, the serialiser's lock was taken after its
// destructor, on the completion queue's thread, and the run ended at "mutex lock failed: Invalid
// argument".

// A queue as the device makes one: its create on a control ring, its command buffers on a
// submission ring, the host's completions on a completion ring, and an 8 MiB region for its
// blocks. The rings, the serialiser and the region are never freed, as the device's are not
// (OUTLIVING QUEUES, above).
struct QueueFixture {
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &controlWriter = *new RgfxRingWriter(
	    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(controlWriter, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	RgfxCommandQueue *queue;

	explicit QueueFixture(id<MTLDevice> device = nil)
	{
		control.setConsumerIdle(1);
		submit.setConsumerIdle(1);
		// The factory's autoreleased reference drains here, so the queue lives no longer than the
		// fixture's reference and its command buffers' records.
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:0
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:device
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
	}

	// The ops of the next command buffer on the submission ring, and its seqno.
	std::vector<Op> nextOps(uint64_t *seqno) { return nextOps(submit, seqno); }

	static std::vector<Op> nextOps(TestRing &submit, uint64_t *seqno)
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		CHECK(submit.next(&h, &bytes));
		CHECK(h.type == RGFX_CMD_COMMAND_BUFFER);
		*seqno = h.seqno;
		std::vector<Op> ops;
		size_t pos = RGFX_COMMAND_BUFFER_OPS_OFFSET;
		while (pos < bytes.size()) {
			RgfxOpHeader oh;
			std::memcpy(&oh, bytes.data() + pos, sizeof(oh));
			CHECK(oh.len >= RGFX_OP_BODY_OFFSET && pos + oh.len <= bytes.size());
			Op op;
			op.tag = oh.tag;
			op.body.assign(bytes.begin() + static_cast<std::ptrdiff_t>(pos + RGFX_OP_BODY_OFFSET),
			               bytes.begin() + static_cast<std::ptrdiff_t>(pos + oh.len));
			ops.push_back(op);
			pos += oh.len;
		}
		return ops;
	}

	// The host completes the command buffer committed with `seqno`, which then has `status`.
	void complete(id<MTLCommandBuffer> cb, uint64_t seqno,
	              MTLCommandBufferStatus status = MTLCommandBufferStatusCompleted)
	{
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = seqno;
		done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
		done.status = RGFX_CB_OK;
		CHECK(completion.postFromHost(&done, sizeof(done)));
		[cb waitUntilCompleted];
		CHECK(cb.status == status);
	}

	// The region bytes at `offset` in the chunk buffer created at `regionOffset`.
	const uint8_t *regionAt(uint64_t regionOffset, uint64_t offset)
	{
		return mem.data() + regionOffset + offset;
	}
};

const Op *findOp(const std::vector<Op> &ops, uint16_t tag, size_t nth = 0)
{
	for (const Op &op : ops) {
		if (op.tag == tag && nth-- == 0)
			return &op;
	}
	return nullptr;
}

MTLRenderPassDescriptor *onePass(id<MTLTexture> target)
{
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = target;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	return rp;
}

// A texture wrapper over no host object, of `desc`'s shape, for the encoders to name.
RgfxTexture *shapeTexture(MTLTextureDescriptor *d, uint64_t objId)
{
	RgfxTextureDescriptor w = {};
	w.pixel_format = static_cast<uint32_t>(d.pixelFormat);
	w.texture_type = static_cast<uint32_t>(d.textureType);
	w.width = static_cast<uint32_t>(d.width);
	w.height = static_cast<uint32_t>(d.height);
	w.depth = static_cast<uint32_t>(d.depth);
	w.mipmap_level_count = static_cast<uint32_t>(d.mipmapLevelCount);
	w.array_length = static_cast<uint32_t>(d.arrayLength);
	w.sample_count = static_cast<uint32_t>(d.sampleCount);
	return [[RgfxTexture alloc] initWithObjId:objId
	                               gpuAddress:0
	                               resourceId:0
	                               descriptor:w
	                                   device:nil
	                               serializer:nullptr];
}

// --- the ops on the wire ---------------------------------------------------------

// Every op of the wire's header, a WIRE_OP(name) line each (tests.mk writes it from
// reims_graphics_wire.h).
const std::pair<uint16_t, const char *> kWireOps[] = {
#define WIRE_OP(op) {op, #op},
#include "wire_ops.inc"
#undef WIRE_OP
};

// The ops test_each_op_s_words sends none of, and where each is held. A new op is a row there, or
// here.
struct HeldElsewhere {
	const char *op, *by;
};
const HeldElsewhere kHeldElsewhere[] = {
    {"RGFX_OP_ENCODER_BEGIN_RENDER", "shell_tests.mm"},
    {"RGFX_OP_ENCODER_BEGIN_COMPUTE", "test_compute_dispatch_type"},
    {"RGFX_OP_ENCODER_BEGIN_BLIT", "shell_tests.mm"},
    {"RGFX_OP_ENCODER_BEGIN_VIDEO", "serializer_tests.cpp"},
    {"RGFX_OP_ENCODER_END", "shell_tests.mm"},
    {"RGFX_OP_SURFACE_USE", "serializer_tests.cpp"},
    {"RGFX_OP_SURFACE_ORDER", "queue_tests.mm"},
    {"RGFX_OP_COMMIT_ORDER", "serializer_tests.cpp"},
    {"RGFX_OP_UPLOADS_WRITTEN", "test_inline_bytes_managed"},
    {"RGFX_OP_GUEST_TIMES", "serializer_tests.cpp"},
    {"RGFX_OP_PIECES_BEFORE", "serializer_tests.cpp"},
    {"RGFX_OP_SUBMITTED", "shell_tests.mm"},
    {"RGFX_OP_SCHEDULED_WANTED", "shell_tests.mm"},
    {"RGFX_OP_SIGNAL_EVENT", "shell_tests.mm"},
    {"RGFX_OP_WAIT_EVENT", "shell_tests.mm"},
    {"RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES", "test_compute_function_table_bindings"},
    {"RGFX_OP_VIDEO_DECODE_H264", "serializer_tests.cpp"},
    {"RGFX_OP_VIDEO_DECODE_H265", "serializer_tests.cpp"},
    // The object and mesh stages', which an encoder of this file's device (nil) does not send.
    {"RGFX_OP_RENDER_SET_OBJECT_BUFFERS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_MESH_BUFFERS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_OBJECT_TEXTURES", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_MESH_TEXTURES", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_DRAW_MESH_THREADS", "serializer_tests.cpp"},
    {"RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT", "serializer_tests.cpp"},
    // Only older bundles send these; the host takes and drops them.
    {"RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS", "none"},
    {"RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS", "none"},
    {"RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS", "none"},
    {"RGFX_OP_BLIT_OPTIMIZE_FOR_CPU", "none"},
    {"RGFX_OP_BLIT_OPTIMIZE_FOR_CPU_SLICE", "none"},
    {"RGFX_OP_BLIT_OPTIMIZE_FOR_GPU", "none"},
    {"RGFX_OP_BLIT_OPTIMIZE_FOR_GPU_SLICE", "none"},
};

// An op a member of Metal's sends, and its body in 8-byte words: its record, then its records'
// list.
struct Sent {
	uint16_t tag;
	const char *op;
	std::vector<uint64_t> words;
};
#define SENT(op, ...)                                                                              \
	Sent                                                                                           \
	{                                                                                              \
		RGFX_OP_##op, "RGFX_OP_" #op, { __VA_ARGS__ }                                              \
	}

// Two 4-byte fields as the word they make, the first in its low half.
uint64_t two(uint32_t low, uint32_t high) { return low | static_cast<uint64_t>(high) << 32; }
uint64_t two(float low, float high)
{
	uint32_t l, h;
	std::memcpy(&l, &low, sizeof(l));
	std::memcpy(&h, &high, sizeof(h));
	return two(l, h);
}
uint64_t word(double value)
{
	uint64_t bits;
	std::memcpy(&bits, &value, sizeof(bits));
	return bits;
}

// Checks `ops`, an encoder's, against `want`, in order: each op's tag, its body's length and its
// words. Ops of kHeldElsewhere (the pass's begin and end) are passed over. What differs is told
// with both bodies, as a swapped pair of fields shows only there.
void expectSent(const std::vector<Op> &ops, const std::vector<Sent> &want)
{
	auto told = [](const char *who, const std::vector<uint64_t> &words) {
		std::fprintf(stderr, "  %s", who);
		for (uint64_t w : words)
			std::fprintf(stderr, " %llu", static_cast<unsigned long long>(w));
		std::fprintf(stderr, "\n");
	};
	size_t at = 0;
	for (const Op &op : ops) {
		const bool elsewhere = std::any_of(
		    std::begin(kHeldElsewhere), std::end(kHeldElsewhere), [&op](const HeldElsewhere &h) {
			    return std::any_of(std::begin(kWireOps), std::end(kWireOps), [&](const auto &w) {
				    return w.first == op.tag && std::strcmp(w.second, h.op) == 0;
			    });
		    });
		if (elsewhere)
			continue;
		CHECK(at < want.size());
		const Sent &w = want[at++];
		std::vector<uint64_t> words(op.body.size() / 8);
		std::memcpy(words.data(), op.body.data(), words.size() * 8);
		if (op.tag != w.tag || op.body.size() != w.words.size() * 8 || words != w.words) {
			std::fprintf(stderr, "%s (op %#06x sent):\n", w.op, op.tag);
			told("sent  ", words);
			told("wanted", w.words);
			CHECK(!"an op carries each argument in its own field");
		}
		g_checks++;
	}
	CHECK(at == want.size());
}

// Each op of the render, compute and blit encoders, and each video encode, carries each argument
// of the member that sends it in its own field, and no op of the header is left out: every argument
// below differs from the others of its call, so two fields that change places change the words.
void test_each_op_s_words()
{
	QueueFixture fx;
	fx.queue.barrierResources = YES; // as where the host takes the op
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	constexpr uint64_t kB = 0x5001, kC = 0x5002, kD = 0x5003, kT = 0x5101, kU = 0x5102;
	auto buffer = [](uint64_t objId) {
		return [[RgfxBuffer alloc] initWithObjId:objId
		                              gpuAddress:0
		                                  length:4096
		                                 options:0
		                                  device:nil
		                              serializer:nullptr];
	};
	auto texture = [](uint64_t objId) {
		return shapeTexture(
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:64
		                                                      height:64
		                                                   mipmapped:NO],
		    objId);
	};
	// A pipeline, a state, a sampler, a heap, a fence: an encoder names each by its id alone.
	auto named = [](uint64_t objId) -> id {
		return [[RgfxResource alloc] initWithObjId:objId device:nil serializer:nullptr];
	};
	constexpr uint64_t kPipeline = 0x5201, kState = 0x5202, kSampler = 0x5203, kHeap = 0x5204,
	                   kFence = 0x5205;
	id<MTLBuffer> b = buffer(kB), c = buffer(kC), d = buffer(kD);
	id<MTLTexture> t = texture(kT), u = texture(kU);
	id pipeline = named(kPipeline), state = named(kState);
	id heap = named(kHeap), fence = named(kFence);
	id<MTLSamplerState> sampler = named(kSampler);
	fx.ser.setAsker(
	    [](void *, const void *, uint32_t, void *reply, uint32_t, uint32_t *size) {
		    RgfxIcbState answer = {};
		    answer.header = {RGFX_EVT_ICB_STATE, sizeof(answer), 1};
		    answer.status = RGFX_STATUS_OK;
		    answer.gpu_resource_id = 0x3c;
		    std::memcpy(reply, &answer, sizeof(answer));
		    *size = sizeof(answer);
		    return true;
	    },
	    nullptr);
	MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
	icbd.commandTypes = MTLIndirectCommandTypeDraw;
	auto commands = [&] { // of 64 commands: every range below lies within them (RgfxIcbClamp)
		return [RgfxIndirectCommandBuffer icbWithDescriptor:icbd
		                                    maxCommandCount:64
		                                            options:0
		                                             device:nil
		                                         serializer:&fx.ser];
	};
	RgfxIndirectCommandBuffer *icb = commands(), *into = commands();
	fx.ser.setAsker(nullptr, nullptr);
	CHECK(icb != nil && into != nil);
	const uint64_t kIcb = icb.rgfxObjId, kInto = into.rgfxObjId;

	const MTLPrimitiveType strip = MTLPrimitiveTypeTriangleStrip;
	const MTLIndexType wide = MTLIndexTypeUInt32;
	const MTLRenderStages vertex = MTLRenderStageVertex, fragment = MTLRenderStageFragment;
	const NSUInteger offsets[] = {101};
	const NSUInteger strides[] = {102};
	const float lows[] = {1.5f}, highs[] = {2.5f};
	const NSRange one = NSMakeRange(7, 1);

	// --- render ---
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:onePass(t)];
	[r setRenderPipelineState:pipeline];
	[r setDepthStencilState:state];
	[r setViewport:(MTLViewport){1.5, 2.5, 3.5, 4.5, 0.25, 0.75}];
	const MTLViewport viewports[] = {{5.5, 6.5, 7.5, 8.5, 0.125, 0.875}};
	[r setViewports:viewports count:1];
	[r setScissorRect:(MTLScissorRect){11, 12, 13, 14}];
	const MTLScissorRect rects[] = {{15, 16, 17, 18}};
	[r setScissorRects:rects count:1];
	[r setCullMode:MTLCullModeBack];
	[r setFrontFacingWinding:MTLWindingCounterClockwise];
	[r setTriangleFillMode:MTLTriangleFillModeLines];
	[r setDepthClipMode:MTLDepthClipModeClamp];
	[r setDepthBias:1.5f slopeScale:2.5f clamp:3.5f];
	[r setBlendColorRed:0.125f green:0.25f blue:0.5f alpha:0.75f];
	[r setStencilFrontReferenceValue:21 backReferenceValue:22];
	[r setVisibilityResultMode:MTLVisibilityResultModeCounting offset:24];
	const MTLVertexAmplificationViewMapping mappings[] = {{25, 26}};
	[r setVertexAmplificationCount:1 viewMappings:mappings];
	[r setTessellationFactorBuffer:b offset:27 instanceStride:28];
	[r setTessellationFactorScale:4.5f];
	((void (*)(id, SEL, float))objc_msgSend)(r, @selector(setLineWidth:), 3.5f);
	((void (*)(id, SEL, BOOL, NSUInteger))objc_msgSend)(
	    r, @selector(setPrimitiveRestartEnabled:index:), YES, 29);
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(r, @selector(setProvokingVertexMode:), 1);
	[r setColorStoreAction:MTLStoreActionStore atIndex:3];
	[r setDepthStoreAction:MTLStoreActionMultisampleResolve];
	[r setStencilStoreAction:MTLStoreActionStoreAndMultisampleResolve];

	[r setVertexBuffer:b offset:31 atIndex:4];
	[r setVertexBufferOffset:32 atIndex:5];
	[r setVertexBufferOffset:33 attributeStride:34 atIndex:6];
	[r setVertexBuffers:&b offsets:offsets withRange:one];
	[r setVertexBuffers:&b offsets:offsets attributeStrides:strides withRange:one];
	[r setVertexTextures:&u withRange:one];
	[r setVertexSamplerStates:&sampler withRange:one];
	[r setVertexSamplerStates:&sampler lodMinClamps:lows lodMaxClamps:highs withRange:one];
	[r setFragmentBuffer:c offset:35 atIndex:8];
	[r setFragmentBufferOffset:36 atIndex:9];
	[r setFragmentTexture:u atIndex:10];
	[r setFragmentBuffers:&c offsets:offsets withRange:one];
	[r setFragmentTextures:&u withRange:one];
	[r setFragmentSamplerStates:&sampler withRange:one];
	[r setFragmentSamplerStates:&sampler lodMinClamps:lows lodMaxClamps:highs withRange:one];
	[r setTileBufferOffset:37 atIndex:11];
	[r setTileBuffers:&d offsets:offsets withRange:one];
	[r setTileTextures:&u withRange:one];
	[r setTileSamplerStates:&sampler withRange:one];
	[r setTileSamplerStates:&sampler lodMinClamps:lows lodMaxClamps:highs withRange:one];
	[r setThreadgroupMemoryLength:48 offset:64 atIndex:12];
	[r dispatchThreadsPerTile:MTLSizeMake(38, 39, 1)];

	[r drawPrimitives:strip vertexStart:41 vertexCount:42];
	[r drawPrimitives:strip vertexStart:41 vertexCount:42 instanceCount:43];
	[r drawPrimitives:strip vertexStart:41 vertexCount:42 instanceCount:43 baseInstance:44];
	[r drawPrimitives:strip indirectBuffer:c indirectBufferOffset:45];
	[r drawIndexedPrimitives:strip indexCount:46 indexType:wide indexBuffer:b indexBufferOffset:47];
	[r drawIndexedPrimitives:strip
	              indexCount:46
	               indexType:wide
	             indexBuffer:b
	       indexBufferOffset:47
	           instanceCount:48];
	[r drawIndexedPrimitives:strip
	              indexCount:46
	               indexType:wide
	             indexBuffer:b
	       indexBufferOffset:47
	           instanceCount:48
	              baseVertex:-49
	            baseInstance:50];
	[r drawIndexedPrimitives:strip
	               indexType:wide
	             indexBuffer:b
	       indexBufferOffset:47
	          indirectBuffer:c
	    indirectBufferOffset:51];
	[r drawPatches:3
	                patchStart:52
	                patchCount:53
	          patchIndexBuffer:b
	    patchIndexBufferOffset:54
	             instanceCount:55
	              baseInstance:56];
	[r drawPatches:3
	          patchIndexBuffer:b
	    patchIndexBufferOffset:54
	            indirectBuffer:c
	      indirectBufferOffset:57];
	[r drawIndexedPatches:3
	                       patchStart:52
	                       patchCount:53
	                 patchIndexBuffer:b
	           patchIndexBufferOffset:54
	          controlPointIndexBuffer:c
	    controlPointIndexBufferOffset:58
	                    instanceCount:55
	                     baseInstance:56];
	[r drawIndexedPatches:3
	                 patchIndexBuffer:b
	           patchIndexBufferOffset:54
	          controlPointIndexBuffer:c
	    controlPointIndexBufferOffset:58
	                   indirectBuffer:d
	             indirectBufferOffset:59];
	[r executeCommandsInBuffer:icb withRange:NSMakeRange(5, 6)];
	[r executeCommandsInBuffer:icb indirectBuffer:c indirectBufferOffset:60];

	[r memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:vertex beforeStages:fragment];
	id<MTLResource> resource = b;
	[r memoryBarrierWithResources:&resource count:1 afterStages:fragment beforeStages:vertex];
	[r barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageVertex];
	[r updateFence:fence afterStages:vertex];
	[r waitForFence:fence beforeStages:fragment];
	[r useResources:&resource count:1 usage:MTLResourceUsageRead];
	[r useResources:&resource count:1 usage:MTLResourceUsageRead stages:fragment];
	[r useHeap:heap];
	[r useHeap:heap stages:fragment];
	[r endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	const uint64_t kBufferKind = RGFX_RESOURCE_KIND_BUFFER;
	const std::vector<Sent> render = {
	    SENT(RENDER_SET_RENDER_PIPELINE_STATE, kPipeline),
	    SENT(RENDER_SET_DEPTH_STENCIL_STATE, kState),
	    SENT(RENDER_SET_VIEWPORT, word(1.5), word(2.5), word(3.5), word(4.5), word(0.25),
	         word(0.75)),
	    SENT(RENDER_SET_VIEWPORTS, 1, word(5.5), word(6.5), word(7.5), word(8.5), word(0.125),
	         word(0.875)),
	    SENT(RENDER_SET_SCISSOR_RECT, 11, 12, 13, 14),
	    SENT(RENDER_SET_SCISSOR_RECTS, 1, 15, 16, 17, 18),
	    SENT(RENDER_SET_CULL_MODE, MTLCullModeBack),
	    SENT(RENDER_SET_FRONT_FACING_WINDING, MTLWindingCounterClockwise),
	    SENT(RENDER_SET_TRIANGLE_FILL_MODE, MTLTriangleFillModeLines),
	    SENT(RENDER_SET_DEPTH_CLIP_MODE_SPI, MTLDepthClipModeClamp),
	    SENT(RENDER_SET_DEPTH_BIAS, two(1.5f, 2.5f), two(3.5f, 0.0f)),
	    SENT(RENDER_SET_BLEND_COLOR_RED, two(0.125f, 0.25f), two(0.5f, 0.75f)),
	    SENT(RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE, two(21u, 22u)),
	    SENT(RENDER_SET_VISIBILITY_RESULT_MODE, MTLVisibilityResultModeCounting, 24),
	    SENT(RENDER_SET_VERTEX_AMPLIFICATION_COUNT, 1, two(25u, 26u)),
	    SENT(RENDER_SET_TESSELLATION_FACTOR_BUFFER, kB, 27, 28),
	    SENT(RENDER_SET_TESSELLATION_FACTOR_SCALE, two(4.5f, 0.0f)),
	    SENT(RENDER_SET_LINE_WIDTH, two(3.5f, 0.0f)),
	    SENT(RENDER_SET_PRIMITIVE_RESTART_ENABLED, 29, 1),
	    SENT(RENDER_SET_PROVOKING_VERTEX_MODE, 1),
	    SENT(RENDER_SET_COLOR_STORE_ACTION, MTLStoreActionStore, 3),
	    SENT(RENDER_SET_DEPTH_STORE_ACTION, MTLStoreActionMultisampleResolve),
	    SENT(RENDER_SET_STENCIL_STORE_ACTION, MTLStoreActionStoreAndMultisampleResolve),
	    SENT(RENDER_SET_VERTEX_BUFFER, kB, 31, 4),
	    SENT(RENDER_SET_VERTEX_BUFFER_OFFSET, 32, 5),
	    SENT(RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE, 33, 34, 6),
	    SENT(RENDER_SET_VERTEX_BUFFERS, 7, 1, kB, 101),
	    SENT(RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES, 7, 1, kB, 101, 102),
	    SENT(RENDER_SET_VERTEX_TEXTURES, 7, 1, kU),
	    SENT(RENDER_SET_VERTEX_SAMPLER_STATES, 7, 1, kSampler),
	    SENT(RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS, 7, 1, kSampler, two(1.5f, 2.5f)),
	    SENT(RENDER_SET_FRAGMENT_BUFFER, kC, 35, 8),
	    SENT(RENDER_SET_FRAGMENT_BUFFER_OFFSET, 36, 9),
	    SENT(RENDER_SET_FRAGMENT_TEXTURE, kU, 10),
	    SENT(RENDER_SET_FRAGMENT_BUFFERS, 7, 1, kC, 101),
	    SENT(RENDER_SET_FRAGMENT_TEXTURES, 7, 1, kU),
	    SENT(RENDER_SET_FRAGMENT_SAMPLER_STATES, 7, 1, kSampler),
	    SENT(RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS, 7, 1, kSampler, two(1.5f, 2.5f)),
	    SENT(RENDER_SET_TILE_BUFFER_OFFSET, 37, 11),
	    SENT(RENDER_SET_TILE_BUFFERS, 7, 1, kD, 101),
	    SENT(RENDER_SET_TILE_TEXTURES, 7, 1, kU),
	    SENT(RENDER_SET_TILE_SAMPLER_STATES, 7, 1, kSampler),
	    SENT(RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS, 7, 1, kSampler, two(1.5f, 2.5f)),
	    SENT(RENDER_SET_THREADGROUP_MEMORY_LENGTH, 48, 64, 12),
	    SENT(RENDER_DISPATCH_THREADS_PER_TILE, 38, 39, 1),
	    SENT(RENDER_DRAW_PRIMITIVES, strip, 41, 42),
	    SENT(RENDER_DRAW_PRIMITIVES_INSTANCES, strip, 41, 42, 43),
	    SENT(RENDER_DRAW_PRIMITIVES_BASE, strip, 41, 42, 43, 44),
	    SENT(RENDER_DRAW_PRIMITIVES_INDIRECT, strip, kC, 45),
	    SENT(RENDER_DRAW_INDEXED_PRIMITIVES, strip, 46, wide, kB, 47),
	    SENT(RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES, strip, 46, wide, kB, 47, 48),
	    SENT(RENDER_DRAW_INDEXED_PRIMITIVES_BASE, strip, 46, wide, kB, 47, 48,
	         static_cast<uint64_t>(-49), 50),
	    SENT(RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT, strip, wide, kB, 47, kC, 51),
	    SENT(RENDER_DRAW_PATCHES, 3, 52, 53, kB, 54, 55, 56),
	    SENT(RENDER_DRAW_PATCHES_INDIRECT, 3, kB, 54, kC, 57),
	    SENT(RENDER_DRAW_INDEXED_PATCHES, 3, 52, 53, kB, 54, kC, 58, 55, 56),
	    SENT(RENDER_DRAW_INDEXED_PATCHES_INDIRECT, 3, kB, 54, kC, 58, kD, 59),
	    SENT(RENDER_EXECUTE_COMMANDS_IN_BUFFER, kIcb, 5, 6),
	    SENT(RENDER_EXECUTE_COMMANDS_INDIRECT, kIcb, kC, 60),
	    SENT(RENDER_MEMORY_BARRIER_WITH_SCOPE, MTLBarrierScopeBuffers, vertex, fragment),
	    SENT(RENDER_MEMORY_BARRIER_WITH_RESOURCES, 1, fragment, vertex, kB, kBufferKind),
	    SENT(QUEUE_BARRIER, MTLStageFragment, MTLStageVertex),
	    SENT(RENDER_UPDATE_FENCE, kFence, vertex),
	    SENT(RENDER_WAIT_FOR_FENCE, kFence, fragment),
	    SENT(RENDER_USE_RESOURCES, 1, MTLResourceUsageRead, kB, kBufferKind),
	    SENT(RENDER_USE_RESOURCES_STAGES, 1, MTLResourceUsageRead, fragment, kB, kBufferKind),
	    SENT(RENDER_USE_HEAPS, 1, kHeap),
	    SENT(RENDER_USE_HEAPS_STAGES, 1, fragment, kHeap),
	};
	expectSent(fx.nextOps(&seqno), render);
	fx.complete(cb, seqno);

	// --- compute ---
	cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
	[k setComputePipelineState:pipeline];
	[k setBufferOffset:61 atIndex:2];
	[k setBufferOffset:62 attributeStride:63 atIndex:3];
	[k setBuffers:&b offsets:offsets withRange:one];
	[k setBuffers:&b offsets:offsets attributeStrides:strides withRange:one];
	[k setTexture:u atIndex:4];
	[k setTextures:&u withRange:one];
	[k setSamplerStates:&sampler withRange:one];
	[k setSamplerStates:&sampler lodMinClamps:lows lodMaxClamps:highs withRange:one];
	[k setVisibleFunctionTable:named(0x5206) atBufferIndex:5];
	[k setThreadgroupMemoryLength:64 atIndex:6];
	[k setImageblockWidth:65 height:66];
	[k setStageInRegion:MTLRegionMake3D(1, 2, 3, 4, 5, 6)];
	[k setStageInRegionWithIndirectBuffer:c indirectBufferOffset:67];
	[k dispatchThreadgroups:MTLSizeMake(1, 2, 3) threadsPerThreadgroup:MTLSizeMake(4, 5, 6)];
	[k dispatchThreadgroupsWithIndirectBuffer:c
	                     indirectBufferOffset:68
	                    threadsPerThreadgroup:MTLSizeMake(4, 5, 6)];
	[k dispatchThreads:MTLSizeMake(7, 8, 9) threadsPerThreadgroup:MTLSizeMake(4, 5, 6)];
	[k useResources:&resource count:1 usage:MTLResourceUsageRead];
	[k useHeap:heap];
	[k memoryBarrierWithResources:&resource count:1];
	[k memoryBarrierWithScope:MTLBarrierScopeTextures];
	[k updateFence:fence];
	[k waitForFence:fence];
	[k executeCommandsInBuffer:icb withRange:NSMakeRange(5, 6)];
	[k executeCommandsInBuffer:icb indirectBuffer:c indirectBufferOffset:69];
	[k endEncoding];
	[cb commit];
	const std::vector<Sent> compute = {
	    SENT(COMPUTE_SET_COMPUTE_PIPELINE_STATE, kPipeline),
	    SENT(COMPUTE_SET_BUFFER_OFFSET, 61, 2),
	    SENT(COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE, 62, 63, 3),
	    SENT(COMPUTE_SET_BUFFERS, 7, 1, kB, 101),
	    SENT(COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES, 7, 1, kB, 101, 102),
	    SENT(COMPUTE_SET_TEXTURE, kU, 4),
	    SENT(COMPUTE_SET_TEXTURES, 7, 1, kU),
	    SENT(COMPUTE_SET_SAMPLER_STATES, 7, 1, kSampler),
	    SENT(COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS, 7, 1, kSampler, two(1.5f, 2.5f)),
	    SENT(COMPUTE_SET_VISIBLE_FUNCTION_TABLE, 0x5206, 5),
	    SENT(COMPUTE_SET_THREADGROUP_MEMORY_LENGTH, 64, 6),
	    SENT(COMPUTE_SET_IMAGEBLOCK_WIDTH, 65, 66),
	    SENT(COMPUTE_SET_STAGE_IN_REGION, 1, 2, 3, 4, 5, 6),
	    SENT(COMPUTE_SET_STAGE_IN_REGION_INDIRECT, kC, 67),
	    SENT(COMPUTE_DISPATCH_THREADGROUPS, 1, 2, 3, 4, 5, 6),
	    SENT(COMPUTE_DISPATCH_THREADGROUPS_INDIRECT, kC, 68, 4, 5, 6),
	    SENT(COMPUTE_DISPATCH_THREADS, 7, 8, 9, 4, 5, 6),
	    // A compute encoder's resource is its kind first (RgfxComputeResourceRef).
	    SENT(COMPUTE_USE_RESOURCES, 1, MTLResourceUsageRead, kBufferKind, kB),
	    SENT(COMPUTE_USE_HEAPS, 1, kHeap),
	    SENT(COMPUTE_MEMORY_BARRIER_RESOURCES, 1, kBufferKind, kB),
	    SENT(COMPUTE_MEMORY_BARRIER_SCOPE, MTLBarrierScopeTextures),
	    SENT(COMPUTE_UPDATE_FENCE, kFence),
	    SENT(COMPUTE_WAIT_FOR_FENCE, kFence),
	    SENT(COMPUTE_EXECUTE_COMMANDS_IN_BUFFER, kIcb, 5, 6),
	    SENT(COMPUTE_EXECUTE_COMMANDS_INDIRECT, kIcb, kC, 69),
	};
	expectSent(fx.nextOps(&seqno), compute);
	fx.complete(cb, seqno);

	// --- blit ---
	cb = [fx.queue commandBuffer];
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	const MTLOrigin from = MTLOriginMake(73, 74, 75), to = MTLOriginMake(76, 77, 78);
	const MTLSize size = MTLSizeMake(79, 80, 81);
	const MTLBlitOption option = MTLBlitOptionDepthFromDepthStencil;
	[l copyFromBuffer:b sourceOffset:71 toBuffer:c destinationOffset:72 size:70];
	[l copyFromBuffer:b
	         sourceOffset:71
	    sourceBytesPerRow:82
	  sourceBytesPerImage:83
	           sourceSize:size
	            toTexture:u
	     destinationSlice:84
	     destinationLevel:85
	    destinationOrigin:to];
	[l copyFromBuffer:b
	         sourceOffset:71
	    sourceBytesPerRow:82
	  sourceBytesPerImage:83
	           sourceSize:size
	            toTexture:u
	     destinationSlice:84
	     destinationLevel:85
	    destinationOrigin:to
	              options:option];
	[l copyFromTexture:t
	                 sourceSlice:86
	                 sourceLevel:87
	                sourceOrigin:from
	                  sourceSize:size
	                    toBuffer:c
	           destinationOffset:72
	      destinationBytesPerRow:88
	    destinationBytesPerImage:89];
	[l copyFromTexture:t
	                 sourceSlice:86
	                 sourceLevel:87
	                sourceOrigin:from
	                  sourceSize:size
	                    toBuffer:c
	           destinationOffset:72
	      destinationBytesPerRow:88
	    destinationBytesPerImage:89
	                     options:option];
	[l copyFromTexture:t
	          sourceSlice:86
	          sourceLevel:87
	         sourceOrigin:from
	           sourceSize:size
	            toTexture:u
	     destinationSlice:84
	     destinationLevel:85
	    destinationOrigin:to];
	[l copyFromTexture:t
	         sourceSlice:86
	         sourceLevel:87
	           toTexture:u
	    destinationSlice:84
	    destinationLevel:85
	          sliceCount:90
	          levelCount:91];
	[l generateMipmapsForTexture:u];
	[l fillBuffer:c range:NSMakeRange(92, 93) value:94];
	[l copyIndirectCommandBuffer:icb
	                 sourceRange:NSMakeRange(5, 6)
	                 destination:into
	            destinationIndex:9];
	[l optimizeIndirectCommandBuffer:icb withRange:NSMakeRange(7, 8)];
	[l resetCommandsInBuffer:into withRange:NSMakeRange(10, 11)];
	[l synchronizeResource:b];
	[l synchronizeTexture:u slice:95 level:96];
	[l updateFence:fence];
	[l waitForFence:fence];
	[l endEncoding];
	[cb commit];
	const std::vector<Sent> blit = {
	    SENT(BLIT_COPY_BUFFER_TO_BUFFER, kB, kC, 71, 72, 70),
	    SENT(BLIT_COPY_BUFFER_TO_TEXTURE, kB, kU, 71, 82, 83, 79, 80, 81, 84, 85, 76, 77, 78),
	    SENT(BLIT_COPY_BUFFER_TO_TEXTURE_OPTIONS, kB, kU, 71, 82, 83, 79, 80, 81, 84, 85, 76, 77,
	         78, option),
	    SENT(BLIT_COPY_TEXTURE_TO_BUFFER, kT, kC, 86, 87, 73, 74, 75, 79, 80, 81, 72, 88, 89),
	    SENT(BLIT_COPY_TEXTURE_TO_BUFFER_OPTIONS, kT, kC, 86, 87, 73, 74, 75, 79, 80, 81, 72, 88,
	         89, option),
	    SENT(BLIT_COPY_TEXTURE_REGION, kT, kU, 86, 87, 73, 74, 75, 79, 80, 81, 84, 85, 76, 77, 78),
	    SENT(BLIT_COPY_TEXTURE_SLICES, kT, kU, 86, 87, 84, 85, 90, 91),
	    SENT(BLIT_GENERATE_MIPMAPS, kU),
	    SENT(BLIT_FILL_BUFFER, kC, 92, 93, 94),
	    SENT(BLIT_COPY_INDIRECT_COMMAND_BUFFER, kIcb, kInto, 5, 6, 9),
	    SENT(BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER, kIcb, 7, 8),
	    SENT(BLIT_RESET_COMMANDS_IN_BUFFER, kInto, 10, 11),
	    SENT(BLIT_SYNCHRONIZE_RESOURCE, kB, kBufferKind),
	    SENT(BLIT_SYNCHRONIZE_TEXTURE, kU, 95, 96),
	    SENT(BLIT_UPDATE_FENCE, kFence),
	    SENT(BLIT_WAIT_FOR_FENCE, kFence),
	};
	expectSent(fx.nextOps(&seqno), blit);
	fx.complete(cb, seqno);

	// --- video ---
	RgfxVideoOpEncode frame = {};
	frame.bitstream_offset = 103;
	frame.bitstream_capacity = 104;
	frame.result_offset = 105;
	frame.frame_index = 106;
	frame.flags = 107;
	RgfxVideoEncodeSettings settings = {};
	auto *bytes = reinterpret_cast<uint8_t *>(&settings);
	for (size_t i = 0; i < sizeof(settings); i++)
		bytes[i] = static_cast<uint8_t>(i + 1);
	cb = [fx.queue commandBuffer];
	[(RgfxCmdBuffer *)cb rgfxEncodeVideoSession:0x5301
	                                      codec:RGFX_VIDEO_CODEC_H264
	                                     encode:frame
	                                   settings:&settings
	                                       luma:t
	                                     chroma:u
	                                     output:c];
	[cb commit];
	const uint64_t kNoSettings = two(107u, 0u), kSettings = two(107u, sizeof(settings));
	std::vector<Sent> h264 = {
	    SENT(VIDEO_ENCODE_H264, kT, kU, kC, 103, 104, kC, 105, 106, kSettings),
	};
	static_assert(sizeof(settings) % 8 == 0, "the settings are whole words");
	for (size_t i = 0; i < sizeof(settings); i += 8) {
		uint64_t eight;
		std::memcpy(&eight, bytes + i, sizeof(eight));
		h264[0].words.push_back(eight);
	}
	expectSent(fx.nextOps(&seqno), h264);
	fx.complete(cb, seqno);
	cb = [fx.queue commandBuffer];
	[(RgfxCmdBuffer *)cb rgfxEncodeVideoSession:0x5301
	                                      codec:RGFX_VIDEO_CODEC_HEVC
	                                     encode:frame
	                                   settings:nullptr
	                                       luma:t
	                                     chroma:u
	                                     output:c];
	[cb commit];
	const std::vector<Sent> h265 = {
	    SENT(VIDEO_ENCODE_H265, kT, kU, kC, 103, 104, kC, 105, 106, kNoSettings),
	};
	expectSent(fx.nextOps(&seqno), h265);
	fx.complete(cb, seqno);

	// Every op of the header has its row, here or in kHeldElsewhere, and only in one of them.
	const std::vector<Sent> *const all[] = {&render, &compute, &blit, &h264, &h265};
	for (const auto &[tag, name] : kWireOps) {
		size_t rows = 0;
		for (const std::vector<Sent> *sent : all)
			for (const Sent &s : *sent)
				rows += s.tag == tag;
		for (const HeldElsewhere &h : kHeldElsewhere)
			rows += std::strcmp(h.op, name) == 0;
		if (rows != 1)
			std::fprintf(stderr, "%s has %zu rows, not one (test_each_op_s_words)\n", name, rows);
		CHECK(rows == 1);
	}
	} // @autoreleasepool
}

// --- the encoders ----------------------------------------------------------------

// Every encoder's inline bytes land in one upload chunk of the command buffer's, at 64-byte
// boundaries, bound as a buffer at their offset; the chunk is made once (one
// BUFFER_OVER_HOST_MEMORY), given back when the host completes the buffer, and the next buffer
// fills it again from its start.
void test_inline_bytes()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);

	const uint32_t a[4] = {0x11111111, 0x22222222, 0x33333333, 0x44444444};
	const float f[3] = {1.0f, 2.0f, 3.0f};
	const uint8_t t[8] = {9, 8, 7, 6, 5, 4, 3, 2};

	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	[renc setVertexBytes:a length:sizeof(a) atIndex:1];
	[renc setFragmentBytes:f length:sizeof(f) atIndex:2];
	[renc setVertexBytes:a length:8 attributeStride:4 atIndex:3];
	[renc setTileBytes:t length:sizeof(t) atIndex:0];
	[renc endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	[cenc setBytes:t length:sizeof(t) atIndex:5];
	[cenc setBytes:a length:12 attributeStride:8 atIndex:6];
	[cenc endEncoding];

	// One chunk was made, over a region block.
	auto chunk = expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
	CHECK(chunk.length == RgfxUploadArena::kUploadChunkSize);
	CHECK(chunk.region_offset >= RGFX_ALLOCATIONS_OFFSET);
	CHECK(chunk.options == MTLResourceStorageModeShared);
	RgfxMsgHeader none = {};
	std::vector<uint8_t> noneBytes;
	CHECK(!fx.control.next(&none, &noneBytes));

	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);

	const Op *v = findOp(ops, RGFX_OP_RENDER_SET_VERTEX_BUFFER);
	CHECK(v != nullptr);
	auto vb = v->as<RgfxOpSetBuffer>();
	CHECK(vb.buffer_obj_id == chunk.obj_id && vb.offset == 0 && vb.index == 1);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 0), a, sizeof(a)) == 0);

	const Op *fr = findOp(ops, RGFX_OP_RENDER_SET_FRAGMENT_BUFFER);
	CHECK(fr != nullptr);
	auto fb = fr->as<RgfxOpSetBuffer>();
	CHECK(fb.buffer_obj_id == chunk.obj_id && fb.offset == 64 && fb.index == 2);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 64), f, sizeof(f)) == 0);

	const Op *vs = findOp(ops, RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES);
	CHECK(vs != nullptr);
	auto vsh = vs->as<RgfxOpBindRange>();
	CHECK(vsh.location == 3 && vsh.length == 1);
	auto vse = vs->elem<RgfxOpBindRange, RgfxBufferStrideBinding>(0);
	CHECK(vse.buffer_obj_id == chunk.obj_id && vse.offset == 128 && vse.stride == 4);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 128), a, 8) == 0);

	const Op *tl = findOp(ops, RGFX_OP_RENDER_SET_TILE_BUFFERS);
	CHECK(tl != nullptr);
	auto tle = tl->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
	CHECK(tle.buffer_obj_id == chunk.obj_id && tle.offset == 192);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 192), t, sizeof(t)) == 0);

	const Op *cs = findOp(ops, RGFX_OP_COMPUTE_SET_BUFFERS);
	CHECK(cs != nullptr);
	auto csh = cs->as<RgfxOpBindRange>();
	CHECK(csh.location == 5 && csh.length == 1);
	auto cse = cs->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
	CHECK(cse.buffer_obj_id == chunk.obj_id && cse.offset == 256);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 256), t, sizeof(t)) == 0);

	const Op *css = findOp(ops, RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES);
	CHECK(css != nullptr);
	auto csse =
	    css->elem<RgfxOpBindRange, RgfxBufferStrideBinding>(0);
	CHECK(csse.buffer_obj_id == chunk.obj_id && csse.offset == 320 && csse.stride == 8);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 320), a, 12) == 0);

	// While the host has not completed the buffer, the next one takes a chunk of its own.
	id<MTLCommandBuffer> cb2 = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc2 = [cb2 renderCommandEncoderWithDescriptor:onePass(target)];
	[renc2 setVertexBytes:f length:sizeof(f) atIndex:0];
	[renc2 endEncoding];
	auto chunk2 =
	    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
	CHECK(chunk2.obj_id != chunk.obj_id && chunk2.region_offset != chunk.region_offset);
	[cb2 commit];
	uint64_t seqno2 = 0;
	(void)fx.nextOps(&seqno2);

	// Once the host completes the first, its chunk is reused from its start: no new create.
	fx.complete(cb, seqno);
	id<MTLCommandBuffer> cb3 = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> cenc3 = [cb3 computeCommandEncoder];
	[cenc3 setBytes:a length:sizeof(a) atIndex:0];
	[cenc3 endEncoding];
	CHECK(!fx.control.next(&none, &noneBytes));
	[cb3 commit];
	uint64_t seqno3 = 0;
	std::vector<Op> ops3 = fx.nextOps(&seqno3);
	auto cse3 = findOp(ops3, RGFX_OP_COMPUTE_SET_BUFFERS)
	                ->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
	CHECK(cse3.buffer_obj_id == chunk.obj_id && cse3.offset == 0);
	CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 0), a, sizeof(a)) == 0);

	// Bytes larger than a chunk take a chunk of their own size, rounded up to a page.
	std::vector<uint8_t> big(RgfxUploadArena::kUploadChunkSize + 100, 0x5a);
	id<MTLCommandBuffer> cb4 = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> cenc4 = [cb4 computeCommandEncoder];
	[cenc4 setBytes:big.data() length:big.size() atIndex:0];
	[cenc4 endEncoding];
	auto chunk4 =
	    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
	CHECK(chunk4.length == RgfxUploadArena::kUploadChunkSize + 0x1000);
	CHECK(std::memcmp(fx.regionAt(chunk4.region_offset, 0), big.data(), big.size()) == 0);
	fx.complete(cb2, seqno2);
	fx.complete(cb3, seqno3);
	} // @autoreleasepool
}

// A call's bytes go in a chunk only where 192 bytes stay free behind them, so a shader that reads
// 256 bytes from a call's start, past the bytes the app handed in, stays in the chunk; the next
// call takes a chunk of its own. A call that all but fills a chunk, or fills it, lies at the start
// of one.
void test_inline_bytes_keep_room()
{
	QueueFixture fx;
	@autoreleasepool {
	const uint64_t kChunk = RgfxUploadArena::kUploadChunkSize;
	const std::vector<uint8_t> bytes(kChunk, 0x5a);
	// Each call's length, the chunk it goes in and its offset there.
	struct {
		uint64_t length, chunk, offset;
	} const calls[] = {
	    {kChunk - 256, 0, 0}, {64, 0, kChunk - 256}, {1, 1, 0},      {kChunk - 256, 1, 64},
	    {1, 2, 0},            {kChunk - 191, 3, 0},  {kChunk, 4, 0}, {64, 5, 0},
	};
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	NSUInteger index = 0;
	for (const auto &call : calls)
		[cenc setBytes:bytes.data() length:call.length atIndex:index++];
	[cenc endEncoding];
	std::vector<uint64_t> chunks;
	RgfxMsgHeader header = {};
	std::vector<uint8_t> message;
	while (fx.control.next(&header, &message)) {
		CHECK(header.type == RGFX_CMD_BUFFER_OVER_HOST_MEMORY &&
		      message.size() == sizeof(RgfxBufferOverHostMemory));
		RgfxBufferOverHostMemory chunk;
		std::memcpy(&chunk, message.data(), sizeof(chunk));
		CHECK(chunk.length == kChunk);
		chunks.push_back(chunk.obj_id);
	}
	CHECK(chunks.size() == 6);
	[cb commit];
	uint64_t seqno = 0;
	size_t seen = 0;
	for (const Op &op : fx.nextOps(&seqno)) {
		if (op.tag != RGFX_OP_COMPUTE_SET_BUFFERS)
			continue;
		CHECK(seen < std::size(calls));
		if (seen == std::size(calls))
			break;
		auto bound = op.elem<RgfxOpBindRange, RgfxBufferBinding>(0);
		CHECK(bound.buffer_obj_id == chunks[calls[seen].chunk] &&
		      bound.offset == calls[seen].offset);
		seen++;
	}
	CHECK(seen == std::size(calls));
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A parallel pass's sub-encoders put inline bytes from threads of their own at once, each into a
// run of a chunk of its own: every binding holds its own bytes, at a place no other binding has,
// in its sub-encoder's order; and the encoder after the pass fills on in a run one of them
// handed back as it ended.
void test_inline_bytes_parallel()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	constexpr uint32_t kSubs = 4, kPuts = 40;
	auto put = [](id<MTLRenderCommandEncoder> sub, uint32_t i, uint32_t j) {
		const uint32_t v[4] = {i, j, 0x5eed0000u + i, ~j};
		[sub setVertexBytes:v length:sizeof(v) atIndex:0];
	};
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLParallelRenderCommandEncoder> par =
	    [cb parallelRenderCommandEncoderWithDescriptor:onePass(target)];
	std::vector<id<MTLRenderCommandEncoder>> subs;
	// Each sub-encoder's first put here, so each holds a run before any hands one back.
	for (uint32_t i = 0; i < kSubs; i++) {
		subs.push_back([par renderCommandEncoder]);
		put(subs[i], i, 0);
	}
	std::vector<std::thread> threads;
	for (uint32_t i = 0; i < kSubs; i++) {
		id<MTLRenderCommandEncoder> sub = subs[i];
		threads.emplace_back([sub, i, put] {
			@autoreleasepool {
				for (uint32_t j = 1; j < kPuts; j++)
					put(sub, i, j);
				[sub endEncoding];
			}
		});
	}
	for (std::thread &t : threads)
		t.join();
	[par endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	const uint32_t last[4] = {9, 8, 7, 6};
	[cenc setBytes:last length:sizeof(last) atIndex:0];
	[cenc endEncoding];

	// One chunk a sub-encoder, and none for the compute encoder.
	std::vector<RgfxBufferOverHostMemory> chunks;
	for (uint32_t i = 0; i < kSubs; i++)
		chunks.push_back(
		    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY));
	RgfxMsgHeader none = {};
	std::vector<uint8_t> noneBytes;
	CHECK(!fx.control.next(&none, &noneBytes));
	auto chunkOf = [&](uint64_t objId) -> const RgfxBufferOverHostMemory * {
		for (const RgfxBufferOverHostMemory &c : chunks) {
			if (c.obj_id == objId)
				return &c;
		}
		return nullptr;
	};

	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	std::vector<std::pair<uint64_t, uint64_t>> places;
	std::vector<uint32_t> next(kSubs, 0);
	for (const Op &op : ops) {
		if (op.tag != RGFX_OP_RENDER_SET_VERTEX_BUFFER)
			continue;
		auto vb = op.as<RgfxOpSetBuffer>();
		const RgfxBufferOverHostMemory *c = chunkOf(vb.buffer_obj_id);
		CHECK(c != nullptr && vb.index == 0 && vb.offset % 64 == 0);
		if (c == nullptr)
			continue;
		const std::pair<uint64_t, uint64_t> place(vb.buffer_obj_id, vb.offset);
		CHECK(std::find(places.begin(), places.end(), place) == places.end());
		places.push_back(place);
		uint32_t v[4];
		std::memcpy(v, fx.regionAt(c->region_offset, vb.offset), sizeof(v));
		CHECK(v[0] < kSubs);
		if (v[0] >= kSubs)
			continue;
		CHECK(v[1] == next[v[0]] && v[2] == 0x5eed0000u + v[0] && v[3] == ~v[1]);
		next[v[0]]++;
	}
	for (uint32_t i = 0; i < kSubs; i++)
		CHECK(next[i] == kPuts);
	// The compute encoder's bytes follow a sub-encoder's last, in its chunk.
	const Op *cs = findOp(ops, RGFX_OP_COMPUTE_SET_BUFFERS);
	CHECK(cs != nullptr);
	auto cse = cs->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
	const RgfxBufferOverHostMemory *cc = chunkOf(cse.buffer_obj_id);
	CHECK(cc != nullptr && cse.offset == kPuts * 64);
	if (cc != nullptr)
		CHECK(std::memcmp(fx.regionAt(cc->region_offset, cse.offset), last, sizeof(last)) == 0);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// The records of the stream's UPLOADS_WRITTEN, which lies before its first encoder; none
// where it holds none.
std::vector<RgfxUploadWritten> writtenOf(const std::vector<Op> &ops)
{
	std::vector<RgfxUploadWritten> written;
	bool seen = false, encoder = false;
	for (const Op &op : ops) {
		if (op.tag == RGFX_OP_ENCODER_BEGIN_RENDER || op.tag == RGFX_OP_ENCODER_BEGIN_COMPUTE ||
		    op.tag == RGFX_OP_ENCODER_BEGIN_BLIT)
			encoder = true;
		if (op.tag != RGFX_OP_UPLOADS_WRITTEN)
			continue;
		CHECK(!seen && !encoder);
		seen = true;
		CHECK(op.body.size() % sizeof(RgfxUploadWritten) == 0);
		for (size_t at = 0; at + sizeof(RgfxUploadWritten) <= op.body.size();
		     at += sizeof(RgfxUploadWritten)) {
			RgfxUploadWritten w = {};
			std::memcpy(&w, op.body.data() + at, sizeof(w));
			written.push_back(w);
		}
	}
	return written;
}

// Where the device keeps a GPU copy of a Managed buffer (uploadsManaged), the chunks are Managed,
// and each commit names what its encoders wrote in each chunk it used in one
// RGFX_OP_UPLOADS_WRITTEN before its first encoder: a record a chunk, from its start to the end of
// the last bytes put there. It posts no range message on the control ring, and a buffer that put
// no bytes carries no such op. A command buffer committed while an earlier one is in flight takes
// a chunk of its own, and a chunk the host completed is reused with the extent of its new bytes
// alone. With Shared chunks a commit tells nothing.
void test_inline_bytes_managed()
{
	MTLTextureDescriptor *shape =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	RgfxMsgHeader none = {};
	std::vector<uint8_t> noneBytes;
	const uint32_t a[4] = {0x11111111, 0x22222222, 0x33333333, 0x44444444};
	const uint8_t t[8] = {9, 8, 7, 6, 5, 4, 3, 2};
	{
		QueueFixture fx;
		@autoreleasepool {
		fx.queue.uploadsManaged = YES;
		RgfxTexture *target = shapeTexture(shape, 0x42);

		// Two encoders fill one chunk: the render encoder's 16 bytes at 0, the compute
		// encoder's 8 at 64.
		id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
		id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
		[renc setVertexBytes:a length:sizeof(a) atIndex:1];
		[renc endEncoding];
		id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
		[cenc setBytes:t length:sizeof(t) atIndex:5];
		[cenc endEncoding];
		auto chunk =
		    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
		CHECK(chunk.length == RgfxUploadArena::kUploadChunkSize);
		CHECK(chunk.options == MTLResourceStorageModeManaged);
		[cb commit];
		CHECK(!fx.control.next(&none, &noneBytes));
		uint64_t seqno = 0;
		std::vector<Op> ops = fx.nextOps(&seqno);
		std::vector<RgfxUploadWritten> written = writtenOf(ops);
		CHECK(written.size() == 1 && written[0].buffer_obj_id == chunk.obj_id &&
		      written[0].length == 64 + 8);
		auto cse = findOp(ops, RGFX_OP_COMPUTE_SET_BUFFERS)
		               ->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
		CHECK(cse.buffer_obj_id == chunk.obj_id && cse.offset == 64);
		CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 64), t, sizeof(t)) == 0);

		// In flight still: the next buffer's bytes go in a chunk of their own, told alone.
		id<MTLCommandBuffer> cb2 = [fx.queue commandBuffer];
		id<MTLComputeCommandEncoder> cenc2 = [cb2 computeCommandEncoder];
		[cenc2 setBytes:a length:12 atIndex:0];
		[cenc2 endEncoding];
		auto chunk2 =
		    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
		CHECK(chunk2.obj_id != chunk.obj_id && chunk2.options == MTLResourceStorageModeManaged);
		[cb2 commit];
		uint64_t seqno2 = 0;
		written = writtenOf(fx.nextOps(&seqno2));
		CHECK(written.size() == 1 && written[0].buffer_obj_id == chunk2.obj_id &&
		      written[0].length == 12);
		// The first chunk's bytes are still the first buffer's.
		CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 0), a, sizeof(a)) == 0);

		// Once the host completed the first buffer, its chunk is reused from its start, and the
		// next commit tells the new bytes' extent alone.
		fx.complete(cb, seqno);
		id<MTLCommandBuffer> cb3 = [fx.queue commandBuffer];
		id<MTLComputeCommandEncoder> cenc3 = [cb3 computeCommandEncoder];
		[cenc3 setBytes:t length:4 atIndex:0];
		[cenc3 endEncoding];
		[cb3 commit];
		CHECK(!fx.control.next(&none, &noneBytes));
		uint64_t seqno3 = 0;
		std::vector<Op> ops3 = fx.nextOps(&seqno3);
		written = writtenOf(ops3);
		CHECK(written.size() == 1 && written[0].buffer_obj_id == chunk.obj_id &&
		      written[0].length == 4);
		auto cse3 = findOp(ops3, RGFX_OP_COMPUTE_SET_BUFFERS)
		                ->elem<RgfxOpBindRange, RgfxBufferBinding>(0);
		CHECK(cse3.buffer_obj_id == chunk.obj_id && cse3.offset == 0);
		CHECK(std::memcmp(fx.regionAt(chunk.region_offset, 0), t, 4) == 0);

		// Bytes past the run's room take the next chunk: each chunk's extent is told, the first
		// up to the run it left.
		std::vector<uint8_t> most(RgfxUploadArena::kUploadChunkSize - 0x20, 0x3c);
		fx.complete(cb2, seqno2);
		fx.complete(cb3, seqno3);
		id<MTLCommandBuffer> cb4 = [fx.queue commandBuffer];
		id<MTLComputeCommandEncoder> cenc4 = [cb4 computeCommandEncoder];
		[cenc4 setBytes:a length:sizeof(a) atIndex:0];
		[cenc4 setBytes:most.data() length:most.size() atIndex:1];
		[cenc4 endEncoding];
		[cb4 commit];
		CHECK(!fx.control.next(&none, &noneBytes));
		uint64_t seqno4 = 0;
		written = writtenOf(fx.nextOps(&seqno4));
		CHECK(written.size() == 2 && written[0].buffer_obj_id != written[1].buffer_obj_id);
		if (written.size() == 2)
			CHECK((written[0].length == sizeof(a) && written[1].length == most.size()) ||
			      (written[1].length == sizeof(a) && written[0].length == most.size()));
		fx.complete(cb4, seqno4);

		// No bytes put: no record.
		id<MTLCommandBuffer> cb5 = [fx.queue commandBuffer];
		[[cb5 computeCommandEncoder] endEncoding];
		[cb5 commit];
		CHECK(!fx.control.next(&none, &noneBytes));
		uint64_t seqno5 = 0;
		CHECK(findOp(fx.nextOps(&seqno5), RGFX_OP_UPLOADS_WRITTEN) == nullptr);
		fx.complete(cb5, seqno5);
		} // @autoreleasepool
	}
	{
		// Shared chunks: the host reads them in place, and a commit tells nothing.
		QueueFixture fx;
		@autoreleasepool {
		id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
		id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
		[cenc setBytes:t length:sizeof(t) atIndex:5];
		[cenc endEncoding];
		auto chunk =
		    expectMessage<RgfxBufferOverHostMemory>(fx.control, RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
		CHECK(chunk.options == MTLResourceStorageModeShared);
		[cb commit];
		CHECK(!fx.control.next(&none, &noneBytes));
		uint64_t seqno = 0;
		CHECK(writtenOf(fx.nextOps(&seqno)).empty());
		fx.complete(cb, seqno);
		} // @autoreleasepool
	}
}

// A parallel pass's sub-encoders fill Managed chunks from threads of their own: each chunk's
// told extent holds every binding's bytes in it.
void test_inline_bytes_managed_parallel()
{
	QueueFixture fx;
	@autoreleasepool {
	fx.queue.uploadsManaged = YES;
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	constexpr uint32_t kSubs = 4, kPuts = 40;
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLParallelRenderCommandEncoder> par =
	    [cb parallelRenderCommandEncoderWithDescriptor:onePass(target)];
	std::vector<id<MTLRenderCommandEncoder>> subs;
	for (uint32_t i = 0; i < kSubs; i++)
		subs.push_back([par renderCommandEncoder]);
	std::vector<std::thread> threads;
	for (uint32_t i = 0; i < kSubs; i++) {
		id<MTLRenderCommandEncoder> sub = subs[i];
		threads.emplace_back([sub, i] {
			@autoreleasepool {
				for (uint32_t j = 0; j < kPuts; j++) {
					const uint32_t v[4] = {i, j, 0, 0};
					[sub setVertexBytes:v length:sizeof(v) atIndex:0];
				}
				[sub endEncoding];
			}
		});
	}
	for (std::thread &t : threads)
		t.join();
	[par endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	const uint32_t last[4] = {9, 8, 7, 6};
	[cenc setBytes:last length:sizeof(last) atIndex:0];
	[cenc endEncoding];
	std::vector<uint64_t> chunkIds;
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	while (fx.control.next(&h, &bytes)) {
		CHECK(h.type == RGFX_CMD_BUFFER_OVER_HOST_MEMORY);
		RgfxBufferOverHostMemory c = {};
		std::memcpy(&c, bytes.data(), sizeof(c));
		CHECK(c.options == MTLResourceStorageModeManaged);
		chunkIds.push_back(c.obj_id);
	}
	CHECK(!chunkIds.empty());
	[cb commit];
	CHECK(!fx.control.next(&h, &bytes));
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	const std::vector<RgfxUploadWritten> told = writtenOf(ops);
	CHECK(told.size() == chunkIds.size());
	auto extentOf = [&](uint64_t objId) -> uint64_t {
		uint64_t extent = 0;
		for (const RgfxUploadWritten &w : told) {
			if (w.buffer_obj_id != objId)
				continue;
			CHECK(extent == 0); // one record a chunk
			extent = w.length;
		}
		return extent;
	};
	uint32_t bound = 0;
	for (const Op &op : ops) {
		if (op.tag == RGFX_OP_RENDER_SET_VERTEX_BUFFER) {
			auto vb = op.as<RgfxOpSetBuffer>();
			CHECK(vb.offset + 16 <= extentOf(vb.buffer_obj_id));
			bound++;
		} else if (op.tag == RGFX_OP_COMPUTE_SET_BUFFERS) {
			auto cse = op.elem<RgfxOpBindRange, RgfxBufferBinding>(0);
			CHECK(cse.offset + sizeof(last) <= extentOf(cse.buffer_obj_id));
			bound++;
		}
	}
	CHECK(bound == kSubs * kPuts + 1);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// Without a region the bytes have nowhere to go: no binding is made (and it is logged), and the
// command buffer fails with MTLCommandBufferErrorOutOfMemory.
void test_inline_bytes_without_region()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	fx.queue.region = nullptr;
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	const uint32_t a = 7;
	[renc setVertexBytes:&a length:sizeof(a) atIndex:0];
	[renc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	CHECK(findOp(ops, RGFX_OP_RENDER_SET_VERTEX_BUFFER) == nullptr);
	// It ran without the binding, so it fails as Metal's does when memory runs out.
	fx.complete(cb, seqno, MTLCommandBufferStatusError);
	CHECK(cb.error != nil && [cb.error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
	      cb.error.code == MTLCommandBufferErrorOutOfMemory);
	CHECK([cb.error.localizedDescription
	    isEqualToString:@"Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"]);
	} // @autoreleasepool
}

// A control route as the kext's, which holds destroys and heap-placed buffers to go together
// (RgfxRingWriter::setBatch), over `direct`'s ring; while `refuse` is set it takes nothing, as the
// kext where its control ring stays full or the device stopped.
struct RefusingKext {
	RgfxRingWriter *direct;
	bool refuse = false;

	static bool submit(void *context, const void *message, uint32_t size, uint64_t *out_seqno,
	                   uint32_t *out_status)
	{
		RefusingKext *kext = static_cast<RefusingKext *>(context);
		RgfxMsgHeader header;
		std::memcpy(&header, message, sizeof(header));
		if (out_status)
			*out_status = kRgfxNoAnswer;
		return !kext->refuse && kext->direct->tryPost(header.type, message, size, out_seqno);
	}

	static uint32_t batch(void *context, const void *messages, uint32_t bytes)
	{
		RefusingKext *kext = static_cast<RefusingKext *>(context);
		const uint8_t *m = static_cast<const uint8_t *>(messages);
		uint32_t posted = 0;
		for (uint32_t at = 0; at < bytes && !kext->refuse; posted++) {
			RgfxMsgHeader header;
			std::memcpy(&header, m + at, sizeof(header));
			if (!kext->direct->tryPost(header.type, m + at, header.size, nullptr))
				break;
			at += header.size;
		}
		return posted;
	}
};

// `cb`, which signals `event` at `value` last, was committed behind what the kext never took: its
// signal alone is on `submit`, and once the host completed it on `completion` it fails with
// MTLCommandBufferErrorInternal, the event known to be at its value.
void failsWithItsEventSignalled(id<MTLCommandBuffer> cb, RgfxEvent *event, uint64_t value,
                                TestRing &submit, TestRing &completion)
{
	CHECK(cb.status != MTLCommandBufferStatusError); // not before its place on the ring
	uint64_t seqno = 0;
	size_t signals = 0;
	for (const Op &op : QueueFixture::nextOps(submit, &seqno)) {
		if (op.tag == RGFX_OP_SUBMITTED || op.tag == RGFX_OP_SCHEDULED_WANTED)
			continue;
		CHECK(op.tag == RGFX_OP_SIGNAL_EVENT);
		const RgfxOpEvent signal = op.as<RgfxOpEvent>();
		CHECK(signal.event_obj_id == event.rgfxObjId && signal.value == value);
		signals++;
	}
	CHECK(signals == 1);
	RgfxCbComplete done = {};
	done.header.type = RGFX_EVT_CB_COMPLETE;
	done.header.size = sizeof(done);
	done.header.seqno = seqno;
	done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
	done.status = RGFX_CB_OK;
	CHECK(completion.postFromHost(&done, sizeof(done)));
	[cb waitUntilCompleted];
	CHECK(cb.status == MTLCommandBufferStatusError);
	CHECK(cb.error != nil && cb.error.code == MTLCommandBufferErrorInternal);
	CHECK([event rgfxSignalledValue] == value);
}

// A heap-placed buffer the kext never took when it was made (RgfxSerializer::createBufferAtOffset
// holds it to go with others) fails the next command buffer committed, unposted, with
// MTLCommandBufferErrorInternal, as the buffer may name it, and the next post is refused, as a
// full control ring refuses it; once the kext takes them again, the buffer goes before the next
// command buffer, which goes on its ring. A texture held so does the same, and so does a device
// buffer (RgfxSerializer::createBuffer), made all the same where the kext takes nothing, the
// command buffer that may name it posted nowhere (serializer_tests' test_held_creates checks
// each kind held).
void test_commit_behind_an_untaken_buffer_fails()
{
	// Never freed (OUTLIVING QUEUES).
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &direct = *new RgfxRingWriter(control.base(), control.dataSize,
	                                             RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RefusingKext &kext = *new RefusingKext{&direct};
	RgfxRingWriter &writer = *new RgfxRingWriter(&RefusingKext::submit, &kext, 0x4000);
	writer.setBatch(&RefusingKext::batch, 4096, 600ull * 1000000000);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	control.setConsumerIdle(1);
	submit.setConsumerIdle(1);
	@autoreleasepool {
		RgfxCommandQueue *queue = nil;
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:0
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:nil
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
		MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
		hd.size = 0x100000;
		hd.storageMode = MTLStorageModePrivate;
		RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&ser];
		CHECK(heap != nil);
		drainRing(control);

		// Made while the kext takes nothing: answered as made, held.
		kext.refuse = true;
		id<MTLBuffer> buffer = [heap newBufferWithLength:256 options:MTLResourceStorageModePrivate];
		CHECK(buffer != nil);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit fillBuffer:buffer range:NSMakeRange(0, 256) value:0];
		[blit endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusError);
		CHECK(cb.error != nil && [cb.error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
		      cb.error.code == MTLCommandBufferErrorInternal);
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		CHECK(!submit.next(&h, &bytes));
		CHECK(!control.next(&h, &bytes));
		// The next post is refused: the held go first, and the kext takes none of them.
		CHECK(!ser.createEvent().posted);

		// The kext takes them again: the buffer goes, then the next command buffer is posted.
		kext.refuse = false;
		id<MTLCommandBuffer> next = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit2 = [next blitCommandEncoder];
		[blit2 fillBuffer:buffer range:NSMakeRange(0, 256) value:1];
		[blit2 endEncoding];
		[next commit];
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_AT_OFFSET);
		uint64_t obj = 0;
		std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
		CHECK(obj == [(RgfxResource *)buffer rgfxObjId]);
		CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = h.seqno;
		done.cb_obj_id = ((RgfxResource *)next).rgfxObjId;
		done.status = RGFX_CB_OK;
		CHECK(completion.postFromHost(&done, sizeof(done)));
		[next waitUntilCompleted];
		CHECK(next.status == MTLCommandBufferStatusCompleted);

		// A texture held so fails the next commit too, as it may name it, and goes before the
		// command buffer after it once the kext takes it again.
		kext.refuse = true;
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:4
		                                                      height:4
		                                                   mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		RgfxTexture *texture = [RgfxTexture textureWithDescriptor:td
		                                                     heap:RGFX_OBJ_NONE
		                                               heapOffset:0
		                                                   device:nil
		                                               serializer:&ser];
		CHECK(texture != nil);
		id<MTLCommandBuffer> third = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit3 = [third blitCommandEncoder];
		[blit3 fillBuffer:buffer range:NSMakeRange(0, 256) value:2];
		[blit3 endEncoding];
		[third commit];
		[third waitUntilCompleted];
		CHECK(third.status == MTLCommandBufferStatusError);
		CHECK(third.error != nil && third.error.code == MTLCommandBufferErrorInternal);
		CHECK(!submit.next(&h, &bytes));
		CHECK(!control.next(&h, &bytes));
		kext.refuse = false;
		id<MTLCommandBuffer> fourth = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit4 = [fourth blitCommandEncoder];
		[blit4 fillBuffer:buffer range:NSMakeRange(0, 256) value:3];
		[blit4 endEncoding];
		[fourth commit];
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_TEXTURE_CREATE);
		std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
		CHECK(obj == [texture rgfxObjId]);
		CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
		done.header.seqno = h.seqno;
		done.cb_obj_id = ((RgfxResource *)fourth).rgfxObjId;
		CHECK(completion.postFromHost(&done, sizeof(done)));
		[fourth waitUntilCompleted];
		CHECK(fourth.status == MTLCommandBufferStatusCompleted);

		// A device buffer made while the kext takes nothing: made all the same, held; the next
		// commit, which names it, fails and is posted nowhere, and the next post is refused.
		// Once the kext takes it again, it goes before the command buffer after it.
		kext.refuse = true;
		// One with no GPU address left is still nil at its make, holding nothing.
		CHECK([RgfxBuffer bufferWithLength:static_cast<NSUInteger>(RGFX_CONTEXT_VA_SPAN)
		                           options:MTLResourceStorageModePrivate
		                            device:nil
		                        serializer:&ser] == nil);
		CHECK(!writer.holdsBut(RGFX_CMD_OBJECT_DESTROY));
		RgfxBuffer *device = [RgfxBuffer bufferWithLength:256
		                                          options:MTLResourceStorageModePrivate
		                                           device:nil
		                                       serializer:&ser];
		CHECK(device != nil && device.gpuAddress != 0);
		id<MTLCommandBuffer> fifth = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit5 = [fifth blitCommandEncoder];
		[blit5 fillBuffer:device range:NSMakeRange(0, 256) value:4];
		[blit5 endEncoding];
		[fifth commit];
		[fifth waitUntilCompleted];
		CHECK(fifth.status == MTLCommandBufferStatusError);
		CHECK(fifth.error != nil && fifth.error.code == MTLCommandBufferErrorInternal);
		CHECK(!submit.next(&h, &bytes));
		CHECK(!control.next(&h, &bytes));
		CHECK(!ser.createEvent().posted);
		kext.refuse = false;
		id<MTLCommandBuffer> sixth = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit6 = [sixth blitCommandEncoder];
		[blit6 fillBuffer:device range:NSMakeRange(0, 256) value:5];
		[blit6 endEncoding];
		[sixth commit];
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_CREATE);
		std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
		CHECK(obj == [device rgfxObjId]);
		CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
		done.header.seqno = h.seqno;
		done.cb_obj_id = ((RgfxResource *)sixth).rgfxObjId;
		CHECK(completion.postFromHost(&done, sizeof(done)));
		[sixth waitUntilCompleted];
		CHECK(sixth.status == MTLCommandBufferStatusCompleted);
	}
}

// A write into an object the kext did not take when it was made waits
// (RgfxSerializer::postWaitingWrites): a Managed texture's region (replaceRegion:) and a texture's
// didModifyData, which no route holds, a Managed buffer's range (didModifyRange:) the held would
// not fit with (a call takes at most 4096 bytes, the ranges past it refused with the held), a
// shared event's value, a visible function table's entries and an indirect command buffer's
// records (posted at the commit). The next command buffer committed fails, unposted, with
// MTLCommandBufferErrorInternal, as it may read what the write changes; once the kext takes them
// again, the writes go before the next command buffer, every one, in the order they were made,
// and it goes on its ring. One that signals an event puts its signal on its ring and fails as that
// completes, so what waits for the event runs. A write of a texture let go while it waits goes
// nowhere: its destroy
// goes alone. A write waiting at the device's stop goes nowhere, and the command buffer committed
// after the stop fails the same way: never dropped while later work runs.
void test_commit_behind_an_untaken_write_fails()
{
	// Never freed (OUTLIVING QUEUES).
	TestRing &control = *new TestRing(0x10000);
	RgfxRingWriter &direct = *new RgfxRingWriter(control.base(), control.dataSize,
	                                             RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RefusingKext &kext = *new RefusingKext{&direct};
	RgfxRingWriter &writer = *new RgfxRingWriter(&RefusingKext::submit, &kext, 0x4000);
	writer.setBatch(&RefusingKext::batch, 4096, 600ull * 1000000000);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	control.setConsumerIdle(1);
	submit.setConsumerIdle(1);
	@autoreleasepool {
		RgfxCommandQueue *queue = nil;
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:0
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:nil
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:4
		                                                      height:4
		                                                   mipmapped:NO];
		td.storageMode = MTLStorageModeManaged;
		RgfxTexture *tex = [RgfxTexture managedTextureWithDescriptor:td
		                                                      region:&region
		                                                       slabs:nullptr
		                                                      device:nil
		                                                  serializer:&ser];
		RgfxRegion::Block block = region.allocate(0x1000);
		CHECK(block.ok);
		RgfxBuffer *buf = [RgfxBuffer
		    bufferOverHostMemoryWithContents:const_cast<uint8_t *>(block.ptr)
		                        regionOffset:block.offset
		                              length:0x1000
		                             options:MTLResourceStorageModeManaged
		                         deallocator:nil
		                              device:nil
		                          serializer:&ser];
		CHECK(tex != nil && buf != nil);
		CHECK(ser.postHeldCreates());
		drainRing(control);
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		auto commit = [&](uint8_t value) {
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit fillBuffer:buf range:NSMakeRange(0, 256) value:value];
			[blit endEncoding];
			[cb commit];
			return cb;
		};
		// Not on its ring, checked first: a buffer posted would wait for a completion no one
		// posts.
		auto fails = [&](id<MTLCommandBuffer> cb) {
			CHECK(!submit.next(&h, &bytes));
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusError);
			CHECK(cb.error != nil && [cb.error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
			      cb.error.code == MTLCommandBufferErrorInternal);
			CHECK(!control.next(&h, &bytes));
		};
		auto completes = [&](id<MTLCommandBuffer> cb) {
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = h.seqno;
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = RGFX_CB_OK;
			CHECK(completion.postFromHost(&done, sizeof(done)));
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
		};
		auto objOf = [&] {
			uint64_t obj = 0;
			std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
			return obj;
		};

		// A region and a didModifyData, refused at once.
		RgfxEvent *event = [RgfxEvent eventWithDevice:nil serializer:&ser];
		drainRing(control);
		kext.refuse = true;
		const uint8_t texel[4] = {1, 2, 3, 4};
		[tex replaceRegion:MTLRegionMake2D(1, 2, 1, 1) mipmapLevel:0 withBytes:texel bytesPerRow:4];
		CHECK(!ser.textureDidModifyData(
		    tex.rgfxObjId, {RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA, RGFX_TEXTURE_CREATOR_TILED}));
		fails(commit(1));
		id<MTLCommandBuffer> signals = [queue commandBuffer];
		id<MTLBlitCommandEncoder> fill = [signals blitCommandEncoder];
		[fill fillBuffer:buf range:NSMakeRange(0, 256) value:1];
		[fill endEncoding];
		[signals encodeSignalEvent:event value:9];
		[signals commit];
		failsWithItsEventSignalled(signals, event, 9, submit, completion);
		kext.refuse = false;
		id<MTLCommandBuffer> next = commit(2);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_TEXTURE_REPLACE_REGION);
		CHECK(objOf() == tex.rgfxObjId);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_TEXTURE_DID_MODIFY_DATA);
		CHECK(objOf() == tex.rgfxObjId);
		completes(next);
		drainRing(control);

		// Ranges past a call's 4096 bytes: those held fail the commit as before, and the one the
		// held would not fit with waits.
		const uint32_t ranges = static_cast<uint32_t>(4096 / sizeof(RgfxBufferDidModifyRange)) + 1;
		kext.refuse = true;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
		for (uint32_t i = 0; i < ranges; i++)
			[buf didModifyRange:NSMakeRange(8 * i, 8)];
#pragma clang diagnostic pop
		fails(commit(3));
		kext.refuse = false;
		next = commit(4);
		for (uint32_t i = 0; i < ranges; i++) {
			CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_DID_MODIFY_RANGE);
			RgfxBufferDidModifyRange range = {};
			std::memcpy(&range, bytes.data(), sizeof(range));
			CHECK(range.obj_id == buf.rgfxObjId && range.location == 8 * i && range.length == 8);
		}
		completes(next);
		drainRing(control);

		// A texture let go while its region waits: its destroy goes, and the region with it.
		@autoreleasepool {
			RgfxTexture *gone = [RgfxTexture managedTextureWithDescriptor:td
			                                                       region:&region
			                                                        slabs:nullptr
			                                                       device:nil
			                                                   serializer:&ser];
			CHECK(gone != nil && ser.postHeldCreates());
			drainRing(control);
			kext.refuse = true;
			[gone replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
			        mipmapLevel:0
			          withBytes:texel
			        bytesPerRow:4];
		}
		kext.refuse = false;
		next = commit(5);
		int destroys = 0;
		while (control.next(&h, &bytes)) {
			CHECK(h.type != RGFX_CMD_TEXTURE_REPLACE_REGION);
			destroys += h.type == RGFX_CMD_OBJECT_DESTROY;
		}
		CHECK(destroys > 0);
		completes(next);

		// A shared event's value, a table's entries and an indirect command buffer's records the
		// commit flushes, refused: the commit fails, and the next one posts them first, in order.
		kext.refuse = true;
		CHECK(!ser.setSharedEventValue(0x5e, 7));
		const RgfxObjId handles[1] = {0x6d};
		CHECK(ser.setFunctionTable(0x6e, 0, handles, 1));
		ser.icbRecord(0x6f, RGFX_ICB_OP_RENDER_SET_BARRIER, 0, nullptr, 0);
		fails(commit(6));
		kext.refuse = false;
		next = commit(7);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_SHARED_EVENT_SET_VALUE);
		CHECK(objOf() == 0x5e);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_FUNCTION_TABLE_SET);
		CHECK(objOf() == 0x6e);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_ICB_WRITE);
		CHECK(objOf() == 0x6f);
		completes(next);
		drainRing(control);

		// The device stops while a value waits: it goes nowhere, though the kext takes posts
		// again, and the command buffer committed after fails, unposted.
		kext.refuse = true;
		CHECK(!ser.setSharedEventValue(0x5e, 8));
		ser.stopWaitingWrites();
		kext.refuse = false;
		fails(commit(8));
	}
}

// A control route as the kext's that takes a queue's publish with the held messages
// (RgfxRingWriter::setBatchPublish, the kext's SubmitBatch with its publish): it posts the held on
// `direct`'s ring, and once every one went it publishes the queue's ring after them by the kext's
// own rule (RgfxQueuePublish.hpp), as the kext does. Every call and doorbell goes in `calls`: B a
// batch, P a batch with a publish, D a doorbell the bundle rang through the kext, K one the kext
// rang in the publish, N the surfaces its buffer writes named after it; `heldAtPublish` is what the control ring held as the kext published.
struct PublishingKext {
	RgfxRingWriter *direct;
	TestRing *control;
	TestRing *submit;
	bool refuse = false;
	std::string calls;
	uint64_t heldAtPublish = 0;
	uint32_t word = 0;
	// At most this many messages of a call are posted, the rest refused, as where the control ring
	// fills.
	uint32_t takes = UINT32_MAX;
	// False where the kext keeps no header of the queue's ring: it posts, and publishes nothing.
	bool keepsHeader = true;
	// The seqno and the writes of the last buffer the kext published with its writes named.
	uint64_t namedSeqno = 0;
	// Run once, in the next call that publishes, between the publish and the naming.
	std::function<void()> published = nullptr;
	std::vector<uint64_t> named = {};
	// Run once, at the next batch call with a publish, before it posts: the bundle's held messages
	// are locked for the call then.
	std::function<void()> once = nullptr;
	// Run once, in the doorbell the bundle rings for a buffer it published itself.
	std::function<void()> rung = nullptr;

	static bool submitOne(void *context, const void *message, uint32_t size, uint64_t *out_seqno,
	                      uint32_t *out_status)
	{
		PublishingKext *kext = static_cast<PublishingKext *>(context);
		RgfxMsgHeader header;
		std::memcpy(&header, message, sizeof(header));
		if (out_status)
			*out_status = kRgfxNoAnswer;
		return !kext->refuse && kext->direct->tryPost(header.type, message, size, out_seqno);
	}

	uint32_t post(const void *messages, uint32_t bytes)
	{
		const uint8_t *m = static_cast<const uint8_t *>(messages);
		uint32_t posted = 0;
		for (uint32_t at = 0; at < bytes && !refuse && posted < takes; posted++) {
			RgfxMsgHeader header;
			std::memcpy(&header, m + at, sizeof(header));
			if (!direct->tryPost(header.type, m + at, header.size, nullptr))
				break;
			at += header.size;
		}
		return posted;
	}

	static uint32_t batch(void *context, const void *messages, uint32_t bytes)
	{
		PublishingKext *kext = static_cast<PublishingKext *>(context);
		kext->calls += 'B';
		return kext->post(messages, bytes);
	}

	struct Header {
		TestRing *ring;
		void storeProducer(uint64_t producer) { ring->setProducer(producer); }
		void fullFence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
		uint32_t consumerIdle()
		{
			uint32_t idle;
			std::memcpy(&idle, ring->mem.data() + __builtin_offsetof(RgfxRingHeader, consumer_idle),
			            sizeof(idle));
			return idle;
		}
	};

	static uint32_t batchPublish(void *context, const void *messages, uint32_t bytes,
	                             const RgfxQueuePublish &publish, bool *out_published)
	{
		PublishingKext *kext = static_cast<PublishingKext *>(context);
		kext->calls += 'P';
		if (std::function<void()> once = std::exchange(kext->once, nullptr))
			once();
		uint32_t count = 0;
		for (uint32_t at = 0; at < bytes; count++) {
			RgfxMsgHeader header;
			std::memcpy(&header, static_cast<const uint8_t *>(messages) + at, sizeof(header));
			at += header.size;
		}
		const uint32_t posted = kext->post(messages, bytes);
		*out_published = false;
		if (posted == count && kext->keepsHeader) {
			kext->heldAtPublish = kext->control->producer();
			Header h{kext->submit};
			const uint64_t flags = (publish.answered ? kRgfxPublishAnswered : 0) |
			                       (publish.asks ? kRgfxPublishAsks : 0);
			if (rgfxQueuePublish(h, kQueueRing, publish.producer, flags, &kext->word))
				kext->calls += 'K';
			if (std::function<void()> then = std::exchange(kext->published, nullptr))
				then();
			if (publish.writeCount != 0) {
				kext->calls += 'N';
				kext->namedSeqno = publish.seqno;
				kext->named.assign(publish.writes, publish.writes + 2 * publish.writeCount);
			}
			*out_published = true;
		}
		return posted;
	}

	static void doorbell(void *context, uint32_t)
	{
		PublishingKext *kext = static_cast<PublishingKext *>(context);
		kext->calls += 'D';
		if (std::function<void()> then = std::exchange(kext->rung, nullptr))
			then();
	}

	static constexpr uint32_t kQueueRing = 0x40000;
};

// The doorbell page (RgfxDoorbellPage.hpp): the bundle takes the page from OpenContext's seventh
// output where it is not 0, and rings a ring there with one 32-bit store of the ring's id at the
// page's first byte, touching nothing else of the page.
void test_doorbell_page_rings_at_its_first_byte()
{
	std::vector<uint32_t> page(RGFX_DOORBELL_PAGE_SIZE / sizeof(uint32_t), 0xffffffffu);
	uint64_t out[7] = {1, 2, 3, 4, 5, 6, reinterpret_cast<uintptr_t>(page.data())};
	CHECK(rgfxDoorbellPageOf(out) == page.data());
	rgfxDoorbellPageRing(rgfxDoorbellPageOf(out), 0x40000 | RGFX_DOORBELL_ASKS);
	CHECK(page[0] == (0x40000u | RGFX_DOORBELL_ASKS));
	CHECK(std::all_of(page.begin() + 1, page.end(), [](uint32_t w) { return w == 0xffffffffu; }));
	out[6] = 0;
	CHECK(rgfxDoorbellPageOf(out) == nullptr);
}

// A command buffer committed behind held messages hands its publish to them where the kext takes
// it (kRgfxKextFeatureQueuePublish): one call posts the held on the control ring and then publishes
// the buffer on its queue's ring, ringing its doorbell as the bundle's own publish would, so the
// host sees what it saw before, the held first. With nothing held the bundle publishes as before;
// with a kext without the feature (no setBatchPublish) the held go in a call of their own first,
// then the bundle publishes and rings. A held create the kext refuses fails the buffer, unposted
// and unseen, its seqno the next buffer's; held destroys it refuses leave the buffer to the bundle's
// own publish, as postHeldCreates leaves it. One behind a refused create that signals an event
// puts its signal alone on the ring, by the bundle's own publish, the create still held: a small
// one, and one whose message lay in a block of the region.
void test_commit_hands_its_publish_to_the_held()
{
	for (int withFeature = 0; withFeature < 2; withFeature++) {
		// Never freed (OUTLIVING QUEUES).
		TestRing &control = *new TestRing(0x8000);
		RgfxRingWriter &direct = *new RgfxRingWriter(
		    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
		TestRing &submit = *new TestRing(0x8000);
		PublishingKext &kext = *new PublishingKext{&direct, &control, &submit, false, {}, 0, 0};
		RgfxRingWriter &writer = *new RgfxRingWriter(&PublishingKext::submitOne, &kext, 0x4000);
		writer.setBatch(&PublishingKext::batch, 4096, 600ull * 1000000000);
		if (withFeature)
			writer.setBatchPublish(&PublishingKext::batchPublish);
		CHECK(writer.publishesQueues() == (withFeature != 0));
		RgfxIdSpace &ids = *new RgfxIdSpace();
		RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
		RgfxRingWriter &submitWriter =
		    *new RgfxRingWriter(submit.base(), submit.dataSize, PublishingKext::kQueueRing,
		                        &PublishingKext::doorbell, &kext);
		TestRing &completion = *new TestRing(0x8000);
		RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
		std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
		RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
		control.setConsumerIdle(1);
		submit.setConsumerIdle(RGFX_CONSUMER_ASLEEP);
		@autoreleasepool {
			RgfxCommandQueue *queue = nil;
			@autoreleasepool {
				queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
				                                 submitOffset:PublishingKext::kQueueRing
				                               completeOffset:0
				                             completeDataSize:0
				                                          ids:&ids
				                                     maxCount:0
				                                       device:nil
				                                   serializer:&ser];
			}
			CHECK(queue != nil);
			queue.replyReader = &reader;
			queue.region = &region;
			(void)expectQueueCreate(control);
			MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
			hd.size = 0x100000;
			hd.storageMode = MTLStorageModePrivate;
			RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&ser];
			CHECK(heap != nil);
			drainRing(control);
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			auto commitFill = [&](id<MTLBuffer> buffer, uint8_t value) {
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				[blit fillBuffer:buffer range:NSMakeRange(0, 256) value:value];
				[blit endEncoding];
				[cb commit];
				return cb;
			};
			auto complete = [&](id<MTLCommandBuffer> cb, uint64_t seqno) {
				RgfxCbComplete done = {};
				done.header.type = RGFX_EVT_CB_COMPLETE;
				done.header.size = sizeof(done);
				done.header.seqno = seqno;
				done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
				done.status = RGFX_CB_OK;
				CHECK(completion.postFromHost(&done, sizeof(done)));
				[cb waitUntilCompleted];
				CHECK(cb.status == MTLCommandBufferStatusCompleted);
			};

			// A heap-placed buffer, held, then a commit that names it.
			kext.calls.clear();
			id<MTLBuffer> buffer = [heap newBufferWithLength:256
			                                         options:MTLResourceStorageModePrivate];
			CHECK(buffer != nil);
			id<MTLCommandBuffer> first = commitFill(buffer, 0);
			CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_AT_OFFSET);
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER && h.seqno == 1);
			if (withFeature) {
				// One call: the held, then the buffer's publish and its doorbell, by the kext.
				CHECK(kext.calls == "PK");
				CHECK(kext.heldAtPublish == control.consumed);
				CHECK(kext.word == PublishingKext::kQueueRing);
			} else {
				// The held in their own call, then the bundle's publish and doorbell.
				CHECK(kext.calls == "BD");
			}
			complete(first, 1);

			// Nothing held: the bundle publishes and rings, as before.
			kext.calls.clear();
			id<MTLCommandBuffer> second = commitFill(buffer, 1);
			CHECK(!control.next(&h, &bytes));
			CHECK(submit.next(&h, &bytes) && h.seqno == 2);
			CHECK(kext.calls == "D");
			complete(second, 2);

			// A held create the kext refuses: the buffer fails unposted, unseen by the host.
			kext.refuse = true;
			kext.calls.clear();
			id<MTLBuffer> refused = [heap newBufferWithLength:256
			                                          options:MTLResourceStorageModePrivate];
			CHECK(refused != nil);
			const uint64_t producedBefore = submit.producer();
			id<MTLCommandBuffer> third = commitFill(refused, 2);
			[third waitUntilCompleted];
			CHECK(third.status == MTLCommandBufferStatusError);
			CHECK(third.error != nil && third.error.code == MTLCommandBufferErrorInternal);
			CHECK(submit.producer() == producedBefore);
			CHECK(!submit.next(&h, &bytes) && !control.next(&h, &bytes));
			CHECK(kext.calls == (withFeature ? "P" : "B"));
			// Taken again: the create goes, then the next buffer, at the seqno the failed one
			// never used.
			kext.refuse = false;
			kext.calls.clear();
			id<MTLCommandBuffer> fourth = commitFill(refused, 3);
			CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_AT_OFFSET);
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			CHECK(h.seqno == 3);
			CHECK(kext.calls == (withFeature ? "PK" : "BD"));
			complete(fourth, h.seqno);

			RgfxEvent *event = [RgfxEvent eventWithDevice:nil serializer:&ser];
			drainRing(control);
			// The kext takes what is held: one create, and the destroys of the buffers before it.
			auto heldCreateGoes = [&] {
				CHECK(ser.postHeldCreates());
				int creates = 0;
				while (control.next(&h, &bytes)) {
					CHECK(h.type == RGFX_CMD_BUFFER_AT_OFFSET || h.type == RGFX_CMD_OBJECT_DESTROY);
					creates += h.type == RGFX_CMD_BUFFER_AT_OFFSET;
				}
				CHECK(creates == 1);
			};
			for (int fills : {1, 4000}) {
				kext.refuse = true;
				kext.calls.clear();
				id<MTLBuffer> untaken = [heap newBufferWithLength:256
				                                          options:MTLResourceStorageModePrivate];
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				for (int i = 0; i < fills; i++)
					[blit fillBuffer:untaken range:NSMakeRange(4 * (i % 64), 4) value:5];
				[blit endEncoding];
				[cb encodeSignalEvent:event value:static_cast<uint64_t>(fills)];
				[cb commit];
				CHECK(!control.next(&h, &bytes));
				CHECK(kext.calls == (withFeature ? "PD" : "BD"));
				failsWithItsEventSignalled(cb, event, static_cast<uint64_t>(fills), submit,
				                           completion);
				kext.refuse = false;
				heldCreateGoes();
			}

			// Held destroys alone that the kext refuses: the buffer goes all the same, published
			// by the bundle, the destroys still held.
			@autoreleasepool {
				id<MTLBuffer> gone = [heap newBufferWithLength:256
				                                       options:MTLResourceStorageModePrivate];
				CHECK(gone != nil);
				heldCreateGoes();
				gone = nil;
			}
			CHECK(writer.holdsBut(RGFX_CMD_OBJECT_DESTROY) == false);
			kext.refuse = true;
			kext.calls.clear();
			id<MTLCommandBuffer> fifth = commitFill(buffer, 4);
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			CHECK(kext.calls == (withFeature ? "PD" : "BD"));
			complete(fifth, h.seqno);
			kext.refuse = false;
			CHECK(writer.flushLater());
			CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_OBJECT_DESTROY);
		}
	}
}

// A device buffer one thread makes, its create held (RgfxSerializer::createBuffer), named by a
// command buffer another thread commits: the commit posts what is held first, so the host reads
// the create on the control ring before the buffer on its queue's ring. Where the kext takes the
// publish (kRgfxKextFeatureQueuePublish), one call posts the create and then publishes the
// buffer; without it, the held go in a call of their own, then the bundle publishes and rings.
void test_a_buffer_held_on_one_thread_goes_before_a_commit_on_another()
{
	for (int withFeature = 0; withFeature < 2; withFeature++) {
		// Never freed (OUTLIVING QUEUES).
		TestRing &control = *new TestRing(0x8000);
		RgfxRingWriter &direct = *new RgfxRingWriter(
		    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
		TestRing &submit = *new TestRing(0x8000);
		PublishingKext &kext = *new PublishingKext{&direct, &control, &submit, false, {}, 0, 0};
		RgfxRingWriter &writer = *new RgfxRingWriter(&PublishingKext::submitOne, &kext, 0x4000);
		writer.setBatch(&PublishingKext::batch, 4096, 600ull * 1000000000);
		if (withFeature)
			writer.setBatchPublish(&PublishingKext::batchPublish);
		RgfxIdSpace &ids = *new RgfxIdSpace();
		RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
		RgfxRingWriter &submitWriter =
		    *new RgfxRingWriter(submit.base(), submit.dataSize, PublishingKext::kQueueRing,
		                        &PublishingKext::doorbell, &kext);
		TestRing &completion = *new TestRing(0x8000);
		RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
		std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
		RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
		control.setConsumerIdle(1);
		submit.setConsumerIdle(RGFX_CONSUMER_ASLEEP);
		@autoreleasepool {
			RgfxCommandQueue *queue = nil;
			@autoreleasepool {
				queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
				                                 submitOffset:PublishingKext::kQueueRing
				                               completeOffset:0
				                             completeDataSize:0
				                                          ids:&ids
				                                     maxCount:0
				                                       device:nil
				                                   serializer:&ser];
			}
			CHECK(queue != nil);
			queue.replyReader = &reader;
			queue.region = &region;
			(void)expectQueueCreate(control);
			drainRing(control);
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			kext.calls.clear();

			// Made on another thread, which ends with the create held.
			id<MTLBuffer> made = nil;
			std::thread maker([&] {
				@autoreleasepool {
					made = [RgfxBuffer bufferWithLength:256
					                            options:MTLResourceStorageModePrivate
					                             device:nil
					                         serializer:&ser];
				}
			});
			maker.join();
			CHECK(made != nil);
			CHECK(kext.calls.empty());
			CHECK(!control.next(&h, &bytes));

			// Committed here, naming it.
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit fillBuffer:made range:NSMakeRange(0, 256) value:0];
			[blit endEncoding];
			[cb commit];
			CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_CREATE);
			uint64_t obj = 0;
			std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
			CHECK(obj == [(RgfxResource *)made rgfxObjId]);
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER && h.seqno == 1);
			if (withFeature) {
				// One call: the create, then the buffer's publish and its doorbell, by the kext.
				CHECK(kext.calls == "PK");
				CHECK(kext.heldAtPublish == control.consumed);
			} else {
				// The create in a call of its own, then the bundle's publish and doorbell.
				CHECK(kext.calls == "BD");
			}
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = h.seqno;
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = RGFX_CB_OK;
			CHECK(completion.postFromHost(&done, sizeof(done)));
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
		}
	}
}

// A create another thread makes while a commit's held messages are in the kext's call with the
// buffer's publish (kRgfxKextFeatureQueuePublish) is none the buffer names, as it was made after
// the commit began, and fails nothing: where the kext refused only a held destroy, the buffer goes
// on its ring, published by the bundle, and completes; the create, held once the call is done,
// goes behind the destroy at the next post. Run in a process of its own on fair-share mutexes
// (rgfxRunFairShare): the other thread then takes the held messages between the call's hold and
// any later one. A commit with nothing held makes no call, and its answer is the same
// (RgfxRingWriter::flushPublishing).
void test_commit_counts_only_the_held_it_posted()
{
	CHECK(rgfxMutexesFairShare());
	// Never freed (OUTLIVING QUEUES).
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &direct = *new RgfxRingWriter(control.base(), control.dataSize,
	                                             RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	TestRing &submit = *new TestRing(0x8000);
	PublishingKext &kext = *new PublishingKext{&direct, &control, &submit, false, {}, 0, 0};
	RgfxRingWriter &writer = *new RgfxRingWriter(&PublishingKext::submitOne, &kext, 0x4000);
	writer.setBatch(&PublishingKext::batch, 4096, 600ull * 1000000000);
	writer.setBatchPublish(&PublishingKext::batchPublish);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, PublishingKext::kQueueRing,
	                        &PublishingKext::doorbell, &kext);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(0x800000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	control.setConsumerIdle(1);
	submit.setConsumerIdle(RGFX_CONSUMER_ASLEEP);
	RgfxTextureDescriptor desc = {};
	desc.texture_type = 2;
	desc.pixel_format = 70;
	desc.width = 4;
	desc.height = 4;
	desc.depth = 1;
	desc.mipmap_level_count = 1;
	desc.sample_count = 1;
	desc.array_length = 1;
	@autoreleasepool {
		RgfxCommandQueue *queue = nil;
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:PublishingKext::kQueueRing
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:nil
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
		MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
		hd.size = 0x100000;
		hd.storageMode = MTLStorageModePrivate;
		RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&ser];
		CHECK(heap != nil);
		drainRing(control);

		// A heap-placed buffer and a destroy, held; the commit's call posts the buffer and refuses
		// the destroy, and meanwhile another thread makes a texture, whose create waits for the
		// held messages the call has locked.
		id<MTLBuffer> buffer = [heap newBufferWithLength:256 options:MTLResourceStorageModePrivate];
		CHECK(buffer != nil);
		CHECK(ser.destroy(0x101));
		kext.takes = 1;
		RgfxCreated made = {};
		std::thread other;
		kext.once = [&] {
			other = std::thread([&] { made = ser.createTexture(desc); });
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
		};
		kext.calls.clear();
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit fillBuffer:buffer range:NSMakeRange(0, 256) value:0];
		[blit endEncoding];
		[cb commit];
		other.join();
		CHECK(made.posted && made.obj_id != 0 && made.seqno == 0);
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_BUFFER_AT_OFFSET);
		CHECK(!control.next(&h, &bytes));
		// The held in the kext's call, which refused the destroy and published nothing, then the
		// bundle's publish and doorbell.
		CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER && h.seqno == 1);
		CHECK(kext.calls == "PD");
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = h.seqno;
		done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
		done.status = RGFX_CB_OK;
		CHECK(completion.postFromHost(&done, sizeof(done)));
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
		CHECK(cb.error == nil);

		// The texture's create, held behind the destroy, goes with it at the next post.
		CHECK(writer.holdsBut(RGFX_CMD_OBJECT_DESTROY));
		kext.takes = UINT32_MAX;
		CHECK(ser.postHeldCreates());
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_OBJECT_DESTROY);
		CHECK(control.next(&h, &bytes) && h.type == RGFX_CMD_TEXTURE_CREATE);
		uint64_t obj = 0;
		std::memcpy(&obj, bytes.data() + sizeof(h), sizeof(obj));
		CHECK(obj == made.obj_id);
	}
}

// The process's four chunks of resource ids, for the textures a test makes.
bool fourIdChunks(void *context, uint64_t *first)
{
	int *calls = static_cast<int *>(context);
	const int n = (*calls)++;
	if (n >= 4)
		return false;
	*first = 1 + (16 + static_cast<uint64_t>(n)) * RGFX_RESOURCE_ID_SMALL_CHUNK;
	return true;
}

// A command buffer that writes surfaces, all in place, and goes behind held messages has its
// writes named to the kext in the call that publishes it, and by no call of its own; its completion
// retires them, and where it comes before that call returns, after the naming. One with nothing held names them by the call
// after its post, as does one the kext posts the held for and does not publish, one that writes a
// copy of a surface, whose view records the seed the naming gave, and, once it is scheduled, one
// held behind an event. One that completes before any of those named its writes has them named by
// its completion, before their retire: a CPU lock asks the host for the pixels of a surface in
// place only where the kext was told of a write.
void test_a_publish_names_the_surfaces_its_buffer_writes()
{
	struct Source {
		uint32_t inPlaceId = 0;
		std::vector<uint64_t> named; // each call's seqno, block and surface
		std::mutex lock;
		std::vector<uint64_t> retired; // each retire's seqno
		size_t namedAtRetire = 0;      // the words of `named` at the last retire
		std::vector<uint64_t> seen()
		{
			std::lock_guard<std::mutex> hold(lock);
			return retired;
		}
		void clear()
		{
			std::lock_guard<std::mutex> hold(lock);
			retired.clear();
			named.clear();
			namedAtRetire = 0;
		}
		static RgfxRegion::PagesAnswer pages(void *c, const void *, uint64_t, uint64_t,
		                                     uint32_t surfaceId, bool,
		                                     const RgfxSurfacePagesLayout *, uint64_t *offset,
		                                     uint64_t *serial, bool *fresh, bool *cached)
		{
			if (surfaceId != static_cast<Source *>(c)->inPlaceId)
				return RgfxRegion::kPagesRefused;
			*offset = RGFX_ALLOCATIONS_OFFSET + 0x40000;
			*serial = 9;
			*fresh = true;
			*cached = false;
			return RgfxRegion::kPagesGiven;
		}
		static bool acquire(void *, const void *, uint64_t, uint64_t, uint64_t *offset,
		                    uint64_t *serial, bool *fresh)
		{
			*offset = RGFX_ALLOCATIONS_OFFSET + 0x60000;
			*serial = 10;
			*fresh = true;
			return true;
		}
		static void release(void *, uint64_t) {}
		static void writes(void *c, uint64_t, uint64_t seqno, const uint64_t *words, uint32_t count)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->named.push_back(seqno);
			src->named.insert(src->named.end(), words, words + 2 * count);
		}
		static void retire(void *c, uint64_t, uint64_t seqno)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->retired.push_back(seqno);
			src->namedAtRetire = src->named.size();
		}
	};
	// Never freed (OUTLIVING QUEUES).
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &direct = *new RgfxRingWriter(control.base(), control.dataSize,
	                                             RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	TestRing &submit = *new TestRing(0x8000);
	PublishingKext &kext = *new PublishingKext{&direct, &control, &submit, false, {}, 0, 0};
	RgfxRingWriter &writer = *new RgfxRingWriter(&PublishingKext::submitOne, &kext, 0x4000);
	writer.setBatch(&PublishingKext::batch, 4096, 600ull * 1000000000);
	writer.setBatchPublish(&PublishingKext::batchPublish);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	ids.setResourceIdSource(&fourIdChunks, new int(0));
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, PublishingKext::kQueueRing,
	                        &PublishingKext::doorbell, &kext);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	Source &src = *new Source();
	region.setSurfaceSource(&Source::acquire, &Source::release, &src);
	region.setSurfacePagesSource(&Source::pages, 16, &src);
	region.setSurfaceWriteSource(&Source::writes, &Source::retire, &src);
	control.setConsumerIdle(1);
	submit.setConsumerIdle(RGFX_CONSUMER_ASLEEP);
	@autoreleasepool {
		RgfxCommandQueue *queue = nil;
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:PublishingKext::kQueueRing
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:nil
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
		NSDictionary *props = @{
			(id)kIOSurfaceWidth : @16,
			(id)kIOSurfaceHeight : @16,
			(id)kIOSurfaceBytesPerElement : @4,
			(id)kIOSurfacePixelFormat : @(static_cast<uint32_t>('BGRA')),
		};
		IOSurfaceRef inPlace = IOSurfaceCreate((__bridge CFDictionaryRef)props);
		IOSurfaceRef copied = IOSurfaceCreate((__bridge CFDictionaryRef)props);
		CHECK(inPlace != nullptr && copied != nullptr);
		src.inPlaceId = IOSurfaceGetID(inPlace);
		auto over = [&](IOSurfaceRef surface) {
			MTLTextureDescriptor *td =
			    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
			                                                       width:16
			                                                      height:16
			                                                   mipmapped:NO];
			td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			return [RgfxIOSurfaceTexture textureWithDescriptor:td
			                                        iosurface:surface
			                                            plane:0
			                                           region:&region
			                                           device:nil
			                                       serializer:&ser];
		};
		id<MTLTexture> placed = over(inPlace);
		id<MTLTexture> copy = over(copied);
		CHECK(placed != nil && copy != nil);
		const std::vector<uint64_t> words = {RGFX_ALLOCATIONS_OFFSET + 0x40000,
		                                     IOSurfaceGetID(inPlace)};
		const std::vector<uint64_t> copyWords = {RGFX_ALLOCATIONS_OFFSET + 0x60000,
		                                         IOSurfaceGetID(copied)};
		auto called = [](uint64_t seqno, const std::vector<uint64_t> &pair) {
			return std::vector<uint64_t>({seqno, pair[0], pair[1]});
		};
		CHECK(ser.postHeldCreates());
		drainRing(control);
		auto draw = [&](id<MTLTexture> t) {
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = t;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
			return cb;
		};
		// Commits `cb`, behind a held destroy where `behind`: its seqno.
		auto commit = [&](id<MTLCommandBuffer> cb, bool behind) {
			CHECK(ser.postHeldCreates());
			if (behind)
				CHECK(ser.destroy(0x101));
			kext.calls.clear();
			kext.named.clear();
			src.clear();
			[cb commit];
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			return h.seqno;
		};
		auto complete = [&](id<MTLCommandBuffer> cb, uint64_t seqno) {
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = seqno;
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = RGFX_CB_OK;
			CHECK(completion.postFromHost(&done, sizeof(done)));
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
			CHECK(src.seen() == std::vector<uint64_t>({seqno}));
		};

		// Behind a held message: named in the call that publishes it, and by no other.
		id<MTLCommandBuffer> cb = draw(placed);
		uint64_t seqno = commit(cb, true);
		CHECK(kext.calls == "PKN");
		CHECK(kext.namedSeqno == seqno && kext.named == words);
		CHECK(src.named.empty());
		complete(cb, seqno);

		// Completed between the kext's publish and its naming: the retire waits for the naming.
		cb = draw(placed);
		std::thread taker;
		bool early = true;
		kext.published = [&] {
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			seqno = h.seqno;
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = seqno;
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = RGFX_CB_OK;
			CHECK(completion.postFromHost(&done, sizeof(done)));
			taker = std::thread([&] { reader.pump(); });
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			early = !src.seen().empty();
		};
		CHECK(ser.destroy(0x101));
		kext.calls.clear();
		src.clear();
		[cb commit];
		CHECK(kext.calls == "PKN" && kext.namedSeqno == seqno);
		taker.join();
		[cb waitUntilCompleted];
		CHECK(!early);
		CHECK(src.seen() == std::vector<uint64_t>({seqno}));
		CHECK(src.named.empty());

		// Nothing held: by a call after its post.
		cb = draw(placed);
		seqno = commit(cb, false);
		CHECK(kext.calls == "D" && kext.named.empty());
		CHECK(src.named == called(seqno, words));
		complete(cb, seqno);

		// The host finishes it, and its completion runs to its retire, in the doorbell of its post,
		// before the post has named its writes: the completion names them, once, then retires them.
		// So for a surface in place and for a copy. No publish goes to the kext here, whose call
		// holds the completion until it returns (above).
		writer.setBatchPublish(nullptr);
		for (id<MTLTexture> t : {placed, copy}) {
			cb = draw(t);
			std::thread finisher;
			bool retiredInPost = false;
			kext.rung = [&] {
				RgfxMsgHeader h = {};
				std::vector<uint8_t> bytes;
				CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
				seqno = h.seqno;
				RgfxCbComplete done = {};
				done.header.type = RGFX_EVT_CB_COMPLETE;
				done.header.size = sizeof(done);
				done.header.seqno = seqno;
				done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
				done.status = RGFX_CB_OK;
				CHECK(completion.postFromHost(&done, sizeof(done)));
				finisher = std::thread([&] { reader.pump(); });
				for (int i = 0; i < 5000 && src.seen().empty(); i++)
					std::this_thread::sleep_for(std::chrono::milliseconds(1));
				retiredInPost = !src.seen().empty();
			};
			CHECK(ser.postHeldCreates());
			kext.calls.clear();
			src.clear();
			[cb commit];
			finisher.join();
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
			CHECK(retiredInPost && src.seen() == std::vector<uint64_t>({seqno}));
			CHECK(src.named == called(seqno, t == placed ? words : copyWords));
			CHECK(src.namedAtRetire == src.named.size());
		}
		writer.setBatchPublish(&PublishingKext::batchPublish);

		// The kext posts the held and does not publish: the bundle does both.
		kext.keepsHeader = false;
		cb = draw(placed);
		seqno = commit(cb, true);
		CHECK(kext.calls == "PD" && kext.named.empty());
		CHECK(src.named == called(seqno, words));
		complete(cb, seqno);
		kext.keepsHeader = true;

		// A copy of a surface: after its post, whether or not a write in place goes with it.
		cb = draw(copy);
		seqno = commit(cb, true);
		CHECK(kext.calls == "PK" && kext.named.empty());
		CHECK(src.named == called(seqno, copyWords));
		complete(cb, seqno);

		// Held behind an event: not at its post.
		RgfxSharedEvent *gate = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                              device:nil
		                                                          serializer:&ser];
		CHECK(gate != nil);
		cb = [queue commandBuffer];
		[cb encodeWaitForEvent:gate value:1];
		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = placed;
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
		seqno = commit(cb, true);
		CHECK(kext.calls == "PK" && kext.named.empty());
		CHECK(src.named.empty());
		// It completes with no CB_SCHEDULED seen: its completion names them.
		complete(cb, seqno);
		CHECK(src.named == called(seqno, words));
		CHECK(src.namedAtRetire == src.named.size());
		CFRelease(inPlace);
		CFRelease(copied);
	}
}

// A program may learn that the GPU got somewhere before the commit has gone on to name the
// buffer's writes to the kext, and lock the surface then:
//   - by an event the buffer signals, a shared one or a plain one, which another buffer waits for:
//     such a buffer's writes are named before the host can see it, once, with nothing held and
//     behind a held message, which then goes in a call of its own; one whose held message the kext
//     refuses is not named, as it never goes;
//   - by its scheduled handler: its writes are named before the handler runs.
// A buffer that does neither is named as before, after its publish.
void test_writes_are_named_before_a_program_can_be_told()
{
	struct Source {
		std::mutex lock;
		std::vector<uint64_t> named, retired; // the seqnos
		std::vector<uint64_t> seen()
		{
			std::lock_guard<std::mutex> hold(lock);
			return named;
		}
		static RgfxRegion::PagesAnswer pages(void *, const void *, uint64_t, uint64_t, uint32_t,
		                                     bool, const RgfxSurfacePagesLayout *,
		                                     uint64_t *offset, uint64_t *serial, bool *fresh,
		                                     bool *cached)
		{
			*offset = RGFX_ALLOCATIONS_OFFSET + 0x40000;
			*serial = 9;
			*fresh = true;
			*cached = false;
			return RgfxRegion::kPagesGiven;
		}
		static bool acquire(void *, const void *, uint64_t, uint64_t, uint64_t *, uint64_t *, bool *)
		{
			return false;
		}
		static void release(void *, uint64_t) {}
		static void writes(void *c, uint64_t, uint64_t seqno, const uint64_t *, uint32_t)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->named.push_back(seqno);
		}
		static void retire(void *c, uint64_t, uint64_t seqno)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->retired.push_back(seqno);
		}
	};
	// Never freed (OUTLIVING QUEUES).
	TestRing &control = *new TestRing(0x8000);
	RgfxRingWriter &direct = *new RgfxRingWriter(control.base(), control.dataSize,
	                                             RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	TestRing &submit = *new TestRing(0x8000);
	PublishingKext &kext = *new PublishingKext{&direct, &control, &submit, false, {}, 0, 0};
	RgfxRingWriter &writer = *new RgfxRingWriter(&PublishingKext::submitOne, &kext, 0x4000);
	writer.setBatch(&PublishingKext::batch, 4096, 600ull * 1000000000);
	writer.setBatchPublish(&PublishingKext::batchPublish);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	ids.setResourceIdSource(&fourIdChunks, new int(0));
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, PublishingKext::kQueueRing,
	                        &PublishingKext::doorbell, &kext);
	TestRing &completion = *new TestRing(0x8000);
	RgfxReplyReader &reader = *new RgfxReplyReader(completion.base(), completion.dataSize);
	std::vector<uint8_t> &mem = *new std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	Source &src = *new Source();
	region.setSurfaceSource(&Source::acquire, &Source::release, &src);
	region.setSurfacePagesSource(&Source::pages, 16, &src);
	region.setSurfaceWriteSource(&Source::writes, &Source::retire, &src);
	control.setConsumerIdle(1);
	submit.setConsumerIdle(RGFX_CONSUMER_ASLEEP);
	@autoreleasepool {
		RgfxCommandQueue *queue = nil;
		@autoreleasepool {
			queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
			                                 submitOffset:PublishingKext::kQueueRing
			                               completeOffset:0
			                             completeDataSize:0
			                                          ids:&ids
			                                     maxCount:0
			                                       device:nil
			                                   serializer:&ser];
		}
		CHECK(queue != nil);
		queue.replyReader = &reader;
		queue.region = &region;
		(void)expectQueueCreate(control);
		IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
			(id)kIOSurfaceWidth : @16,
			(id)kIOSurfaceHeight : @16,
			(id)kIOSurfaceBytesPerElement : @4,
			(id)kIOSurfacePixelFormat : @(static_cast<uint32_t>('BGRA')),
		});
		CHECK(surface != nullptr);
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:16
		                                                      height:16
		                                                   mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		id<MTLTexture> target = [RgfxIOSurfaceTexture textureWithDescriptor:td
		                                                          iosurface:surface
		                                                              plane:0
		                                                             region:&region
		                                                             device:nil
		                                                         serializer:&ser];
		RgfxSharedEvent *shared = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                                device:nil
		                                                            serializer:&ser];
		RgfxEvent *plain = [RgfxEvent eventWithDevice:nil serializer:&ser];
		CHECK(target != nil && shared != nil && plain != nil);
		MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
		hd.size = 0x10000;
		hd.storageMode = MTLStorageModePrivate;
		RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&ser];
		CHECK(heap != nil);
		auto draw = [&](id<MTLEvent> event) {
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = target;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
			if (event != nil)
				[cb encodeSignalEvent:event value:1];
			return cb;
		};
		auto fresh = [&](bool behind) {
			CHECK(ser.postHeldCreates());
			drainRing(control);
			if (behind)
				CHECK(ser.destroy(0x101));
			kext.calls.clear();
			std::lock_guard<std::mutex> hold(src.lock);
			src.named.clear();
			src.retired.clear();
		};
		auto taken = [&] {
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			CHECK(submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
			return h.seqno;
		};
		auto complete = [&](id<MTLCommandBuffer> cb, uint64_t seqno) {
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = seqno;
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = RGFX_CB_OK;
			CHECK(completion.postFromHost(&done, sizeof(done)));
			reader.pump();
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
			// Named once in all.
			std::lock_guard<std::mutex> hold(src.lock);
			CHECK(src.retired == std::vector<uint64_t>({seqno}));
			CHECK(src.named == std::vector<uint64_t>({seqno}));
		};

		// Signalling: named by the time its doorbell rings, with nothing held and behind a held
		// destroy, whose call the kext gets on its own.
		for (id<MTLEvent> event : {(id<MTLEvent>)shared, (id<MTLEvent>)plain}) {
			for (bool behind : {false, true}) {
				id<MTLCommandBuffer> cb = draw(event);
				fresh(behind);
				uint64_t seqno = 0;
				std::vector<uint64_t> atDoorbell;
				kext.rung = [&] {
					seqno = taken();
					atDoorbell = src.seen();
				};
				[cb commit];
				CHECK(kext.calls == (behind ? "BD" : "D"));
				CHECK(seqno != 0 && atDoorbell == std::vector<uint64_t>({seqno}));
				complete(cb, seqno);
			}
		}

		// Signalling, behind a create the kext refuses: its event alone goes, and it names nothing,
		// which would hold the surface's locks for a write that never comes.
		{
			fresh(false);
			kext.refuse = true;
			id<MTLBuffer> untaken = [heap newBufferWithLength:256
			                                          options:MTLResourceStorageModePrivate];
			CHECK(untaken != nil);
			id<MTLCommandBuffer> cb = draw(plain);
			kext.calls.clear();
			[cb commit];
			CHECK(kext.calls == "BD");
			failsWithItsEventSignalled(cb, plain, 1, submit, completion);
			CHECK(src.seen().empty());
			kext.refuse = false;
			CHECK(ser.postHeldCreates());
		}

		// Signalling nothing: named after its doorbell, or in the call that publishes it.
		{
			id<MTLCommandBuffer> cb = draw(nil);
			fresh(false);
			uint64_t seqno = 0;
			std::vector<uint64_t> atDoorbell;
			kext.rung = [&] {
				seqno = taken();
				atDoorbell = src.seen();
			};
			[cb commit];
			CHECK(kext.calls == "D" && seqno != 0 && atDoorbell.empty());
			complete(cb, seqno);
			cb = draw(nil);
			fresh(true);
			[cb commit];
			CHECK(kext.calls == "PKN" && src.seen().empty());
			seqno = taken();
			CHECK(kext.namedSeqno == seqno);
			{
				std::lock_guard<std::mutex> hold(src.lock);
				src.named.push_back(seqno);
			}
			complete(cb, seqno);
		}

		// Scheduled as its doorbell rings, on another thread: named before its handler runs. No
		// publish goes to the kext here, whose call holds the handler until it has named them.
		writer.setBatchPublish(nullptr);
		{
			id<MTLCommandBuffer> cb = draw(nil);
			dispatch_semaphore_t ran = dispatch_semaphore_create(0);
			std::vector<uint64_t> atHandler;
			std::vector<uint64_t> *const at = &atHandler;
			Source *const source = &src;
			[cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
				(void)c;
				*at = source->seen();
				dispatch_semaphore_signal(ran);
			}];
			fresh(false);
			uint64_t seqno = 0;
			bool inPost = false;
			std::thread scheduler;
			kext.rung = [&] {
				seqno = taken();
				RgfxCbScheduled s = {};
				s.header.type = RGFX_EVT_CB_SCHEDULED;
				s.header.size = sizeof(s);
				s.header.seqno = seqno;
				s.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
				CHECK(completion.postFromHost(&s, sizeof(s)));
				scheduler = std::thread([&] { reader.pump(); });
				inPost = dispatch_semaphore_wait(
				             ran, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0;
			};
			[cb commit];
			scheduler.join();
			CHECK(inPost && atHandler == std::vector<uint64_t>({seqno}));
			complete(cb, seqno);
		}
		writer.setBatchPublish(&PublishingKext::batchPublish);
		drainRing(control);
		CFRelease(surface);
	}
}

// The render barriers: the scope barrier as given; the texture barrier as the render targets'
// fragment barrier; a resource barrier by its resources where the queue names them
// (barrierResources), in a parallel pass's sub-encoder too, and elsewhere as the scope of the
// resources' kinds.
void test_render_barriers()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:0x50
	                                            gpuAddress:0
	                                                length:16
	                                               options:0
	                                                device:nil
	                                            serializer:nullptr];
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	[renc memoryBarrierWithScope:MTLBarrierScopeBuffers
	                 afterStages:MTLRenderStageVertex
	                beforeStages:MTLRenderStageFragment];
	id<MTLResource> onlyBuffer[1] = {buffer};
	[renc memoryBarrierWithResources:onlyBuffer
	                           count:1
	                     afterStages:MTLRenderStageFragment
	                    beforeStages:MTLRenderStageVertex];
	id<MTLResource> both[2] = {buffer, target};
	[renc memoryBarrierWithResources:both
	                           count:2
	                     afterStages:MTLRenderStageVertex
	                    beforeStages:MTLRenderStageVertex];
	[renc memoryBarrierWithResources:both count:0 afterStages:0 beforeStages:0]; // nothing
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	[renc textureBarrier];
#pragma clang diagnostic pop
	[renc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	auto b0 = findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 0)->as<RgfxOpMemoryBarrierWithScope>();
	CHECK(b0.scope == MTLBarrierScopeBuffers && b0.after == MTLRenderStageVertex &&
	      b0.before == MTLRenderStageFragment);
	auto b1 = findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 1)->as<RgfxOpMemoryBarrierWithScope>();
	CHECK(b1.scope == MTLBarrierScopeBuffers && b1.after == MTLRenderStageFragment &&
	      b1.before == MTLRenderStageVertex);
	auto b2 = findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 2)->as<RgfxOpMemoryBarrierWithScope>();
	CHECK(b2.scope == (MTLBarrierScopeBuffers | MTLBarrierScopeTextures |
	                   MTLBarrierScopeRenderTargets));
	auto b3 = findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 3)->as<RgfxOpMemoryBarrierWithScope>();
	CHECK(b3.scope == MTLBarrierScopeRenderTargets && b3.after == MTLRenderStageFragment &&
	      b3.before == MTLRenderStageFragment);
	CHECK(findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 4) == nullptr);
	CHECK(findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_RESOURCES, 0) == nullptr);
	fx.complete(cb, seqno);

	fx.queue.barrierResources = YES;
	for (bool parallel : {false, true}) {
		cb = [fx.queue commandBuffer];
		id<MTLParallelRenderCommandEncoder> pass = nil;
		if (parallel) {
			pass = [cb parallelRenderCommandEncoderWithDescriptor:onePass(target)];
			renc = [pass renderCommandEncoder];
		} else {
			renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
		}
		[renc memoryBarrierWithResources:both
		                           count:2
		                     afterStages:MTLRenderStageFragment
		                    beforeStages:MTLRenderStageVertex];
		[renc memoryBarrierWithResources:both count:0 afterStages:0 beforeStages:0]; // nothing
		[renc endEncoding];
		[pass endEncoding];
		[cb commit];
		ops = fx.nextOps(&seqno);
		const Op *named = findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_RESOURCES, 0);
		CHECK(named != nullptr);
		auto head = named->as<RgfxOpMemoryBarrierWithResources>();
		CHECK(head.count == 2 && head.after == MTLRenderStageFragment &&
		      head.before == MTLRenderStageVertex);
		RgfxResourceBinding of[2] = {};
		CHECK(named->body.size() == sizeof(head) + sizeof(of));
		std::memcpy(of, named->body.data() + sizeof(head), sizeof(of));
		CHECK(of[0].obj_id == 0x50 && of[0].kind == RGFX_RESOURCE_KIND_BUFFER);
		CHECK(of[1].obj_id == 0x42 && of[1].kind == RGFX_RESOURCE_KIND_TEXTURE);
		CHECK(findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_RESOURCES, 1) == nullptr);
		CHECK(findOp(ops, RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE, 0) == nullptr);
		fx.complete(cb, seqno);
	}
	} // @autoreleasepool
}

// A useResource: names its resource by its id and its kind, the same at each: a buffer's, a
// texture's, an indirect command buffer's, and none for a visible function table and for nil.
void test_used_resources_kinds()
{
	QueueFixture fx;
	// Drained while fx lives, as above.
	@autoreleasepool {
	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:0x50
	                                            gpuAddress:0
	                                                length:16
	                                               options:0
	                                                device:nil
	                                            serializer:nullptr];
	RgfxTexture *texture = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	RgfxVisibleFunctionTable *table = [[RgfxVisibleFunctionTable alloc] initWithObjId:0x77
	                                                                             device:nil
	                                                                         serializer:nullptr];
	fx.ser.setAsker(
	    [](void *, const void *, uint32_t, void *reply, uint32_t, uint32_t *size) {
		    RgfxIcbState answer = {};
		    answer.header = {RGFX_EVT_ICB_STATE, sizeof(answer), 1};
		    answer.status = RGFX_STATUS_OK;
		    answer.gpu_resource_id = 0x3c;
		    std::memcpy(reply, &answer, sizeof(answer));
		    *size = sizeof(answer);
		    return true;
	    },
	    nullptr);
	MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
	icbd.commandTypes = MTLIndirectCommandTypeDraw;
	RgfxIndirectCommandBuffer *icb = [RgfxIndirectCommandBuffer icbWithDescriptor:icbd
	                                                              maxCommandCount:2
	                                                                      options:0
	                                                                       device:nil
	                                                                   serializer:&fx.ser];
	fx.ser.setAsker(nullptr, nullptr);
	CHECK(icb != nil);
	const std::pair<id<MTLResource>, uint32_t> all[] = {
	    {buffer, RGFX_RESOURCE_KIND_BUFFER}, {texture, RGFX_RESOURCE_KIND_TEXTURE},
	    {icb, RGFX_RESOURCE_KIND_ICB},       {table, RGFX_RESOURCE_KIND_NONE},
	    {nil, RGFX_RESOURCE_KIND_NONE},
	};
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	for (int pass = 0; pass < 2; pass++) {
		for (const auto &[resource, kind] : all)
			[enc useResource:resource usage:MTLResourceUsageRead];
	}
	[enc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	for (int i = 0; i < 10; i++) {
		const Op *op = findOp(ops, RGFX_OP_COMPUTE_USE_RESOURCES, i);
		CHECK(op != nullptr && op->as<RgfxComputeOpUseResources>().count == 1);
		const auto ref = op->elem<RgfxComputeOpUseResources, RgfxComputeResourceRef>(0);
		const auto &[resource, kind] = all[i % 5];
		CHECK(ref.kind == kind && ref.obj_id == ((RgfxResource *)resource).rgfxObjId);
	}
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A compute pass opened with a dispatch type carries it, and the encoder answers it; one
// opened without answers Serial.
void test_compute_dispatch_type()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> serial = [cb computeCommandEncoder];
	CHECK(serial.dispatchType == MTLDispatchTypeSerial);
	[serial endEncoding];
	id<MTLComputeCommandEncoder> conc =
	    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	CHECK(conc.dispatchType == MTLDispatchTypeConcurrent);
	[conc endEncoding];
	MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
	cpd.dispatchType = MTLDispatchTypeConcurrent;
	id<MTLComputeCommandEncoder> viaDesc = [cb computeCommandEncoderWithDescriptor:cpd];
	CHECK(viaDesc.dispatchType == MTLDispatchTypeConcurrent);
	[viaDesc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	auto p1 = findOp(ops, RGFX_OP_ENCODER_BEGIN_COMPUTE, 1)->as<RgfxComputePassDesc>();
	CHECK(p1.dispatch_type == MTLDispatchTypeConcurrent);
	auto p2 = findOp(ops, RGFX_OP_ENCODER_BEGIN_COMPUTE, 2)->as<RgfxComputePassDesc>();
	CHECK(p2.dispatch_type == MTLDispatchTypeConcurrent);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A compute encoder binds a visible function table by its id at a buffer index (nil as 0), and a
// range of them by theirs, nil among them; an empty range binds nothing.
void test_compute_function_table_bindings()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxVisibleFunctionTable *t = [[RgfxVisibleFunctionTable alloc] initWithObjId:0x77
	                                                                         device:nil
	                                                                     serializer:nullptr];
	RgfxVisibleFunctionTable *u = [[RgfxVisibleFunctionTable alloc] initWithObjId:0x78
	                                                                         device:nil
	                                                                     serializer:nullptr];
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setVisibleFunctionTable:t atBufferIndex:3];
	id<MTLVisibleFunctionTable> tables[3] = {u, nil, t};
	[e setVisibleFunctionTables:tables withBufferRange:NSMakeRange(4, 3)];
	[e setVisibleFunctionTables:tables withBufferRange:NSMakeRange(9, 0)];
	[e setVisibleFunctionTable:nil atBufferIndex:3];
	[e endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	std::vector<RgfxComputeOpSetVisibleFunctionTable> ones;
	std::vector<const Op *> ranges;
	for (const Op &op : ops) {
		if (op.tag == RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLE)
			ones.push_back(op.as<RgfxComputeOpSetVisibleFunctionTable>());
		else if (op.tag == RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES)
			ranges.push_back(&op);
	}
	CHECK(ones.size() == 2 && ranges.size() == 1);
	if (ones.size() == 2 && ranges.size() == 1) {
		CHECK(ones[0].table_obj_id == 0x77 && ones[0].index == 3);
		CHECK(ones[1].table_obj_id == 0 && ones[1].index == 3);
		auto head = ranges[0]->as<RgfxOpBindRange>();
		CHECK(head.location == 4 && head.length == 3);
		auto tableAt = [&](size_t i) {
			return ranges[0]
			    ->elem<RgfxOpBindRange, RgfxComputeVisibleFunctionTableBinding>(i)
			    .table_obj_id;
		};
		CHECK(tableAt(0) == 0x78 && tableAt(1) == 0 && tableAt(2) == 0x77);
	}
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// copyFromTexture:toTexture: copies as many whole surfaces as both have: lined up at the
// level of one that is the other's first level's size, the levels both have from there, and
// the slices both have (six faces a cube); textures no level of which lines up copy nothing. An
// optimize for the CPU's or the GPU's access sends nothing.
void test_blit_copy_texture_to_texture()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	MTLTextureDescriptor *big =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:YES]; // 7 levels
	MTLTextureDescriptor *small =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:16
	                                                      height:16
	                                                   mipmapped:YES]; // 5 levels
	small.textureType = MTLTextureType2DArray;
	small.arrayLength = 3;
	MTLTextureDescriptor *cube = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                                                   size:16
	                                                                              mipmapped:NO];
	MTLTextureDescriptor *odd =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:24
	                                                      height:16
	                                                   mipmapped:NO];
	RgfxTexture *tBig = shapeTexture(big, 0x60);
	RgfxTexture *tSmall = shapeTexture(small, 0x61);
	RgfxTexture *tCube = shapeTexture(cube, 0x62);
	RgfxTexture *tOdd = shapeTexture(odd, 0x63);

	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
	[benc copyFromTexture:tBig toTexture:tSmall]; // big's level 2 is small's level 0
	[benc copyFromTexture:tSmall toTexture:tBig]; // small's level 0 is big's level 2
	[benc copyFromTexture:tCube toTexture:tCube]; // 6 faces, 1 level
	[benc copyFromTexture:tOdd toTexture:tBig];   // nothing lines up: no op
	[benc optimizeContentsForGPUAccess:tBig];     // an optimize for either side: no op
	[benc optimizeContentsForGPUAccess:tBig slice:0 level:0];
	[benc optimizeContentsForCPUAccess:tBig];
	[benc optimizeContentsForCPUAccess:tBig slice:0 level:0];
	[benc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	auto c0 = findOp(ops, RGFX_OP_BLIT_COPY_TEXTURE_SLICES, 0)->as<RgfxBlitOpCopyTextureSlices>();
	CHECK(c0.source_texture_obj_id == 0x60 && c0.destination_texture_obj_id == 0x61);
	CHECK(c0.source_level == 2 && c0.destination_level == 0);
	CHECK(c0.level_count == 5 && c0.slice_count == 1);
	auto c1 = findOp(ops, RGFX_OP_BLIT_COPY_TEXTURE_SLICES, 1)->as<RgfxBlitOpCopyTextureSlices>();
	CHECK(c1.source_level == 0 && c1.destination_level == 2);
	CHECK(c1.level_count == 5 && c1.slice_count == 1);
	auto c2 = findOp(ops, RGFX_OP_BLIT_COPY_TEXTURE_SLICES, 2)->as<RgfxBlitOpCopyTextureSlices>();
	CHECK(c2.slice_count == 6 && c2.level_count == 1);
	CHECK(findOp(ops, RGFX_OP_BLIT_COPY_TEXTURE_SLICES, 3) == nullptr);
	for (uint16_t optimize : {RGFX_OP_BLIT_OPTIMIZE_FOR_CPU, RGFX_OP_BLIT_OPTIMIZE_FOR_CPU_SLICE,
	                          RGFX_OP_BLIT_OPTIMIZE_FOR_GPU, RGFX_OP_BLIT_OPTIMIZE_FOR_GPU_SLICE})
		CHECK(findOp(ops, optimize, 0) == nullptr);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// The tile size an encoder answers: its pass descriptor's; the device's own choice, which is
// not on the wire, answers 0 and is logged.
void test_render_tile_size()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	MTLRenderPassDescriptor *rp = onePass(target);
	rp.tileWidth = 16;
	rp.tileHeight = 32;
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rp];
	CHECK(renc.tileWidth == 16 && renc.tileHeight == 32);
	[renc endEncoding];
	id<MTLParallelRenderCommandEncoder> par = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	id<MTLRenderCommandEncoder> sub = [par renderCommandEncoder];
	CHECK(sub.tileWidth == 16 && sub.tileHeight == 32);
	[sub endEncoding];
	[par endEncoding];
	id<MTLRenderCommandEncoder> chosen = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	CHECK(chosen.tileWidth == 0);
	CHECK(RgfxUnsupportedWasLogged([RgfxRenderCommandEncoder class], @selector(tileWidth)));
	[chosen endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	(void)fx.nextOps(&seqno);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// --- trace ids, encoders' command buffers, unrecognised selectors ----------------------

// The trace ids Metal answers (RgfxInterop.h): on queues, command buffers, every encoder (a
// parallel pass's sub-encoders too), heaps and shared events; each taken as the object is made,
// so in creation order, and the same each time it is asked. Each encoder answers the command
// buffer that made it.
void test_trace_ids()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	auto trace = [](id object) {
		return ((uint64_t(*)(id, SEL))objc_msgSend)(object, @selector(globalTraceObjectID));
	};
	std::vector<uint64_t> made;
	made.push_back(trace(fx.queue));
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	made.push_back(trace(cb));
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	made.push_back(trace(renc));
	CHECK([(id)renc commandBuffer] == cb);
	[renc endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	made.push_back(trace(cenc));
	CHECK([(id)cenc commandBuffer] == cb);
	[cenc endEncoding];
	id<MTLComputeCommandEncoder> conc =
	    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	made.push_back(trace(conc));
	CHECK([(id)conc commandBuffer] == cb);
	[conc endEncoding];
	id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
	made.push_back(trace(benc));
	CHECK([(id)benc commandBuffer] == cb);
	[benc endEncoding];
	id<MTLParallelRenderCommandEncoder> par =
	    [cb parallelRenderCommandEncoderWithDescriptor:onePass(target)];
	made.push_back(trace(par));
	CHECK([(id)par commandBuffer] == cb);
	id<MTLRenderCommandEncoder> sub = [par renderCommandEncoder];
	made.push_back(trace(sub));
	CHECK([(id)sub commandBuffer] == cb);
	[sub endEncoding];
	[par endEncoding];
	MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
	hd.size = 0x10000;
	RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&fx.ser];
	CHECK(heap != nil);
	made.push_back(trace(heap));
	RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:0
	                                                             device:nil
	                                                         serializer:&fx.ser];
	CHECK(ev != nil);
	made.push_back(trace(ev));
	// Unique, in creation order, and stable.
	for (size_t i = 0; i < made.size(); i++)
		CHECK(made[i] != 0 && (i == 0 || made[i] > made[i - 1]));
	CHECK(trace(fx.queue) == made[0] && trace(cb) == made[1] && trace(sub) == made[7]);
	CHECK(trace(ev) == made.back());
	// The kinds Metal gives no trace id answer none.
	for (Class kind : {[RgfxBuffer class], [RgfxTexture class], [RgfxSampler class],
	                   [RgfxFence class], [RgfxEvent class], [RgfxLibrary class],
	                   [RgfxFunction class], [RgfxRenderPipelineState class],
	                   [RgfxComputePipelineState class], [RgfxDepthStencilState class],
	                   [RgfxArgumentEncoder class]})
		CHECK(![kind instancesRespondToSelector:@selector(globalTraceObjectID)]);
	[cb commit];
	uint64_t seqno = 0;
	(void)fx.nextOps(&seqno);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// What an app sees of the encoders' and pipeline states' classes, which share superclasses of ours:
// each conforms to the protocols of its own kind alone and is no other kind's subclass, and a
// member only some kinds have is answered by those alone.
void test_shared_superclasses_show_one_kind()
{
	const struct {
		Class kind;
		Protocol *own;
	} kinds[] = {
	    {[RgfxRenderCommandEncoder class], @protocol(MTLRenderCommandEncoder)},
	    {[RgfxComputeCommandEncoder class], @protocol(MTLComputeCommandEncoder)},
	    {[RgfxBlitCommandEncoder class], @protocol(MTLBlitCommandEncoder)},
	    {[RgfxParallelRenderCommandEncoder class], @protocol(MTLParallelRenderCommandEncoder)},
	    {[RgfxRenderPipelineState class], @protocol(MTLRenderPipelineState)},
	    {[RgfxComputePipelineState class], @protocol(MTLComputePipelineState)},
	};
	for (const auto &a : kinds) {
		for (const auto &b : kinds) {
			CHECK([a.kind conformsToProtocol:b.own] == (a.kind == b.kind));
			CHECK([a.kind isSubclassOfClass:b.kind] == (a.kind == b.kind));
		}
		CHECK([a.kind conformsToProtocol:@protocol(MTLCommandEncoder)] ==
		      [a.kind isSubclassOfClass:[RgfxCommandEncoder class]]);
		CHECK([a.kind isSubclassOfClass:[RgfxCommandEncoder class]] !=
		      [a.kind isSubclassOfClass:[RgfxPipelineState class]]);
		// Only the render and compute encoders take residency sets.
		CHECK([a.kind instancesRespondToSelector:@selector(useResidencySet:)] ==
		      (a.kind == [RgfxRenderCommandEncoder class] || a.kind == [RgfxComputeCommandEncoder class]));
		// Only a render pipeline has mesh stages, and only a compute one a SIMD width of its own.
		CHECK([a.kind instancesRespondToSelector:@selector(maxTotalThreadsPerMeshThreadgroup)] ==
		      (a.kind == [RgfxRenderPipelineState class]));
		CHECK([a.kind instancesRespondToSelector:@selector(threadExecutionWidth)] ==
		      (a.kind == [RgfxComputePipelineState class]));
	}
	unsigned int adopted = 0;
	free(class_copyProtocolList([RgfxCommandEncoder class], &adopted));
	CHECK(adopted == 0);
	free(class_copyProtocolList([RgfxPipelineState class], &adopted));
	CHECK(adopted == 0);
}

// A selector a class does not answer is logged with the class, once, and then raises as
// NSObject does.
void test_unrecognized_selectors_logged()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	SEL missing = NSSelectorFromString(@"rgfxNoSuchMember");
	auto send = [missing](id object) {
		BOOL raised = NO;
		@try {
			((void (*)(id, SEL))objc_msgSend)(object, missing);
		} @catch (NSException *e) {
			raised = [e.name isEqualToString:NSInvalidArgumentException];
		}
		return raised;
	};
	CHECK(!RgfxUnrecognizedWasLogged([RgfxComputeCommandEncoder class], missing));
	CHECK(send(cenc));
	CHECK(RgfxUnrecognizedWasLogged([RgfxComputeCommandEncoder class], missing));
	CHECK(send(cenc)); // still raises, logged once
	// A subclass of the resource root logs its own class.
	CHECK(send(cb));
	CHECK(RgfxUnrecognizedWasLogged([RgfxCmdBuffer class], missing));
	CHECK(!RgfxUnrecognizedWasLogged([RgfxResource class], missing));
	[cenc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	(void)fx.nextOps(&seqno);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// The members Apple's frameworks send queues, command buffers and encoders beyond their
// protocols (selector-sweep), each as Metal's answers it.
void test_framework_members()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	RgfxTexture *image = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:16
	                                                      height:16
	                                                   mipmapped:NO],
	    0x43);
	id queue = fx.queue;
	// The queue: no perf samples, no counters, statistics taken.
	__block int perfCalls = 0;
	((void (*)(id, SEL, void (^)(id)))objc_msgSend)(queue, @selector(addPerfSampleHandler:),
	                                                ^(id sample) {
		                                                (void)sample;
		                                                perfCalls++;
	                                                });
	auto counters = [queue](NSArray *list) {
		return ((int (*)(id, SEL, NSArray *, NSUInteger))objc_msgSend)(
		    queue, @selector(requestCounters:withIndex:), list, 0);
	};
	CHECK(counters(nil) == -1 && counters(@[]) == -1 && counters(@[ @0 ]) == -1);
	((void (*)(id, SEL, BOOL))objc_msgSend)(queue, @selector(setStatEnabled:), NO);
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(queue, @selector(setStatLocations:), 1);
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(queue, @selector(setStatOptions:), 1);
	CHECK(!RgfxUnsupportedWasLogged([RgfxCommandQueue class], @selector(setStatEnabled:)));
	((void (*)(id, SEL, BOOL))objc_msgSend)(queue, @selector(setStatEnabled:), YES);
	CHECK(RgfxUnsupportedWasLogged([RgfxCommandQueue class], @selector(setStatEnabled:)));

	// A fragment texture and its sampler set together are the two sets.
	std::vector<Op> together, apart;
	for (int k = 0; k < 2; k++) {
		id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
		id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
		if (k == 0) {
			((void (*)(id, SEL, id, NSUInteger, id, NSUInteger))objc_msgSend)(
			    renc, @selector(setFragmentTexture:atTextureIndex:samplerState:atSamplerIndex:),
			    image, 3, nil, 5);
		} else {
			[renc setFragmentTexture:image atIndex:3];
			[renc setFragmentSamplerState:nil atIndex:5];
		}
		// Every line width is posted, as its bits.
		((void (*)(id, SEL, float))objc_msgSend)(renc, @selector(setLineWidth:), 1.0f);
		((void (*)(id, SEL, float))objc_msgSend)(renc, @selector(setLineWidth:), 3.5f);
		CHECK(!RgfxUnsupportedWasLogged([RgfxRenderCommandEncoder class], @selector(setLineWidth:)));
		((void (*)(id, SEL, id))objc_msgSend)(renc, @selector(useResidencySet:), nil);
		CHECK(!RgfxUnsupportedWasLogged([RgfxRenderCommandEncoder class],
		                                @selector(useResidencySet:)));
		[renc endEncoding];
		[cb commit];
		uint64_t seqno = 0;
		(k == 0 ? together : apart) = fx.nextOps(&seqno);
		fx.complete(cb, seqno);
	}
	for (uint16_t tag : {RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE, RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES}) {
		const Op *a = findOp(together, tag);
		const Op *b = findOp(apart, tag);
		CHECK(a != nullptr && b != nullptr && a->body == b->body);
	}
	CHECK(findOp(together, RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE)->as<RgfxOpSetTexture>().index == 3);
	const float widths[] = {1.0f, 3.5f};
	for (size_t n = 0; n < 2; n++) {
		const Op *w = findOp(together, RGFX_OP_RENDER_SET_LINE_WIDTH, n);
		CHECK(w != nullptr && w->body.size() == sizeof(RgfxOpSetLineWidth));
		RgfxOpSetLineWidth b = w->as<RgfxOpSetLineWidth>();
		uint32_t bits;
		std::memcpy(&bits, &widths[n], sizeof(bits));
		CHECK(b.line_width_bits == bits && b.reserved_04 == 0);
	}
	CHECK(findOp(together, RGFX_OP_RENDER_SET_LINE_WIDTH, 2) == nullptr);

	// The GL renderer's two encoder SPIs, as the Intel 630 answers them. A restart that is not
	// enabled posts nothing until an enabled one came before it, then the all-ones index once; an
	// enabled one posts its index, once while it stays. Every provoking vertex mode is posted.
	{
		id<MTLCommandBuffer> rcb = [fx.queue commandBuffer];
		id<MTLRenderCommandEncoder> renc = [rcb renderCommandEncoderWithDescriptor:onePass(target)];
		const SEL restartSel = @selector(setPrimitiveRestartEnabled:index:);
		const SEL provokingSel = @selector(setProvokingVertexMode:);
		CHECK([renc respondsToSelector:restartSel] && [renc respondsToSelector:provokingSel]);
		auto restart = [&](BOOL enabled, NSUInteger index) {
			((void (*)(id, SEL, BOOL, NSUInteger))objc_msgSend)(renc, restartSel, enabled, index);
		};
		restart(NO, 0);
		restart(YES, 3);
		restart(YES, 3);
		restart(NO, 7);
		restart(NO, 7);
		restart(YES, 0xffff);
		((void (*)(id, SEL, NSUInteger))objc_msgSend)(renc, provokingSel, 1);
		((void (*)(id, SEL, NSUInteger))objc_msgSend)(renc, provokingSel, 0);
		[renc endEncoding];
		[rcb commit];
		uint64_t seqno = 0;
		const std::vector<Op> ops = fx.nextOps(&seqno);
		fx.complete(rcb, seqno);
		// The second carries the all-ones index (kRgfxRestartAtAllOnes).
		const uint64_t restarts[][2] = {{3, 1}, {0xffffffffu, 0}, {0xffff, 1}};
		for (size_t n = 0; n < 3; n++) {
			const Op *r = findOp(ops, RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED, n);
			CHECK(r != nullptr && r->body.size() == sizeof(RgfxOpSetPrimitiveRestartEnabled));
			const RgfxOpSetPrimitiveRestartEnabled b = r->as<RgfxOpSetPrimitiveRestartEnabled>();
			CHECK(b.index == restarts[n][0] && b.enabled == restarts[n][1] && b.reserved_0c == 0);
		}
		CHECK(findOp(ops, RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED, 3) == nullptr);
		for (uint64_t mode = 0; mode < 2; mode++) {
			const Op *p = findOp(ops, RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE, mode);
			CHECK(p != nullptr && p->as<RgfxOpSetMode>().mode == 1 - mode);
		}
		CHECK(findOp(ops, RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE, 2) == nullptr);
	}

	// The command buffer: its dictionary, its agent-masked signal, statistics, validate.
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	auto userDictionary = [cb] {
		return ((NSMutableDictionary * (*)(id, SEL)) objc_msgSend)(cb, @selector(userDictionary));
	};
	NSMutableDictionary *dict = userDictionary();
	CHECK([dict isKindOfClass:[NSMutableDictionary class]] && userDictionary() == dict);
	dict[@"key"] = @1;
	CHECK([userDictionary()[@"key"] isEqual:@1]);
	((void (*)(id, SEL))objc_msgSend)(cb, @selector(validate));
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(cb, @selector(setStatLocations:), 1);
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(cb, @selector(setStatOptions:), 1);
	CHECK(cb.status == MTLCommandBufferStatusNotEnqueued);
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	((void (*)(id, SEL, MTLSize, MTLRegion))objc_msgSend)(
	    renc, @selector(dispatchThreadsPerTile:inRegion:), MTLSizeMake(8, 8, 1),
	    MTLRegionMake2D(0, 0, 16, 16));
	CHECK(RgfxUnsupportedWasLogged([RgfxRenderCommandEncoder class],
	                               @selector(dispatchThreadsPerTile:inRegion:)));
	[renc endEncoding];
	// The compute encoder: no loop is ever open.
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	CHECK(((BOOL (*)(id, SEL))objc_msgSend)(cenc, @selector(encodeEndWhile)) == NO);
	((void (*)(id, SEL, id, NSUInteger, MTLCompareFunction, uint32_t))objc_msgSend)(
	    cenc, @selector(encodeStartWhile:offset:comparison:referenceValue:), nil, 0,
	    MTLCompareFunctionNever, 0);
	CHECK(RgfxUnsupportedWasLogged([RgfxComputeCommandEncoder class],
	                               @selector(encodeStartWhile:offset:comparison:referenceValue:)));
	CHECK(((BOOL (*)(id, SEL))objc_msgSend)(cenc, @selector(encodeEndWhile)) == NO);
	((void (*)(id, SEL, id))objc_msgSend)(cenc, @selector(useResidencySet:), nil);
	CHECK(!RgfxUnsupportedWasLogged([RgfxComputeCommandEncoder class], @selector(useResidencySet:)));
	[cenc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	(void)fx.nextOps(&seqno);
	fx.complete(cb, seqno);
	CHECK(perfCalls == 0);
	} // @autoreleasepool
}

// --- programmable sample positions ---------------------------------------------------

} // namespace

// A device that answers only which texture sample counts it makes: 1, 2 and 4, as the M3 Max's.
@interface RgfxSampleCountDevice : NSObject
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount;
@end
@implementation RgfxSampleCountDevice
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount
{
	return sampleCount == 1 || sampleCount == 2 || sampleCount == 4;
}
@end

// A device that answers an Apple family (Apple7, as every Apple-silicon Mac's GPU), so the
// objects made of it take an Apple GPU's rules (rgfxAppleGPU).
@interface RgfxAppleRulesTestDevice : NSObject
- (BOOL)supportsFamily:(MTLGPUFamily)family;
@end
@implementation RgfxAppleRulesTestDevice
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
	return family >= MTLGPUFamilyApple1 && family <= MTLGPUFamilyApple9;
}
@end

namespace {

// The sample positions record after the pass's colour records in a BEGIN_RENDER body; its count
// is 0 where the pass flag is clear.
RgfxRenderPassSamplePositions passPositions(const Op &begin)
{
	RgfxRenderPassSamplePositions p = {};
	const RgfxRenderPassDesc d = begin.as<RgfxRenderPassDesc>();
	const size_t at = RGFX_RENDER_PASS_COLOR_OFFSET +
	                  static_cast<size_t>(d.color_count) * sizeof(RgfxRenderPassColorAttachment);
	if ((d.flags & RGFX_PASS_FLAG_SAMPLE_POSITIONS) == 0) {
		CHECK(begin.body.size() == at);
		return p;
	}
	CHECK(begin.body.size() == at + sizeof(p));
	if (begin.body.size() >= at + sizeof(p))
		std::memcpy(&p, begin.body.data() + at, sizeof(p));
	return p;
}

bool positionIs(const RgfxRenderPassSamplePositions &p, uint32_t i, float x, float y)
{
	float gx, gy;
	std::memcpy(&gx, &p.position_bits[i][0], sizeof(gx));
	std::memcpy(&gy, &p.position_bits[i][1], sizeof(gy));
	return gx == x && gy == y;
}

// A pass in OpenGL's mode, as the system's OpenGL renderer makes them, says so in its flags, and a
// restart that is not enabled is off there: index 0, whatever index it has, posted once while it
// stays. A pass that is not says nothing (what a restart is there, the encoder's test above has).
void test_restart_in_opengl_pass()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO],
	    0x42);
	for (const BOOL openGL : {NO, YES}) {
		MTLRenderPassDescriptor *pass = onePass(target);
		((void (*)(id, SEL, BOOL))objc_msgSend)(pass, NSSelectorFromString(@"setOpenGLModeEnabled:"), openGL);
		id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
		id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:pass];
		const struct {
			BOOL enabled;
			NSUInteger index;
		} calls[] = {{NO, 5}, {NO, 0}, {YES, 3}, {YES, 3}, {NO, 0xffff}};
		for (const auto &call : calls)
			((void (*)(id, SEL, BOOL, NSUInteger))objc_msgSend)(
			    renc, @selector(setPrimitiveRestartEnabled:index:), call.enabled, call.index);
		[renc endEncoding];
		[cb commit];
		uint64_t seqno = 0;
		const std::vector<Op> ops = fx.nextOps(&seqno);
		fx.complete(cb, seqno);
		const Op *begin = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER);
		CHECK(begin != nullptr);
		CHECK(((begin->as<RgfxRenderPassDesc>().flags & RGFX_PASS_FLAG_OPENGL_MODE) != 0) == openGL);
		using Restarts = std::vector<std::pair<uint64_t, uint32_t>>;
		const Restarts want = openGL ? Restarts{{0, 0}, {3, 1}, {0, 0}} : Restarts{{3, 1}, {0xffffffffu, 0}};
		Restarts got;
		while (const Op *r = findOp(ops, RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED, got.size())) {
			const RgfxOpSetPrimitiveRestartEnabled b = r->as<RgfxOpSetPrimitiveRestartEnabled>();
			got.push_back({b.index, b.enabled});
		}
		CHECK(got == want);
	}
	} // @autoreleasepool
}

// A pass's sample positions travel after its colour records, in render and parallel passes; a
// pass without them carries none, and a count the device makes no texture of answers no encoder
// and sends nothing, as Metal's validation stops it. A store action's options send nothing.
void test_sample_positions()
{
	RgfxSampleCountDevice *device = [RgfxSampleCountDevice new];
	QueueFixture fx((id<MTLDevice>)device);
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO];
	td.textureType = MTLTextureType2DMultisample;
	td.sampleCount = 4;
	RgfxTexture *target = shapeTexture(td, 0x42);
	const MTLSamplePosition four[4] = {
	    MTLSamplePositionMake(0.125f, 0.375f), MTLSamplePositionMake(0.625f, 0.125f),
	    MTLSamplePositionMake(0.375f, 0.875f), MTLSamplePositionMake(0.875f, 0.625f)};
	const MTLSamplePosition two[2] = {MTLSamplePositionMake(0.25f, 0.25f),
	                                  MTLSamplePositionMake(0.75f, 0.75f)};
	MTLSamplePosition eight[8];
	for (int i = 0; i < 8; i++)
		eight[i] = MTLSamplePositionMake((i + 0.5f) / 8.0f, (7 - i + 0.5f) / 8.0f);

	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	MTLRenderPassDescriptor *rp = onePass(target);
	[rp setSamplePositions:four count:4];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rp];
	CHECK(renc != nil);
	[renc setDepthStoreActionOptions:MTLStoreActionOptionCustomSamplePositions];
	[renc endEncoding];
	[rp setSamplePositions:two count:2];
	id<MTLParallelRenderCommandEncoder> par = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	CHECK(par != nil);
	[par setDepthStoreActionOptions:MTLStoreActionOptionNone];
	[par endEncoding];
	id<MTLRenderCommandEncoder> plain = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	[plain endEncoding];
	[rp setSamplePositions:eight count:8];
	CHECK([cb renderCommandEncoderWithDescriptor:rp] == nil);
	CHECK([cb parallelRenderCommandEncoderWithDescriptor:rp] == nil);
	[cb commit];

	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	const Op *b0 = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 0);
	const Op *b1 = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 1);
	const Op *b2 = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 2);
	CHECK(b0 != nullptr && b1 != nullptr && b2 != nullptr);
	CHECK(findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 3) == nullptr); // the 8-sample passes
	if (b0 != nullptr && b1 != nullptr && b2 != nullptr) {
		const RgfxRenderPassSamplePositions p0 = passPositions(*b0);
		CHECK(p0.count == 4);
		CHECK(positionIs(p0, 0, 0.125f, 0.375f) && positionIs(p0, 1, 0.625f, 0.125f));
		CHECK(positionIs(p0, 2, 0.375f, 0.875f) && positionIs(p0, 3, 0.875f, 0.625f));
		CHECK(p0.position_bits[4][0] == 0 && p0.position_bits[15][1] == 0);
		const RgfxRenderPassSamplePositions p1 = passPositions(*b1);
		CHECK(p1.count == 2);
		CHECK(positionIs(p1, 0, 0.25f, 0.25f) && positionIs(p1, 1, 0.75f, 0.75f));
		CHECK(passPositions(*b2).count == 0);
	}
	CHECK(findOp(ops, RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS, 0) == nullptr);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A pass's rasterization rate map travels after its colour records and its visibility result
// buffer, in render and parallel passes, and the command buffer keeps it; a pass with none
// carries none.
void test_rasterization_rate_map_pass()
{
	QueueFixture fx;
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	RgfxBuffer *results = [[RgfxBuffer alloc] initWithObjId:0x50
	                                             gpuAddress:0
	                                                 length:16
	                                                options:0
	                                                 device:nil
	                                             serializer:nullptr];
	RgfxRasterizationRateMap *map = [[RgfxRasterizationRateMap alloc] initWithObjId:0x60
	                                                                         device:nil
	                                                                     serializer:nullptr];
	__weak RgfxRasterizationRateMap *weakMap = map;
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	MTLRenderPassDescriptor *rp = onePass(target);
	rp.visibilityResultBuffer = results;
	rp.rasterizationRateMap = map;
	[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	rp.visibilityResultBuffer = nil;
	[[cb parallelRenderCommandEncoderWithDescriptor:rp] endEncoding];
	[[cb renderCommandEncoderWithDescriptor:onePass(target)] endEncoding];
	rp = nil;
	map = nil;
	// The command buffer keeps the map it names until it completes.
	CHECK(weakMap != nil);
	[cb commit];

	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	const size_t at = RGFX_RENDER_PASS_COLOR_OFFSET + sizeof(RgfxRenderPassColorAttachment);
	const Op *both = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 0);
	CHECK(both != nullptr);
	if (both != nullptr) {
		CHECK(both->as<RgfxRenderPassDesc>().flags ==
		      (RGFX_PASS_FLAG_VISIBILITY_RESULT | RGFX_PASS_FLAG_RATE_MAP));
		const size_t mapAt = at + sizeof(RgfxRenderPassVisibility);
		CHECK(both->body.size() == mapAt + sizeof(RgfxRenderPassRateMap));
		if (both->body.size() == mapAt + sizeof(RgfxRenderPassRateMap)) {
			RgfxRenderPassRateMap m = {};
			std::memcpy(&m, both->body.data() + mapAt, sizeof(m));
			CHECK(m.map_obj_id == 0x60);
		}
	}
	const Op *parallel = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 1);
	CHECK(parallel != nullptr);
	if (parallel != nullptr) {
		CHECK(parallel->as<RgfxRenderPassDesc>().flags == RGFX_PASS_FLAG_RATE_MAP);
		CHECK(parallel->body.size() == at + sizeof(RgfxRenderPassRateMap));
		if (parallel->body.size() == at + sizeof(RgfxRenderPassRateMap)) {
			RgfxRenderPassRateMap m = {};
			std::memcpy(&m, parallel->body.data() + at, sizeof(m));
			CHECK(m.map_obj_id == 0x60);
		}
	}
	const Op *plain = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 2);
	CHECK(plain != nullptr && plain->body.size() == at && plain->as<RgfxRenderPassDesc>().flags == 0);
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A pass's visibility result buffer and its type travel after its colour records, in render
// and parallel passes, and the modes after it; a pass whose buffer is not ours, or that has none,
// carries none.
void test_visibility_result_buffer()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	RgfxBuffer *results = [[RgfxBuffer alloc] initWithObjId:0x50
	                                             gpuAddress:0
	                                                 length:16
	                                                options:0
	                                                 device:nil
	                                             serializer:nullptr];
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	MTLRenderPassDescriptor *rp = onePass(target);
	rp.visibilityResultBuffer = results;
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rp];
	[renc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
	[renc setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8];
	[renc endEncoding];
	const bool typed =
	    [MTLRenderPassDescriptor instancesRespondToSelector:@selector(setVisibilityResultType:)];
	if (typed)
		rp.visibilityResultType = MTLVisibilityResultTypeAccumulate;
	id<MTLParallelRenderCommandEncoder> par = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	[par endEncoding];
	[[cb renderCommandEncoderWithDescriptor:onePass(target)] endEncoding];
	[cb commit];

	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	const size_t at = RGFX_RENDER_PASS_COLOR_OFFSET + sizeof(RgfxRenderPassColorAttachment);
	const uint32_t types[2] = {0, typed ? 1u : 0u};
	for (uint32_t i = 0; i < 2; i++) {
		const Op *b = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, i);
		CHECK(b != nullptr);
		if (b == nullptr)
			continue;
		CHECK(b->as<RgfxRenderPassDesc>().flags == RGFX_PASS_FLAG_VISIBILITY_RESULT);
		CHECK(b->body.size() == at + sizeof(RgfxRenderPassVisibility));
		if (b->body.size() < at + sizeof(RgfxRenderPassVisibility))
			continue;
		RgfxRenderPassVisibility v = {};
		std::memcpy(&v, b->body.data() + at, sizeof(v));
		CHECK(v.buffer_obj_id == 0x50 && v.result_type == types[i] && v.reserved_0c == 0);
	}
	const Op *plain = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 2);
	CHECK(plain != nullptr && plain->body.size() == at);
	const Op *m0 = findOp(ops, RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE, 0);
	const Op *m1 = findOp(ops, RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE, 1);
	CHECK(m0 != nullptr && m1 != nullptr);
	if (m0 != nullptr && m1 != nullptr) {
		CHECK(m0->as<RgfxOpSetVisibilityResultMode>().mode == MTLVisibilityResultModeCounting);
		CHECK(m0->as<RgfxOpSetVisibilityResultMode>().offset == 0);
		CHECK(m1->as<RgfxOpSetVisibilityResultMode>().mode == MTLVisibilityResultModeBoolean);
		CHECK(m1->as<RgfxOpSetVisibilityResultMode>().offset == 8);
	}
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// A pass that supports colour attachment mapping (macOS 26) travels as the same pass without it,
// in render and parallel passes: each output lands in the attachment of its index, as on the M3
// Max (fillRenderPass), and nothing is logged.
void test_color_attachment_mapping_pass()
{
	if (![MTLRenderPassDescriptor instancesRespondToSelector:@selector(
	                                  setSupportColorAttachmentMapping:)])
		return;
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	MTLRenderPassDescriptor *mapped = onePass(target);
	mapped.supportColorAttachmentMapping = YES;
	[[cb renderCommandEncoderWithDescriptor:mapped] endEncoding];
	[[cb parallelRenderCommandEncoderWithDescriptor:mapped] endEncoding];
	[[cb renderCommandEncoderWithDescriptor:onePass(target)] endEncoding];
	[cb commit];

	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	const Op *plain = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, 2);
	CHECK(plain != nullptr);
	for (uint32_t i = 0; i < 2 && plain != nullptr; i++) {
		const Op *b = findOp(ops, RGFX_OP_ENCODER_BEGIN_RENDER, i);
		CHECK(b != nullptr && b->body == plain->body);
	}
	CHECK(!RgfxUnsupportedWasLogged([RgfxCmdBuffer class],
	                                @selector(renderCommandEncoderWithDescriptor:)));
	CHECK(!RgfxUnsupportedWasLogged([RgfxCmdBuffer class],
	                                @selector(parallelRenderCommandEncoderWithDescriptor:)));
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// The members of features the device answers NO for do nothing on the wire: a nil or default
// argument is exact and not logged; any other use is logged once.
void test_encoders_unsupported()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	Class r = [RgfxRenderCommandEncoder class];
	[renc setVertexAccelerationStructure:nil atBufferIndex:0];
	[renc setFragmentVisibleFunctionTable:nil atBufferIndex:0];
	[renc setObjectBuffer:nil offset:0 atIndex:0];
	[renc setDepthTestMinBound:0.0f maxBound:1.0f];
	[renc setColorAttachmentMap:nil];
	CHECK(!RgfxUnsupportedWasLogged(r, @selector(setVertexAccelerationStructure:atBufferIndex:)));
	CHECK(!RgfxUnsupportedWasLogged(r, @selector(setFragmentVisibleFunctionTable:atBufferIndex:)));
	CHECK(!RgfxUnsupportedWasLogged(r, @selector(setObjectBuffer:offset:atIndex:)));
	CHECK(!RgfxUnsupportedWasLogged(r, @selector(setDepthTestMinBound:maxBound:)));
	CHECK(!RgfxUnsupportedWasLogged(r, @selector(setColorAttachmentMap:)));
	[renc setDepthTestMinBound:0.25f maxBound:0.5f];
	[renc drawMeshThreads:MTLSizeMake(1, 1, 1)
	    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
	      threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
	[renc setMeshBytes:&r length:sizeof(r) atIndex:0];
	CHECK(RgfxUnsupportedWasLogged(r, @selector(setDepthTestMinBound:maxBound:)));
	CHECK(RgfxUnsupportedWasLogged(
	    r, @selector(drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:)));
	CHECK(RgfxUnsupportedWasLogged(r, @selector(setMeshBytes:length:atIndex:)));
	[renc endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	[cenc setAccelerationStructure:nil atBufferIndex:1];
	id<MTLVisibleFunctionTable> noTables[1] = {nil};
	[cenc setVisibleFunctionTables:noTables withBufferRange:NSMakeRange(0, 0)];
	CHECK(!RgfxUnsupportedWasLogged([RgfxComputeCommandEncoder class],
	                                @selector(setAccelerationStructure:atBufferIndex:)));
	[cenc endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	// Only the framing reached the wire.
	for (const Op &op : ops) {
		CHECK(op.tag == RGFX_OP_ENCODER_BEGIN_RENDER || op.tag == RGFX_OP_ENCODER_BEGIN_COMPUTE ||
		      op.tag == RGFX_OP_ENCODER_END);
	}
	fx.complete(cb, seqno);
	} // @autoreleasepool
}

// --- queue barriers -----------------------------------------------------------------

// Whether `tag` is a fence op of any encoder's.
bool isFenceOp(uint16_t tag)
{
	return tag == RGFX_OP_RENDER_UPDATE_FENCE || tag == RGFX_OP_RENDER_WAIT_FOR_FENCE ||
	       tag == RGFX_OP_COMPUTE_UPDATE_FENCE || tag == RGFX_OP_COMPUTE_WAIT_FOR_FENCE ||
	       tag == RGFX_OP_BLIT_UPDATE_FENCE || tag == RGFX_OP_BLIT_WAIT_FOR_FENCE;
}

// A QUEUE_BARRIER of `ops`: the encoder it stands in (its begins counted from 0), its place in
// `ops`, and its stages.
struct QueueBarrierAt {
	int encoder;
	size_t at;
	uint64_t after, before;
};

// The QUEUE_BARRIERs of `ops`, in order; encoder -1 for one outside every encoder.
std::vector<QueueBarrierAt> queueBarriers(const std::vector<Op> &ops)
{
	std::vector<QueueBarrierAt> out;
	int begins = -1;
	bool in = false;
	for (size_t i = 0; i < ops.size(); i++) {
		const uint16_t tag = ops[i].tag;
		if (tag == RGFX_OP_ENCODER_BEGIN_RENDER || tag == RGFX_OP_ENCODER_BEGIN_COMPUTE ||
		    tag == RGFX_OP_ENCODER_BEGIN_BLIT) {
			begins++;
			in = true;
		} else if (tag == RGFX_OP_ENCODER_END) {
			in = false;
		} else if (tag == RGFX_OP_QUEUE_BARRIER) {
			const auto b = ops[i].as<RgfxOpQueueBarrier>();
			out.push_back({in ? begins : -1, i, b.after_stages, b.before_stages});
		}
	}
	return out;
}

// A queue makes no fence of its own, and 16 encoders over two command buffers, render, compute,
// blit and a parallel pass with a sub-encoder, write no fence op. Each
// barrierAfterQueueStages:beforeStages: is one QUEUE_BARRIER with its stages as passed, at every
// call, a second in one encoder too, in the encoder it was called on. A parallel pass's own stands
// after its begin and before its sub-encoders' commands, whenever it was called, and a
// sub-encoder's among its own commands, in its place.
void test_queue_barrier_ops()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	RgfxTexture *target = shapeTexture(
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:8
	                                                      height:8
	                                                   mipmapped:NO],
	    0x42);
	// Encoders 0..7: render, compute and blit, each with a barrier, then five blits.
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:onePass(target)];
	[renc barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageVertex];
	[renc endEncoding];
	id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
	[cenc barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch];
	[cenc endEncoding];
	id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
	[benc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit];
	[benc barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageBlit];
	[benc endEncoding];
	for (int i = 3; i < 8; i++)
		[[cb blitCommandEncoder] endEncoding];
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	int fenceOps = 0;
	for (const Op &op : ops)
		fenceOps += isFenceOp(op.tag) ? 1 : 0;
	CHECK(fenceOps == 0);
	auto barriers = queueBarriers(ops);
	CHECK(barriers.size() == 4);
	if (barriers.size() == 4) {
		CHECK(barriers[0].encoder == 0 && barriers[0].after == MTLStageFragment &&
		      barriers[0].before == MTLStageVertex);
		CHECK(barriers[1].encoder == 1 && barriers[1].after == MTLStageDispatch &&
		      barriers[1].before == MTLStageDispatch);
		CHECK(barriers[2].encoder == 2 && barriers[2].after == MTLStageAll &&
		      barriers[2].before == MTLStageBlit);
		CHECK(barriers[3].encoder == 2 && barriers[3].after == MTLStageBlit &&
		      barriers[3].before == MTLStageBlit);
	}
	fx.complete(cb, seqno);

	// Encoders 8..15: a render pass, a parallel pass whose sub-encoder calls its barrier before
	// the pass calls its own, and six blits.
	id<MTLCommandBuffer> cb2 = [fx.queue commandBuffer];
	[[cb2 renderCommandEncoderWithDescriptor:onePass(target)] endEncoding];
	id<MTLParallelRenderCommandEncoder> par =
	    [cb2 parallelRenderCommandEncoderWithDescriptor:onePass(target)];
	id<MTLRenderCommandEncoder> sub = [par renderCommandEncoder];
	[sub setCullMode:MTLCullModeBack];
	[sub barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageVertex];
	[par barrierAfterQueueStages:MTLStageVertex beforeStages:MTLStageFragment];
	[sub endEncoding];
	[par endEncoding];
	for (int i = 10; i < 16; i++)
		[[cb2 blitCommandEncoder] endEncoding];
	[cb2 commit];
	ops = fx.nextOps(&seqno);
	for (const Op &op : ops)
		fenceOps += isFenceOp(op.tag) ? 1 : 0;
	CHECK(fenceOps == 0);
	int begins = 0;
	for (const Op &op : ops)
		begins += op.tag == RGFX_OP_ENCODER_BEGIN_RENDER || op.tag == RGFX_OP_ENCODER_BEGIN_BLIT;
	CHECK(begins == 8);
	barriers = queueBarriers(ops);
	CHECK(barriers.size() == 2);
	const Op *cull = findOp(ops, RGFX_OP_RENDER_SET_CULL_MODE);
	CHECK(cull != nullptr);
	if (barriers.size() == 2 && cull != nullptr) {
		const size_t cullAt = static_cast<size_t>(cull - ops.data());
		// The pass's own, first, then the sub-encoder's, after its cull mode: both in encoder 1.
		CHECK(barriers[0].encoder == 1 && barriers[0].after == MTLStageVertex &&
		      barriers[0].before == MTLStageFragment);
		CHECK(barriers[1].encoder == 1 && barriers[1].after == MTLStageFragment &&
		      barriers[1].before == MTLStageVertex);
		CHECK(barriers[0].at < cullAt && cullAt < barriers[1].at);
	}
	fx.complete(cb2, seqno);
	} // @autoreleasepool
}


// --- the command buffer and the queue ---------------------------------------------

// The encoders of features the device does not support are nil, logged; no residency sets
// change nothing; a capture boundary marks nothing.
void test_command_buffer_and_queue_members()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go (a command buffer, the queue it holds)
	// posts its destroy through fx.
	@autoreleasepool {
	id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
	CHECK([cb accelerationStructureCommandEncoder] == nil);
	CHECK([cb accelerationStructureCommandEncoderWithDescriptor:
	              [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor]] ==
	      nil);
	CHECK([cb resourceStateCommandEncoder] == nil);
	CHECK([cb resourceStateCommandEncoderWithDescriptor:
	              [MTLResourceStatePassDescriptor resourceStatePassDescriptor]] == nil);
	CHECK(RgfxUnsupportedWasLogged([RgfxCmdBuffer class],
	                               @selector(accelerationStructureCommandEncoder)));
	CHECK(RgfxUnsupportedWasLogged([RgfxCmdBuffer class], @selector(resourceStateCommandEncoder)));
	id<MTLResidencySet> noSets[1] = {nil};
	[cb useResidencySets:noSets count:0];
	CHECK(!RgfxUnsupportedWasLogged([RgfxCmdBuffer class], @selector(useResidencySets:count:)));
	[fx.queue addResidencySets:noSets count:0];
	[fx.queue removeResidencySets:noSets count:0];
	CHECK(!RgfxUnsupportedWasLogged([RgfxCommandQueue class], @selector(addResidencySets:count:)));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	[fx.queue insertDebugCaptureBoundary];
#pragma clang diagnostic pop
	// None of it reached a ring.
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(!fx.control.next(&h, &bytes));
	[cb commit];
	uint64_t seqno = 0;
	std::vector<Op> ops = fx.nextOps(&seqno);
	CHECK(ops.empty());
	fx.complete(cb, seqno);
	} // @autoreleasepool
}


// --- textures ---------------------------------------------------------------------

// The descriptor's members the wire does not carry answer as made; a texture that is not a
// view, sparse, shared or remote answers as Metal's such texture does; views, remote views and
// shared handles are nil, logged.
void test_texture_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);

	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:32
	                                                      height:32
	                                                   mipmapped:NO];
	d.allowGPUOptimizedContents = NO;
	d.compressionType = MTLTextureCompressionTypeLossy;
	RgfxTexture *t = [RgfxTexture textureWithDescriptor:d
	                                               heap:RGFX_OBJ_NONE
	                                         heapOffset:0
	                                             device:nil
	                                         serializer:&ser];
	CHECK(t != nil);
	CHECK(t.allowGPUOptimizedContents == NO);
	CHECK(t.compressionType == MTLTextureCompressionTypeLossy);

	// Metal's defaults where no descriptor was taken.
	RgfxTexture *plain = shapeTexture(d, 0x70);
	CHECK(plain.allowGPUOptimizedContents == YES);
	CHECK(plain.compressionType == MTLTextureCompressionTypeLossless);

	CHECK(t.iosurfacePlane == 0);
	CHECK(t.isShareable == NO);
	CHECK(t.sparseTextureTier == MTLTextureSparseTierNone);
	CHECK(t.isSparse == NO && t.firstMipmapInTail == 0 && t.tailSizeInBytes == 0);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	CHECK(t.rootResource == nil); // no parent, no buffer
	CHECK(t.remoteStorageTexture == nil);
	CHECK([t newRemoteTextureViewForDevice:(id<MTLDevice>)t] == nil);
#pragma clang diagnostic pop

	// Not a shared texture: no handle (newSharedTextureWithDescriptor: makes the shared ones).
	CHECK([t newSharedTextureHandle] == nil);
	} // @autoreleasepool
}

// A stand-in for the kext's two shared texture calls (RgfxTextureShareLink): what each was asked,
// and what each answers.
struct ShareStandIn {
	int exports = 0;
	uint64_t exportedTexture = 0;
	uint32_t exportedSurface = 0;
	uint32_t exportStatus = RGFX_STATUS_OK;
	int imports = 0;
	uint64_t importedTexture = 0;
	uint64_t importedResource = 0;
	uint32_t importedSurface = 0;
	uint32_t importStatus = RGFX_STATUS_OK;
	RgfxTextureDescriptor importDesc = {};

	static uint32_t exportTexture(void *context, uint64_t texture, uint32_t surfaceId)
	{
		ShareStandIn *s = static_cast<ShareStandIn *>(context);
		s->exports++;
		s->exportedTexture = texture;
		s->exportedSurface = surfaceId;
		return s->exportStatus;
	}
	static uint32_t importTexture(void *context, uint64_t texture, uint64_t resourceId,
	                              uint32_t surfaceId, RgfxTextureDescriptor *desc)
	{
		ShareStandIn *s = static_cast<ShareStandIn *>(context);
		s->imports++;
		s->importedTexture = texture;
		s->importedResource = resourceId;
		s->importedSurface = surfaceId;
		if (s->importStatus == RGFX_STATUS_OK)
			*desc = s->importDesc;
		return s->importStatus;
	}
	RgfxTextureShareLink link() { return {&exportTexture, &importTexture, this}; }
};

// Whether a message of the four shared texture types is on `control`'s ring, read to its end.
bool sharedTextureMessageOn(TestRing &control)
{
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	bool seen = false;
	while (control.next(&h, &bytes)) {
		seen = seen || h.type == RGFX_CMD_SHARED_TEXTURE_CREATE ||
		       h.type == RGFX_CMD_SHARED_TEXTURE_NAME || h.type == RGFX_CMD_SHARED_TEXTURE_IMPORT ||
		       h.type == RGFX_CMD_SHARED_TEXTURE_UNNAME;
	}
	return seen;
}

MTLTextureDescriptor *sharedDescriptor(MTLStorageMode storage)
{
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:256
	                                                      height:128
	                                                   mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	d.storageMode = storage;
	return d;
}

// A shared texture (newSharedTextureWithDescriptor:) is a Private texture the device makes by
// RGFX_CMD_SHARED_TEXTURE_CREATE, shareable; nil for another storage mode, as Metal's devices
// answer (oracle_shtex refuse). Its handles, each a new one of Metal's own class labelled as the
// texture, carry one token, named to the kext at the first; a refused name gives no handle and is
// asked again at the next. The texture opened from a handle takes the kext's descriptor and the
// handle's label, is shareable, and hands out the same token without naming it again; the bundle
// posts nothing for the opening, which the kext does. A view is not shareable, as Metal's.
void test_shared_textures()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	ShareStandIn kext;
	const RgfxTextureShareLink link = kext.link();
	// This Mac's own device: a handle's token names its registryID, as Metal's handle asks.
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	const bool handles =
	    [MTLSharedTextureHandle instancesRespondToSelector:@selector(initWithIOSurface:label:)] &&
	    [MTLSharedTextureHandle instancesRespondToSelector:@selector(ioSurface)];
	CHECK(handles); // this Mac's Metal makes them

	@autoreleasepool {
	for (MTLStorageMode storage :
	     {MTLStorageModeShared, MTLStorageModeManaged, MTLStorageModeMemoryless})
		CHECK([RgfxTexture sharedTextureWithDescriptor:sharedDescriptor(storage)
		                                        device:nil
		                                    serializer:&ser
		                                         share:&link] == nil);
	CHECK(!sharedTextureMessageOn(control));

	MTLTextureDescriptor *td = sharedDescriptor(MTLStorageModePrivate);
	RgfxTexture *t = [RgfxTexture sharedTextureWithDescriptor:td
	                                                   device:metal
	                                               serializer:&ser
	                                                    share:&link];
	CHECK(t != nil);
	const RgfxSharedTextureCreate create =
	    expectMessage<RgfxSharedTextureCreate>(control, RGFX_CMD_SHARED_TEXTURE_CREATE);
	CHECK(create.obj_id == t.rgfxObjId && create.resource_id != 0);
	CHECK(create.desc.pixel_format == MTLPixelFormatBGRA8Unorm && create.desc.width == 256 &&
	      create.desc.height == 128 &&
	      create.desc.usage == (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget));
	CHECK(t.isShareable == YES && t.storageMode == MTLStorageModePrivate);
	CHECK(kext.exports == 0); // named at its first handle

	t.label = @"shtex-label";
	MTLSharedTextureHandle *h1 = [t newSharedTextureHandle];
	MTLSharedTextureHandle *h2 = [t newSharedTextureHandle];
	CHECK(h1 != nil && h2 != nil && h1 != h2);
	CHECK([h1.label isEqualToString:@"shtex-label"] && h1.device.registryID == metal.registryID);
	CHECK(kext.exports == 1 && kext.exportedTexture == t.rgfxObjId);
	IOSurfaceRef token = [h1 ioSurface];
	CHECK(token != nullptr && [h2 ioSurface] == token &&
	      IOSurfaceGetID(token) == kext.exportedSurface);
	CHECK(IOSurfaceGetAllocSize(token) <= 16384); // a page (16 KiB on arm64), holding no texels

	// Opened from a handle: the kext's descriptor, the handle's label.
	kext.importDesc = create.desc;
	RgfxTexture *o = [RgfxTexture textureFromSharedHandle:h1
	                                               device:metal
	                                           serializer:&ser
	                                                share:&link];
	CHECK(o != nil && kext.imports == 1);
	CHECK(kext.importedTexture == o.rgfxObjId && kext.importedTexture != t.rgfxObjId);
	CHECK(kext.importedSurface == kext.exportedSurface && kext.importedResource != 0 &&
	      kext.importedResource != create.resource_id);
	CHECK(o.width == 256 && o.height == 128 && o.pixelFormat == MTLPixelFormatBGRA8Unorm &&
	      o.textureType == MTLTextureType2D &&
	      o.usage == (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget));
	CHECK(o.isShareable == YES && [o.label isEqualToString:@"shtex-label"]);
	MTLSharedTextureHandle *oh = [o newSharedTextureHandle];
	CHECK(oh != nil && [oh ioSurface] == token && kext.exports == 1);
	CHECK(!sharedTextureMessageOn(control)); // the kext posts the name and the import

	// The kext opens nothing: nil, and the resource id goes back.
	kext.importStatus = kRgfxShareNoStatus;
	CHECK([RgfxTexture textureFromSharedHandle:h2 device:nil serializer:&ser share:&link] == nil);
	CHECK(kext.imports == 2);
	kext.importStatus = RGFX_STATUS_NOT_FOUND;
	CHECK([RgfxTexture textureFromSharedHandle:h2 device:nil serializer:&ser share:&link] == nil);
	CHECK([RgfxTexture textureFromSharedHandle:nil device:nil serializer:&ser share:&link] == nil);
	CHECK(kext.imports == 3);

	// A refused name: no handle, asked again at the next.
	MTLTextureDescriptor *ud = sharedDescriptor(MTLStorageModePrivate);
	RgfxTexture *u = [RgfxTexture sharedTextureWithDescriptor:ud
	                                                   device:metal
	                                               serializer:&ser
	                                                    share:&link];
	(void)expectMessage<RgfxSharedTextureCreate>(control, RGFX_CMD_SHARED_TEXTURE_CREATE);
	kext.exportStatus = kRgfxShareNoStatus;
	CHECK([u newSharedTextureHandle] == nil && kext.exports == 2);
	kext.exportStatus = RGFX_STATUS_OK;
	MTLSharedTextureHandle *uh = [u newSharedTextureHandle];
	CHECK(uh != nil && kext.exports == 3 && kext.exportedTexture == u.rgfxObjId &&
	      IOSurfaceGetID([uh ioSurface]) == kext.exportedSurface &&
	      kext.exportedSurface != IOSurfaceGetID(token));

	// A texture whose device answers no registryID has no token, so no handle.
	MTLTextureDescriptor *nd = sharedDescriptor(MTLStorageModePrivate);
	RgfxTexture *n = [RgfxTexture sharedTextureWithDescriptor:nd
	                                                   device:nil
	                                               serializer:&ser
	                                                    share:&link];
	(void)expectMessage<RgfxSharedTextureCreate>(control, RGFX_CMD_SHARED_TEXTURE_CREATE);
	CHECK(n != nil && [n newSharedTextureHandle] == nil && kext.exports == 3);

	// A view of a shared texture, or of an opened one, is not shareable and has no handle, as
	// Metal's (oracle_shtex views).
	id<MTLTexture> view = [t newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
	id<MTLTexture> openedView = [o newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
	CHECK(view != nil && view.isShareable == NO && [view newSharedTextureHandle] == nil);
	CHECK(openedView != nil && openedView.isShareable == NO &&
	      [openedView newSharedTextureHandle] == nil);
	CHECK(kext.exports == 3);
	} // @autoreleasepool
}

// A new guest set on a host before shared textures: the device's FEATURES_EXT reads 0, so the
// kext's word offers no shared textures (RgfxSharedTextureNames.hpp, rgfxShtexKextWord), the
// device takes no calls (rgfxOfferedTextureShare), and newSharedTextureWithDescriptor:,
// newSharedTextureHandle and newSharedTextureWithHandle: answer nil, with none of the four
// shared texture messages on the wire and neither call made. Where FEATURES_EXT offers them, the
// device takes the calls.
void test_shared_textures_on_a_host_without_them()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	ShareStandIn kext;
	const RgfxTextureShareLink link = kext.link();
	const uint64_t kextWord = kRgfxKextFeaturePagesBlock | kRgfxKextFeatureSharedEventTokens;

	const uint64_t offered = rgfxShtexKextWord(kextWord, RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES);
	CHECK(rgfxOfferedTextureShare(offered, &link) == &link);
	const RgfxTextureShareLink *share =
	    rgfxOfferedTextureShare(rgfxShtexKextWord(kextWord, 0), &link);
	CHECK(share == nullptr);

	@autoreleasepool {
	CHECK([RgfxTexture sharedTextureWithDescriptor:sharedDescriptor(MTLStorageModePrivate)
	                                        device:nil
	                                    serializer:&ser
	                                         share:share] == nil);
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceAllocSize : @4096,
		@"kMetalRegistryID" : @(metal.registryID),
	});
	CHECK(surface != nullptr);
	MTLSharedTextureHandle *handle =
	    [[MTLSharedTextureHandle alloc] initWithIOSurface:surface label:@"from another process"];
	CHECK(handle != nil);
	CHECK([RgfxTexture textureFromSharedHandle:handle device:nil serializer:&ser share:share] ==
	      nil);
	RgfxTexture *plain = [RgfxTexture textureWithDescriptor:sharedDescriptor(MTLStorageModePrivate)
	                                                   heap:RGFX_OBJ_NONE
	                                             heapOffset:0
	                                                 device:nil
	                                             serializer:&ser];
	CHECK(plain != nil && plain.isShareable == NO && [plain newSharedTextureHandle] == nil);
	CHECK(kext.exports == 0 && kext.imports == 0);
	CHECK(!sharedTextureMessageOn(control));
	if (surface != nullptr)
		CFRelease(surface);
	} // @autoreleasepool
}


// --- buffers and heaps ------------------------------------------------------------

// A buffer that is not sparse or remote answers as Metal's; debug markers change nothing on
// the wire; a remote view or a tensor over it is nil (with an NSError where the member has an
// error out), logged.
void test_buffer_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	RgfxBuffer *b = [RgfxBuffer bufferWithLength:256
	                                     options:MTLResourceStorageModeShared
	                                      device:nil
	                                  serializer:&ser];
	(void)expectMessage<RgfxBufferCreate>(control, RGFX_CMD_BUFFER_CREATE);
	CHECK(b.sparseBufferTier == MTLBufferSparseTierNone);
	[b addDebugMarker:@"marker" range:NSMakeRange(0, 16)];
	[b removeAllDebugMarkers];
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(!control.next(&h, &bytes));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	CHECK(b.remoteStorageBuffer == nil);
	CHECK([b newRemoteBufferViewForDevice:(id<MTLDevice>)b] == nil);
#pragma clang diagnostic pop
	NSError *error = nil;
	MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
	CHECK([b newTensorWithDescriptor:td offset:0 error:&error] == nil);
	CHECK(error != nil && [error.domain isEqualToString:RgfxMetalErrorDomain] &&
	      error.code == RgfxMetalErrorUnsupported);
	CHECK([b newTensorWithDescriptor:td offset:0 error:nullptr] == nil); // no error out: fine
	CHECK(RgfxUnsupportedWasLogged([RgfxBuffer class], @selector(newTensorWithDescriptor:offset:error:)));

	// A texture over the buffer: a TEXTURE_FROM_BUFFER naming it, with the offset and the rows;
	// the texture keeps the buffer and answers where it lies.
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:4
	                                                      height:2
	                                                   mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [b newTextureWithDescriptor:d offset:64 bytesPerRow:64];
	CHECK(t != nil);
	RgfxTextureFromBuffer m =
	    expectMessage<RgfxTextureFromBuffer>(control, RGFX_CMD_TEXTURE_FROM_BUFFER);
	CHECK(m.buffer_obj_id == b.rgfxObjId && m.offset == 64 && m.bytes_per_row == 64);
	CHECK(m.desc.width == 4 && m.desc.height == 2);
	CHECK(t.buffer == b && t.bufferOffset == 64 && t.bufferBytesPerRow == 64);
	} // @autoreleasepool
}

// A heap's allocated size is its size; acceleration structures are nil, logged; a Placement
// heap makes nothing at an offset it picks (only an Automatic heap does), and logs no buffer.
void test_heap_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
	hd.size = 0x100000;
	hd.type = MTLHeapTypePlacement;
	RgfxHeap *heap = [RgfxHeap heapWithDescriptor:hd device:nil serializer:&ser];
	CHECK(heap != nil);
	CHECK(heap.allocatedSize == 0x100000);
	CHECK([heap newAccelerationStructureWithSize:4096] == nil);
	CHECK([heap newAccelerationStructureWithSize:4096 offset:0] == nil);
	MTLAccelerationStructureDescriptor *ad = [[MTLAccelerationStructureDescriptor alloc] init];
	CHECK([heap newAccelerationStructureWithDescriptor:ad] == nil);
	CHECK([heap newAccelerationStructureWithDescriptor:ad offset:0] == nil);
	CHECK([heap newBufferWithLength:64 options:0] == nil);
	CHECK(RgfxUnsupportedWasLogged([RgfxHeap class], @selector(newAccelerationStructureWithSize:)));
	CHECK([heap newTextureWithDescriptor:[MTLTextureDescriptor
	                                         texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
	                                                                      width:4
	                                                                     height:4
	                                                                  mipmapped:NO]] == nil);
	CHECK(!RgfxUnsupportedWasLogged([RgfxHeap class], @selector(newBufferWithLength:options:)));
	} // @autoreleasepool
}


// --- pipeline states ---------------------------------------------------------------

// What the create asked answers as asked; a pipeline a device makes has no reflection object
// and no validation; a vertex/fragment pipeline answers 0 for the mesh, object and tile
// stages; the host's memory and imageblock answers are not on the wire (0, logged); function
// handles, binary functions and function tables are nil (with an NSError where there is an
// error out), logged.
void test_pipeline_state_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	const uint8_t libBytes[] = {9, 9, 9};
	uint32_t libStatus = 0;
	RgfxLibrary *lib = [RgfxLibrary libraryWithData:libBytes
	                                        length:sizeof(libBytes)
	                                           key:nullptr
	                                        device:nil
	                                    serializer:&ser
	                                        status:&libStatus];
	id<MTLFunction> kfn = [lib newFunctionWithName:@"kmain"];
	id<MTLFunction> vfn = [lib newFunctionWithName:@"vmain"];
	id<MTLFunction> ffn = [lib newFunctionWithName:@"fmain"];

	// --- compute ---
	MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
	cd.computeFunction = kfn;
	cd.supportIndirectCommandBuffers = YES;
	cd.requiredThreadsPerThreadgroup = MTLSizeMake(8, 4, 1);
	NSError *err = nil;
	RgfxComputePipelineState *cs =
	    [RgfxComputePipelineState computePipelineStateWithDescriptor:cd
	                                                         device:nil
	                                                     serializer:&ser
	                                                          error:&err];
	CHECK(cs != nil);
	CHECK(cs.supportIndirectCommandBuffers == YES);
	MTLSize req = cs.requiredThreadsPerThreadgroup;
	CHECK(req.width == 8 && req.height == 4 && req.depth == 1);
	CHECK(cs.maxTotalThreadsPerThreadgroup == 32); // the required size's threads, as Metal answers
	// Automatic answers Weak, as the M3 Max under macOS 27.0.1 answers it (oracle_threads), where
	// the guest's descriptor has forwardProgressUsage; where it lacks it (macOS 26.7.1), no program
	// of that release sets or reads it, so nothing is asked.
	if ([cd respondsToSelector:@selector(forwardProgressUsage)])
		CHECK(cs.forwardProgressUsage == MTLForwardProgressUsageWeak);
	CHECK(cs.shaderValidation == MTLShaderValidationDisabled);
	CHECK(cs.reflection == nil);
	CHECK(cs.allocatedSize == 0);
	CHECK([cs imageblockMemoryLengthForDimensions:MTLSizeMake(8, 8, 1)] == 0);
	CHECK(RgfxUnsupportedWasLogged([RgfxComputePipelineState class], @selector(allocatedSize)));
	CHECK([cs functionHandleWithFunction:kfn] == nil);
	// The AMD 5300M's pipeline raises an unrecognized selector at a handle by name.
	bool raisedByName = false;
	@try {
		(void)[cs functionHandleWithName:@"kmain"];
	} @catch (NSException *e) {
		raisedByName = [e.name isEqualToString:NSInvalidArgumentException];
	}
	CHECK(raisedByName);
	CHECK([cs newVisibleFunctionTableWithDescriptor:[MTLVisibleFunctionTableDescriptor
	                                                    visibleFunctionTableDescriptor]] == nil);
	CHECK([cs newIntersectionFunctionTableWithDescriptor:
	              [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor]] ==
	      nil);
	// The pipeline itself, with no error, as the AMD 5300M's answers.
	err = nil;
	CHECK([cs newComputePipelineStateWithAdditionalBinaryFunctions:@[ kfn ] error:&err] == cs);
	CHECK(err == nil);
	// A function-only pipeline answers Metal's defaults.
	RgfxComputePipelineState *plain =
	    [RgfxComputePipelineState computePipelineStateWithFunction:kfn
	                                                       device:nil
	                                                   serializer:&ser
	                                                        error:nullptr];
	CHECK(plain.supportIndirectCommandBuffers == NO);
	MTLSize none = plain.requiredThreadsPerThreadgroup;
	CHECK(none.width == 0 && none.height == 0 && none.depth == 0);
	// Metal's private members: no GPU address, and an identifier unique to the object.
	auto u64 = [](id object, NSString *name) {
		return ((uint64_t(*)(id, SEL))objc_msgSend)(object, NSSelectorFromString(name));
	};
	CHECK(u64(cs, @"gpuAddress") == 0 && u64(plain, @"gpuAddress") == 0);
	CHECK(u64(cs, @"uniqueIdentifier") == reinterpret_cast<uintptr_t>((__bridge void *)cs));
	CHECK(u64(cs, @"uniqueIdentifier") == u64(cs, @"uniqueIdentifier"));
	CHECK(u64(cs, @"uniqueIdentifier") != u64(plain, @"uniqueIdentifier"));
	// Metal's compute-pipeline SPI, as its base pipeline answers it: the resource index and the
	// handle are gpuResourceID's value, the telemetry ID uniqueIdentifier's low 32 bits; no debug
	// instrumentation, global constants or binaries; validation disabled; the descriptor's texture
	// write rounding; and an unrecognized selector for a function's reflection.
	auto obj = [](id object, NSString *name) {
		return ((id (*)(id, SEL))objc_msgSend)(object, NSSelectorFromString(name));
	};
	CHECK(u64(cs, @"resourceIndex") == cs.gpuResourceID._impl &&
	      u64(cs, @"gpuHandle") == u64(cs, @"resourceIndex"));
	CHECK(((uint32_t (*)(id, SEL))objc_msgSend)(cs, NSSelectorFromString(@"getComputeKernelTelemetryID")) ==
	      static_cast<uint32_t>(u64(cs, @"uniqueIdentifier")));
	CHECK(obj(cs, @"debugInstrumentationData") == nil && u64(cs, @"globalConstantsBase") == 0 &&
	      u64(cs, @"globalConstantsSize") == 0);
	NSDictionary *binaries = obj(cs, @"pipelineBinaries");
	CHECK(binaries != nil && binaries.count == 0);
	CHECK(u64(cs, @"shaderValidationState") == static_cast<uint64_t>(MTLShaderValidationDisabled));
	CHECK(u64(cs, @"textureWriteRoundingMode") == 0 && u64(plain, @"textureWriteRoundingMode") == 0);
	bool computeRaised = false;
	@try {
		(void)((id (*)(id, SEL, id))objc_msgSend)(
		    cs, NSSelectorFromString(@"functionReflectionWithFunctionDescriptor:"),
		    [MTLFunctionDescriptor functionDescriptor]);
	} @catch (NSException *e) {
		computeRaised = [e.name isEqualToString:NSInvalidArgumentException];
	}
	CHECK(computeRaised);

	// --- render ---
	MTLRenderPipelineDescriptor *rd = [[MTLRenderPipelineDescriptor alloc] init];
	rd.vertexFunction = vfn;
	rd.fragmentFunction = ffn;
	rd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	rd.supportIndirectCommandBuffers = YES;
	RgfxRenderPipelineState *rs =
	    [RgfxRenderPipelineState renderPipelineStateWithDescriptor:rd
	                                                       device:nil
	                                                   serializer:&ser
	                                                        error:nullptr];
	CHECK(rs != nil);
	CHECK(rs.supportIndirectCommandBuffers == YES);
	CHECK(rs.shaderValidation == MTLShaderValidationDisabled);
	CHECK(rs.reflection == nil);
	CHECK(rs.maxTotalThreadsPerObjectThreadgroup == 0 && rs.maxTotalThreadsPerMeshThreadgroup == 0);
	CHECK(rs.objectThreadExecutionWidth == 0 && rs.meshThreadExecutionWidth == 0);
	CHECK(rs.maxTotalThreadgroupsPerMeshGrid == 0);
	CHECK(rs.requiredThreadsPerTileThreadgroup.width == 0);
	CHECK(rs.requiredThreadsPerObjectThreadgroup.width == 0);
	CHECK(rs.requiredThreadsPerMeshThreadgroup.width == 0);
	CHECK(u64(rs, @"gpuAddress") == 0);
	CHECK(u64(rs, @"uniqueIdentifier") == reinterpret_cast<uintptr_t>((__bridge void *)rs));
	// Metal's render-pipeline SPI, as its base pipeline answers it: the resource index and the
	// handle are gpuResourceID's value, the telemetry IDs uniqueIdentifier's low 32 bits; for each
	// stage no debug instrumentation, global constants or function handle, and its function tables
	// the device's (none); no binaries or visibility group; validation disabled; the descriptor's
	// texture write rounding; no mesh shader emulation, whatever is set; and an unrecognized
	// selector for a function's reflection.
	CHECK(u64(rs, @"resourceIndex") == rs.gpuResourceID._impl &&
	      u64(rs, @"gpuHandle") == u64(rs, @"resourceIndex"));
	for (NSString *member in @[ @"getVertexShaderTelemetryID", @"getFragmentShaderTelemetryID" ])
		CHECK(((uint32_t (*)(id, SEL))objc_msgSend)(rs, NSSelectorFromString(member)) ==
		      static_cast<uint32_t>(u64(rs, @"uniqueIdentifier")));
	for (NSString *stage in @[ @"vertex", @"fragment", @"tile", @"mesh", @"object" ]) {
		NSString *Stage = [stage capitalizedString];
		CHECK(obj(rs, [stage stringByAppendingString:@"DebugInstrumentationData"]) == nil);
		CHECK(u64(rs, [stage stringByAppendingString:@"GlobalConstantsBase"]) == 0 &&
		      u64(rs, [stage stringByAppendingString:@"GlobalConstantsSize"]) == 0);
		CHECK(((id (*)(id, SEL, id))objc_msgSend)(
		          rs, NSSelectorFromString([stage stringByAppendingString:@"FunctionHandleWithFunction:"]),
		          vfn) == nil);
		NSString *visible =
		    [NSString stringWithFormat:@"newVisibleFunctionTableFrom%@StageWithDescriptor:", Stage];
		NSString *intersection =
		    [NSString stringWithFormat:@"new%@IntersectionFunctionTableWithDescriptor:", Stage];
		CHECK(((id (*)(id, SEL, id))objc_msgSend)(
		          rs, NSSelectorFromString(visible),
		          [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor]) == nil);
		CHECK(((id (*)(id, SEL, id))objc_msgSend)(
		          rs, NSSelectorFromString(intersection),
		          [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor]) == nil);
	}
	CHECK(((NSDictionary *)obj(rs, @"pipelineBinaries")).count == 0 && obj(rs, @"pipelineBinaries") != nil);
	CHECK(obj(rs, @"newVertexShaderDebugInfo") == nil && obj(rs, @"newFragmentShaderDebugInfo") == nil);
	CHECK(((uint32_t (*)(id, SEL))objc_msgSend)(rs, NSSelectorFromString(@"explicitVisibilityGroupID")) == 0);
	CHECK(u64(rs, @"shaderValidationState") == static_cast<uint64_t>(MTLShaderValidationDisabled));
	CHECK(u64(rs, @"textureWriteRoundingMode") == 0);
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(rs, NSSelectorFromString(@"setEmulationMeshSize:"), 64);
	((void (*)(id, SEL, BOOL))objc_msgSend)(rs, NSSelectorFromString(@"setUsesMeshShaderEmulation:"), YES);
	CHECK(!((BOOL (*)(id, SEL))objc_msgSend)(rs, NSSelectorFromString(@"usesMeshShaderEmulation")));
	CHECK(u64(rs, @"emulationMeshSize") == 0 && obj(rs, @"emulationMeshShaderPSO") == nil);
	CHECK(RgfxUnsupportedWasLogged([RgfxRenderPipelineState class],
	                               NSSelectorFromString(@"setEmulationMeshSize:")));
	err = nil;
	CHECK(((id (*)(id, SEL, id, NSError **))objc_msgSend)(
	          rs, NSSelectorFromString(@"newTileRenderPipelineStateWithAdditionalBinaryFunctions:error:"),
	          @[], &err) == nil &&
	      err != nil);
	bool renderRaised = false;
	@try {
		(void)((id (*)(id, SEL, id))objc_msgSend)(rs, NSSelectorFromString(@"reflectionForFunctionDescriptor:"),
		                                          [MTLFunctionDescriptor functionDescriptor]);
	} @catch (NSException *e) {
		renderRaised = [e.name isEqualToString:NSInvalidArgumentException];
	}
	CHECK(renderRaised);
	// The two members a compute pipeline declares, which Metal's render pipelines answer too.
	id<MTLComputePipelineState> asCompute = (id<MTLComputePipelineState>)rs;
	MTLSize rsRequired = asCompute.requiredThreadsPerThreadgroup;
	CHECK(rsRequired.width == 0 && rsRequired.height == 0 && rsRequired.depth == 0);
	CHECK(asCompute.staticThreadgroupMemoryLength == 0);
	CHECK(rs.allocatedSize == 0);
	CHECK([rs functionHandleWithFunction:vfn stage:MTLRenderStageVertex] == nil);
	CHECK([rs newRenderPipelineDescriptorForSpecialization] == nil);
	err = nil;
	CHECK([rs newRenderPipelineStateWithAdditionalBinaryFunctions:
	              [[MTLRenderPipelineFunctionsDescriptor alloc] init]
	                                                        error:&err] == nil);
	CHECK(err != nil && err.code == RgfxMetalErrorUnsupported);
	CHECK(RgfxUnsupportedWasLogged([RgfxRenderPipelineState class],
	                               @selector(newRenderPipelineDescriptorForSpecialization)));

	// --- depth/stencil ---
	RgfxDepthStencilState *ds =
	    [RgfxDepthStencilState depthStencilStateWithDescriptor:[[MTLDepthStencilDescriptor alloc] init]
	                                                    device:nil
	                                                serializer:&ser];
	// No resource id, as on both x86 Macs: it raises an unrecognized selector, unlogged.
	bool raised = false;
	@try {
		(void)ds.gpuResourceID;
	} @catch (NSException *e) {
		raised = [e.name isEqualToString:NSInvalidArgumentException];
	}
	CHECK(raised);
	CHECK(!RgfxUnsupportedWasLogged([RgfxDepthStencilState class], @selector(gpuResourceID)));
	// Nor an index or an identifier.
	for (NSString *member in @[ @"resourceIndex", @"uniqueIdentifier" ]) {
		bool stateRaised = false;
		@try {
			(void)((uint64_t (*)(id, SEL))objc_msgSend)(ds, NSSelectorFromString(member));
		} @catch (NSException *e) {
			stateRaised = [e.name isEqualToString:NSInvalidArgumentException];
		}
		CHECK(stateRaised);
	}
	} // @autoreleasepool
}


// --- libraries, argument encoders and shared events -----------------------------------

// An intersection function is nil with Metal's own unsupported library error, through both
// forms; a function's reflection is nil, logged.
void test_library_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	@autoreleasepool {
		const uint8_t libBytes[] = {1, 2, 3};
		uint32_t libStatus = 0;
		RgfxLibrary *lib = [RgfxLibrary libraryWithData:libBytes
		                                        length:sizeof(libBytes)
		                                           key:nullptr
		                                        device:nil
		                                    serializer:&ser
		                                        status:&libStatus];
		MTLIntersectionFunctionDescriptor *d = [[MTLIntersectionFunctionDescriptor alloc] init];
		d.name = @"hit";
		NSError *err = nil;
		CHECK([lib newIntersectionFunctionWithDescriptor:d error:&err] == nil);
		CHECK(err != nil && [err.domain isEqualToString:MTLLibraryErrorDomain] &&
		      err.code == MTLLibraryErrorUnsupported);
		__block BOOL called = NO;
		__block NSError *handlerErr = nil;
		[lib newIntersectionFunctionWithDescriptor:d
		                         completionHandler:^(id<MTLFunction> fn, NSError *e) {
			                         called = fn == nil;
			                         handlerErr = e;
		                         }];
		CHECK(RgfxWaitForCreations(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
		CHECK(called && handlerErr.code == MTLLibraryErrorUnsupported);
		CHECK([lib reflectionForFunctionWithName:@"vmain"] == nil);
		CHECK(RgfxUnsupportedWasLogged([RgfxLibrary class],
		                               @selector(reflectionForFunctionWithName:)));
	} // @autoreleasepool: the library drains while ser lives
}

// A fake device's sampler creates: each answered SAMPLER_STATE with `status` and the next id from
// `id` on, the creates it was asked kept.
struct SamplerAsker {
	uint64_t id = 1;
	uint32_t status = RGFX_STATUS_OK;
	bool answers = true;
	std::vector<RgfxSamplerCreateWhole> asked;

	static bool ask(void *context, const void *message, uint32_t size, void *reply,
	                uint32_t capacity, uint32_t *reply_size)
	{
		SamplerAsker *self = static_cast<SamplerAsker *>(context);
		RgfxSamplerCreateWhole m = {};
		CHECK(size == sizeof(m));
		std::memcpy(&m, message, sizeof(m));
		self->asked.push_back(m);
		if (!self->answers)
			return false;
		RgfxSamplerState answer = {};
		answer.header = {RGFX_EVT_SAMPLER_STATE, sizeof(answer), 11};
		answer.status = self->status;
		answer.gpu_resource_id = self->status == RGFX_STATUS_OK ? self->id++ : 0;
		CHECK(capacity >= sizeof(answer));
		std::memcpy(reply, &answer, sizeof(answer));
		*reply_size = sizeof(answer);
		return true;
	}
};

// A sampler takes the resource id its create was answered with, and is nil where the device
// refused it or no answer came back; with no asker its create goes on the ring unanswered. The
// create carries the descriptor's lodBias and reductionMode in its extension, Metal's defaults
// where the descriptor has neither.
void test_sampler_resource_ids()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	SamplerAsker asker;
	asker.id = 7;
	ser.setAsker(&SamplerAsker::ask, &asker);
	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	MTLSamplerDescriptor *d = [[MTLSamplerDescriptor alloc] init];
	d.minFilter = MTLSamplerMinMagFilterLinear;
	d.supportArgumentBuffers = YES;
	d.lodMaxClamp = 4.0f;
	const BOOL extended = [d respondsToSelector:@selector(setLodBias:)] &&
	                      [d respondsToSelector:@selector(setReductionMode:)];
	if (extended) {
		d.lodBias = 1.5f;
		d.reductionMode = MTLSamplerReductionModeMinimum;
	}
	RgfxSampler *a = [RgfxSampler samplerWithDescriptor:d device:nil serializer:&ser];
	RgfxSampler *b = [RgfxSampler samplerWithDescriptor:d device:nil serializer:&ser];
	CHECK(a != nil && b != nil);
	CHECK(a.gpuResourceID._impl == 7 && b.gpuResourceID._impl == 8);
	CHECK(asker.asked.size() == 2);
	const RgfxSamplerCreateWhole &m = asker.asked[0];
	CHECK(m.create.header.type == RGFX_CMD_SAMPLER_CREATE && m.create.header.size == sizeof(m));
	CHECK(m.create.obj_id == a.rgfxObjId && asker.asked[1].create.obj_id == b.rgfxObjId);
	CHECK(m.create.min_filter == MTLSamplerMinMagFilterLinear && (m.create.flags & 0x4) != 0);
	float lod = 0;
	std::memcpy(&lod, &m.create.lod_max_clamp_bits, sizeof(lod));
	CHECK(lod == 4.0f);
	float bias = -1.0f;
	std::memcpy(&bias, &m.ext.lod_bias_bits, sizeof(bias));
	CHECK(extended ? bias == 1.5f && m.ext.reduction_mode == MTLSamplerReductionModeMinimum
	               : bias == 0.0f && m.ext.reduction_mode == 0);
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(!control.next(&h, &bytes)); // asked, not posted

	asker.status = RGFX_STATUS_REFUSED;
	CHECK([RgfxSampler samplerWithDescriptor:d device:nil serializer:&ser] == nil);
	asker.answers = false;
	CHECK([RgfxSampler samplerWithDescriptor:d device:nil serializer:&ser] == nil);
	CHECK(asker.asked.size() == 4);

	ser.setAsker(nullptr, nullptr);
	RgfxSampler *plain = [RgfxSampler samplerWithDescriptor:d device:nil serializer:&ser];
	CHECK(plain != nil && plain.gpuResourceID._impl == 0);
	(void)expectMessage<RgfxSamplerCreateWhole>(control, RGFX_CMD_SAMPLER_CREATE);
	} // @autoreleasepool
}

// The word at `offset` of `buffer`'s contents.
uint64_t wordAt(id<MTLBuffer> buffer, uint64_t offset)
{
	uint64_t v = 0;
	std::memcpy(&v, static_cast<uint8_t *>(buffer.contents) + offset, sizeof(v));
	return v;
}

// An argument encoder writes each argument's word where its layout puts the index, in the
// argument buffer at the offset it was set to: a buffer's GPU address plus the offset, a
// texture's or pipeline's resource id, 0 for nil, at the arguments' offset 0 for an index no
// argument has, each word of a range in turn; nothing past the buffer's end, nor with no
// argument buffer set. A depth/stencil state and a sampler with no resource id log that the
// wire carries none; what the device makes no object of takes only nil, which writes 0.
void test_argument_encoder_members()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	Class c = [RgfxArgumentEncoder class];
	auto probe = probeReply().bytes();
	RgfxArgumentEncoder *enc =
	    [[RgfxArgumentEncoder alloc] initWithLayout:RgfxArgLayout::parse(probe.data(), probe.size())
	                                         device:nil
	                                     serializer:&ser];
	CHECK(enc.rgfxObjId == 0 && enc.encodedLength == 64 && enc.alignment == 16);
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(!control.next(&h, &bytes)); // an encoder makes nothing on the device
	// Metal's encoder SPI: no layout object of the device's, logged.
	CHECK(((id (*)(id, SEL))objc_msgSend)(enc, NSSelectorFromString(@"layout")) == nil);
	CHECK(RgfxUnsupportedWasLogged(c, NSSelectorFromString(@"layout")));

	// No argument buffer: nothing to write into.
	[enc setBuffer:nil offset:0 atIndex:4];
	CHECK([enc constantDataAtIndex:3] == nullptr);

	RgfxBuffer *args = [[RgfxBuffer alloc] initWithObjId:0x50
	                                          gpuAddress:0x1000000
	                                              length:256
	                                             options:MTLResourceStorageModeShared
	                                              device:nil
	                                          serializer:nullptr];
	RgfxBuffer *data = [[RgfxBuffer alloc] initWithObjId:0x51
	                                          gpuAddress:0x2000000
	                                              length:64
	                                             options:MTLResourceStorageModeShared
	                                              device:nil
	                                          serializer:nullptr];
	std::memset(args.contents, 0xaa, 256);
	[enc setArgumentBuffer:args offset:64];
	[enc setBuffer:data offset:16 atIndex:4];
	CHECK(wordAt(args, 64 + 48) == 0x2000010);
	RgfxTextureDescriptor tw = {};
	tw.pixel_format = 70;
	tw.texture_type = 2;
	tw.width = tw.height = 4;
	tw.depth = tw.mipmap_level_count = tw.array_length = tw.sample_count = 1;
	RgfxTexture *named = [[RgfxTexture alloc] initWithObjId:0x61
	                                             gpuAddress:0
	                                             resourceId:0x1234
	                                             descriptor:tw
	                                                 device:nil
	                                             serializer:nullptr];
	[enc setTexture:named atIndex:0];
	const uint64_t namedId = named.gpuResourceID._impl; // the index, a word above it where one is
	CHECK(static_cast<uint32_t>(namedId) == 0x1234 && wordAt(args, 64) == namedId);
	[enc setTexture:nil atIndex:0];
	CHECK(wordAt(args, 64) == 0);
	CHECK(static_cast<uint8_t *>([enc constantDataAtIndex:3]) ==
	      static_cast<uint8_t *>(args.contents) + 64 + 32);
	// An index no argument has lands at the arguments' offset 0, as Metal's encoder writes it.
	[enc setBuffer:data offset:0 atIndex:9];
	CHECK(wordAt(args, 64) == 0x2000000);
	CHECK(static_cast<uint8_t *>([enc constantDataAtIndex:9]) ==
	      static_cast<uint8_t *>(args.contents) + 64);
	CHECK(wordAt(args, 56) == 0xaaaaaaaaaaaaaaaaull); // nothing before the arguments

	// The third element of an array of argument buffers; nothing past the buffer's end.
	[enc setArgumentBuffer:args startOffset:0 arrayElement:2];
	[enc setBuffer:data offset:8 atIndex:4];
	CHECK(wordAt(args, 128 + 48) == 0x2000008);
	[enc setArgumentBuffer:args offset:240];
	[enc setBuffer:data offset:0 atIndex:4];
	CHECK(wordAt(args, 240) == 0xaaaaaaaaaaaaaaaaull);

	// A nested argument buffer's encoder, from the layout; none where the index holds none.
	id<MTLArgumentEncoder> inner = [enc newArgumentEncoderForBufferAtIndex:1];
	CHECK(inner != nil && inner.encodedLength == 16 && inner.alignment == 8);
	CHECK([enc newArgumentEncoderForBufferAtIndex:4] == nil);
	CHECK([enc newArgumentEncoderForBufferAtIndex:0] == nil);
	CHECK([enc newArgumentEncoderForBufferAtIndex:7] == nil);
	[inner setArgumentBuffer:args offset:16];
	[inner setTexture:named atIndex:0];
	CHECK(wordAt(args, 16) == namedId);

	// A sampler's word is the resource id the host answered its create with.
	[enc setArgumentBuffer:args offset:0];
	SamplerAsker samplers;
	samplers.id = 0x2a;
	ser.setAsker(&SamplerAsker::ask, &samplers);
	RgfxSampler *smp = [RgfxSampler samplerWithDescriptor:[[MTLSamplerDescriptor alloc] init]
	                                               device:nil
	                                           serializer:&ser];
	ser.setAsker(nullptr, nullptr);
	CHECK(smp != nil && smp.gpuResourceID._impl == 0x2a);
	std::memset(args.contents, 0x5c, 24);
	[enc setSamplerState:nil atIndex:2];
	CHECK(wordAt(args, 16) == 0);
	[enc setSamplerState:smp atIndex:2];
	CHECK(wordAt(args, 16) == 0x2a);
	CHECK(!RgfxUnsupportedWasLogged(c, @selector(setSamplerState:atIndex:)));
	// A depth/stencil state has no resource id, as on both x86 Macs: its gpuResourceID raises an
	// unrecognized selector, and setting a state, nil among them, raises one of the encoder's,
	// though it responds, before anything is written.
	RgfxDepthStencilState *ds =
	    [RgfxDepthStencilState depthStencilStateWithDescriptor:[[MTLDepthStencilDescriptor alloc] init]
	                                                    device:nil
	                                                serializer:&ser];
	CHECK([ds respondsToSelector:@selector(gpuResourceID)]);
	CHECK([enc respondsToSelector:@selector(setDepthStencilState:atIndex:)]);
	auto raisesUnrecognized = [](NSString *selector, void (^call)(void)) {
		bool raised = false;
		@try {
			call();
		} @catch (NSException *e) {
			raised = [e.name isEqualToString:NSInvalidArgumentException] &&
			         [e.reason containsString:[selector stringByAppendingString:
			                                                 @"]: unrecognized selector"]];
		}
		return raised;
	};
	CHECK(raisesUnrecognized(@"gpuResourceID", ^{
		(void)ds.gpuResourceID;
	}));
	std::memset(args.contents, 0x5c, 8);
	CHECK(raisesUnrecognized(@"setDepthStencilState:atIndex:", ^{
		[enc setDepthStencilState:ds atIndex:0];
	}));
	CHECK(wordAt(args, 0) == 0x5c5c5c5c5c5c5c5cull);
	CHECK(raisesUnrecognized(@"setDepthStencilState:atIndex:", ^{
		[enc setDepthStencilState:nil atIndex:0];
	}));
	CHECK(wordAt(args, 0) == 0x5c5c5c5c5c5c5c5cull);
	CHECK(!RgfxUnsupportedWasLogged(c, @selector(setDepthStencilState:atIndex:)));
	// On an Apple GPU, as the M3 Max under macOS 27.0.1 answers (oracle_bundle Apple argbuf.ds.id,
	// .set, .mixed, .tex, .texnil and .nil): a state's gpuResourceID is 0, and setting a state or
	// nil writes nothing and raises nothing.
	{
		id apple = [RgfxAppleRulesTestDevice new]; // held: objects keep their device weakly
		RgfxDepthStencilState *appleDs = [RgfxDepthStencilState
		    depthStencilStateWithDescriptor:[[MTLDepthStencilDescriptor alloc] init]
		                             device:(id<MTLDevice>)apple
		                         serializer:&ser];
		CHECK(appleDs != nil && appleDs.gpuResourceID._impl == 0);
		RgfxArgumentEncoder *appleEnc =
		    [[RgfxArgumentEncoder alloc] initWithLayout:RgfxArgLayout::parse(probe.data(), probe.size())
		                                         device:(id<MTLDevice>)apple
		                                     serializer:&ser];
		[appleEnc setArgumentBuffer:args offset:0];
		std::memset(args.contents, 0x5c, 8);
		[appleEnc setDepthStencilState:appleDs atIndex:0];
		[appleEnc setDepthStencilState:nil atIndex:0];
		CHECK(wordAt(args, 0) == 0x5c5c5c5c5c5c5c5cull);
	}
	// An indirect command buffer writes its gpuResourceID, the host's id, as a pipeline; nil 0.
	{
		RgfxIcbState state = {};
		state.header = {RGFX_EVT_ICB_STATE, sizeof(state), 1};
		state.status = RGFX_STATUS_OK;
		state.gpu_resource_id = 0x3c;
		static RgfxIcbState answer;
		answer = state;
		ser.setAsker(
		    [](void *, const void *, uint32_t, void *reply, uint32_t, uint32_t *size) {
			    std::memcpy(reply, &answer, sizeof(answer));
			    *size = sizeof(answer);
			    return true;
		    },
		    nullptr);
		MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
		icbd.commandTypes = MTLIndirectCommandTypeDraw;
		RgfxIndirectCommandBuffer *icb = [RgfxIndirectCommandBuffer icbWithDescriptor:icbd
		                                                              maxCommandCount:2
		                                                                      options:0
		                                                                       device:nil
		                                                                   serializer:&ser];
		ser.setAsker(nullptr, nullptr);
		CHECK(icb != nil);
		[enc setIndirectCommandBuffer:icb atIndex:0];
		CHECK(wordAt(args, 0) == 0x3c);
	}
	[enc setIndirectCommandBuffer:nil atIndex:0];
	CHECK(wordAt(args, 0) == 0);
	CHECK(!RgfxUnsupportedWasLogged(c, @selector(setIndirectCommandBuffer:atIndex:)));
	// A visible function table writes its gpuResourceID, the host's id, as a pipeline; nil 0.
	{
		RgfxFunctionPointerState state = {};
		state.header = {RGFX_EVT_FUNCTION_POINTER_STATE, sizeof(state), 1};
		state.status = RGFX_STATUS_OK;
		state.gpu_resource_id = 0x3d;
		static RgfxFunctionPointerState answer;
		answer = state;
		ser.setAsker(
		    [](void *, const void *, uint32_t, void *reply, uint32_t, uint32_t *size) {
			    std::memcpy(reply, &answer, sizeof(answer));
			    *size = sizeof(answer);
			    return true;
		    },
		    nullptr);
		RgfxVisibleFunctionTable *table = [RgfxVisibleFunctionTable tableOfPipeline:0x21
		                                                                      count:2
		                                                                     device:nil
		                                                                 serializer:&ser];
		ser.setAsker(nullptr, nullptr);
		CHECK(table != nil);
		std::memset(args.contents, 0x5c, 8);
		[enc setVisibleFunctionTable:table atIndex:0];
		CHECK(wordAt(args, 0) == 0x3d);
		CHECK(!RgfxUnsupportedWasLogged(c, @selector(setVisibleFunctionTable:atIndex:)));
	}
	// What the device makes no object of, and a nil table: nil writes 0, unlogged.
	std::memset(args.contents, 0x5c, 8);
	[enc setAccelerationStructure:nil atIndex:0];
	[enc setVisibleFunctionTable:nil atIndex:0];
	CHECK(wordAt(args, 0) == 0);
	// The atBufferIndex: and withBufferRange: names write as atIndex: and withRange:.
	auto tableAt = [&](const char *name) {
		std::memset(args.contents, 0x5c, 16);
		((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(enc, sel_registerName(name), nil, 1);
		return wordAt(args, 0) == 0x5c5c5c5c5c5c5c5cull && wordAt(args, 8) == 0;
	};
	CHECK(tableAt("setVisibleFunctionTable:atBufferIndex:"));
	CHECK(tableAt("setIntersectionFunctionTable:atBufferIndex:"));
	auto tablesIn = [&](const char *name) {
		std::memset(args.contents, 0x5c, 24);
		const id none[2] = {nil, nil};
		((void (*)(id, SEL, const id *, NSRange))objc_msgSend)(enc, sel_registerName(name), none,
		                                                         NSMakeRange(1, 2));
		return wordAt(args, 0) == 0x5c5c5c5c5c5c5c5cull && wordAt(args, 8) == 0 &&
		       wordAt(args, 16) == 0;
	};
	CHECK(tablesIn("setVisibleFunctionTables:withBufferRange:"));
	CHECK(tablesIn("setIntersectionFunctionTables:withBufferRange:"));

	// A range writes each word in turn: the descriptors' layout of a texture, four pointers,
	// a float4 and a float (measured: M3 Max, macOS 27).
	ArgReply arr;
	arr.layout(80, 16)
	    .member(0, RGFX_ARGUMENT_TEXTURE, 0, 8)
	    .member(1, RGFX_ARGUMENT_BUFFER, 8, 8, 4, 8)
	    .member(5, RGFX_ARGUMENT_CONSTANT, 48, 16)
	    .member(6, RGFX_ARGUMENT_CONSTANT, 64, 4);
	auto ab = arr.bytes();
	RgfxArgumentEncoder *ranged =
	    [[RgfxArgumentEncoder alloc] initWithLayout:RgfxArgLayout::parse(ab.data(), ab.size())
	                                         device:nil
	                                     serializer:nullptr];
	CHECK(ranged.encodedLength == 80);
	[ranged setArgumentBuffer:args offset:0];
	id<MTLBuffer> four[4] = {data, nil, data, data};
	NSUInteger offsets[4] = {0, 8, 16, 24};
	[ranged setBuffers:four offsets:offsets withRange:NSMakeRange(1, 4)];
	CHECK(wordAt(args, 8) == 0x2000000 && wordAt(args, 16) == 0);
	CHECK(wordAt(args, 24) == 0x2000010 && wordAt(args, 32) == 0x2000018);
	id<MTLTexture> textures[2] = {named, nil};
	std::memset(args.contents, 0xaa, 16);
	[ranged setTextures:textures withRange:NSMakeRange(0, 2)];
	CHECK(wordAt(args, 0) == namedId && wordAt(args, 8) == 0);
	} // @autoreleasepool
}

// A fake device's argument layouts, written into the region's block the query names: the
// whole layout where it fits, else the bytes it needs and TOO_SMALL; `status` where it is set.
struct RegionAsker {
	uint8_t *region = nullptr;
	std::vector<uint8_t> reply;
	std::vector<RgfxArgumentLayoutQuery> asked;
	std::vector<std::string> names;
	uint32_t status = RGFX_STATUS_OK;

	static bool ask(void *context, const void *message, uint32_t size, void *answer,
	                uint32_t capacity, uint32_t *answer_size)
	{
		RegionAsker *self = static_cast<RegionAsker *>(context);
		RgfxArgumentLayoutQuery q = {};
		CHECK(size >= sizeof(q));
		std::memcpy(&q, message, sizeof(q));
		CHECK(q.header.type == RGFX_CMD_ARGUMENT_LAYOUT);
		self->asked.push_back(q);
		self->names.emplace_back(static_cast<const char *>(message) + q.name_offset, q.name_len);
		RgfxComplete c = {};
		c.header = {RGFX_EVT_COMPLETE, sizeof(c), 7};
		c.status = self->status;
		if (c.status == RGFX_STATUS_OK && self->reply.size() > q.reply_length) {
			const uint64_t needed = self->reply.size();
			std::memcpy(self->region + q.reply_offset, &needed, sizeof(needed));
			c.status = RGFX_STATUS_TOO_SMALL;
		} else if (c.status == RGFX_STATUS_OK) {
			std::memcpy(self->region + q.reply_offset, self->reply.data(), self->reply.size());
		}
		CHECK(capacity >= sizeof(c));
		std::memcpy(answer, &c, sizeof(c));
		*answer_size = sizeof(c);
		return true;
	}
};

// The region's blocks, counted: a bump of whole pages past the reserved head.
struct CountedBlocks {
	uint64_t next = RGFX_ALLOCATIONS_OFFSET;
	int live = 0;

	static bool alloc(void *context, uint64_t size, uint64_t align, uint64_t *offset)
	{
		CountedBlocks *self = static_cast<CountedBlocks *>(context);
		self->next = (self->next + align - 1) & ~(align - 1);
		*offset = self->next;
		self->next += (size + 4095) & ~uint64_t(4095);
		self->live++;
		return true;
	}
	static void release(void *context, uint64_t)
	{
		static_cast<CountedBlocks *>(context)->live--;
	}
};

// The device's and a function's encoders take their layout from the host's answer, asked into
// a block of the region that goes back once the answer is read, and again, once, into a block
// of the size the host says it needs; nil where the host refuses, or there is no region, and,
// asking nothing, where a descriptor's value is past the wire's 32 bits.
void test_argument_encoder_query()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + (8u << 20), 0);
	RgfxRegion region(mem.data(), mem.size());
	CountedBlocks blocks;
	region.setBlockSource(&CountedBlocks::alloc, &CountedBlocks::release, &blocks);
	RegionAsker asker;
	asker.region = mem.data();
	asker.reply = probeReply().bytes();
	ser.setAsker(&RegionAsker::ask, &asker);

	// Drained while the transport lives: what the test lets go posts its destroy through ser.
	@autoreleasepool {
	MTLArgumentDescriptor *t = [MTLArgumentDescriptor argumentDescriptor];
	t.dataType = MTLDataTypeTexture;
	t.index = 0;
	t.textureType = MTLTextureType2D;
	t.access = MTLBindingAccessReadOnly;
	MTLArgumentDescriptor *p = [MTLArgumentDescriptor argumentDescriptor];
	p.dataType = MTLDataTypePointer;
	p.index = 1;
	p.arrayLength = 4;
	RgfxArgumentEncoder *enc = [RgfxArgumentEncoder encoderOfArguments:@[ t, p ]
	                                                            region:&region
	                                                            device:nil
	                                                        serializer:&ser];
	CHECK(enc != nil && enc.encodedLength == 64 && enc.alignment == 16);
	CHECK(asker.asked.size() == 1 && blocks.live == 0);
	const RgfxArgumentLayoutQuery &q = asker.asked[0];
	CHECK(q.source == RGFX_ARGUMENT_SOURCE_DESCRIPTORS && q.count == 2 && q.reply_length == 4096);
	CHECK(q.reply_offset >= RGFX_ALLOCATIONS_OFFSET);

	// A layout past the first block: asked again into one of the size the host needs.
	ArgReply big;
	big.layout(8 * 100, 8);
	for (uint32_t i = 0; i < 100; i++)
		big.member(i, RGFX_ARGUMENT_BUFFER, 8 * i, 8);
	asker.reply = big.bytes();
	CHECK(asker.reply.size() > 4096);
	enc = [RgfxArgumentEncoder encoderOfArguments:@[ p ] region:&region device:nil serializer:&ser];
	CHECK(enc != nil && enc.encodedLength == 800 && enc.rgfxLayout->members.size() == 100);
	CHECK(asker.asked.size() == 3 && asker.asked[2].reply_length >= asker.reply.size());
	CHECK(blocks.live == 0);

	// A value past the wire's 32 bits (an index, an array length, a block alignment) makes no
	// encoder, as the host makes none for one, and asks the host nothing: cut to 32 bits, it
	// would ask for the layout of another argument.
	asker.reply = probeReply().bytes();
	for (int field = 0; field < 3; field++) {
		MTLArgumentDescriptor *wide = [MTLArgumentDescriptor argumentDescriptor];
		wide.dataType = MTLDataTypePointer;
		wide.index = field == 0 ? (NSUInteger{1} << 32) + 1 : 1;
		wide.arrayLength = field == 1 ? (NSUInteger{1} << 32) + 4 : 4;
		wide.constantBlockAlignment = field == 2 ? NSUInteger{1} << 32 : 0;
		const size_t before = asker.asked.size();
		CHECK([RgfxArgumentEncoder encoderOfArguments:@[ wide ]
		                                       region:&region
		                                       device:nil
		                                   serializer:&ser] == nil);
		CHECK(asker.asked.size() == before && blocks.live == 0);
	}

	// A function's buffer argument, under its library, name and constants.
	RgfxResource *lib = [[RgfxResource alloc] initWithObjId:0x70 device:nil serializer:&ser];
	RgfxFunctionConstant fc = {};
	fc.index = 1;
	fc.data_type = 53; // MTLDataTypeBool
	fc.value[0] = 1;
	RgfxFunction *fn = [RgfxFunction functionWithLibrary:lib
	                                                name:@"argument_probe"
	                                           constants:&fc
	                                               count:1
	                                              device:nil
	                                          serializer:&ser];
	asker.reply = probeReply().bytes();
	enc = [RgfxArgumentEncoder encoderOfFunction:fn
	                                 bufferIndex:2
	                                      region:&region
	                                      device:nil
	                                  serializer:&ser];
	CHECK(enc != nil && enc.encodedLength == 64);
	const RgfxArgumentLayoutQuery &fq = asker.asked.back();
	CHECK(fq.source == RGFX_ARGUMENT_SOURCE_FUNCTION && fq.library_obj_id == 0x70);
	CHECK(fq.buffer_index == 2 && fq.constant_count == 1);
	CHECK(asker.names.back() == "argument_probe");
	// Its later encoders of the buffer are laid out alike, with nothing asked; another function,
	// and another buffer, are asked for.
	const size_t once = asker.asked.size();
	RgfxArgumentEncoder *second = [RgfxArgumentEncoder encoderOfFunction:fn
	                                                         bufferIndex:2
	                                                              region:&region
	                                                              device:nil
	                                                          serializer:&ser];
	CHECK(second != nil && second != enc && second.rgfxLayout == enc.rgfxLayout);
	CHECK(asker.asked.size() == once);
	CHECK([RgfxArgumentEncoder encoderOfFunction:fn
	                                 bufferIndex:3
	                                      region:&region
	                                      device:nil
	                                  serializer:&ser] != nil);
	CHECK(asker.asked.size() == once + 1 && asker.asked.back().buffer_index == 3);
	RgfxFunction *plain = [RgfxFunction functionWithLibrary:lib
	                                                   name:@"argument_probe"
	                                              constants:nullptr
	                                                  count:0
	                                                 device:nil
	                                             serializer:&ser];
	CHECK([RgfxArgumentEncoder encoderOfFunction:plain
	                                 bufferIndex:2
	                                      region:&region
	                                      device:nil
	                                  serializer:&ser] != nil);
	CHECK(asker.asked.size() == once + 2 && asker.asked.back().constant_count == 0);

	// Refused, or no region: no encoder, and no block kept.
	asker.status = RGFX_STATUS_REFUSED;
	CHECK([RgfxArgumentEncoder encoderOfArguments:@[ t ] region:&region device:nil
	                                   serializer:&ser] == nil);
	CHECK([RgfxArgumentEncoder encoderOfFunction:fn
	                                 bufferIndex:0
	                                      region:&region
	                                      device:nil
	                                  serializer:&ser] == nil);
	CHECK(blocks.live == 0);
	// A refusal is not kept: the next ask has the answer.
	asker.status = RGFX_STATUS_OK;
	CHECK([RgfxArgumentEncoder encoderOfFunction:fn
	                                 bufferIndex:0
	                                      region:&region
	                                      device:nil
	                                  serializer:&ser] != nil);
	const size_t asked = asker.asked.size();
	CHECK([RgfxArgumentEncoder encoderOfArguments:@[ t ] region:nullptr device:nil
	                                   serializer:&ser] == nil);
	// A function with no device to hold a region makes none, nor answers a reflection.
	MTLAutoreleasedArgument reflection = (MTLArgument *)@"unset";
	CHECK([fn newArgumentEncoderWithBufferIndex:0 reflection:&reflection] == nil);
	CHECK(reflection == nil && asker.asked.size() == asked);
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(!control.next(&h, &bytes)); // queries go through the asker, never the ring
	} // @autoreleasepool
}

// An encoder of a buffer binding (newArgumentEncoderWithBufferBinding:) and an encoder's
// reflection, over every_access of tests/air_arguments.metal: a binding noted as a function's (as
// the library's reflection notes each of its own) is the function's own encoder, asked of the host
// by the function, as both x86 Macs answer the same encoder for the two; a binding the device did
// not answer (Metal's own pipeline reflection here) is laid out from descriptors of its struct's
// members; a plain buffer's binding has none, as the AMD answers; a function's encoder at a plain
// buffer has no arguments, asked of nobody. The library's reflection is Metal's own over the same
// bytes, its buffer bindings noted, and an encoder's reflection out is its binding of the buffer.
// Metal reflects a library built for macOS 26 (RGFX_AIR_REFLECTED); where it reflects none, the
// device answers none too, which is all that is checked of it.
void test_argument_encoders_of_bindings()
{
	const char *path = getenv("RGFX_AIR_ARGUMENTS");
	const char *reflectedPath = getenv("RGFX_AIR_REFLECTED");
	CHECK(path != nullptr && reflectedPath != nullptr);
	if (path == nullptr || reflectedPath == nullptr)
		return;
	TestRing control(0x100000); // posts up to half its size: the 274 KiB library for macOS 26
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + (8u << 20), 0);
	RgfxRegion region(mem.data(), mem.size());
	CountedBlocks blocks;
	region.setBlockSource(&CountedBlocks::alloc, &CountedBlocks::release, &blocks);
	RegionAsker asker;
	asker.region = mem.data();
	asker.reply = probeReply().bytes();
	ser.setAsker(&RegionAsker::ask, &asker);
	@autoreleasepool {
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	auto ours = [&](NSData *bytes) {
		uint32_t status = 0;
		RgfxLibrary *l = [RgfxLibrary libraryWithData:bytes.bytes
		                                       length:bytes.length
		                                          key:nullptr
		                                       device:nil
		                                   serializer:&ser
		                                       status:&status];
		[l rgfxSetSource:dispatch_data_create(bytes.bytes, bytes.length, nil, ^{
			   (void)bytes;
		   })
		     shadowMaker:^id<MTLLibrary>(dispatch_data_t d) {
			     return [metal newLibraryWithData:d error:nil];
		     }];
		return l;
	};
	NSData *bytes = [NSData dataWithContentsOfFile:@(path)];
	RgfxLibrary *lib = ours(bytes);
	CHECK(lib != nil);
	RgfxFunction *everyAccess = (RgfxFunction *)[lib newFunctionWithName:@"every_access"];
	CHECK(everyAccess != nil && [everyAccess rgfxAirFunction] != nullptr);

	// Metal's own pipeline over the function, whose reflection's bindings the device did not answer.
	id<MTLLibrary> metals = [metal newLibraryWithData:dispatch_data_create(bytes.bytes, bytes.length, nil, ^{
		                                  (void)bytes;
	                                  })
	                                            error:nil];
	MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
	bool scale = true;
	[values setConstantValue:&scale type:MTLDataTypeBool atIndex:0];
	id<MTLFunction> metalsFunction = [metals newFunctionWithName:@"every_access" constantValues:values error:nil];
	auto pipelineBuffer = [&](NSUInteger index) -> id<MTLBufferBinding> {
		MTLComputePipelineReflection *pipelineReflection = nil;
		id<MTLComputePipelineState> pipeline =
		    [metal newComputePipelineStateWithFunction:metalsFunction
		                                       options:MTLPipelineOptionBindingInfo |
		                                               MTLPipelineOptionBufferTypeInfo
		                                    reflection:&pipelineReflection
		                                         error:nil];
		CHECK(pipeline != nil);
		for (id<MTLBinding> b in pipelineReflection.bindings)
			if (b.type == MTLBindingTypeBuffer && b.index == index)
				return (id<MTLBufferBinding>)b;
		return nil;
	};
	id<MTLBufferBinding> argumentBuffer = pipelineBuffer(2), plain = pipelineBuffer(0);
	CHECK(argumentBuffer != nil && plain != nil);
	CHECK(argumentBuffer.bufferPointerType.elementIsArgumentBuffer);

	// A binding the device did not answer: descriptors of its struct's members, by their indices.
	NSArray<MTLArgumentDescriptor *> *descriptors =
	    RgfxDescriptorsOfArguments(argumentBuffer.bufferStructType);
	CHECK(descriptors.count == 2);
	CHECK(descriptors[0].index == 0 && descriptors[0].dataType == MTLDataTypeTexture &&
	      descriptors[0].textureType == MTLTextureType2D &&
	      descriptors[0].access == MTLBindingAccessWriteOnly);
	CHECK(descriptors[1].index == 1 && descriptors[1].dataType == MTLDataTypePointer);
	RgfxArgumentEncoder *enc = [RgfxArgumentEncoder encoderOfBinding:argumentBuffer
	                                                           region:&region
	                                                           device:nil
	                                                       serializer:&ser];
	CHECK(enc != nil && asker.asked.size() == 1);
	CHECK(asker.asked.back().source == RGFX_ARGUMENT_SOURCE_DESCRIPTORS && asker.asked.back().count == 2);

	// The same binding noted as the function's: the function's own encoder of buffer 2.
	RgfxNoteArgumentBinding(argumentBuffer, everyAccess);
	enc = [RgfxArgumentEncoder encoderOfBinding:argumentBuffer
	                                     region:&region
	                                     device:nil
	                                 serializer:&ser];
	CHECK(enc != nil && enc.encodedLength == 64 && asker.asked.size() == 2);
	CHECK(asker.asked.back().source == RGFX_ARGUMENT_SOURCE_FUNCTION);
	CHECK(asker.asked.back().buffer_index == 2 && asker.asked.back().library_obj_id == lib.rgfxObjId);
	CHECK(asker.names.back() == "every_access" && blocks.live == 0);
	// A plain buffer's binding: none, and nothing asked.
	CHECK([RgfxArgumentEncoder encoderOfBinding:plain region:&region device:nil serializer:&ser] == nil);
	CHECK(asker.asked.size() == 2);
	// The function's encoders at its plain buffers, 0 and 1: of no arguments, 0 bytes long, as
	// both x86 Macs make (oracle_bundle argbuf.index.1), and nothing asked.
	for (NSUInteger index : {NSUInteger(0), NSUInteger(1)}) {
		id<MTLArgumentEncoder> none = [everyAccess newArgumentEncoderWithBufferIndex:index];
		CHECK(none != nil && none.encodedLength == 0 && none.alignment == 1);
	}
	CHECK(asker.asked.size() == 2);

	// The library's reflection, Metal's own, its argument buffers' bindings noted as the
	// function's; an encoder's reflection out, its binding of the buffer.
	NSData *reflectedBytes = [NSData dataWithContentsOfFile:@(reflectedPath)];
	RgfxMsgHeader h = {};
	std::vector<uint8_t> drained;
	while (control.next(&h, &drained)) { // the first library's create, for room for this one's
	}
	RgfxLibrary *reflected = ours(reflectedBytes);
	CHECK(reflected != nil);
	MTLFunctionReflection *reflection = [reflected reflectionForFunctionWithName:@"every_access"];
	MTLFunctionReflection *metalsReflection =
	    [[reflected rgfxShadow] reflectionForFunctionWithName:@"every_access"];
	CHECK((reflection == nil) == (metalsReflection == nil) &&
	      reflection.bindings.count == metalsReflection.bindings.count);
	id<MTLBufferBinding> reflectedBuffer = nil;
	for (id<MTLBinding> b in reflection.bindings)
		if (b.type == MTLBindingTypeBuffer && b.index == 2)
			reflectedBuffer = (id<MTLBufferBinding>)b;
	fprintf(stderr, "test_argument_encoders_of_bindings: Metal reflects %lu bindings%s\n",
	        static_cast<unsigned long>(reflection.bindings.count),
	        reflectedBuffer != nil ? ", buffer 2 among them" : "");
	const size_t asked = asker.asked.size();
	if (reflectedBuffer.bufferPointerType.elementIsArgumentBuffer) {
		enc = [RgfxArgumentEncoder encoderOfBinding:reflectedBuffer
		                                     region:&region
		                                     device:nil
		                                 serializer:&ser];
		CHECK(enc != nil && asker.asked.size() == asked + 1);
		CHECK(asker.asked.back().source == RGFX_ARGUMENT_SOURCE_FUNCTION &&
		      asker.asked.back().buffer_index == 2 &&
		      asker.asked.back().library_obj_id == reflected.rgfxObjId);
	}
	// The encoder's reflection of buffer 2: the binding the function's pipelines reflect, built from
	// its AIR, of the library's binding's name.
	RgfxFunction *fn = (RgfxFunction *)[reflected newFunctionWithName:@"every_access"];
	MTLArgument *of2 = [fn rgfxArgumentOfBufferAtIndex:2];
	CHECK(of2 != nil && [of2.name isEqualToString:@"writesOne"] && of2.index == 2 &&
	      of2.type == MTLArgumentTypeBuffer && of2.bufferDataType == MTLDataTypeStruct);
	CHECK(reflectedBuffer == nil || [of2.name isEqualToString:reflectedBuffer.name]);
	CHECK([fn rgfxArgumentOfBufferAtIndex:7] == nil);
	while (control.next(&h, &drained)) {
	}
	} // @autoreleasepool
}

// waitUntilSignaledValue:timeoutMS: answers YES at once for a value reached, NO once the
// timeout passes, and YES when the value is reached meanwhile: by the CPU's set on another
// thread, or by the host's EVENT_SIGNALLED, which the wait takes off a reader no thread drives.
void test_shared_event_wait()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	TestRing completion(0x8000);
	RgfxReplyReader reader(completion.base(), completion.dataSize);
	@autoreleasepool {
		RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:5
		                                                             device:nil
		                                                         serializer:&ser];
		CHECK([ev waitUntilSignaledValue:5 timeoutMS:0] == YES);
		CHECK([ev waitUntilSignaledValue:6 timeoutMS:20] == NO);

		std::thread setter([ev] {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			ev.signaledValue = 9;
		});
		// The longest timeout, which no clock reaches.
		CHECK([ev waitUntilSignaledValue:9 timeoutMS:UINT64_MAX] == YES);
		setter.join();

		[ev rgfxRegisterWithReplyReader:&reader];
		RgfxEventSignalled sig = {};
		sig.header.type = RGFX_EVT_EVENT_SIGNALLED;
		sig.header.size = sizeof(sig);
		sig.obj_id = ev.rgfxObjId;
		sig.value = 12;
		CHECK(completion.postFromHost(&sig, sizeof(sig)));
		CHECK([ev waitUntilSignaledValue:12 timeoutMS:5000] == YES);
		CHECK(ev.signaledValue == 12);
		CHECK([ev waitUntilSignaledValue:13 timeoutMS:10] == NO);
	} // @autoreleasepool: ev drains while ser and reader live
}

NSTimeInterval (*g_sinceNow)(id, SEL);

// -[NSDate timeIntervalSinceNow] where the time of day has moved on by an hour since the date was
// made.
NSTimeInterval anHourOn(id date, SEL name)
{
	return g_sinceNow(date, name) - 3600;
}

// waitUntilSignaledValue:timeoutMS: keeps to its timeout where the time of day moves on under it,
// as it does at a VM's resume by as long as it was suspended: a signal that is not yet its value
// wakes it, and it goes on to its own.
void test_shared_event_wait_over_a_moved_clock()
{
	TestRing control(0x8000);
	control.setConsumerIdle(1);
	RgfxRingWriter writer(control.base(), control.dataSize, RGFX_CONTROL_RING_ID,
	                      TestRing::doorbell, nullptr);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	@autoreleasepool {
		RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:5
		                                                             device:nil
		                                                         serializer:&ser];
		Method method = class_getInstanceMethod([[NSDate dateWithTimeIntervalSinceNow:1] class],
		                                        @selector(timeIntervalSinceNow));
		g_sinceNow = reinterpret_cast<NSTimeInterval (*)(id, SEL)>(
		    method_setImplementation(method, reinterpret_cast<IMP>(anHourOn)));
		CHECK([[NSDate dateWithTimeIntervalSinceNow:1] timeIntervalSinceNow] < -3000);
		std::thread setter([ev] {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			ev.signaledValue = 7;
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			ev.signaledValue = 9;
		});
		CHECK([ev waitUntilSignaledValue:9 timeoutMS:5000] == YES);
		setter.join();
		CHECK([ev waitUntilSignaledValue:10 timeoutMS:20] == NO);
		method_setImplementation(method, reinterpret_cast<IMP>(g_sinceNow));
	} // @autoreleasepool: ev drains while ser lives
}

// --- heap placement sizes ------------------------------------------------------------

// A heap buffer is its length at the host's alignment (Metal's 256 where the host gave none).
// A heap texture's bound holds Metal's answer for shapes of each kind (Metal's sizes measured on
// an M3 Max, macOS 27), at Metal's coarsest alignment; a descriptor of no texture answers 0.
void test_heap_sizes()
{
	RgfxHeapSizeAlign b = rgfxHeapBufferSizeAndAlign(100001, 256);
	CHECK(b.size == 100001 && b.align == 256);
	b = rgfxHeapBufferSizeAndAlign(7, 0);
	CHECK(b.size == 7 && b.align == kRgfxHeapBufferAlign);
	b = rgfxHeapBufferSizeAndAlign(0, 4096);
	CHECK(b.size == 0 && b.align == 4096);

	struct Shape {
		uint32_t format, type;
		uint64_t w, h, d;
		uint32_t levels;
		uint64_t array, samples, metal; // Metal's size
	};
	const Shape shapes[] = {
	    {10, 2, 1, 1, 1, 1, 1, 1, 128},                 // R8Unorm 1x1
	    {10, 2, 100, 37, 1, 7, 1, 1, 11776},            // R8Unorm, mipmapped
	    {10, 2, 1920, 1080, 1, 11, 1, 1, 3457408},      // the bound's closest (1.06x)
	    {70, 2, 1920, 1080, 1, 1, 1, 1, 8486912},       // RGBA8Unorm
	    {70, 4, 1920, 1080, 1, 1, 1, 4, 33947648},      // RGBA8Unorm, 4 samples
	    {252, 4, 1920, 1080, 1, 1, 1, 4, 33947648},     // Depth32Float, 4 samples
	    {130, 2, 1920, 1080, 1, 1, 1, 1, 1179648},      // BC1_RGBA
	    {115, 3, 333, 777, 1, 10, 3, 1, 10469376},      // RGBA16Float array
	    {70, 5, 64, 64, 1, 7, 1, 1, 198912},            // RGBA8Unorm cube
	    {10, 7, 256, 256, 256, 9, 1, 1, 25919488},      // R8Unorm 3D, mipmapped
	    {125, 1, 16384, 1, 1, 1, 9, 1, 2359296},        // RGBA32Float 1D array
	    {70, 2, 16384, 16384, 1, 15, 1, 1, 1442841088}, // RGBA8Unorm 16K, mipmapped
	};
	for (const Shape &t : shapes) {
		RgfxHeapSizeAlign sa = {};
		CHECK(rgfxHeapTextureBound(t.format, t.type, t.w, t.h, t.d, t.levels, t.array, t.samples,
		                           &sa));
		CHECK(sa.size >= t.metal && sa.align == kRgfxHeapTextureGranule);
		CHECK(sa.size % sa.align == 0);
	}
	// A large texture's bound stays near Metal's size.
	RgfxHeapSizeAlign big = {};
	CHECK(rgfxHeapTextureBound(70, 2, 1920, 1080, 1, 1, 1, 1, &big));
	CHECK(big.size < 8486912ull * 5 / 4);

	RgfxHeapSizeAlign none = {};
	CHECK(!rgfxHeapTextureBound(70, 2, 0, 16, 1, 1, 1, 1, &none));
	CHECK(none.size == 0);
	CHECK(!rgfxHeapTextureBound(70, 2, 16, 16, 1, 0, 1, 1, &none));
	CHECK(!rgfxHeapTextureBound(125, 3, 1ull << 40, 1ull << 40, 1, 1, 1ull << 20, 1, &none));
	CHECK(none.size == 0);
	// A format the CPU copies hold no block of still has one: depth, stencil, PVRTC, any other.
	CHECK(rgfxHeapFormatBlock(260).bytes == 8 && rgfxHeapFormatBlock(253).bytes == 1);
	CHECK(rgfxHeapFormatBlock(160).width == 8 && rgfxHeapFormatBlock(0xffff).bytes == 16);
}

// The IOSurfaceAllocSize the device answers for a texture (copyIOSurfaceSharedTextureProperties:):
// its linear rows of blocks at the host's alignment, through every level, slice and depth image.
// A 64 x 64 BGRA8 texture and a two-element array of them take what both x86 Macs answer (16384
// and 32768: oracle_bundle props2).
void test_surface_texture_alloc_sizes()
{
	struct Shape {
		uint32_t format, type;
		uint64_t w, h, d;
		uint32_t levels;
		uint64_t array, samples, align, size;
	};
	const Shape shapes[] = {
	    {80, 2, 64, 64, 1, 1, 1, 1, 256, 16384},   // BGRA8Unorm, as both x86 Macs
	    {80, 3, 64, 64, 1, 1, 2, 1, 256, 32768},   // an array of two, as both x86 Macs
	    {80, 2, 100, 30, 1, 1, 1, 1, 256, 15360},  // rows of 400 bytes at 512
	    {80, 2, 100, 30, 1, 1, 1, 1, 16, 12000},   // at 16, rows of 400
	    {80, 2, 1, 1, 1, 1, 1, 1, 256, 256},       // one texel, one row
	    {10, 2, 17, 9, 1, 1, 1, 1, 256, 2304},     // R8Unorm
	    {130, 2, 64, 64, 1, 1, 1, 1, 256, 4096},   // BC1: 16 rows of 16 blocks of 8 bytes
	    {80, 2, 64, 64, 1, 7, 1, 1, 256, 32512},   // mipmapped: 127 rows of 256
	    {10, 7, 16, 16, 4, 1, 1, 1, 256, 16384},   // R8Unorm 3D: four images
	    {10, 7, 16, 16, 4, 2, 1, 1, 256, 20480},   // and a second level, of two images of 8 rows
	    {70, 5, 16, 16, 1, 1, 1, 1, 256, 24576},   // RGBA8Unorm cube: six faces
	    {252, 4, 32, 32, 1, 1, 1, 4, 256, 32768},  // Depth32Float, four samples
	};
	for (const Shape &t : shapes) {
		uint64_t size = 1;
		CHECK(rgfxSurfaceTextureAllocSize(t.format, t.type, t.w, t.h, t.d, t.levels, t.array,
		                                  t.samples, t.align, &size));
		CHECK(size == t.size);
	}
	uint64_t none = 1;
	CHECK(!rgfxSurfaceTextureAllocSize(80, 2, 0, 16, 1, 1, 1, 1, 256, &none) && none == 0);
	CHECK(!rgfxSurfaceTextureAllocSize(80, 2, 16, 16, 1, 0, 1, 1, 256, &none));
	CHECK(!rgfxSurfaceTextureAllocSize(80, 2, 16, 16, 1, 1, 1, 1, 0, &none));
	CHECK(!rgfxSurfaceTextureAllocSize(125, 3, 1ull << 40, 1ull << 40, 1, 1, 1ull << 20, 1, 256,
	                                   &none));
	CHECK(none == 0);
}

// A texture let go while a command buffer committed before is in flight keeps its resource id
// until the host completes the buffer, a failed completion counting, so a texture made meanwhile
// takes another; one let go with none in flight gives its id back at once (RgfxRetireGate).
void test_a_release_waits_for_the_buffers_committed_before_it()
{
	QueueFixture fx;
	// Drained while fx lives: what the test lets go posts its destroy through fx.
	@autoreleasepool {
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:16
		                                                      height:16
		                                                   mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		auto make = [&]() -> RgfxTexture * {
			RgfxTexture *t = nil;
			@autoreleasepool {
				t = [RgfxTexture textureWithDescriptor:td
				                                  heap:RGFX_OBJ_NONE
				                            heapOffset:0
				                                device:nil
				                            serializer:&fx.ser];
			}
			CHECK(t != nil);
			return t;
		};
		auto let_go = [](RgfxTexture *__strong &t) {
			@autoreleasepool {
				t = nil;
			}
		};
		// None in flight: the id goes back at once, and the next texture takes it.
		RgfxTexture *t = make();
		const uint64_t first = t.gpuResourceID._impl;
		let_go(t);
		t = make();
		CHECK(t.gpuResourceID._impl == first);

		// Let go after a commit: kept until the buffer completes.
		id<MTLCommandBuffer> cb = [fx.queue commandBuffer];
		[cb commit];
		uint64_t seqno = 0;
		(void)fx.nextOps(&seqno);
		let_go(t);
		CHECK(fx.ser.heldGiveBacks() == 1);
		RgfxTexture *meanwhile = make();
		CHECK(meanwhile.gpuResourceID._impl != first);
		fx.complete(cb, seqno);
		CHECK(fx.ser.heldGiveBacks() == 0);
		t = make();
		CHECK(t.gpuResourceID._impl == first);

		// A buffer the host fails is done too.
		id<MTLCommandBuffer> failing = [fx.queue commandBuffer];
		[failing commit];
		(void)fx.nextOps(&seqno);
		let_go(t);
		CHECK(fx.ser.heldGiveBacks() == 1);
		RgfxCbComplete failed = {};
		failed.header.type = RGFX_EVT_CB_COMPLETE;
		failed.header.size = sizeof(failed);
		failed.header.seqno = seqno;
		failed.cb_obj_id = ((RgfxResource *)failing).rgfxObjId;
		failed.status = RGFX_CB_INTERNAL;
		failed.error_code = MTLCommandBufferErrorInternal;
		CHECK(fx.completion.postFromHost(&failed, sizeof(failed)));
		[failing waitUntilCompleted];
		CHECK(failing.status == MTLCommandBufferStatusError);
		CHECK(fx.ser.heldGiveBacks() == 0);
		t = make();
		CHECK(t.gpuResourceID._impl == first);
	}
}

} // namespace

void rgfxProtocolTests(const char *self)
{
	test_inline_bytes();
	test_inline_bytes_keep_room();
	test_inline_bytes_parallel();
	test_inline_bytes_managed();
	test_inline_bytes_managed_parallel();
	test_inline_bytes_without_region();
	test_commit_behind_an_untaken_buffer_fails();
	test_commit_behind_an_untaken_write_fails();
	test_commit_hands_its_publish_to_the_held();
	test_a_buffer_held_on_one_thread_goes_before_a_commit_on_another();
	test_a_publish_names_the_surfaces_its_buffer_writes();
	test_writes_are_named_before_a_program_can_be_told();
	rgfxRunFairShare(self, "--protocol-fair-share", "commit-counts-only-the-held-it-posted");
	test_doorbell_page_rings_at_its_first_byte();
	test_render_barriers();
	test_each_op_s_words();
	test_used_resources_kinds();
	test_compute_dispatch_type();
	test_compute_function_table_bindings();
	test_blit_copy_texture_to_texture();
	test_render_tile_size();
	test_trace_ids();
	test_shared_superclasses_show_one_kind();
	test_unrecognized_selectors_logged();
	test_framework_members();
	test_restart_in_opengl_pass();
	test_sample_positions();
	test_visibility_result_buffer();
	test_rasterization_rate_map_pass();
	test_color_attachment_mapping_pass();
	test_encoders_unsupported();
	test_command_buffer_and_queue_members();
	test_texture_members();
	test_shared_textures();
	test_shared_textures_on_a_host_without_them();
	test_buffer_members();
	test_heap_members();
	test_pipeline_state_members();
	test_library_members();
	test_argument_encoder_members();
	test_argument_encoder_query();
	test_argument_encoders_of_bindings();
	test_sampler_resource_ids();
	test_shared_event_wait();
	test_shared_event_wait_over_a_moved_clock();
	test_heap_sizes();
	test_surface_texture_alloc_sizes();
	test_queue_barrier_ops();
	test_a_release_waits_for_the_buffers_committed_before_it();
}

// A case rgfxRunFairShare runs in a process of its own (shell_tests --protocol-fair-share NAME): 0
// where it passed.
int rgfxProtocolFairShareCase(const char *name)
{
	if (std::strcmp(name, "commit-counts-only-the-held-it-posted") == 0) {
		test_commit_counts_only_the_held_it_posted();
		return 0;
	}
	std::fprintf(stderr, "no protocol fair-share case %s\n", name);
	return 2;
}
