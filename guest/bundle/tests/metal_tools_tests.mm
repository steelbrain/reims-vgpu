// The bundle's device inside Metal's own developer tools: the API validation layer, whose classes
// (MTLDebug*, MTLTools*) wrap the device's objects, and the GPU capture layer (CaptureMTL*). Each
// answers an app's calls, checks or records them, and sends the device's objects what it needs,
// members of Metal's base classes that no protocol names among them. A member they lack, or answer
// otherwise than Metal's own objects, ends the app at a correct call; the guest's apps meet it as
// soon as Xcode's scheme turns a tool on.
//   metal_tools_tests BUNDLE SHADERS
//     BUNDLE is the bundle of the test's own architecture, SHADERS the directory of the
//     repository's test metallibs (tests/shaders). RGFX_PIPELINE_REFUSALS is the metallib of
//     tests/pipeline_refusals.metal.
// Metal makes and wraps the device itself, as in a guest. The test finds this Mac's GPU driver and
// runs itself again, a process a case (`--case NAME DRIVER CLASS BUNDLE SHADERS`), with the
// variables that turn the tools on. The case answers the driver's initWithAcceleratorPort: with a
// device of the bundle's over a stand-in for the kext and the host: a region in plain memory, a
// create taken at once, and a thread that completes each command buffer and signals its shared
// events. No GPU work runs.
//   plain       the workload with no tool on, so a failure below is the tool's, and the errors
//               of the device's libraries
//   validation  a correct workload, and a description of each object. The layer ends the process
//               at anything it takes for a mistake, so the case passes where it reports none.
//   capturable  the workload with the capture layer loaded and no capture under way
//   capture     a capture of the workload to a .gputrace document
//   both        the same with the validation layer too
//   refusals    every creator of a pipeline state, with a device that makes the pipeline, refuses
//               it, and takes no create: with no tool on
// A case that ends otherwise than it should, or not within kSeconds, fails, with its output.
// Where this Mac has no Metal device, or its Metal wraps none for a tool, the test says so and
// fails: it checked nothing.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "RgfxCaps.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"
#include "../../kext/src/RgfxUserClientABI.hpp" // kRgfxSelectorMap
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK

extern char **environ;

// The creators no header declares, by the types Metal's own have.
@protocol UndeclaredCreators
- (id)newRenderPipelineStateWithMeshDescriptor:(id)descriptor error:(NSError **)error;
- (void)newRenderPipelineStateWithMeshDescriptor:(id)descriptor
                               completionHandler:(void (^)(id, NSError *))handler;
- (id)newComputePipelineStateWithDescriptor:(id)descriptor error:(NSError **)error;
- (void)newComputePipelineStateWithDescriptor:(id)descriptor
                            completionHandler:(void (^)(id, NSError *))handler;
- (id)newRenderPipelineStateWithTileDescriptor:(id)descriptor error:(NSError **)error;
- (void)newRenderPipelineStateWithTileDescriptor:(id)descriptor
                               completionHandler:(void (^)(id, NSError *))handler;
- (void)newPrecompiledComputePipelineStateWithDescriptor:(id)descriptor
                                                 options:(MTLPipelineOption)options
                                           pipelineCache:(id)cache
                                       completionHandler:(void (^)(id, id, NSError *))handler;
- (void)newPrecompiledRenderPipelineStateWithDescriptor:(id)descriptor
                                                options:(MTLPipelineOption)options
                                          pipelineCache:(id)cache
                                      completionHandler:(void (^)(id, id, NSError *))handler;
- (id)newComputePipelineStateWithImageFilterFunctionsSPI:(NSArray *)functions
                                 imageFilterFunctionInfo:(const void *)info
                                                   error:(NSError **)error;
@end

namespace {

constexpr unsigned kSeconds = 30;
constexpr uint64_t kRegionSize = 1ull << 30;

// --- the stand-in for the kext and the host ------------------------------------------------

uint8_t *g_region;
uint64_t g_nextBlock = RGFX_ALLOCATIONS_OFFSET;
std::mutex g_lock; // the blocks and the queues
RgfxReplyReader *g_replies;

bool allocBlock(void *, uint64_t size, uint64_t align, uint64_t *offset)
{
	std::lock_guard<std::mutex> hold(g_lock);
	const uint64_t to = align > 0x4000 ? align : 0x4000;
	const uint64_t at = (g_nextBlock + to - 1) / to * to;
	if (at + size > kRegionSize)
		return false;
	g_nextBlock = at + size;
	*offset = at;
	return true;
}

void releaseBlock(void *, uint64_t)
{
}

// A queue's rings, as its QUEUE_CREATE placed them, and the host's counts in them.
struct HostQueue {
	uint64_t submit, complete;
	uint32_t submitSize, completeSize;
	uint64_t consumed = 0, produced = 0;

	static uint64_t *count(uint64_t ring, size_t field)
	{
		return reinterpret_cast<uint64_t *>(g_region + ring + field);
	}

	void post(const void *message, uint32_t size)
	{
		uint8_t *data = g_region + complete + RGFX_RING_HEADER_SIZE;
		uint32_t at = static_cast<uint32_t>(produced) & (completeSize - 1);
		if (completeSize - at < size) {
			const uint32_t pad[2] = {RGFX_MSG_PAD, completeSize - at};
			std::memcpy(data + at, pad, sizeof(pad));
			produced += completeSize - at;
			at = 0;
		}
		std::memcpy(data + at, message, size);
		produced += size;
		__atomic_store_n(count(complete, offsetof(RgfxRingHeader, producer)), produced, __ATOMIC_RELEASE);
	}

	// Signals the shared events `message`, a COMMAND_BUFFER of `size` bytes, signals, then
	// completes it.
	void run(const uint8_t *message, uint32_t size)
	{
		RgfxCommandBuffer cb;
		std::memcpy(&cb, message, sizeof(cb));
		RgfxOpHeader op;
		for (uint32_t at = RGFX_COMMAND_BUFFER_OPS_OFFSET; at + sizeof(op) <= size; at += op.len) {
			std::memcpy(&op, message + at, sizeof(op));
			CHECK(op.len >= RGFX_OP_BODY_OFFSET && op.len <= size - at);
			if (op.tag != RGFX_OP_SIGNAL_EVENT)
				continue;
			RgfxOpEvent event;
			std::memcpy(&event, message + at + RGFX_OP_BODY_OFFSET, sizeof(event));
			RgfxEventSignalled signalled = {};
			signalled.header.type = RGFX_EVT_EVENT_SIGNALLED;
			signalled.header.size = sizeof(signalled);
			signalled.obj_id = event.event_obj_id;
			signalled.value = event.value;
			post(&signalled, sizeof(signalled));
		}
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = cb.header.seqno;
		done.cb_obj_id = cb.cb_obj_id;
		done.status = RGFX_CB_OK;
		post(&done, sizeof(done));
	}

	void take()
	{
		const uint64_t posted =
		    __atomic_load_n(count(submit, offsetof(RgfxRingHeader, producer)), __ATOMIC_ACQUIRE);
		while (consumed < posted) {
			const uint8_t *message =
			    g_region + submit + RGFX_RING_HEADER_SIZE + (consumed & (submitSize - 1));
			RgfxMsgHeader header;
			std::memcpy(&header, message, sizeof(header));
			if (header.type == RGFX_CMD_COMMAND_BUFFER)
				run(message, header.size);
			else
				CHECK(header.type == RGFX_MSG_PAD);
			consumed += header.size;
			__atomic_store_n(count(submit, offsetof(RgfxRingHeader, consumer)), consumed, __ATOMIC_RELEASE);
		}
	}
};

std::vector<HostQueue> &g_queues = *new std::vector<HostQueue>();

void runHost()
{
	for (;;) {
		{
			std::lock_guard<std::mutex> hold(g_lock);
			for (HostQueue &q : g_queues)
				q.take();
		}
		usleep(200);
	}
}

// What the host answers a library's create.
std::atomic<uint32_t> g_libraryStatus{RGFX_STATUS_OK};

// What becomes of a pipeline's create.
enum class Host {
	Makes,   // answered as a pipeline made
	Refuses, // answered as one the device refused, as a translation it does not make is
	Stopped, // not sent: the kext takes no message of a device that has stopped
};
std::atomic<Host> g_host{Host::Makes};

// The control ring's messages: a queue's rings are kept, a pipeline's create answered, and every
// other create taken, a library's answered g_libraryStatus.
bool takeControl(void *, const void *message, uint32_t, uint64_t *seqno, uint32_t *status)
{
	static std::atomic<uint64_t> last{0};
	*seqno = ++last;
	if (status != nullptr)
		*status = RGFX_STATUS_OK;
	RgfxMsgHeader header;
	std::memcpy(&header, message, sizeof(header));
	if (header.type == RGFX_CMD_LIBRARY_CREATE && status != nullptr)
		*status = g_libraryStatus;
	const bool compute = header.type == RGFX_CMD_COMPUTE_PIPELINE_CREATE;
	const bool mesh = header.type == RGFX_CMD_MESH_RENDER_PIPELINE_CREATE;
	const bool pipeline = compute || mesh || header.type == RGFX_CMD_RENDER_PIPELINE_CREATE;
	if (pipeline && g_host == Host::Stopped)
		return false;
	if (header.type == RGFX_CMD_QUEUE_CREATE) {
		RgfxQueueCreate create;
		std::memcpy(&create, message, sizeof(create));
		std::lock_guard<std::mutex> hold(g_lock);
		g_queues.push_back({create.submit_offset, create.complete_offset, create.submit_data_size,
		                    create.complete_data_size});
	} else if (pipeline) {
		RgfxPipelineReflection made = {};
		made.header.type = RGFX_EVT_PIPELINE_REFLECTION;
		made.header.size = sizeof(made);
		made.header.seqno = *seqno;
		// Each create names the pipeline first.
		std::memcpy(&made.obj_id, static_cast<const uint8_t *>(message) + sizeof(header),
		            sizeof(made.obj_id));
		if (g_host == Host::Refuses)
			made.status = RGFX_PIPELINE_REFUSED;
		made.max_total_threads_per_threadgroup = 1024;
		made.thread_execution_width = 32;
		made.kind = compute ? RGFX_PIPELINE_KIND_COMPUTE
		            : mesh  ? RGFX_PIPELINE_KIND_MESH
		                    : RGFX_PIPELINE_KIND_RENDER;
		made.flags = RGFX_PIPELINE_REFLECT_SUPPORT_ICB; // whether asked or not: more than an app needs
		g_replies->deliver(reinterpret_cast<const uint8_t *>(&made), sizeof(made));
	}
	return true;
}

// The caps of a plain desktop GPU: what the workload and the layers' checks read of them.
RgfxDeviceInfo deviceInfo()
{
	RgfxDeviceInfo info = {};
	info.version = RGFX_DEVICE_INFO_VERSION;
	info.name_len = 4;
	std::memcpy(info.name, "test", 4);
	for (int64_t family : {2002, 3001, 3002, 3003}) { // Mac2, Common1 to Common3
		info.family_values[info.family_count] = family;
		info.family_answers[info.family_count++] = 1;
	}
	for (uint64_t &size : info.sizes)
		size = 1; // the argument buffers' tier 2 among them
	info.sizes[kRgfxSizeRecommendedMaxWorkingSetSize] = 8ull << 30;
	info.sizes[kRgfxSizeMaxBufferLength] = 1ull << 30;
	for (uint64_t &limit : info.limits)
		limit = 1024;
	for (uint64_t &threads : info.max_threads_per_threadgroup)
		threads = 1024;
	for (uint8_t &answer : info.sample_counts)
		answer = 1;
	for (uint8_t &answer : info.primitive_types)
		answer = 1;
	info.linear_row_alignment = 256;
	info.min_linear_alignment_bgra8 = 256;
	return info;
}

// The instance variable `name` of `device`, one of the bundle's class.
template <typename T> T &ivar(id device, const char *name)
{
	Ivar found = class_getInstanceVariable(object_getClass(device), name);
	if (found == nullptr) {
		std::fprintf(stderr, "metal_tools_tests: RgfxMetalDevice has no %s\n", name);
		std::abort();
	}
	return *reinterpret_cast<T *>(static_cast<uint8_t *>((__bridge void *)device) + ivar_getOffset(found));
}

// A device of the bundle's class over the stand-in: what its initWithAcceleratorPort: sets up over
// the kext, as far as the workload needs it, and Metal's base device set up as its own does.
id makeDevice()
{
	void *mapped = mmap(nullptr, kRegionSize, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
	CHECK(mapped != MAP_FAILED);
	g_region = static_cast<uint8_t *>(mapped);
	id device = class_createInstance(objc_getClass("RgfxMetalDevice"), 0);
	struct objc_super base = {device, objc_getClass("_MTLDevice")};
	((id(*)(struct objc_super *, SEL))objc_msgSendSuper)(&base, @selector(init));

	RgfxCaps &caps = ivar<RgfxCaps>(device, "_caps");
	CHECK(caps.load(deviceInfo()));
	const uint64_t features[3] = {
	    RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS | RGFX_FEATURE_MESH_PIPELINES, 0, kRgfxSelectorMap};
	CHECK(caps.takeFeatures(0, 3, features));
	RgfxIdSpace &ids = ivar<RgfxIdSpace>(device, "_ids");
	ids.setBases(1ull << RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_CONTEXT_VA_BASE, RGFX_CONTEXT_VA_UNIT);
	auto *region = new RgfxRegion(g_region, kRegionSize);
	region->setBlockSource(&allocBlock, &releaseBlock, nullptr);
	g_replies = new RgfxReplyReader();
	auto *control = new RgfxRingWriter(&takeControl, nullptr, 0x10000);
	auto *serializer = new RgfxSerializer(*control, ids);
	auto *source = new RgfxRegionSlabSource(*region, *serializer);
	ivar<RgfxRegion *>(device, "_region") = region;
	ivar<RgfxReplyReader *>(device, "_replyReader") = g_replies;
	ivar<RgfxSerializer *>(device, "_serializer") = serializer;
	ivar<std::unique_ptr<RgfxSlabs>>(device, "_slabs").reset(new RgfxSlabs(*source));
	id cache = ((id(*)(id, SEL, id, RgfxSerializer *))objc_msgSend)(
	    [objc_getClass("RgfxStateCache") alloc], sel_registerName("initWithDevice:serializer:"), device,
	    serializer);
	object_setIvar(device, class_getInstanceVariable(object_getClass(device), "_stateCache"), cache);
	CFRetain((__bridge CFTypeRef)cache); // object_setIvar keeps none
	CFRetain((__bridge CFTypeRef)device);

	for (const char *set : {"initGPUFamilySupport", "initFeatureQueries", "initLimits"}) {
		if ([device respondsToSelector:sel_registerName(set)])
			((void (*)(id, SEL))objc_msgSend)(device, sel_registerName(set));
	}
	std::thread(runHost).detach();
	return device;
}

// --- the workload --------------------------------------------------------------------------

id<MTLFunction> function(id<MTLDevice> device, NSString *shaders, NSString *file, NSString *name)
{
	NSString *path = [shaders stringByAppendingPathComponent:file];
	NSError *error = nil;
	id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
	id<MTLFunction> made = [library newFunctionWithName:name];
	if (made == nil)
		std::fprintf(stderr, "no function %s of %s: %s\n", name.UTF8String, path.UTF8String,
		             error.description.UTF8String ?: "");
	CHECK(made != nil);
	return made;
}

// Three command buffers, one of each of the queue's makers, that blit, compute and draw, wait on
// and signal events, and are labelled and grouped as an app's are. Every use is a correct one.
void runWorkload(id<MTLDevice> device, NSString *shaders, bool describe)
{
	NSError *error = nil;
	id<MTLCommandQueue> queue = [device newCommandQueue];
	CHECK(queue != nil);
	queue.label = @"queue";
	id<MTLBuffer> buffer = [device newBufferWithLength:0x4000 options:MTLResourceStorageModeShared];
	id<MTLBuffer> gpu = [device newBufferWithLength:0x4000 options:MTLResourceStorageModePrivate];
	buffer.label = @"shared buffer";
	std::memset(buffer.contents, 1, 0x4000);

	MTLTextureDescriptor *shape =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:32
	                                                      height:32
	                                                   mipmapped:NO];
	shape.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	shape.storageMode = MTLStorageModePrivate;
	id<MTLTexture> target = [device newTextureWithDescriptor:shape];
	target.label = @"target";
	id<MTLTexture> view = [target newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
	id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
	id<MTLDepthStencilState> depth =
	    [device newDepthStencilStateWithDescriptor:[MTLDepthStencilDescriptor new]];
	id<MTLFence> fence = [device newFence];
	id<MTLEvent> event = [device newEvent];
	id<MTLSharedEvent> shared = [device newSharedEvent];

	id<MTLFunction> kernel = function(device, shaders, @"compute_add.metallib", @"add_one");
	id<MTLComputePipelineState> compute = [device newComputePipelineStateWithFunction:kernel error:&error];
	CHECK(compute != nil);
	MTLRenderPipelineDescriptor *pipeline = [MTLRenderPipelineDescriptor new];
	pipeline.vertexFunction = function(device, shaders, @"vert.metallib", @"tri_vert");
	pipeline.fragmentFunction = function(device, shaders, @"frag.metallib", @"tri_frag");
	pipeline.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> render = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
	CHECK(render != nil);

	for (uint64_t frame = 1; frame <= 3; frame++) {
		@autoreleasepool {
			id<MTLCommandBuffer> cb = frame == 1   ? [queue commandBuffer]
			                          : frame == 2 ? [queue commandBufferWithUnretainedReferences]
			                                       : [queue commandBufferWithDescriptor:
			                                                    [MTLCommandBufferDescriptor new]];
			CHECK(cb != nil);
			cb.label = @"frame";

			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit pushDebugGroup:@"copies"];
			[blit fillBuffer:buffer range:NSMakeRange(0, 0x1000) value:7];
			[blit copyFromBuffer:buffer sourceOffset:0 toBuffer:gpu destinationOffset:0 size:0x4000];
			[blit updateFence:fence];
			[blit popDebugGroup];
			[blit endEncoding];

			id<MTLComputeCommandEncoder> dispatch = [cb computeCommandEncoder];
			[dispatch waitForFence:fence];
			[dispatch setComputePipelineState:compute];
			[dispatch setBuffer:buffer offset:0 atIndex:0];
			[dispatch setBuffer:gpu offset:0 atIndex:1];
			[dispatch dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[dispatch endEncoding];

			[cb encodeSignalEvent:event value:frame];
			[cb encodeWaitForEvent:event value:frame];

			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = target;
			pass.colorAttachments[0].loadAction = MTLLoadActionClear;
			pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> draw = [cb renderCommandEncoderWithDescriptor:pass];
			[draw setRenderPipelineState:render];
			[draw setDepthStencilState:depth];
			[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[draw endEncoding];

			id<MTLParallelRenderCommandEncoder> parallel =
			    [cb parallelRenderCommandEncoderWithDescriptor:pass];
			draw = [parallel renderCommandEncoder];
			[draw setRenderPipelineState:render];
			[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[draw endEncoding];
			[parallel endEncoding];
			[cb encodeSignalEvent:shared value:frame];

			dispatch_semaphore_t ran = dispatch_semaphore_create(0);
			[cb addScheduledHandler:^(id<MTLCommandBuffer>) {}];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
				CHECK(done.status == MTLCommandBufferStatusCompleted);
				dispatch_semaphore_signal(ran);
			}];
			[cb commit];
			[cb waitUntilCompleted];
			CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
			CHECK(dispatch_semaphore_wait(ran, DISPATCH_TIME_NOW) == 0);
		}
	}
	CHECK(shared.signaledValue == 3);
	if (!describe)
		return;

	// What a debugger prints of each object, and the layer in its reports: the buffer's and the
	// texture's own words, asked of them through the layer's.
	for (id object in @[ queue, sampler, depth, fence, event, shared, compute, render, kernel ])
		CHECK([object description].length != 0);
	CHECK([buffer.description containsString:@"label = shared buffer"]);
	CHECK([buffer.description containsString:@"\n    length = 16384"]);
	CHECK([buffer.description containsString:@"\n    storageMode = MTLStorageModeShared"]);
	for (NSString *field in @[
		     @"label = target", @"textureType = MTLTextureType2D", @"pixelFormat = MTLPixelFormatRGBA8Unorm",
		     @"width = 32", @"storageMode = MTLStorageModePrivate", @"parentTexture = <null>"
	     ])
		CHECK([target.description containsString:[@"\n    " stringByAppendingString:field]]);
	CHECK([view.description containsString:@"\n        label = target"]); // its parent's, further in
}

// Commits `cb` and waits for it: it must complete with no error.
void finish(id<MTLCommandBuffer> cb)
{
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
}

// The other objects an app makes, each used once: a heap and its resources, a texture view, a
// multisample pass with a depth attachment, an indirect command buffer, a concurrent dispatch, a
// buffer over the app's memory and, on an Apple GPU, a residency set.
void runObjects(id<MTLDevice> device, NSString *shaders)
{
	NSError *error = nil;
	id<MTLCommandQueue> queue = [device newCommandQueue];
	MTLHeapDescriptor *heapShape = [MTLHeapDescriptor new];
	heapShape.size = 1 << 22;
	heapShape.storageMode = MTLStorageModePrivate;
	heapShape.hazardTrackingMode = MTLHazardTrackingModeTracked;
	id<MTLHeap> heap = [device newHeapWithDescriptor:heapShape];
	heap.label = @"heap";
	id<MTLBuffer> heapBuffer = [heap newBufferWithLength:0x1000 options:MTLResourceStorageModePrivate];
	MTLTextureDescriptor *shape =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:YES];
	shape.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	shape.storageMode = MTLStorageModePrivate;
	id<MTLTexture> heapTexture = [heap newTextureWithDescriptor:shape];
	CHECK(heapBuffer != nil && heapTexture != nil);
	id<MTLTexture> view = [heapTexture newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
	                                                     textureType:MTLTextureType2D
	                                                          levels:NSMakeRange(0, 1)
	                                                          slices:NSMakeRange(0, 1)];
	CHECK(view.parentTexture != nil);

	shape.mipmapLevelCount = 1;
	shape.textureType = MTLTextureType2DMultisample;
	shape.sampleCount = 4;
	shape.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> samples = [device newTextureWithDescriptor:shape];
	shape.pixelFormat = MTLPixelFormatDepth32Float;
	id<MTLTexture> depth = [device newTextureWithDescriptor:shape];
	MTLRenderPipelineDescriptor *pipeline = [MTLRenderPipelineDescriptor new];
	pipeline.vertexFunction = function(device, shaders, @"vert.metallib", @"tri_vert");
	pipeline.fragmentFunction = function(device, shaders, @"frag.metallib", @"tri_frag");
	pipeline.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	pipeline.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	pipeline.rasterSampleCount = 4;
	pipeline.supportIndirectCommandBuffers = YES;
	id<MTLRenderPipelineState> render = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
	CHECK(render != nil);
	MTLIndirectCommandBufferDescriptor *commands = [MTLIndirectCommandBufferDescriptor new];
	commands.commandTypes = MTLIndirectCommandTypeDraw;
	commands.inheritBuffers = YES;
	commands.inheritPipelineState = YES;
	id<MTLIndirectCommandBuffer> indirect =
	    [device newIndirectCommandBufferWithDescriptor:commands maxCommandCount:1 options:0];
	CHECK(indirect != nil);
	[[indirect indirectRenderCommandAtIndex:0] drawPrimitives:MTLPrimitiveTypeTriangle
	                                              vertexStart:0
	                                              vertexCount:3
	                                            instanceCount:1
	                                             baseInstance:0];

	id<MTLCommandBuffer> cb = [queue commandBuffer];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = samples;
	pass.colorAttachments[0].resolveTexture = heapTexture;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
	pass.depthAttachment.texture = depth;
	pass.depthAttachment.loadAction = MTLLoadActionClear;
	id<MTLRenderCommandEncoder> draw = [cb renderCommandEncoderWithDescriptor:pass];
	[draw setRenderPipelineState:render];
	[draw setViewport:(MTLViewport){0, 0, 64, 64, 0, 1}];
	[draw setScissorRect:(MTLScissorRect){0, 0, 64, 64}];
	[draw insertDebugSignpost:@"draws"];
	[draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:2];
	[draw executeCommandsInBuffer:indirect withRange:NSMakeRange(0, 1)];
	[draw endEncoding];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit generateMipmapsForTexture:heapTexture];
	[blit fillBuffer:heapBuffer range:NSMakeRange(0, 0x1000) value:0];
	[blit resetCommandsInBuffer:indirect withRange:NSMakeRange(0, 1)];
	[blit endEncoding];
	finish(cb);

	id<MTLFunction> kernel = function(device, shaders, @"compute_add.metallib", @"add_one");
	id<MTLComputePipelineState> compute = [device newComputePipelineStateWithFunction:kernel error:&error];
	id<MTLBuffer> out = [device newBufferWithLength:0x1000 options:0];
	CHECK(compute != nil && out != nil);
	cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> dispatch =
	    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	[dispatch setComputePipelineState:compute];
	[dispatch setBuffer:out offset:0 atIndex:0];
	[dispatch setBuffer:heapBuffer offset:0 atIndex:1];
	[dispatch useHeap:heap];
	[dispatch useResource:heapBuffer usage:MTLResourceUsageRead];
	[dispatch memoryBarrierWithScope:MTLBarrierScopeBuffers];
	[dispatch dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[dispatch endEncoding];
	finish(cb);

	const size_t page = static_cast<size_t>(getpagesize());
	id<MTLBuffer> own = [device newBufferWithBytesNoCopy:valloc(page)
	                                              length:page
	                                             options:0
	                                         deallocator:^(void *bytes, NSUInteger) { std::free(bytes); }];
	CHECK(own != nil);
#if defined(__arm64__)
	// The x86-64 device makes none, as the x86 Macs do. The validation layer ends the process at
	// the ask on a device of no Apple family, which the arm64 device is too.
	if (getenv("MTL_DEBUG_LAYER") != nullptr)
		return;
	if (@available(macOS 15, *)) {
		id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
		                                                          error:&error];
		CHECK(set != nil);
		[set addAllocation:out];
		[set commit];
		cb = [queue commandBuffer];
		[cb useResidencySet:set];
		finish(cb);
	}
#endif
}

// The files of the capture at `url` that hold its calls and its objects, none empty.
void checkDocument(NSURL *url)
{
	NSFileManager *files = NSFileManager.defaultManager;
	for (NSString *name in @[ @"capture", @"index", @"metadata", @"store0" ]) {
		NSString *path = [url.path stringByAppendingPathComponent:name];
		const uint64_t size = [files attributesOfItemAtPath:path error:nil].fileSize;
		std::printf("  %s: %llu bytes\n", name.UTF8String, (unsigned long long)size);
		CHECK(size != 0);
	}
}

// The errors of a library that cannot be made are Metal's own, by domain, code and words, as an app
// may tell a library that is not there from one that does not read by them. Each step's answer was
// measured on macOS 27.0.1, the M3 Max (tools/oracle/oracle_errors.m, libraries).
void runLibraryErrors(id<MTLDevice> device)
{
	const auto is = [](const char *what, id<MTLLibrary> made, NSError *error, MTLLibraryError code,
	                   NSString *words) {
		const bool same = made == nil && [error.domain isEqualToString:MTLLibraryErrorDomain] &&
		                  error.code == static_cast<NSInteger>(code) &&
		                  [error.userInfo isEqual:@{NSLocalizedDescriptionKey : words}];
		if (!same)
			std::fprintf(stderr, "metal_tools_tests: a library of %s: %s\n", what,
			             error.description.UTF8String ?: "no error");
		CHECK(same);
	};
	NSError *error = nil;
	dispatch_data_t none = nil;
	id<MTLLibrary> made = [device newLibraryWithData:(dispatch_data_t _Nonnull)none error:&error];
	is("nil data", made, error, MTLLibraryErrorUnsupported, @"data should not be null");

	NSBundle *bare = [NSBundle bundleForClass:NSObject.class];
	error = nil;
	made = [device newDefaultLibraryWithBundle:bare error:&error];
	is("a bundle that holds none", made, error, MTLLibraryErrorFileNotFound, @"no default library was found");
	CHECK([device newDefaultLibraryWithBundle:bare error:nil] == nil && [device newDefaultLibrary] == nil);

	g_libraryStatus = RGFX_STATUS_REFUSED;
	const uint8_t zeros[64] = {};
	const struct {
		const char *what;
		size_t length;
		NSString *words;
	} cases[] = {
	    {"64 zeros", sizeof zeros, @"Invalid library file"},
	    {"no bytes", 0, @"Invalid library file (unexpected end of file)"},
	};
	for (const auto &c : cases) {
		error = nil;
		made = [device newLibraryWithData:dispatch_data_create(zeros, c.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
		                            error:&error];
		is(c.what, made, error, MTLLibraryErrorUnsupported, c.words);
	}
	NSURL *file = [NSURL fileURLWithPath:[NSTemporaryDirectory()
	                                         stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	CHECK([[NSData dataWithBytes:zeros length:sizeof zeros] writeToURL:file atomically:NO]);
	error = nil;
	made = [device newLibraryWithURL:file error:&error];
	is("a file of 64 zeros", made, error, MTLLibraryErrorUnsupported, @"Invalid library file");
	[NSFileManager.defaultManager removeItemAtURL:file error:nil];

	// A create the host did not carry out says nothing of the bytes: not Metal's error of a bad file,
	// by which an app may delete its cache.
	g_libraryStatus = RGFX_STATUS_INVALID_ARGUMENT;
	error = nil;
	made = [device newLibraryWithData:dispatch_data_create(zeros, sizeof zeros, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
	                            error:&error];
	CHECK(made == nil && [error.domain isEqualToString:@"RgfxMetalErrorDomain"]);
	g_libraryStatus = RGFX_STATUS_OK;
}

// --- the refusals of every creator of a pipeline state -------------------------------------

// What one creator answered: `calls` how often its handler ran, 1 for a creator that returns its
// answer. Kept to the case's end, as a handler called again is what `calls` is there to show.
struct Answer {
	std::atomic<int> calls{0};
	id state;
	NSError *error;
	id reflection;

	void take(id made, NSError *why, id reflected)
	{
		state = made;
		error = why;
		reflection = reflected;
		calls++;
	}
};

// A creator of the device's by its selector, a call of it, and whether the device is asked for the
// pipeline the call names.
struct Creator {
	const char *selector;
	bool makes;
	std::function<void(Answer *)> call;
};

std::vector<Creator> creators(id<MTLDevice> device, NSString *shaders)
{
	const id<UndeclaredCreators> spi = (id<UndeclaredCreators>)device;
	const id<MTLFunction> kernel = function(device, shaders, @"compute_add.metallib", @"add_one");
	const char *stages = getenv("RGFX_PIPELINE_REFUSALS");
	CHECK(stages != nullptr);
	NSString *meshFile = @(stages).lastPathComponent;
	NSString *meshShaders = @(stages).stringByDeletingLastPathComponent;

	MTLComputePipelineDescriptor *compute = [MTLComputePipelineDescriptor new];
	compute.computeFunction = kernel;
	MTLRenderPipelineDescriptor *render = [MTLRenderPipelineDescriptor new];
	render.vertexFunction = function(device, shaders, @"vert.metallib", @"tri_vert");
	render.fragmentFunction = function(device, shaders, @"frag.metallib", @"tri_frag");
	render.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	MTLMeshRenderPipelineDescriptor *mesh = [MTLMeshRenderPipelineDescriptor new];
	mesh.objectFunction = function(device, meshShaders, meshFile, @"refused_object");
	mesh.meshFunction = function(device, meshShaders, meshFile, @"refused_mesh");
	mesh.fragmentFunction = function(device, meshShaders, meshFile, @"refused_fragment");
	mesh.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	MTLTileRenderPipelineDescriptor *tile = [MTLTileRenderPipelineDescriptor new];
	tile.tileFunction = kernel;
	tile.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;

	// Archives: one that has the pipelines, whose hit is no answer of the device's, and one that has
	// none. No archive takes a mesh pipeline (RgfxBinaryArchive.mm).
	NSError *error = nil;
	MTLBinaryArchiveDescriptor *empty = [MTLBinaryArchiveDescriptor new];
	id<MTLBinaryArchive> full = [device newBinaryArchiveWithDescriptor:empty error:&error];
	id<MTLBinaryArchive> bare = [device newBinaryArchiveWithDescriptor:empty error:&error];
	CHECK(full != nil && bare != nil);
	CHECK([full addComputePipelineFunctionsWithDescriptor:compute error:&error]);
	CHECK([full addRenderPipelineFunctionsWithDescriptor:render error:&error]);

	const MTLPipelineOption reflect =
	    MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;
	const MTLPipelineOption onlyArchived = reflect | MTLPipelineOptionFailOnBinaryArchiveMiss;
	std::vector<Creator> all = {
	    {"newComputePipelineStateWithFunction:error:", true,
	     [=](Answer *a) {
		     NSError *why = nil;
		     id made = [device newComputePipelineStateWithFunction:kernel error:&why];
		     a->take(made, why, nil);
	     }},
	    {"newComputePipelineStateWithFunction:options:reflection:error:", true,
	     [=](Answer *a) {
		     NSError *why = nil;
		     MTLComputePipelineReflection *reflection = nil;
		     id made = [device newComputePipelineStateWithFunction:kernel
		                                                   options:reflect
		                                                reflection:&reflection
		                                                     error:&why];
		     a->take(made, why, reflection);
	     }},
	    {"newComputePipelineStateWithFunction:completionHandler:", true,
	     [=](Answer *a) {
		     [device newComputePipelineStateWithFunction:kernel
		                               completionHandler:^(id made, NSError *why) { a->take(made, why, nil); }];
	     }},
	    {"newComputePipelineStateWithFunction:options:completionHandler:", true,
	     [=](Answer *a) {
		     [device newComputePipelineStateWithFunction:kernel
		                                         options:reflect
		                               completionHandler:^(id made, id reflection, NSError *why) {
			                               a->take(made, why, reflection);
		                               }];
	     }},
	    {"newRenderPipelineStateWithDescriptor:error:", true,
	     [=](Answer *a) {
		     NSError *why = nil;
		     id made = [device newRenderPipelineStateWithDescriptor:render error:&why];
		     a->take(made, why, nil);
	     }},
	    {"newRenderPipelineStateWithDescriptor:completionHandler:", true,
	     [=](Answer *a) {
		     [device newRenderPipelineStateWithDescriptor:render
		                                completionHandler:^(id made, NSError *why) { a->take(made, why, nil); }];
	     }},
	    {"newComputePipelineStateWithDescriptor:error:", true,
	     [=](Answer *a) {
		     NSError *why = nil;
		     id made = [spi newComputePipelineStateWithDescriptor:compute error:&why];
		     a->take(made, why, nil);
	     }},
	    {"newComputePipelineStateWithDescriptor:completionHandler:", true,
	     [=](Answer *a) {
		     [spi newComputePipelineStateWithDescriptor:compute
		                              completionHandler:^(id made, NSError *why) { a->take(made, why, nil); }];
	     }},
	    {"newRenderPipelineStateWithMeshDescriptor:error:", true,
	     [=](Answer *a) {
		     NSError *why = nil;
		     id made = [spi newRenderPipelineStateWithMeshDescriptor:mesh error:&why];
		     a->take(made, why, nil);
	     }},
	    {"newRenderPipelineStateWithMeshDescriptor:completionHandler:", true,
	     [=](Answer *a) {
		     [spi newRenderPipelineStateWithMeshDescriptor:mesh
		                                 completionHandler:^(id made, NSError *why) { a->take(made, why, nil); }];
	     }},
	    {"newRenderPipelineStateWithTileDescriptor:error:", false,
	     [=](Answer *a) {
		     NSError *why = nil;
		     id made = [spi newRenderPipelineStateWithTileDescriptor:tile error:&why];
		     a->take(made, why, nil);
	     }},
	    {"newRenderPipelineStateWithTileDescriptor:completionHandler:", false,
	     [=](Answer *a) {
		     [spi newRenderPipelineStateWithTileDescriptor:tile
		                                 completionHandler:^(id made, NSError *why) { a->take(made, why, nil); }];
	     }},
	    {"newRenderPipelineStateWithTileDescriptor:options:reflection:error:", false,
	     [=](Answer *a) {
		     NSError *why = nil;
		     MTLRenderPipelineReflection *reflection = nil;
		     id made = [device newRenderPipelineStateWithTileDescriptor:tile
		                                                        options:reflect
		                                                     reflection:&reflection
		                                                          error:&why];
		     a->take(made, why, reflection);
	     }},
	    {"newRenderPipelineStateWithTileDescriptor:options:completionHandler:", false,
	     [=](Answer *a) {
		     [device newRenderPipelineStateWithTileDescriptor:tile
		                                              options:reflect
		                                    completionHandler:^(id made, id reflection, NSError *why) {
			                                    a->take(made, why, reflection);
		                                    }];
	     }},
	    {"newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:", false,
	     [=](Answer *a) {
		     // Of functions Core Image's linker takes none of: a link it makes becomes the create of
		     // newComputePipelineStateWithFunction:error:.
		     NSError *why = nil;
		     id made = [spi newComputePipelineStateWithImageFilterFunctionsSPI:@[]
		                                               imageFilterFunctionInfo:nullptr
		                                                                 error:&why];
		     a->take(made, why, nil);
	     }},
	};
	// The forms with options: of a descriptor that names no archive, of one whose archive has the
	// pipeline, and of one whose archive lacks it, which makes none whatever the device would do.
	for (id<MTLBinaryArchive> archive : {(id<MTLBinaryArchive>)nil, full, bare}) {
		const bool makes = archive != bare;
		const MTLPipelineOption options = archive == nil ? reflect : onlyArchived;
		const MTLPipelineOption meshOptions = archive == bare ? onlyArchived : reflect;
		MTLComputePipelineDescriptor *c = [compute copy];
		MTLRenderPipelineDescriptor *r = [render copy];
		MTLMeshRenderPipelineDescriptor *m = [mesh copy];
		if (archive != nil) {
			c.binaryArchives = @[ archive ];
			r.binaryArchives = @[ archive ];
			m.binaryArchives = @[ archive ];
		}
		const std::vector<Creator> forms = {
		    {"newComputePipelineStateWithDescriptor:options:reflection:error:", makes,
		     [=](Answer *a) {
			     NSError *why = nil;
			     MTLComputePipelineReflection *reflection = nil;
			     id made = [device newComputePipelineStateWithDescriptor:c
			                                                     options:options
			                                                  reflection:&reflection
			                                                       error:&why];
			     a->take(made, why, reflection);
		     }},
		    {"newComputePipelineStateWithDescriptor:options:completionHandler:", makes,
		     [=](Answer *a) {
			     [device newComputePipelineStateWithDescriptor:c
			                                           options:options
			                                 completionHandler:^(id made, id reflection, NSError *why) {
				                                 a->take(made, why, reflection);
			                                 }];
		     }},
		    {"newRenderPipelineStateWithDescriptor:options:reflection:error:", makes,
		     [=](Answer *a) {
			     NSError *why = nil;
			     MTLRenderPipelineReflection *reflection = nil;
			     id made = [device newRenderPipelineStateWithDescriptor:r
			                                                    options:options
			                                                 reflection:&reflection
			                                                      error:&why];
			     a->take(made, why, reflection);
		     }},
		    {"newRenderPipelineStateWithDescriptor:options:completionHandler:", makes,
		     [=](Answer *a) {
			     [device newRenderPipelineStateWithDescriptor:r
			                                          options:options
			                                completionHandler:^(id made, id reflection, NSError *why) {
				                                a->take(made, why, reflection);
			                                }];
		     }},
		    {"newRenderPipelineStateWithMeshDescriptor:options:reflection:error:", makes,
		     [=](Answer *a) {
			     NSError *why = nil;
			     MTLRenderPipelineReflection *reflection = nil;
			     id made = [device newRenderPipelineStateWithMeshDescriptor:m
			                                                        options:meshOptions
			                                                     reflection:&reflection
			                                                          error:&why];
			     a->take(made, why, reflection);
		     }},
		    {"newRenderPipelineStateWithMeshDescriptor:options:completionHandler:", makes,
		     [=](Answer *a) {
			     [device newRenderPipelineStateWithMeshDescriptor:m
			                                              options:meshOptions
			                                    completionHandler:^(id made, id reflection, NSError *why) {
				                                    a->take(made, why, reflection);
			                                    }];
		     }},
		    {"newPrecompiledComputePipelineStateWithDescriptor:options:pipelineCache:completionHandler:", makes,
		     [=](Answer *a) {
			     [spi newPrecompiledComputePipelineStateWithDescriptor:c
			                                                   options:options
			                                             pipelineCache:nil
			                                         completionHandler:^(id made, id reflection, NSError *why) {
				                                         a->take(made, why, reflection);
			                                         }];
		     }},
		    {"newPrecompiledRenderPipelineStateWithDescriptor:options:pipelineCache:completionHandler:", makes,
		     [=](Answer *a) {
			     [spi newPrecompiledRenderPipelineStateWithDescriptor:r
			                                                  options:options
			                                            pipelineCache:nil
			                                        completionHandler:^(id made, id reflection, NSError *why) {
				                                        a->take(made, why, reflection);
			                                        }];
		     }},
		};
		all.insert(all.end(), forms.begin(), forms.end());
	}
	return all;
}

// Every way an app can ask the device for a pipeline state answers a refusal as Metal does: no
// state, no reflection, an error that says why, and the handler called, once. An app given neither
// a state nor an error waits for ever or goes on without its pipeline, and one called twice frees
// what it holds twice.
void runPipelineRefusals(id<MTLDevice> device, NSString *shaders)
{
	const std::vector<Creator> all = creators(device, shaders);

	// A creator the device gains is one of them, or fails here.
	std::set<std::string> known, has;
	for (const Creator &c : all)
		known.insert(c.selector);
	unsigned count = 0;
	Method *methods = class_copyMethodList(object_getClass(device), &count);
	for (unsigned i = 0; i < count; i++) {
		const std::string name = sel_getName(method_getName(methods[i]));
		if (name.compare(0, 3, "new") == 0 && name.find("PipelineStateWith") != std::string::npos)
			has.insert(name);
	}
	std::free(methods);
	for (const std::string &name : has) {
		if (known.count(name) == 0)
			std::fprintf(stderr, "metal_tools_tests: no call of -%s here\n", name.c_str());
	}
	CHECK(known == has);

	const struct {
		const char *name;
		Host host;
		NSInteger code;  // RgfxMetalErrorCode's
		NSString *words; // in the error's description
	} hosts[] = {
	    {"makes it", Host::Makes, 0, @""},
	    {"refuses it", Host::Refuses, 5, @"the device refused the pipeline"},
	    {"has stopped", Host::Stopped, 2, @"the device took no create, as it has stopped"},
	};
	int failed = 0;
	for (const auto &h : hosts) {
		g_host = h.host;
		std::vector<std::unique_ptr<Answer>> answers;
		for (const Creator &c : all) {
			answers.push_back(std::make_unique<Answer>());
			@autoreleasepool {
				c.call(answers.back().get());
			}
			while (answers.back()->calls == 0) // the case's alarm ends one never called
				usleep(200);
		}
		usleep(200'000); // for a second call
		int wrong = 0;
		for (size_t i = 0; i < all.size(); i++) {
			const Creator &c = all[i];
			const Answer &a = *answers[i];
			const bool made = c.makes && h.host == Host::Makes;
			bool same = a.calls == 1 && (a.state != nil) == made && (a.error == nil) == made;
			if (!made)
				same = same && a.reflection == nil && a.error.localizedDescription.length != 0;
			if (h.host != Host::Makes && c.makes)
				same = same && [a.error.domain isEqualToString:@"RgfxMetalErrorDomain"] && a.error.code == h.code &&
				       [a.error.localizedDescription containsString:h.words];
			if (same)
				continue;
			wrong++;
			std::fprintf(stderr, "metal_tools_tests: where the device %s, -%s: %d calls, %s state, %s\n", h.name,
			             c.selector, a.calls.load(), a.state != nil ? "a" : "no",
			             a.error.description.UTF8String ?: "no error");
		}
		std::printf("  where the device %s: %zu creators, %d wrong\n", h.name, all.size(), wrong);
		failed += wrong;
	}
	CHECK(failed == 0);
	g_host = Host::Makes;
}

// One case, in its own process: main's `--case NAME DRIVER CLASS BUNDLE SHADERS`.
int runCase(const std::string &name, const char *driver, const char *driverClass, const char *bundle,
            NSString *shaders)
{
	alarm(kSeconds);
	if (dlopen(driver, RTLD_NOW) == nullptr || dlopen(bundle, RTLD_NOW) == nullptr) {
		std::fprintf(stderr, "metal_tools_tests: %s\n", dlerror());
		return 1;
	}
	__block int made = 0;
	id (^create)(id, mach_port_t) = ^id(id, mach_port_t) {
		made++;
		return makeDevice();
	};
	class_replaceMethod(objc_getClass(driverClass), sel_registerName("initWithAcceleratorPort:"),
	                    imp_implementationWithBlock(create), "@@:I");
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	const bool wrapped = [(id)device class] != objc_getClass("RgfxMetalDevice");
	std::printf("  the device: %s\n", object_getClassName(device));
	CHECK(made == 1);
	CHECK(wrapped == (name != "plain" && name != "refusals"));
	if (name == "refusals") {
		runPipelineRefusals(device, shaders);
		std::fflush(nullptr);
		_exit(0);
	}

	const bool captures = name == "capture" || name == "both";
	NSURL *document = nil;
	MTLCaptureManager *manager = MTLCaptureManager.sharedCaptureManager;
	if (captures) {
		document = [NSURL fileURLWithPath:[NSTemporaryDirectory()
		                                      stringByAppendingPathComponent:[NSString
		                                          stringWithFormat:@"%@.gputrace", NSUUID.UUID.UUIDString]]];
		CHECK([manager supportsDestination:MTLCaptureDestinationGPUTraceDocument]);
		MTLCaptureDescriptor *capture = [MTLCaptureDescriptor new];
		capture.captureObject = device;
		capture.destination = MTLCaptureDestinationGPUTraceDocument;
		capture.outputURL = document;
		NSError *error = nil;
		const BOOL started = [manager startCaptureWithDescriptor:capture error:&error];
		if (!started)
			std::fprintf(stderr, "startCapture: %s\n", error.description.UTF8String ?: "");
		CHECK(started);
	}
	runWorkload(device, shaders, name == "validation");
	runObjects(device, shaders);
	if (!wrapped)
		runLibraryErrors(device);
	if (captures) {
		[manager stopCapture];
		CHECK(!manager.isCapturing);
		checkDocument(document);
		[NSFileManager.defaultManager removeItemAtURL:document error:nil];
	}
	std::fflush(nullptr);
	_exit(0); // the host's thread still runs
}

struct Case {
	const char *name;
	std::vector<std::string> variables;
};

// Runs `c` in a process of its own, with none of this process's Metal variables; whether it passed.
bool passes(const char *self, const Case &c, const std::string &driver, const std::string &driverClass,
            const char *bundle, const char *shaders)
{
	std::vector<std::string> variables = c.variables;
	for (char **e = environ; *e != nullptr; e++) {
		if (std::strncmp(*e, "MTL_", 4) != 0 && std::strncmp(*e, "METAL_", 6) != 0)
			variables.push_back(*e);
	}
	std::vector<std::string> arguments = {self, "--case", c.name, driver, driverClass, bundle, shaders};
	std::vector<char *> env, args;
	for (std::string &v : variables)
		env.push_back(v.data());
	env.push_back(nullptr);
	for (std::string &a : arguments)
		args.push_back(a.data());
	args.push_back(nullptr);
	std::printf("metal_tools_tests: %s\n", c.name);
	std::fflush(nullptr);
	pid_t pid = 0;
	CHECK(posix_spawn(&pid, self, nullptr, nullptr, args.data(), env.data()) == 0);
	int status = 0;
	CHECK(waitpid(pid, &status, 0) == pid);
	if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
		return true;
	if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM)
		std::printf("FAIL: %s did not end in %u s\n", c.name, kSeconds);
	else
		std::printf("FAIL: %s ended with status 0x%x\n", c.name, status);
	return false;
}

} // namespace

int main(int argc, char **argv)
{
	@autoreleasepool {
		if (argc == 7 && std::strcmp(argv[1], "--case") == 0)
			return runCase(argv[2], argv[3], argv[4], argv[5], @(argv[6]));
		if (argc != 3) {
			std::fprintf(stderr, "usage: metal_tools_tests BUNDLE SHADERS\n");
			return 2;
		}
		id<MTLDevice> native = MTLCreateSystemDefaultDevice();
		if (native == nil) {
			std::printf("FAIL: this Mac has no Metal device to put the bundle's in place of\n");
			return 1;
		}
		Class driverClass = object_getClass(native);
		const std::string driver = class_getImageName(driverClass);
		const Case cases[] = {
		    {"plain", {}},
		    {"validation", {"MTL_DEBUG_LAYER=1"}},
		    {"capturable", {"MTL_CAPTURE_ENABLED=1"}},
		    {"capture", {"MTL_CAPTURE_ENABLED=1"}},
		    {"both", {"MTL_CAPTURE_ENABLED=1", "MTL_DEBUG_LAYER=1"}},
		    {"refusals", {}},
		};
		int failures = 0;
		for (const Case &c : cases)
			failures += !passes(argv[0], c, driver, class_getName(driverClass), argv[1], argv[2]);
		if (failures != 0) {
			std::printf("metal_tools_tests: %d of %zu cases failed\n", failures, std::size(cases));
			return 1;
		}
		std::printf("metal_tools_tests: the bundle's device works inside Metal's validation and "
		            "capture layers\n");
	}
	return 0;
}
