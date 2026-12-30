/*
 * queue_tests: the command queue's and the command buffer's contract with their encoders,
 * against Metal's answers, part of the Metal shell's check (shell_tests.mm calls
 * rgfxQueueTests; guest/bundle/Makefile `test`). Metal's answers these hold to were measured on
 * the M3 Max (macOS 27) and on the MacBook Pro 2019's AMD Radeon Pro 5300M and Intel UHD 630
 * (macOS 26.7.1), which agree on each.
 */

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <crt_externs.h>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#import "RgfxBuffer.h"
#import "RgfxHeap.h"
#import "RgfxCommandObjects.h"
#import "RgfxEvent.h"
#import "RgfxFunction.h"
#import "RgfxIOSurface.h"
#import "RgfxMetalPrivate.h"
#import "RgfxResidencySet.h"
#import "RgfxResource.h"
#import "RgfxSharedEvent.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include "RgfxCompletionThread.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"
#include "RgfxTextureUploads.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_pool.hpp"
#include "rgfx_test_ring.hpp" // CHECK, g_checks, TestRing

void rgfxQueueTests(const char *self);
void rgfxQueueWaitTests(const char *self);
int rgfxQueueDiesCase(const char *name);
int rgfxQueueTimings(int rounds);

@interface QueueTestHandle : RgfxResource <MTLBuffer, MTLTexture>
@end

// The command-queue SPI WindowServer sets its queues' completion queues with.
@protocol QueueTestCompletionQueueSPI
- (void)setCompletionQueue:(dispatch_queue_t)queue;
- (dispatch_queue_t)completionQueue;
@end

@implementation QueueTestHandle
@end

// A handle that answers its pixel format, as a fill from a color asks the texture's.
@interface QueueTestFormatHandle : QueueTestHandle
@end

@implementation QueueTestFormatHandle
- (MTLPixelFormat)pixelFormat
{
	return MTLPixelFormatBGRA8Unorm;
}
@end

// A handle that answers the resource SPI as the bundle's buffers and textures do
// (RGFX_RESOURCE_SPI).
@interface QueueTestSpiHandle : QueueTestHandle
- (BOOL)isComplete;
- (BOOL)isWriteComplete;
- (void)waitUntilComplete;
@end

@implementation QueueTestSpiHandle
RGFX_RESOURCE_SPI
@end

// A handle whose first to go waits up to 5 s for `gQueueTestWaitReturned`, and says whether it came.
static dispatch_semaphore_t gQueueTestWaitReturned;
static std::atomic<int> gQueueTestGone{0};
static std::atomic<bool> gQueueTestWentAfterTheWait{false};
@interface QueueTestSlowToGo : QueueTestHandle
@end

@implementation QueueTestSlowToGo
- (void)dealloc
{
	if (gQueueTestGone.fetch_add(1) == 0)
		gQueueTestWentAfterTheWait.store(
		    dispatch_semaphore_wait(gQueueTestWaitReturned,
		                            dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
}
@end

// A handle that is counted while it lives.
static std::atomic<int> gQueueTestLiving{0};
@interface QueueTestCounted : QueueTestHandle
@end

@implementation QueueTestCounted
- (void)dealloc
{
	gQueueTestLiving.fetch_sub(1);
}
@end

// An object of the app's own that an encoder names as a state (none of ours), which a command
// buffer keeps with what it encodes: it counts the class questions it is asked
// (isKindOfClass:, which RgfxIsResource sends a class it has not found to be ours).
static std::atomic<int> gQueueTestForeignKindAsks{0};
@interface QueueTestForeignState : NSObject
@end

@implementation QueueTestForeignState
- (BOOL)isKindOfClass:(Class)cls
{
	gQueueTestForeignKindAsks.fetch_add(1);
	return [super isKindOfClass:cls];
}
@end

// A device for that queue alone: it answers newCommandQueue with the queue it is given.
@interface QueueTestCopyDevice : NSObject
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@end

@implementation QueueTestCopyDevice
- (id<MTLCommandQueue>)newCommandQueue
{
	return self.queue;
}
@end

// A device whose copy queue is `queue`, with the uploads no call waits for, and Shared buffers
// over blocks of `region`.
@interface QueueTestUploadDevice : QueueTestCopyDevice <RgfxTextureUploading>
@property(nonatomic) std::shared_ptr<RgfxTextureUploads> textureUploads;
@property(nonatomic) RgfxRegion *region;
@property(nonatomic) RgfxSerializer *serializer;
@end

@implementation QueueTestUploadDevice
- (BOOL)hasUnifiedMemory
{
	return YES;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
	RgfxRegion::Block block = self.region->allocate(length);
	CHECK(block.ok);
	return [RgfxBuffer bufferOverHostMemoryWithContents:const_cast<uint8_t *>(block.ptr)
	                                       regionOffset:block.offset
	                                             length:length
	                                            options:options
	                                        deallocator:nil
	                                             device:nil
	                                         serializer:self.serializer];
}
@end

// A device whose heaps may be Shared and whose copy queue is `queue`: its GPU has memory of its own,
// `workingSet` bytes of it to recommend, but where `unified`.
@interface QueueTestHeapDevice : QueueTestCopyDevice
@property(nonatomic) BOOL unified;
@property(nonatomic) uint64_t workingSet;
@end

@implementation QueueTestHeapDevice
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
	return family >= MTLGPUFamilyApple1 && family <= MTLGPUFamilyApple9;
}
- (BOOL)hasUnifiedMemory
{
	return self.unified;
}
- (uint64_t)recommendedMaxWorkingSetSize
{
	return self.workingSet;
}
- (NSUInteger)currentAllocatedSize
{
	return 0;
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length
                                            options:(MTLResourceOptions)options
{
	(void)options;
	return {length, 256};
}
@end

// The command-buffer SPI the guest's frameworks send (MTLCommandBufferSPI), as the AMD 5300M's and
// the Intel 630's buffers answer it.
@protocol QueueTestCommandBufferSPI
- (void)__waitUntilScheduledAsync:(void (^)(id<MTLCommandBuffer>))block;
- (void)__waitUntilCompletedAsync:(void (^)(id<MTLCommandBuffer>))block;
- (id)privateData;
- (void)setPrivateData:(id)privateData;
- (NSUInteger)privateDataOffset;
- (void)setPrivateDataOffset:(NSUInteger)offset;
- (id)privateLoggingBuffer;
- (void)setPrivateLoggingBuffer:(id)buffer;
- (BOOL)sharedIndirectionTable;
- (void)setSharedIndirectionTable:(BOOL)shared;
- (BOOL)isProfilingEnabled;
- (void)setProfilingEnabled:(BOOL)enabled;
- (NSDictionary *)profilingResults;
- (NSUInteger)getListIndex;
- (id)deadlineProfile;
- (void *)debugBufferContentsWithLength:(NSUInteger *)length;
- (void)setLogs:(id)logs;
- (id)sampledBlitCommandEncoder:(uintptr_t)programInfoBuffer capacity:(NSUInteger)capacity;
- (id)sampledComputeCommandEncoderWithProgramInfoBuffer:(uintptr_t)programInfoBuffer
                                               capacity:(NSUInteger)capacity;
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor *)descriptor;
- (void)setResponsibleTaskIDs:(const int *)taskIDs count:(NSUInteger)count;
- (void)useInternalResidencySet:(id)residencySet;
- (void)useInternalResidencySets:(const id _Nonnull[_Nonnull])residencySets count:(NSUInteger)count;
@end

// The command-buffer SPI an Apple GPU's buffers answer, and an arm64 guest's.
@protocol QueueTestScheduledSignalSPI
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value;
@end

// The command-queue SPI members the queue answers (RgfxCommandQueue, MTLCommandQueueSPI).
@protocol QueueTestCommandQueueSPI
- (NSUInteger)qosLevel;
- (dispatch_queue_t)commitQueue;
- (BOOL)commitSynchronously;
- (BOOL)commitsWithQoS;
- (BOOL)disableCrossQueueHazardTracking;
- (BOOL)isOpenGLQueue;
- (dispatch_queue_t)completionQueue;
- (int)backgroundTrackingPID;
- (void)setBackgroundTrackingPID:(int)pid;
- (BOOL)executionEnabled;
- (BOOL)skipRender;
- (BOOL)isProfilingEnabled;
- (void)setProfilingEnabled:(BOOL)enabled;
- (BOOL)isStatEnabled;
- (void)setStatOptions:(NSUInteger)options;
- (void)setStatLocations:(NSUInteger)locations;
- (NSUInteger)StatOptions;
- (NSUInteger)getStatOptions;
- (NSUInteger)StatLocations;
- (NSUInteger)getStatLocations;
- (NSUInteger)numRequestedCounters;
- (void)setNumRequestedCounters:(NSUInteger)count;
- (NSUInteger)numInternalSampleCounters;
- (void)setNumInternalSampleCounters:(NSUInteger)count;
- (NSMutableDictionary *)counterInfo;
- (void)setCounterInfo:(NSMutableDictionary *)info;
- (NSArray *)availableCounters;
- (NSArray *)getRequestedCounters;
- (int)requestCounters:(NSArray *)counters;
- (NSArray *)subdivideCounterList:(NSArray *)list;
- (void)dispatchAvailableCompletionNotifications;
- (void)finish;
@end

// The command-queue SPI's priority members (MTLCommandQueueSPI), and the queue's GPUPriority.
@protocol QueueTestPrioritySPI
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)GPUPriority;
- (NSUInteger)getGPUPriority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)getBackgroundGPUPriority;
@end

// The setters of Metal's queue descriptor's internal subclass, which the Mac's descriptor is.
@protocol QueueTestQueueDescriptorSPI
- (void)setQosLevel:(NSUInteger)level;
- (void)setCommitQueue:(dispatch_queue_t)queue;
- (void)setCommitSynchronously:(BOOL)value;
- (void)setCommitsWithQoS:(BOOL)value;
- (void)setDisableCrossQueueHazardTracking:(BOOL)value;
- (void)setIsOpenGLQueue:(BOOL)value;
- (void)setCompletionQueue:(dispatch_queue_t)queue;
@end

// The members of Metal's encoders' SPI the bundle's encoders answer (src/RgfxCommandObjects.mm).
@protocol QueueTestEncoderSPI
- (id)endEncodingAndRetrieveProgramAddressTable;
- (void)insertSplit;
@end
@protocol QueueTestRenderEncoderSPI <QueueTestEncoderSPI>
- (void)addSplitHandler:(void (^)(void))handler;
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer
                          atIndex:(NSUInteger)index
                           stages:(NSUInteger)stages;
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value;
@end
@protocol QueueTestComputeEncoderSPI <QueueTestEncoderSPI>
- (void)encodeStartIf:(id<MTLBuffer>)buffer
                offset:(NSUInteger)offset
            comparison:(MTLCompareFunction)comparison
        referenceValue:(uint32_t)referenceValue;
- (void)encodeStartElse;
- (BOOL)encodeEndIf;
- (void)encodeStartDoWhile;
- (BOOL)encodeEndDoWhile:(id<MTLBuffer>)buffer
                  offset:(NSUInteger)offset
              comparison:(MTLCompareFunction)comparison
          referenceValue:(uint32_t)referenceValue;
- (void)setThreadgroupDistributionMode:(NSInteger)mode;
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)index;
- (void)setThreadgroupPackingDisabled:(BOOL)disabled;
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index;
- (id)newKernelDebugInfo;
@end
@protocol QueueTestBlitEncoderSPI <QueueTestEncoderSPI>
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture;
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
                              slice:(NSUInteger)slice
                              level:(NSUInteger)level;
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor;
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor
                             slice:(NSUInteger)slice
                             level:(NSUInteger)level;
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern;
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              bytes:(const void *)bytes
             length:(NSUInteger)length;
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color;
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color
        pixelFormat:(MTLPixelFormat)pixelFormat;
@end
@protocol QueueTestParallelEncoderSPI <QueueTestEncoderSPI>
- (id)sampledRenderCommandEncoderWithProgramInfoBuffer:(void *)programInfoBuffer
                                               capacity:(NSUInteger)capacity;
- (BOOL)separateCommits;
- (void)setSeparateCommits:(BOOL)separateCommits;
@end
// The function SPI member every x86 Mac's function ends the process at.
@protocol QueueTestFunctionSPI
- (id)functionHandle;
@end

namespace {

const char *g_self = nullptr;
constexpr int kAborted = 128 + SIGABRT;

QueueTestHandle *handle(uint64_t objId)
{
	return [[QueueTestHandle alloc] initWithObjId:objId device:nil serializer:nullptr];
}

// A queue over test rings, with or without a reader of its completion ring. The rings, the
// serialiser and the reader are never freed: objects a test lets go may outlive it and its queue,
// and post their destroys, or a shared event stop listening on the reader, which in a guest is
// the device's.
struct Queue {
	TestRing &control = *new TestRing(0x10000);
	RgfxRingWriter &controlWriter = *new RgfxRingWriter(
	    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(controlWriter, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	TestRing &completion = *new TestRing(0x8000);
	RgfxCommandQueue *queue = nil;

	explicit Queue(bool reader = false, NSUInteger maxCount = 0)
	{
		control.setConsumerIdle(1);
		submit.setConsumerIdle(1);
		queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
		                                 submitOffset:0
		                               completeOffset:0
		                             completeDataSize:0
		                                          ids:&ids
		                                     maxCount:maxCount
		                                       device:nil
		                                   serializer:&ser];
		if (reader) {
			[queue adoptReplyReader:new RgfxReplyReader(completion.base(), completion.dataSize)];
			new std::shared_ptr<RgfxReplyReader>([queue sharedReplyReader]);
		}
	}
};

// The seqno of the next command buffer posted on `q`'s submission ring, waiting up to 5 s for one
// another thread posts.
uint64_t nextSeqno(Queue &q)
{
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	// Past the asks of the threads that waited for a buffer's scheduling.
	auto next = [&] { return q.submit.next(&h, &bytes) && h.type != RGFX_CMD_SCHEDULED_ASK; };
	bool got = next();
	for (int i = 0; i < 5000 && !got; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
		got = next();
	}
	CHECK(got && h.type == RGFX_CMD_COMMAND_BUFFER);
	return h.seqno;
}

// The kext's wait the completion thread sleeps in: a wake count the host's post moves.
struct FakeKext {
	std::mutex lock;
	std::condition_variable changed;
	uint64_t count = 0;
	bool closed = false;
	void wake()
	{
		std::lock_guard<std::mutex> hold(lock);
		count++;
		changed.notify_all();
	}
	void close()
	{
		std::lock_guard<std::mutex> hold(lock);
		closed = true;
		changed.notify_all();
	}
	static RgfxCompletionThread::WaitResult wait(void *context, uint64_t last, uint64_t *now)
	{
		FakeKext *k = static_cast<FakeKext *>(context);
		std::unique_lock<std::mutex> hold(k->lock);
		k->changed.wait(hold, [&] { return k->count != last || k->closed; });
		*now = k->count;
		return k->closed ? RgfxCompletionThread::kStop : RgfxCompletionThread::kWoke;
	}
};

// The host's post (ring.rs Producer::post): the record published, a full fence, then `armed`
// read and cleared, the vector raised where it was set.
void hostPost(TestRing &ring, FakeKext &kext, const void *msg, uint32_t size)
{
	CHECK(ring.postFromHost(msg, size));
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	uint32_t *armed =
	    reinterpret_cast<uint32_t *>(ring.mem.data() + __builtin_offsetof(RgfxRingHeader, armed));
	if (__atomic_exchange_n(armed, 0u, __ATOMIC_SEQ_CST) == 1)
		kext.wake();
}

void hostComplete(Queue &q, FakeKext &kext, uint64_t seqno, id<MTLCommandBuffer> cb)
{
	RgfxCbComplete done = {};
	done.header.type = RGFX_EVT_CB_COMPLETE;
	done.header.size = sizeof(done);
	done.header.seqno = seqno;
	done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
	done.status = RGFX_CB_OK;
	hostPost(q.completion, kext, &done, sizeof(done));
}

void hostScheduled(Queue &q, FakeKext &kext, uint64_t seqno, id<MTLCommandBuffer> cb)
{
	RgfxCbScheduled scheduled = {};
	scheduled.header.type = RGFX_EVT_CB_SCHEDULED;
	scheduled.header.size = sizeof(scheduled);
	scheduled.header.seqno = seqno;
	scheduled.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
	hostPost(q.completion, kext, &scheduled, sizeof(scheduled));
}

void hostSubmitted(Queue &q, FakeKext &kext, uint64_t seqno, id<MTLCommandBuffer> cb)
{
	RgfxCbSubmitted submitted = {};
	submitted.header.type = RGFX_EVT_CB_SUBMITTED;
	submitted.header.size = sizeof(submitted);
	submitted.header.seqno = seqno;
	submitted.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
	hostPost(q.completion, kext, &submitted, sizeof(submitted));
}

// A completion thread driving `queues`' readers, over a kext of its own; stopped at the end.
struct Driven {
	FakeKext *kext = new FakeKext(); // outlives the thread, which may sleep in it
	RgfxCompletionThread thread{&FakeKext::wait, kext};
	explicit Driven(std::initializer_list<Queue *> queues)
	{
		for (Queue *q : queues)
			thread.add([q->queue sharedReplyReader]);
		CHECK(thread.start());
	}
	~Driven()
	{
		kext->close();
		for (int i = 0; i < 5000 && thread.running(); i++)
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
};

long waitFor(dispatch_semaphore_t s, double seconds)
{
	return dispatch_semaphore_wait(
	    s, dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(seconds * NSEC_PER_SEC)));
}

MTLRenderPassDescriptor *pass()
{
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = handle(42);
	return rp;
}

// The process's Shared heaps of a pool over plain memory, on a device whose GPU has memory of its own,
// with a queue and the device's copy queue, both driven. Never freed: an object let go after the test
// gives its block back.
struct SharedHeaps {
	Queue q{true}, copies{true};
	Driven driven{&q, &copies};
	std::vector<uint8_t> mem = std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x20000);
	RgfxRegion region{mem.data(), mem.size()};
	TestPoolKext kext;
	RgfxPoolSlabSource pool{region, q.ser, kext.calls(), 1ull << 30};
	QueueTestHeapDevice *device = [QueueTestHeapDevice new];

	SharedHeaps()
	{
		kext.gpuBase = 0x7000000000;
		device.queue = copies.queue;
		device.workingSet = 1ull << 30;
		drain();
	}
	RgfxHeap *heap(uint64_t size = 0x10000, MTLHeapType type = MTLHeapTypeAutomatic)
	{
		MTLHeapDescriptor *d = [MTLHeapDescriptor new];
		d.size = size;
		d.type = type;
		d.storageMode = MTLStorageModeShared;
		return [RgfxHeap heapForDeviceWithDescriptor:d
		                                   maxLength:0
		                                      region:&region
		                                        pool:&pool
		                                      device:(id<MTLDevice>)device
		                                  serializer:&q.ser];
	}
	void drain()
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		while (q.control.next(&h, &bytes))
			;
	}
	bool quiet()
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		return !q.control.next(&h, &bytes);
	}
	// The next control message, a heap's make under the id of `heap`, of storage `mode`.
	void made(RgfxHeap *heap, uint32_t type, MTLStorageMode mode)
	{
		uint64_t id = 0;
		uint32_t options = 0;
		if (type == RGFX_CMD_HEAP_CREATE) {
			const auto m = expectMessage<RgfxHeapCreate>(q.control, type);
			id = m.obj_id, options = static_cast<uint32_t>(m.options);
		} else {
			const auto m = expectMessage<RgfxHeapOverHostMemory>(q.control, type);
			id = m.obj_id, options = static_cast<uint32_t>(m.options);
		}
		CHECK(id == heap.rgfxObjId && ((options >> 4) & 15) == mode);
	}
	// The next control messages, the makes of `buffers` and no other in `heap`, of storage `mode`, in
	// any order.
	void placed(RgfxHeap *heap, std::set<uint64_t> buffers, MTLStorageMode mode)
	{
		for (size_t n = buffers.size(); n != 0; n--) {
			const auto m = expectMessage<RgfxBufferAtOffset>(q.control, RGFX_CMD_BUFFER_AT_OFFSET);
			CHECK(m.heap_obj_id == heap.rgfxObjId && buffers.erase(m.obj_id) == 1 &&
			      ((m.options >> 4) & 15) == mode);
		}
	}
	// The next control message, the make of a buffer over all of `heap`, of storage `mode`.
	uint64_t whole(RgfxHeap *heap, MTLStorageMode mode)
	{
		const auto m = expectMessage<RgfxBufferAtOffset>(q.control, RGFX_CMD_BUFFER_AT_OFFSET);
		CHECK(m.heap_obj_id == heap.rgfxObjId && m.offset == 0 && m.length == heap.size &&
		      ((m.options >> 4) & 15) == mode);
		return m.obj_id;
	}
	// A command buffer that fills `buffer`, not committed.
	id<MTLCommandBuffer> fills(id<MTLBuffer> buffer)
	{
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit fillBuffer:buffer range:NSMakeRange(0, 4) value:1];
		[blit endEncoding];
		return cb;
	}
	// Commits `cb`, the host copying meanwhile the bytes of each heap that goes to the GPU's memory for it
	// after the GPU wrote it, which the commit waits for: the body of the last such copy, empty where
	// there was none.
	std::vector<uint8_t> commits(id<MTLCommandBuffer> cb)
	{
		std::atomic<bool> returned{false};
		std::thread commit([&] {
			[cb commit];
			returned.store(true);
		});
		std::vector<uint8_t> copy, bytes;
		RgfxMsgHeader header = {};
		while (!returned.load()) {
			if (copies.submit.next(&header, &bytes) && header.type == RGFX_CMD_COMMAND_BUFFER) {
				copy = bytes;
				ends(header.seqno);
			}
			std::this_thread::sleep_for(std::chrono::microseconds(100));
		}
		commit.join();
		return copy;
	}
	// The host does the copy that brings a heap's bytes back.
	void copiesBack() { ends(nextSeqno(copies)); }
	// The command buffer `s` of the copy queue has run.
	void ends(uint64_t s)
	{
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = s;
		done.status = RGFX_CB_OK;
		hostPost(copies.completion, *driven.kext, &done, sizeof(done));
	}
};

uint64_t idOf(id object) { return ((RgfxResource *)object).rgfxObjId; }

// A Shared heap nobody asked the bytes of goes to the GPU's memory at the first commit that names a
// buffer in it, each buffer in it with it, under the ids they have, ahead of the command buffer; a
// buffer made then lies there too. The first ask waits for the command buffer in flight, then for one
// copy of the heap, and answers the bytes in the heap's block: the heap is over its block again, as
// each buffer in it, for good: no later commit moves it.
void test_a_shared_heap_lies_in_the_gpus_memory_until_it_is_asked()
{
	@autoreleasepool {
		SharedHeaps &h = *new SharedHeaps();
		const uint64_t gone = rgfxSharedHeapsToGpu(), back = rgfxSharedHeapsBack();
		RgfxHeap *heap = h.heap();
		h.made(heap, RGFX_CMD_HEAP_OVER_POOL, MTLStorageModeShared);
		id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		id<MTLBuffer> b = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		h.placed(heap, {idOf(a), idOf(b)}, MTLStorageModeShared);
		id<MTLCommandBuffer> first = h.fills(a);
		CHECK(h.quiet());
		CHECK(h.commits(first).empty()); // nobody wrote it: no copy, and nothing waited for
		const uint64_t s1 = nextSeqno(h.q);
		h.made(heap, RGFX_CMD_HEAP_CREATE, MTLStorageModePrivate);
		h.whole(heap, MTLStorageModePrivate);
		h.placed(heap, {idOf(a), idOf(b)}, MTLStorageModePrivate);
		CHECK(h.quiet() && rgfxSharedHeapsToGpu() == gone + 1);
		id<MTLBuffer> c = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		h.placed(heap, {idOf(c)}, MTLStorageModePrivate);
		// What the app reads of them is a Shared heap's.
		CHECK(heap.storageMode == MTLStorageModeShared && c.storageMode == MTLStorageModeShared &&
		      a.heap == heap && h.quiet());
		// One recorded meanwhile, and committed after the heap is back.
		id<MTLCommandBuffer> later = h.fills(b);

		std::atomic<void *> answer{nullptr};
		std::thread asks([&] { answer.store([b contents]); });
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		CHECK(answer.load() == nullptr && h.quiet()); // the command buffer runs
		hostComplete(h.q, *h.driven.kext, s1, first);
		h.copiesBack();
		asks.join();
		CHECK(answer.load() == static_cast<uint8_t *>(heap.rgfxContents) + 256);
		h.made(heap, RGFX_CMD_HEAP_OVER_POOL, MTLStorageModeShared);
		h.placed(heap, {idOf(a), idOf(b), idOf(c)}, MTLStorageModeShared);
		h.whole(heap, MTLStorageModeShared);
		CHECK(rgfxSharedHeapsBack() == back + 1);
		h.drain(); // the two buffers of the copy go
		[later commit];
		hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), later);
		[later waitUntilCompleted];
		CHECK(h.quiet() && rgfxSharedHeapsToGpu() == gone + 1);
	}
}

// A completed handler that asks while a later command buffer of its queue names the heap waits for
// that buffer's run alone, not for its handlers, which come after.
void test_a_handler_asks_while_a_later_buffer_runs()
{
	@autoreleasepool {
		SharedHeaps &h = *new SharedHeaps();
		RgfxHeap *heap = h.heap();
		id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		dispatch_semaphore_t asking = dispatch_semaphore_create(0), asked = dispatch_semaphore_create(0);
		id<MTLCommandBuffer> first = h.fills(a), second = h.fills(a);
		[first addCompletedHandler:^(id<MTLCommandBuffer>) {
			dispatch_semaphore_signal(asking);
			CHECK([a contents] != nullptr);
			dispatch_semaphore_signal(asked);
		}];
		[second addCompletedHandler:^(id<MTLCommandBuffer>) {
		}];
		[first commit];
		const uint64_t s1 = nextSeqno(h.q);
		[second commit];
		const uint64_t s2 = nextSeqno(h.q);
		hostComplete(h.q, *h.driven.kext, s1, first);
		CHECK(waitFor(asking, 5) == 0);
		CHECK(waitFor(asked, 0.05) != 0);
		hostComplete(h.q, *h.driven.kext, s2, second);
		h.copiesBack();
		CHECK(waitFor(asked, 5) == 0);
		[second waitUntilCompleted];
	}
}

// A Shared heap whose first command buffer waited for the app's event stays in the pool for it, and goes
// to the GPU's memory at the first commit once that one ended, with the bytes it wrote.
void test_a_shared_heap_goes_once_nothing_waits()
{
	@autoreleasepool {
		SharedHeaps &h = *new SharedHeaps();
		RgfxHeap *heap = h.heap();
		id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		RgfxEvent *event = [RgfxEvent eventWithDevice:nil serializer:&h.q.ser];
		id<MTLCommandBuffer> waits = [h.q.queue commandBuffer];
		[waits encodeWaitForEvent:event value:1];
		id<MTLBlitCommandEncoder> blit = [waits blitCommandEncoder];
		[blit fillBuffer:a range:NSMakeRange(0, 4) value:1];
		[blit endEncoding];
		h.drain();
		[waits commit];
		const uint64_t s1 = nextSeqno(h.q);
		CHECK(h.quiet());
		hostComplete(h.q, *h.driven.kext, s1, waits);
		[waits waitUntilCompleted];

		id<MTLCommandBuffer> next = h.fills(a);
		const std::vector<uint8_t> copy = h.commits(next);
		const uint64_t from = h.whole(heap, MTLStorageModeShared);
		h.made(heap, RGFX_CMD_HEAP_CREATE, MTLStorageModePrivate);
		const uint64_t to = h.whole(heap, MTLStorageModePrivate);
		h.placed(heap, {idOf(a)}, MTLStorageModePrivate);
		for (const uint64_t &id : {from, to}) {
			const auto *named = reinterpret_cast<const uint8_t *>(&id);
			CHECK(std::search(copy.begin(), copy.end(), named, named + sizeof(id)) != copy.end());
		}
		hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), next);
		[next waitUntilCompleted];
	}
}

// What keeps a Shared heap in the pool, no message sent: an ask before the first commit that names it
// (a buffer's contents or address, the heap's address), a command buffer that may wait for the app
// (behind one enqueued and not committed, for an event not at its value, or while another queue's
// buffer waits for one), a heap past half
// of the memory the device recommends, and a device whose memory is the CPU's too.
void test_what_keeps_a_shared_heap_in_the_pool()
{
	@autoreleasepool {
		SharedHeaps &h = *new SharedHeaps();
		const uint64_t gone = rgfxSharedHeapsToGpu();
		const auto stays = [&](void (^before)(RgfxHeap *, id<MTLBuffer>), uint64_t size = 0x10000) {
			RgfxHeap *heap = h.heap(size);
			id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
			before(heap, a);
			id<MTLCommandBuffer> cb = h.fills(a);
			h.drain();
			[cb commit];
			hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), cb);
			[cb waitUntilCompleted];
			CHECK(h.quiet());
		};
		stays(^(RgfxHeap *, id<MTLBuffer> a) { CHECK([a contents] != nullptr); });
		stays(^(RgfxHeap *, id<MTLBuffer> a) { CHECK([a gpuAddress] != 0); });
		stays(^(RgfxHeap *heap, id<MTLBuffer>) {
			CHECK([(id<RgfxMetalHeapInternals>)heap gpuAddress] != 0);
		});
		h.device.workingSet = 0x10000;
		stays(^(RgfxHeap *, id<MTLBuffer>) {});
		h.device.workingSet = 1ull << 30;
		h.device.unified = YES;
		stays(^(RgfxHeap *, id<MTLBuffer>) {});
		h.device.unified = NO;

		RgfxHeap *heap = h.heap();
		id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> ahead = [h.q.queue commandBuffer], behind = h.fills(a);
		[ahead enqueue];
		h.drain();
		[behind commit];
		CHECK(h.quiet() && [a contents] != nullptr); // answered with neither buffer run
		[ahead commit];
		hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), ahead);
		hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), behind);
		[behind waitUntilCompleted];

		heap = h.heap();
		a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		RgfxEvent *event = [RgfxEvent eventWithDevice:nil serializer:&h.q.ser];
		id<MTLCommandBuffer> waits = [h.q.queue commandBuffer];
		[waits encodeWaitForEvent:event value:1];
		id<MTLBlitCommandEncoder> blit = [waits blitCommandEncoder];
		[blit fillBuffer:a range:NSMakeRange(0, 4) value:1];
		[blit endEncoding];
		h.drain();
		[waits commit];
		CHECK(h.quiet() && [a contents] != nullptr);

		// And behind it one of another queue, which waits for nothing itself: the host may run it
		// after the held one.
		heap = h.heap();
		a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> other = [h.copies.queue commandBuffer];
		blit = [other blitCommandEncoder];
		[blit fillBuffer:a range:NSMakeRange(0, 4) value:1];
		[blit endEncoding];
		h.drain();
		[other commit];
		CHECK(h.quiet() && [a contents] != nullptr);
		hostComplete(h.copies, *h.driven.kext, nextSeqno(h.copies), other);
		[other waitUntilCompleted];
		hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), waits);
		[waits waitUntilCompleted];
		CHECK(rgfxSharedHeapsToGpu() == gone);
	}
}

// A process that asks for the bytes of heap after heap once the GPU wrote them, each time a wait and a
// copy, gets its next ones in the pool from the start: after at most eight more here.
void test_a_process_that_reads_its_heaps_back_keeps_them_in_the_pool()
{
	@autoreleasepool {
		SharedHeaps &h = *new SharedHeaps();
		unsigned back = 0;
		for (bool stayed = false; !stayed; back++) {
			CHECK(back < 64);
			RgfxHeap *heap = h.heap();
			id<MTLBuffer> a = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
			h.drain();
			const uint64_t gone = rgfxSharedHeapsToGpu();
			id<MTLCommandBuffer> cb = h.fills(a);
			[cb commit];
			stayed = rgfxSharedHeapsToGpu() == gone;
			hostComplete(h.q, *h.driven.kext, nextSeqno(h.q), cb);
			CHECK(h.quiet() == stayed);
			std::thread asks([&] { CHECK([a contents] != nullptr); });
			if (!stayed)
				h.copiesBack();
			asks.join();
		}
		CHECK(back >= 2);
	}
}

// An encoder keeps its command buffer, and the stream it writes, until its endEncoding, as
// Metal's does: a buffer made in a pool that drains lives on while its open encoder does, and goes
// once the encoder ends, though the encoder is kept; the ended encoder's commandBuffer is then
// nil. Each kind of encoder, and a parallel pass's sub-encoder.
void test_encoder_keeps_its_buffer_until_it_ends()
{
	Queue q;
	auto check = [&](id<MTLCommandEncoder> (^make)(id<MTLCommandBuffer>)) {
		__weak id<MTLCommandBuffer> weakCB = nil;
		id<MTLCommandEncoder> enc = nil;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			weakCB = cb;
			enc = make(cb);
		}
		CHECK(weakCB != nil);
		CHECK([(id)enc commandBuffer] == weakCB);
		// Encoding through the kept encoder writes the live buffer's stream.
		if ([(id)enc conformsToProtocol:@protocol(MTLBlitCommandEncoder)])
			[(id<MTLBlitCommandEncoder>)enc fillBuffer:handle(7) range:NSMakeRange(0, 4) value:1];
		@autoreleasepool {
			[enc endEncoding];
		}
		CHECK(weakCB == nil);
		CHECK([(id)enc commandBuffer] == nil);
	};
	check(^id<MTLCommandEncoder>(id<MTLCommandBuffer> cb) {
		return [cb renderCommandEncoderWithDescriptor:pass()];
	});
	check(^id<MTLCommandEncoder>(id<MTLCommandBuffer> cb) {
		return [cb computeCommandEncoder];
	});
	check(^id<MTLCommandEncoder>(id<MTLCommandBuffer> cb) {
		return [cb blitCommandEncoder];
	});
	check(^id<MTLCommandEncoder>(id<MTLCommandBuffer> cb) {
		return [cb parallelRenderCommandEncoderWithDescriptor:pass()];
	});

	// A parallel pass's sub-encoder keeps the buffer until its end, and the pass until its own.
	__weak id<MTLCommandBuffer> weakCB = nil;
	id<MTLParallelRenderCommandEncoder> pe = nil;
	id<MTLRenderCommandEncoder> sub = nil;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		weakCB = cb;
		pe = [cb parallelRenderCommandEncoderWithDescriptor:pass()];
		sub = [pe renderCommandEncoder];
	}
	CHECK(weakCB != nil && [(id)sub commandBuffer] == weakCB);
	@autoreleasepool {
		[sub drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[sub endEncoding];
	}
	CHECK(weakCB != nil);
	@autoreleasepool {
		[pe endEncoding];
	}
	CHECK(weakCB == nil);
}

// Whether `body` raises an unrecognized selector, as Metal's base encoders do for the SPI members
// they leave to their subclasses.
bool raisesUnrecognized(void (^body)(void))
{
	@try {
		body();
	} @catch (NSException *e) {
		return [e.name isEqualToString:NSInvalidArgumentException] &&
		       [e.reason containsString:@"unrecognized selector"];
	}
	return false;
}

// The encoders' SPI members (src/RgfxCommandObjects.mm): what Metal's base encoders raise an
// unrecognized selector for, these raise; the ones that end an encoding end it, answering no
// program address table, and so release the buffer, as endEncoding does; the conditionals and
// loops the GPU would evaluate close as none was open; a split handler is never called; and a
// parallel pass makes no sampling sub-encoder.
void test_encoder_spi_members()
{
	Queue q;
	auto ends = [&](id (^make)(id<MTLCommandBuffer>)) {
		__weak id<MTLCommandBuffer> weakCB = nil;
		id enc = nil;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			weakCB = cb;
			enc = make(cb);
		}
		CHECK(weakCB != nil);
		id table = @"not asked";
		@autoreleasepool {
			table = [(id<QueueTestEncoderSPI>)enc endEncodingAndRetrieveProgramAddressTable];
		}
		CHECK(table == nil);
		CHECK(weakCB == nil);
	};
	ends(^id(id<MTLCommandBuffer> cb) {
		return [cb renderCommandEncoderWithDescriptor:pass()];
	});
	ends(^id(id<MTLCommandBuffer> cb) {
		return [cb computeCommandEncoder];
	});
	ends(^id(id<MTLCommandBuffer> cb) {
		return [cb blitCommandEncoder];
	});
	ends(^id(id<MTLCommandBuffer> cb) {
		return [cb parallelRenderCommandEncoderWithDescriptor:pass()];
	});

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		id<QueueTestRenderEncoderSPI> render =
		    (id<QueueTestRenderEncoderSPI>)[cb renderCommandEncoderWithDescriptor:pass()];
		__block bool called = false;
		[render addSplitHandler:^{
			called = true;
		}];
		CHECK(raisesUnrecognized(^{
			[render insertSplit];
		}));
		CHECK(raisesUnrecognized(^{
			[render setToolsDispatchBufferSPI:0 atIndex:0 stages:1];
		}));
		[render setVertexAmplificationMode:1 value:2];
		[(id<MTLRenderCommandEncoder>)render endEncoding];
		CHECK(!called);

		id<QueueTestComputeEncoderSPI> compute =
		    (id<QueueTestComputeEncoderSPI>)[cb computeCommandEncoder];
		[compute encodeStartIf:handle(7) offset:0 comparison:MTLCompareFunctionEqual referenceValue:1];
		[compute encodeStartElse];
		CHECK(![compute encodeEndIf]);
		[compute encodeStartDoWhile];
		CHECK(![compute encodeEndDoWhile:handle(7)
		                          offset:0
		                      comparison:MTLCompareFunctionEqual
		                  referenceValue:1]);
		[compute setThreadgroupDistributionMode:1];
		[compute setThreadgroupDistributionModeWithClusterGroupIndex:2];
		CHECK(raisesUnrecognized(^{
			[compute setThreadgroupPackingDisabled:YES];
		}));
		CHECK(raisesUnrecognized(^{
			[compute setToolsDispatchBufferSPI:0 atIndex:0];
		}));
		CHECK(raisesUnrecognized(^{
			[compute insertSplit];
		}));
		CHECK([compute newKernelDebugInfo] == nil);
		[(id<MTLComputeCommandEncoder>)compute endEncoding];

		id<QueueTestBlitEncoderSPI> blit = (id<QueueTestBlitEncoderSPI>)[cb blitCommandEncoder];
		id<MTLTexture> texture = (id<MTLTexture>)handle(42);
		CHECK(raisesUnrecognized(^{
			[blit invalidateCompressedTexture:texture];
		}));
		CHECK(raisesUnrecognized(^{
			[blit invalidateCompressedTexture:texture slice:0 level:0];
		}));
		CHECK(raisesUnrecognized(^{
			[blit optimizeContentsForTexture:texture readAccessPattern:0 readAccessor:0];
		}));
		CHECK(raisesUnrecognized(^{
			[blit optimizeContentsForTexture:texture readAccessPattern:0 readAccessor:0 slice:0 level:0];
		}));
		CHECK(raisesUnrecognized(^{
			[blit insertSplit];
		}));
		// Each fill raises, those from a color at the fill from bytes they come to.
		const MTLRegion region = MTLRegionMake2D(0, 0, 1, 1);
		const uint32_t word = 0;
		CHECK(raisesUnrecognized(^{
			[blit fillBuffer:(id<MTLBuffer>)handle(43) range:NSMakeRange(0, 4) pattern4:7];
		}));
		CHECK(raisesUnrecognized(^{
			[blit fillTexture:texture level:0 slice:0 region:region bytes:&word length:4];
		}));
		id<MTLTexture> formatted = (id<MTLTexture>)[[QueueTestFormatHandle alloc] initWithObjId:44
		                                                                                 device:nil
		                                                                             serializer:nullptr];
		for (int withFormat = 0; withFormat < 2; withFormat++) {
			NSString *reason = nil;
			@try {
				if (withFormat)
					[blit fillTexture:formatted
					            level:0
					            slice:0
					           region:region
					            color:MTLClearColorMake(1, 0, 0, 1)
					      pixelFormat:MTLPixelFormatBGRA8Unorm];
				else
					[blit fillTexture:formatted
					            level:0
					            slice:0
					           region:region
					            color:MTLClearColorMake(1, 0, 0, 1)];
			} @catch (NSException *e) {
				reason = e.reason;
			}
			CHECK([reason containsString:@"fillTexture:level:slice:region:bytes:length:"]);
		}
		[(id<MTLBlitCommandEncoder>)blit endEncoding];

		id<QueueTestParallelEncoderSPI> parallel =
		    (id<QueueTestParallelEncoderSPI>)[cb parallelRenderCommandEncoderWithDescriptor:pass()];
		CHECK([parallel sampledRenderCommandEncoderWithProgramInfoBuffer:nullptr capacity:0] == nil);
		CHECK(![parallel separateCommits]);
		[parallel setSeparateCommits:YES];
		CHECK(![parallel separateCommits]);
		CHECK(raisesUnrecognized(^{
			[parallel insertSplit];
		}));
		[(id<MTLParallelRenderCommandEncoder>)parallel endEncoding];
	}
}

// Runs the case `name` of rgfxQueueDiesCase in a process of its own: it must end the process
// (SIGABRT) with `words` on stderr.
void checkDies(const char *name, const char *words)
{
	int fds[2];
	CHECK(pipe(fds) == 0);
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_adddup2(&fa, fds[1], 2);
	posix_spawn_file_actions_addclose(&fa, fds[0]);
	char *args[] = {const_cast<char *>(g_self), const_cast<char *>("--queue-dies"),
	                const_cast<char *>(name), nullptr};
	pid_t pid = 0;
	CHECK(posix_spawn(&pid, g_self, &fa, nullptr, args, *_NSGetEnviron()) == 0);
	posix_spawn_file_actions_destroy(&fa);
	close(fds[1]);
	std::string err;
	char chunk[512];
	ssize_t n;
	while ((n = read(fds[0], chunk, sizeof chunk)) > 0)
		err.append(chunk, static_cast<size_t>(n));
	close(fds[0]);
	int status = 0;
	CHECK(waitpid(pid, &status, 0) == pid);
	const bool aborted = WIFEXITED(status) && WEXITSTATUS(status) == kAborted;
	if (!aborted || err.find(words) == std::string::npos)
		std::fprintf(stderr, "--queue-dies %s ended with status %d:\n%s\n", name, status,
		             err.c_str());
	CHECK(aborted);
	CHECK(err.find(words) != std::string::npos);
}

// The host's completion of the one command buffer `q` holds on its submission ring: posted on
// its completion ring and taken off it (the reader is undriven, so the taker delivers).
void complete(Queue &q, id<MTLCommandBuffer> cb)
{
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	CHECK(q.submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER);
	RgfxCbComplete done = {};
	done.header.type = RGFX_EVT_CB_COMPLETE;
	done.header.size = sizeof(done);
	done.header.seqno = h.seqno;
	done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
	done.status = RGFX_CB_OK;
	CHECK(q.completion.postFromHost(&done, sizeof(done)));
	[cb waitUntilCompleted];
	CHECK(cb.status == MTLCommandBufferStatusCompleted);
}

// On an M4 Pro each handler's captures go before the next handler runs, even within one
// stage. A is the first scheduled handler, a the release of its last capture, and so on.
void test_handlers_release_their_captures_in_turn()
{
	struct Capture {
		std::string &order;
		char release;
		Capture(std::string &s, char c) : order(s), release(c) {}
		~Capture() { order += release; }
	};
	Queue q(true);
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	std::string order;
	for (int i = 0; i < 4; i++) {
		@autoreleasepool {
			auto capture = std::make_shared<Capture>(order, 'a' + i);
			MTLCommandBufferHandler handler = ^(id<MTLCommandBuffer>) {
				capture->order += 'A' + i;
			};
			if (i < 2)
				[cb addScheduledHandler:handler];
			else
				[cb addCompletedHandler:handler];
		}
	}
	CHECK(order.empty());
	[cb commit];
	complete(q, cb);
	CHECK(order == "AaBbCcDd");

	// Both lists also let go of their captures when the app drops an uncommitted buffer.
	std::weak_ptr<int> weak;
	@autoreleasepool {
		id<MTLCommandBuffer> dropped = [q.queue commandBuffer];
		auto owner = std::make_shared<int>(7);
		weak = owner;
		[dropped addScheduledHandler:^(id<MTLCommandBuffer>) { CHECK(*owner == 7); }];
		[dropped addCompletedHandler:^(id<MTLCommandBuffer>) { CHECK(*owner == 7); }];
	}
	CHECK(weak.expired());
}

// Global block literal supplied by a C client. Its prefix and bit 28 are Clang's Block
// Implementation Specification. The block has process lifetime but no Objective-C class.
// Metal takes this handler for either stage on an M4 Pro, natively and under Rosetta.
void test_handlers_accept_a_global_block_without_a_class()
{
	struct Descriptor {
		unsigned long reserved, size;
	};
	struct Literal {
		void *isa;
		uint32_t flags, reserved;
		void (*invoke)(const void *, id<MTLCommandBuffer>);
		const Descriptor *descriptor;
	};
	static const Descriptor desc = {0, sizeof(Literal)};
	static std::string order;
	static const Literal literal = {
	    nullptr, 1u << 28, 0,
	    [](const void *, id<MTLCommandBuffer> cb) {
		    order += cb.status == MTLCommandBufferStatusScheduled ? 's' : 'c';
	    },
	    &desc};
	__unsafe_unretained MTLCommandBufferHandler handler =
	    (__bridge MTLCommandBufferHandler)(const void *)&literal;
	order.clear();
	Queue q(true);
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	[cb addScheduledHandler:handler];
	[cb addCompletedHandler:handler];
	[cb commit];
	complete(q, cb);
	CHECK(order == "sc");
}

// What Metal's API validation layer asks of a command buffer and of an encoder of the device's,
// members of Metal's base classes, answered as those answer (measured on the M3 Max under macOS
// 27.0.1). An ended encoder names no command buffer, though the buffer lives on: the layer takes an
// encoder that names one for open, and ends the process as the buffer makes its next.
void test_what_the_validation_layer_asks()
{
	Queue q(true);
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	auto answers = [&](const char *name) {
		return ((BOOL(*)(id, SEL))objc_msgSend)(cb, sel_registerName(name));
	};
	CHECK(!answers("isStatEnabled") && !answers("isCommitted"));
	id<MTLCommandEncoder> (^makes[])(void) = {
	    ^id<MTLCommandEncoder> { return [cb renderCommandEncoderWithDescriptor:pass()]; },
	    ^id<MTLCommandEncoder> { return [cb computeCommandEncoder]; },
	    ^id<MTLCommandEncoder> { return [cb blitCommandEncoder]; },
	    ^id<MTLCommandEncoder> { return [cb parallelRenderCommandEncoderWithDescriptor:pass()]; },
	};
	for (auto make : makes) {
		id<MTLCommandEncoder> encoder = make();
		CHECK([(id)encoder commandBuffer] == cb);
		[encoder endEncoding];
		CHECK([(id)encoder commandBuffer] == nil);
	}
	[cb enqueue];
	CHECK(!answers("isCommitted"));
	[cb commit];
	CHECK(answers("isCommitted"));
	complete(q, cb);
	CHECK(answers("isCommitted"));
}

// Metal's GPU capture layer puts a method of its own in place of the device's command buffer
// class's encodeWaitForEvent:value:, one that sends the buffer encodeWaitForEvent:value:timeout:
// (tests/metal_tools_tests.mm runs the layer itself). A wait still encodes one wait, and ends: the
// timeout member must not send the one that was replaced. (The two sent each other for ever.)
void test_a_wait_under_the_capture_layer_encodes_once()
{
	Queue q(true);
	id<MTLEvent> event = [RgfxEvent eventWithDevice:nil serializer:&q.ser];
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	Method wait = class_getInstanceMethod(object_getClass(cb), @selector(encodeWaitForEvent:value:));
	CHECK(wait != nullptr);
	static int sent;
	sent = 0;
	IMP ours = method_setImplementation(
	    wait, imp_implementationWithBlock(^(id self, id<MTLEvent> e, uint64_t value) {
		    // A loop ends here rather than at the stack's end.
		    CHECK(++sent == 1);
		    ((void (*)(id, SEL, id<MTLEvent>, uint64_t, uint32_t))objc_msgSend)(
		        self, sel_registerName("encodeWaitForEvent:value:timeout:"), e, value, 0);
	    }));
	[cb encodeWaitForEvent:event value:4];
	method_setImplementation(wait, ours);
	CHECK(sent == 1);
	[cb commit];
	complete(q, cb);
}

// A handler added after the commit ends the process at the call with Metal's words, before the
// buffer completes and after, as Metal does; so does presentDrawable: after the commit, which
// adds a scheduled handler. (It used to race the delivering thread's walk of the list, or be
// dropped unrun.)
void test_handlers_after_commit_end_the_process()
{
	const char *completed = "-[_MTLCommandBuffer addCompletedHandler:]: failed assertion "
	                        "`Completed handler provided after commit call'";
	const char *scheduled = "-[_MTLCommandBuffer addScheduledHandler:]: failed assertion "
	                        "`Scheduled handler provided after commit call'";
	checkDies("completed-after-commit", completed);
	checkDies("completed-after-completion", completed);
	checkDies("scheduled-after-commit", scheduled);
	checkDies("scheduled-after-completion", scheduled);
	checkDies("present-after-commit", scheduled);
	// A function's functionHandle, as Metal's base function's on every x86 Mac.
	checkDies("function-handle",
	          "-[_MTLFunction functionHandle]: failed assertion `Driver needs to override this'");

	// Added before the commit, each runs once, in the order added.
	Queue q(true);
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	__block std::string order;
	[cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
		(void)c;
		order += "s";
	}];
	[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
		(void)c;
		order += "1";
	}];
	[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
		(void)c;
		order += "2";
	}];
	[cb commit];
	complete(q, cb);
	CHECK(order == "s12");
}

// A completed handler of one queue that waits for another queue's completed handler, or for its
// buffer's completion, is released, as Metal's is on all three GPUs: each queue's handlers run on
// a completion queue of its own, so one queue's waiting handler holds back no other queue's.
void test_handlers_of_queues_wait_for_each_other()
{
	@autoreleasepool {
		Queue q1(true), q2(true);
		Driven driven({&q1, &q2});
		dispatch_semaphore_t fromQ2 = dispatch_semaphore_create(0);
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block long waited = -1;
		__block long completedSeen = -1;
		id<MTLCommandBuffer> a = [q1.queue commandBuffer];
		id<MTLCommandBuffer> b = [q2.queue commandBuffer];
		id<MTLCommandBuffer> c = [q2.queue commandBuffer];
		[a addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			waited = waitFor(fromQ2, 3);
			[c waitUntilCompleted];
			completedSeen = (long)c.status;
			dispatch_semaphore_signal(done);
		}];
		[b addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			dispatch_semaphore_signal(fromQ2);
		}];
		[a commit];
		const uint64_t sa = nextSeqno(q1);
		[b commit];
		const uint64_t sb = nextSeqno(q2);
		[c commit];
		const uint64_t sc = nextSeqno(q2);
		hostComplete(q1, *driven.kext, sa, a);
		std::this_thread::sleep_for(std::chrono::milliseconds(20)); // a's handler waits
		hostComplete(q2, *driven.kext, sb, b);
		hostComplete(q2, *driven.kext, sc, c);
		CHECK(waitFor(done, 5) == 0);
		CHECK(waited == 0);
		CHECK(completedSeen == MTLCommandBufferStatusCompleted);
	}
}

// The completion thread sleeps, and so wakes, at user-interactive QoS, whatever class the thread
// that started it has: threads that wait for a completion cannot raise it.
void test_the_completion_thread_is_user_interactive()
{
	struct Seen {
		std::atomic<int> qos{-1};
		std::atomic<bool> closed{false};
		static RgfxCompletionThread::WaitResult wait(void *context, uint64_t, uint64_t *)
		{
			Seen *seen = static_cast<Seen *>(context);
			seen->qos.store(static_cast<int>(qos_class_self()));
			while (!seen->closed.load())
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			return RgfxCompletionThread::kStop;
		}
	};
	Seen seen;
	RgfxCompletionThread thread{&Seen::wait, &seen};
	std::thread([&] {
		pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
		CHECK(thread.start());
	}).join();
	for (int i = 0; i < 5000 && seen.qos.load() == -1; i++)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	CHECK(seen.qos.load() == static_cast<int>(QOS_CLASS_USER_INTERACTIVE));
	seen.closed.store(true);
	while (thread.running())
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// After setCompletionQueue:, the queue's scheduled and completed handlers run on the dispatch
// queue it gave, in the ring's order, as Metal's do (WindowServer sets one on its queues); before
// it, on the queue's own (labelled com.Metal.CompletionQueueDispatch, as Metal's), and never on
// the completion thread. completionQueue answers the queue given.
void test_handlers_run_on_the_completion_queue()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		static char key;
		dispatch_queue_t given = dispatch_queue_create("test.completion", DISPATCH_QUEUE_SERIAL);
		dispatch_queue_set_specific(given, &key, &key, nullptr);
		CHECK([(id<QueueTestCompletionQueueSPI>)q.queue completionQueue] == nil);

		std::mutex lock;
		std::mutex *logLock = &lock;
		std::vector<std::string> log;
		std::vector<std::string> *logp = &log;
		auto where = [] {
			if (RgfxCompletionThread::onCurrentThread())
				return std::string("thread");
			if (dispatch_get_specific(&key) == &key)
				return std::string("given");
			const char *label = dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL);
			return std::string(std::strcmp(label, "com.Metal.CompletionQueueDispatch") == 0 ? "own"
			                                                                              : label);
		};
		auto make = [&](const char *name) {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			std::string n = name;
			[cb addScheduledHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				std::lock_guard<std::mutex> hold(*logLock);
				logp->push_back("s" + n + "@" + where());
			}];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				std::lock_guard<std::mutex> hold(*logLock);
				logp->push_back("c" + n + "@" + where());
			}];
			[cb commit];
			return cb;
		};
		id<MTLCommandBuffer> before = make("0");
		const uint64_t s0 = nextSeqno(q);
		hostScheduled(q, *driven.kext, s0, before);
		hostComplete(q, *driven.kext, s0, before);
		[before waitUntilCompleted];

		[(id<QueueTestCompletionQueueSPI>)q.queue setCompletionQueue:given];
		CHECK([(id<QueueTestCompletionQueueSPI>)q.queue completionQueue] == given);
		id<MTLCommandBuffer> first = make("1");
		const uint64_t s1 = nextSeqno(q);
		id<MTLCommandBuffer> second = make("2");
		const uint64_t s2 = nextSeqno(q);
		hostScheduled(q, *driven.kext, s1, first);
		hostComplete(q, *driven.kext, s1, first);
		hostComplete(q, *driven.kext, s2, second); // no CB_SCHEDULED: the completion stands for it
		[second waitUntilCompleted];
		std::lock_guard<std::mutex> hold(lock);
		std::vector<std::string> want = {"s0@own",   "c0@own",   "s1@given",
		                                 "c1@given", "s2@given", "c2@given"};
		CHECK(log == want);
	}
}

// A buffer with no handler and nothing to write back completes on the thread that takes its
// records off the ring, which wakes its waiter, as Metal's does for a buffer with no completed
// handler: its wait returns while the queue's completion queue runs nothing. One with a handler
// still runs there, and a buffer with no handler behind one whose record is still to run
// completes after it, in the ring's order, its status final before its wait returns.
void test_buffers_without_handlers_complete_where_seen()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		dispatch_queue_t given = dispatch_queue_create("test.completion", DISPATCH_QUEUE_SERIAL);
		[(id<QueueTestCompletionQueueSPI>)q.queue setCompletionQueue:given];
		dispatch_suspend(given);
		bool resumed = false;
		auto within = [](const std::function<bool()> &pred) {
			for (int i = 0; i < 5000 && !pred(); i++)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			return pred();
		};

		// No handler: the wait returns, Completed, with the completion queue suspended.
		id<MTLCommandBuffer> plain = [q.queue commandBuffer];
		[plain commit];
		const uint64_t s0 = nextSeqno(q);
		std::atomic<bool> waited{false};
		std::atomic<bool> *waitedp = &waited;
		MTLCommandBufferStatus atReturn = MTLCommandBufferStatusNotEnqueued;
		std::thread waiter([plain, waitedp, &atReturn] {
			[plain waitUntilCompleted];
			atReturn = plain.status;
			waitedp->store(true);
		});
		hostScheduled(q, *driven.kext, s0, plain);
		hostComplete(q, *driven.kext, s0, plain);
		const bool seen = within([&] { return waited.load(); });
		CHECK(seen);
		if (!seen) {
			dispatch_resume(given);
			resumed = true;
		}
		waiter.join();
		CHECK(atReturn == MTLCommandBufferStatusCompleted);

		// A handler: its record waits for the queue, and so does a buffer with none behind it.
		__block MTLCommandBufferStatus behindAtHandler = MTLCommandBufferStatusCompleted;
		id<MTLCommandBuffer> handled = [q.queue commandBuffer];
		id<MTLCommandBuffer> behind = [q.queue commandBuffer];
		__unsafe_unretained id<MTLCommandBuffer> behindRaw = behind; // alive through the test
		[handled addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			behindAtHandler = behindRaw.status;
		}];
		[handled commit];
		const uint64_t s1 = nextSeqno(q);
		[behind commit];
		const uint64_t s2 = nextSeqno(q);
		hostComplete(q, *driven.kext, s1, handled);
		hostComplete(q, *driven.kext, s2, behind);
		// Both taken off the ring; neither delivered while the queue runs nothing.
		CHECK(within([&] { return q.completion.consumerCount() == q.completion.produced; }));
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		CHECK(resumed || handled.status != MTLCommandBufferStatusCompleted);
		CHECK(resumed || behind.status != MTLCommandBufferStatusCompleted);
		if (!resumed)
			dispatch_resume(given);
		[behind waitUntilCompleted];
		CHECK(handled.status == MTLCommandBufferStatusCompleted);
		CHECK(behindAtHandler != MTLCommandBufferStatusCompleted);
		CHECK(behind.status == MTLCommandBufferStatusCompleted);
	}
}

// waitUntilCompleted returns once a buffer's completed handlers have run, not behind the release of
// what it kept, as Metal's does (measured on the M3 Max, oracle_released): the first of its objects
// to go here waits for the wait to have returned. They have all gone before the queue's next buffer
// is seen complete, so an app that waits for each buffer never has two buffers' objects still to go.
// With no handler, delivered by the thread that takes the record, and with one, on the queue's
// completion queue.
void test_a_wait_returns_before_what_its_buffer_kept_goes()
{
	constexpr int kKept = 1000;
	for (const bool handler : {false, true}) {
		@autoreleasepool {
			Queue q(true);
			Driven driven({&q});
			gQueueTestWaitReturned = dispatch_semaphore_create(0);
			gQueueTestGone.store(0);
			gQueueTestWentAfterTheWait.store(false);
			std::atomic<bool> handled{false};
			std::atomic<bool> *handledp = &handled;
			__block int goneAtHandler = -1;
			id<MTLCommandBuffer> cb = nil;
			@autoreleasepool {
				cb = [q.queue commandBuffer];
				NSMutableArray<id<MTLResource>> *kept = [NSMutableArray array];
				for (int i = 0; i < kKept; i++)
					[kept addObject:[[QueueTestSlowToGo alloc] initWithObjId:0x1000 + i
					                                                  device:nil
					                                              serializer:nullptr]];
				std::vector<__unsafe_unretained id<MTLResource>> named(kKept);
				[kept getObjects:named.data() range:NSMakeRange(0, kKept)];
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e useResources:named.data() count:kKept usage:MTLResourceUsageRead];
				[e endEncoding];
				if (handler)
					[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
						(void)x;
						goneAtHandler = gQueueTestGone.load();
						handledp->store(true);
					}];
				[cb commit];
			}
			CHECK(gQueueTestGone.load() == 0);
			const uint64_t s0 = nextSeqno(q);
			hostComplete(q, *driven.kext, s0, cb);
			[cb waitUntilCompleted];
			CHECK(handled.load() == handler);
			CHECK(!handler || goneAtHandler == 0);
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
			dispatch_semaphore_signal(gQueueTestWaitReturned);

			id<MTLCommandBuffer> next = [q.queue commandBuffer];
			[next commit];
			const uint64_t s1 = nextSeqno(q);
			hostComplete(q, *driven.kext, s1, next);
			[next waitUntilCompleted];
			CHECK(gQueueTestGone.load() == kKept);
			CHECK(gQueueTestWentAfterTheWait.load());
		}
	}
}

// A buffer with a completed handler and no scheduled handler is scheduled on the thread that takes
// its CB_SCHEDULED off the ring: Scheduled, and its waitUntilScheduled returned, while the queue's
// completion queue runs nothing, its completed handler still to run there. Behind a record of its
// queue still to run, a later one's scheduling waits its turn, Committed until that record ran.
void test_scheduling_without_a_scheduled_handler_runs_where_seen()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		dispatch_queue_t given = dispatch_queue_create("test.completion", DISPATCH_QUEUE_SERIAL);
		[(id<QueueTestCompletionQueueSPI>)q.queue setCompletionQueue:given];
		dispatch_suspend(given);
		bool resumed = false;
		auto within = [](const std::function<bool()> &pred) {
			for (int i = 0; i < 5000 && !pred(); i++)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			return pred();
		};

		__block int firstRan = 0;
		__block MTLCommandBufferStatus laterAtFirst = MTLCommandBufferStatusNotEnqueued;
		id<MTLCommandBuffer> first = [q.queue commandBuffer];
		id<MTLCommandBuffer> later = [q.queue commandBuffer];
		__unsafe_unretained id<MTLCommandBuffer> laterRaw = later; // alive through the test
		[first addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			laterAtFirst = laterRaw.status;
			firstRan = 1;
		}];
		[later addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
		}];
		[first commit];
		const uint64_t s0 = nextSeqno(q);
		[later commit];
		const uint64_t s1 = nextSeqno(q);
		std::atomic<bool> waited{false};
		std::atomic<bool> *waitedp = &waited;
		MTLCommandBufferStatus atReturn = MTLCommandBufferStatusNotEnqueued;
		std::thread waiter([first, waitedp, &atReturn] {
			[first waitUntilScheduled];
			atReturn = first.status;
			waitedp->store(true);
		});
		hostScheduled(q, *driven.kext, s0, first);
		const bool seen = within([&] { return waited.load(); });
		CHECK(seen);
		if (!seen) {
			dispatch_resume(given);
			resumed = true;
		}
		waiter.join();
		CHECK(atReturn == MTLCommandBufferStatusScheduled);
		CHECK(resumed || firstRan == 0);

		// The first's completion goes to the queue, still suspended; the later one's scheduling,
		// behind it, waits there too.
		hostComplete(q, *driven.kext, s0, first);
		hostScheduled(q, *driven.kext, s1, later);
		CHECK(within([&] { return q.completion.consumerCount() == q.completion.produced; }));
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		CHECK(resumed || later.status == MTLCommandBufferStatusCommitted);
		if (!resumed)
			dispatch_resume(given);
		[later waitUntilScheduled];
		CHECK(firstRan == 1);
		CHECK(laterAtFirst == MTLCommandBufferStatusCommitted);
		CHECK(later.status == MTLCommandBufferStatusScheduled);
		hostComplete(q, *driven.kext, s1, later);
		[later waitUntilCompleted];
		CHECK(later.status == MTLCommandBufferStatusCompleted);
	}
}

// One queue's records run one at a time, in the ring's order, the status flips among them: while
// an earlier buffer's completed handler runs, a later buffer whose CB_SCHEDULED came first is
// Scheduled, and one whose CB_SCHEDULED came after is still Committed, its scheduled handler
// unrun; the later buffer's handlers run once that one returns, and a wait for it returns only
// then, as Metal's does on all three GPUs. Another queue's handlers run meanwhile.
void test_one_queues_handlers_run_in_order()
{
	for (int scheduledFirst = 1; scheduledFirst >= 0; scheduledFirst--) {
		@autoreleasepool {
			Queue q1(true), q2(true);
			Driven driven({&q1, &q2});
			std::atomic<int> earlierDone{0};
			std::atomic<int> *earlierDonep = &earlierDone;
			std::atomic<int> laterScheduledRan{0};
			std::atomic<int> *laterScheduledRanp = &laterScheduledRan;
			__block long laterWhileEarlier = -1;
			__block int laterScheduledRanWhileEarlier = -1;
			__block int laterRanAfter = -1;
			__block int otherQueueDuring = -1;
			dispatch_semaphore_t otherRan = dispatch_semaphore_create(0);
			id<MTLCommandBuffer> earlier = [q1.queue commandBuffer];
			id<MTLCommandBuffer> later = [q1.queue commandBuffer];
			id<MTLCommandBuffer> other = [q2.queue commandBuffer];
			[earlier addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				otherQueueDuring = waitFor(otherRan, 3) == 0;
				std::this_thread::sleep_for(std::chrono::milliseconds(50));
				laterWhileEarlier = (long)later.status;
				laterScheduledRanWhileEarlier = laterScheduledRanp->load();
				earlierDonep->store(1);
			}];
			[later addScheduledHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				laterScheduledRanp->store(1);
			}];
			[later addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				laterRanAfter = earlierDonep->load();
			}];
			[other addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				dispatch_semaphore_signal(otherRan);
			}];
			[earlier commit];
			const uint64_t se = nextSeqno(q1);
			[later commit];
			const uint64_t sl = nextSeqno(q1);
			[other commit];
			const uint64_t so = nextSeqno(q2);
			if (scheduledFirst)
				hostScheduled(q1, *driven.kext, sl, later);
			hostComplete(q1, *driven.kext, se, earlier);
			if (!scheduledFirst)
				hostScheduled(q1, *driven.kext, sl, later);
			hostComplete(q1, *driven.kext, sl, later);
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
			hostComplete(q2, *driven.kext, so, other);
			[later waitUntilCompleted];
			CHECK(earlierDone.load() == 1); // the wait returned after the earlier handler
			CHECK(laterWhileEarlier == (scheduledFirst ? MTLCommandBufferStatusScheduled
			                                           : MTLCommandBufferStatusCommitted));
			CHECK(laterScheduledRanWhileEarlier == scheduledFirst);
			CHECK(laterRanAfter == 1);
			CHECK(otherQueueDuring == 1);
			CHECK(later.status == MTLCommandBufferStatusCompleted);
		}
	}
}

// A handler's commitAndWaitUntilSubmitted of a buffer of its own queue returns at the host's
// CB_SCHEDULED, as Metal's returns there, though the queue's handlers wait behind it. The queue's
// slots wait for the handlers, as Metal's do (tools/oracle/oracle_slots, the M3 Max): while one
// stands on a full queue, neither its own buffer's slot nor that of a later one the host has done
// lets another buffer be made; both go back once it has returned.
void test_slots_wait_for_handlers_and_submission_does_not()
{
	@autoreleasepool {
		Queue q(true, 3);
		Driven driven({&q});
		RgfxCommandQueue *queue = q.queue;
		dispatch_semaphore_t made = dispatch_semaphore_create(0);
		dispatch_semaphore_t submitted = dispatch_semaphore_create(0);
		dispatch_semaphore_t go = dispatch_semaphore_create(0);
		__block id<MTLCommandBuffer> inside = nil;
		__block BOOL submittedOK = NO;
		id<MTLCommandBuffer> a = [queue commandBuffer];
		id<MTLCommandBuffer> b = [queue commandBuffer];
		[a addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			inside = [queue commandBuffer]; // the third slot
			dispatch_semaphore_signal(made);
			submittedOK = [(id<MTLCommandBufferSPI>)inside commitAndWaitUntilSubmitted];
			dispatch_semaphore_signal(submitted);
			waitFor(go, 10);
		}];
		[a commit];
		const uint64_t sa = nextSeqno(q);
		[b commit];
		const uint64_t sb = nextSeqno(q);
		hostComplete(q, *driven.kext, sa, a);
		CHECK(waitFor(made, 5) == 0);
		// The host takes `inside` and schedules it while a's handler waits in its submission.
		const uint64_t si = nextSeqno(q);
		hostScheduled(q, *driven.kext, si, inside);
		CHECK(waitFor(submitted, 5) == 0);
		CHECK(submittedOK);
		std::thread maker([queue, made] {
			@autoreleasepool {
				for (int i = 0; i < 2; i++) {
					CHECK([queue commandBuffer] != nil);
					dispatch_semaphore_signal(made);
				}
			}
		});
		hostComplete(q, *driven.kext, sb, b);
		CHECK(waitFor(made, 0.1) != 0); // a and b are done, and a's handler stands
		dispatch_semaphore_signal(go);
		CHECK(waitFor(made, 5) == 0);
		CHECK(waitFor(made, 5) == 0);
		maker.join();
		hostComplete(q, *driven.kext, si, inside);
		[inside waitUntilCompleted];
		CHECK(b.status == MTLCommandBufferStatusCompleted);
	}
}

// Behind a handler that stands, a completed one or a scheduled one, an app that goes on makes its
// queue's count of buffers and no more, as on Metal's queue (tools/oracle/oracle_slots), though the
// host has done every one: what its buffers keep is never more than that many hold. Once the
// handler returns, the app goes on and all of it goes.
void test_a_handler_that_stands_holds_its_queue_at_its_count()
{
	constexpr int kCount = 4;
	for (const bool scheduled : {false, true}) {
		@autoreleasepool {
			Queue q(true, kCount);
			Driven driven({&q});
			RgfxCommandQueue *queue = q.queue;
			dispatch_semaphore_t go = dispatch_semaphore_create(0);
			dispatch_semaphore_t stands = dispatch_semaphore_create(0);
			gQueueTestLiving.store(0);
			NSMutableArray<id<MTLCommandBuffer>> *made = [NSMutableArray array];
			void (^makeOne)(void) = ^{
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					QueueTestCounted *kept = [[QueueTestCounted alloc] initWithObjId:0x1000
					                                                          device:nil
					                                                      serializer:nullptr];
					gQueueTestLiving.fetch_add(1);
					id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
					[e useResource:kept usage:MTLResourceUsageRead];
					[e endEncoding];
					if (made.count == 0) {
						MTLCommandBufferHandler stand = ^(id<MTLCommandBuffer> x) {
							(void)x;
							dispatch_semaphore_signal(stands);
							waitFor(go, 10);
						};
						if (scheduled)
							[cb addScheduledHandler:stand];
						else
							[cb addCompletedHandler:stand];
					}
					[made addObject:cb];
					[cb commit];
				}
			};
			for (int i = 0; i < kCount; i++) {
				makeOne();
				const uint64_t seqno = nextSeqno(q);
				hostScheduled(q, *driven.kext, seqno, made[i]);
				hostComplete(q, *driven.kext, seqno, made[i]);
			}
			CHECK(waitFor(stands, 5) == 0);
			std::thread app([makeOne] {
				for (int i = 0; i < kCount; i++)
					makeOne();
			});
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			CHECK(gQueueTestLiving.load() == kCount);
			dispatch_semaphore_signal(go);
			app.join();
			CHECK(made.count == 2 * kCount);
			for (int i = kCount; i < 2 * kCount; i++)
				hostComplete(q, *driven.kext, nextSeqno(q), made[i]);
			for (id<MTLCommandBuffer> cb in made)
				[cb waitUntilCompleted];
			for (int i = 0; i < 5000 && gQueueTestLiving.load() != 0; i++)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			CHECK(gQueueTestLiving.load() == 0);
		}
	}
}

// The cb_obj_ids of the command buffers posted on `q`'s submission ring since the last call, in
// ring order.
std::vector<uint64_t> posted(Queue &q)
{
	std::vector<uint64_t> out;
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	while (q.submit.next(&h, &bytes)) {
		if (h.type != RGFX_CMD_COMMAND_BUFFER)
			continue;
		RgfxCommandBuffer cbh = {};
		std::memcpy(&cbh, bytes.data(), sizeof(cbh));
		out.push_back(cbh.cb_obj_id);
	}
	return out;
}

uint64_t objId(id<MTLCommandBuffer> cb)
{
	return ((RgfxResource *)cb).rgfxObjId;
}

// Command buffers run in the order they were enqueued, whatever order they are committed in, as
// Metal's do on all three GPUs: one committed before a buffer enqueued ahead of it is not posted,
// and stays Committed, until that one is committed; then both go, the earlier first. A commit
// with no enqueue enqueues the buffer there. An enqueued buffer let go uncommitted stays and
// holds back the buffers after it, as Metal's does.
void test_buffers_run_in_enqueue_order()
{
	@autoreleasepool {
		Queue q;
		id<MTLCommandBuffer> a = [q.queue commandBuffer];
		id<MTLCommandBuffer> b = [q.queue commandBuffer];
		CHECK(a.status == MTLCommandBufferStatusNotEnqueued);
		[a enqueue];
		[b enqueue];
		CHECK(a.status == MTLCommandBufferStatusEnqueued && b.status == MTLCommandBufferStatusEnqueued);
		[b commit];
		CHECK(b.status == MTLCommandBufferStatusCommitted);
		CHECK(posted(q).empty());
		// Committed without an enqueue, behind both.
		id<MTLCommandBuffer> c = [q.queue commandBuffer];
		[c commit];
		CHECK(posted(q).empty());
		[a commit];
		CHECK((posted(q) == std::vector<uint64_t>{objId(a), objId(b), objId(c)}));
		// The enqueue a commit makes is its only one: nothing waits behind a posted buffer.
		id<MTLCommandBuffer> d = [q.queue commandBuffer];
		[d commit];
		CHECK((posted(q) == std::vector<uint64_t>{objId(d)}));
	}
	@autoreleasepool {
		Queue q;
		__weak id<MTLCommandBuffer> weakA = nil;
		@autoreleasepool {
			id<MTLCommandBuffer> a = [q.queue commandBuffer];
			weakA = a;
			[a enqueue];
		}
		CHECK(weakA != nil);
		id<MTLCommandBuffer> b = [q.queue commandBuffer];
		[b commit];
		CHECK(posted(q).empty());
		CHECK(b.status == MTLCommandBufferStatusCommitted);
		id<MTLCommandBuffer> a = weakA;
		[a commit];
		CHECK((posted(q) == std::vector<uint64_t>{objId(a), objId(b)}));
	}
}

// Buffers enqueued in one order and committed from several threads at once, in any order, go on
// the ring in the enqueue order.
void test_threads_commit_in_enqueue_order()
{
	@autoreleasepool {
		Queue q;
		const int n = 400;
		NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray array];
		std::vector<uint64_t> want;
		for (int i = 0; i < n; i++) {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
			[e fillBuffer:handle(7) range:NSMakeRange(0, 4) value:static_cast<uint8_t>(i)];
			[e endEncoding];
			[cb enqueue];
			[cbs addObject:cb];
			want.push_back(objId(cb));
		}
		// The host takes the ring as the threads post, so it never fills.
		std::atomic<bool> stop{false};
		std::vector<uint64_t> got;
		std::thread host([&] {
			while (!stop.load()) {
				for (uint64_t id : posted(q))
					got.push_back(id);
				std::this_thread::yield();
			}
			for (uint64_t id : posted(q))
				got.push_back(id);
		});
		std::vector<std::thread> threads;
		for (int t = 0; t < 4; t++) {
			threads.emplace_back([cbs, t] {
				@autoreleasepool {
					// Each thread commits every fourth buffer, from the last.
					for (int i = n - 1 - t; i >= 0; i -= 4)
						[cbs[static_cast<NSUInteger>(i)] commit];
				}
			});
		}
		for (std::thread &th : threads)
			th.join();
		stop.store(true);
		host.join();
		CHECK(got == want);
	}
}

// commitAndWaitUntilSubmitted of a buffer behind one enqueued and not yet committed returns only
// once that one is committed and both are submitted, as Metal's does.
void test_submitted_waits_for_the_buffers_before()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		id<MTLCommandBuffer> a = [q.queue commandBuffer];
		id<MTLCommandBuffer> b = [q.queue commandBuffer];
		[a enqueue];
		std::vector<uint64_t> order;
		std::thread host([&] {
			// The host schedules each buffer as it takes it.
			for (int taken = 0; taken < 2;) {
				RgfxMsgHeader h = {};
				std::vector<uint8_t> bytes;
				if (!q.submit.next(&h, &bytes)) {
					std::this_thread::sleep_for(std::chrono::milliseconds(1));
					continue;
				}
				RgfxCommandBuffer cbh = {};
				std::memcpy(&cbh, bytes.data(), sizeof(cbh));
				order.push_back(cbh.cb_obj_id);
				hostScheduled(q, *driven.kext, h.seqno, cbh.cb_obj_id == objId(a) ? a : b);
				taken++;
			}
		});
		// The wait is counted from before a's commit is scheduled, so it is at least the 50 ms
		// before it however late this thread gets to the call.
		const auto start = std::chrono::steady_clock::now();
		std::thread late([a] {
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			[a commit];
		});
		CHECK([(id<MTLCommandBufferSPI>)b commitAndWaitUntilSubmitted]);
		CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(40));
		late.join();
		host.join();
		CHECK((order == std::vector<uint64_t>{objId(a), objId(b)}));
	}
}

// A resource answers isComplete and isWriteComplete NO, and its waitUntilComplete waits, while a
// command buffer that names it is submitted and its completion is yet to be taken: the Intel
// 630's answers once the buffer is scheduled, for any use (docs/graphics-kext/dgpu-oracle.md,
// Q26). Before (encoded, or committed and not yet submitted) it answers YES at once, as all three
// Macs do, and so does a resource no buffer in flight names. Apple's GL renderer reads a texture
// back with getBytes: after its waitUntilComplete, behind a draw committed on another queue with
// unretained references, as this one is: answered at once, the read saw the texture as it was
// before the draw (macOS 11.7.11's Safari WebGL on a 780M host). The wait ends at the
// completion's take, not behind an earlier buffer's handler on its queue, as the 630's returns
// with the buffer still Scheduled.
void test_resources_wait_for_their_buffers_in_flight()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		auto spiHandle = [](uint64_t objId) {
			return [[QueueTestSpiHandle alloc] initWithObjId:objId device:nil serializer:nullptr];
		};
		auto draw = [](id<MTLCommandBuffer> cb, id<MTLTexture> target) {
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = target;
			[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
		};
		QueueTestSpiHandle *drawn = spiHandle(51), *other = spiHandle(52);
		id<MTLCommandBuffer> cb = [q.queue commandBufferWithUnretainedReferences];
		draw(cb, (id<MTLTexture>)drawn);
		CHECK([drawn isComplete] && [drawn isWriteComplete]);
		[cb commit];
		CHECK([drawn isComplete] && [drawn isWriteComplete]);
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		[cb waitUntilScheduled];
		CHECK(![drawn isComplete] && ![drawn isWriteComplete]);
		CHECK([other isComplete] && [other isWriteComplete]);
		[other waitUntilComplete];
		std::atomic<bool> waited{false};
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		std::thread waiter([&] {
			[drawn waitUntilComplete];
			waited.store(true);
			dispatch_semaphore_signal(done);
		});
		CHECK(waitFor(done, 0.1) != 0 && !waited.load());
		hostComplete(q, *driven.kext, seqno, cb);
		CHECK(waitFor(done, 5) == 0);
		waiter.join();
		CHECK([drawn isComplete] && [drawn isWriteComplete]);
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);

		// Behind a buffer of its queue whose completed handler has not returned, the wait ends at
		// the take of its own buffer's completion, with that buffer not yet complete.
		dispatch_semaphore_t release = dispatch_semaphore_create(0);
		id<MTLCommandBuffer> first = [q.queue commandBuffer];
		[first addCompletedHandler:^(id<MTLCommandBuffer>) {
			dispatch_semaphore_wait(release, DISPATCH_TIME_FOREVER);
		}];
		[first commit];
		const uint64_t firstSeqno = nextSeqno(q);
		id<MTLCommandBuffer> second = [q.queue commandBuffer];
		draw(second, (id<MTLTexture>)drawn);
		[second commit];
		const uint64_t secondSeqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, firstSeqno, first);
		hostScheduled(q, *driven.kext, secondSeqno, second);
		[second waitUntilScheduled];
		CHECK(![drawn isComplete]);
		hostComplete(q, *driven.kext, firstSeqno, first);
		hostComplete(q, *driven.kext, secondSeqno, second);
		std::thread late([&] {
			[drawn waitUntilComplete];
			dispatch_semaphore_signal(done);
		});
		CHECK(waitFor(done, 5) == 0);
		late.join();
		CHECK(second.status != MTLCommandBufferStatusCompleted);
		dispatch_semaphore_signal(release);
		[second waitUntilCompleted];
		CHECK(first.status == MTLCommandBufferStatusCompleted &&
		      second.status == MTLCommandBufferStatusCompleted);
	}
}

// A command buffer counts the resources it keeps in and out of flight by what their naming found
// (RgfxKept): its submission and its landing ask no kept object its class, an object of the app's
// own among them included, while its resources still read in flight from its submission to its
// completion's take, as the test above has them.
void test_a_buffer_counts_its_resources_in_flight_asking_no_class()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		auto spiHandle = [](uint64_t objId) {
			return [[QueueTestSpiHandle alloc] initWithObjId:objId device:nil serializer:nullptr];
		};
		auto pass = [](id<MTLCommandBuffer> cb, id<MTLTexture> target) {
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = target;
			return [cb renderCommandEncoderWithDescriptor:rp];
		};
		QueueTestSpiHandle *first = spiHandle(61), *second = spiHandle(62);
		QueueTestForeignState *foreign = [QueueTestForeignState new];
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		id<MTLRenderCommandEncoder> enc = pass(cb, (id<MTLTexture>)first);
		[enc setDepthStencilState:(id<MTLDepthStencilState>)foreign];
		[enc endEncoding];
		[pass(cb, (id<MTLTexture>)second) endEncoding];
		// Its naming asked: it is kept as none of ours.
		const int asked = gQueueTestForeignKindAsks.load();
		CHECK(asked >= 1);
		[cb commit];
		CHECK([first isComplete] && [second isComplete]);
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		[cb waitUntilScheduled];
		CHECK(![first isComplete] && ![second isComplete]);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
		CHECK([first isComplete] && [second isComplete]);
		CHECK(gQueueTestForeignKindAsks.load() == asked);
	}
}

// A buffer's submission runs once (rgfxReachSubmitted: its resources counted in flight once, its
// group left once), whichever thread gets there first: the thread in commitAndWaitUntilSubmitted,
// which the vector for the buffer's CB_SUBMITTED wakes beside the completion thread and which
// finds the record on the ring, or the completion thread, which takes it. Over many buffers, each
// with the two racing for its record: each wait returns YES with the buffer Committed, its
// scheduled handler runs once, then its completed handler once, and its resources are out of
// flight once it completes.
void test_reach_submitted_runs_once_from_both_threads()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		auto pass = [](id<MTLCommandBuffer> cb, id<MTLTexture> target) {
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = target;
			return [cb renderCommandEncoderWithDescriptor:rp];
		};
		for (uint64_t i = 0; i < 200; i++) {
			@autoreleasepool {
				QueueTestSpiHandle *drawn =
				    [[QueueTestSpiHandle alloc] initWithObjId:1000 + i device:nil serializer:nullptr];
				id<MTLCommandBuffer> cb = [q.queue commandBuffer];
				[pass(cb, (id<MTLTexture>)drawn) endEncoding];
				auto stage = std::make_shared<std::atomic<int>>(0);
				auto wrong = std::make_shared<std::atomic<int>>(0);
				[cb addScheduledHandler:^(id<MTLCommandBuffer>) {
					if (stage->exchange(1) != 0)
						wrong->fetch_add(1);
				}];
				[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
					if (stage->exchange(2) != 1)
						wrong->fetch_add(1);
				}];
				std::atomic<bool> answer{false};
				std::atomic<int> atReturn{-1};
				id<MTLCommandBuffer> waited = cb;
				std::thread waiter([&answer, &atReturn, waited] {
					answer.store([(id<MTLCommandBufferSPI>)waited commitAndWaitUntilSubmitted]);
					atReturn.store(static_cast<int>(waited.status));
				});
				const uint64_t seqno = nextSeqno(q);
				hostSubmitted(q, *driven.kext, seqno, cb);
				waiter.join();
				CHECK(answer.load());
				CHECK(atReturn.load() == static_cast<int>(MTLCommandBufferStatusCommitted));
				CHECK(stage->load() == 0);
				hostScheduled(q, *driven.kext, seqno, cb);
				hostComplete(q, *driven.kext, seqno, cb);
				[cb waitUntilCompleted];
				CHECK(cb.status == MTLCommandBufferStatusCompleted);
				CHECK(stage->load() == 2 && wrong->load() == 0);
				CHECK([drawn isComplete] && [drawn isWriteComplete]);
			}
		}
	}
}

// A second enqueue, an enqueue after the commit and a second commit end the process at the call
// with Metal's words, as Metal does on all three GPUs. (They used to do nothing.)
void test_enqueue_and_commit_are_once()
{
	const char *enqueued = "-[_MTLCommandBuffer enqueue]: failed assertion `enqueue an already "
	                       "enqueued command buffer'";
	checkDies("enqueue-twice", enqueued);
	checkDies("enqueue-after-commit", enqueued);
	checkDies("commit-twice", "-[IOGPUMetalCommandBuffer validate]: failed assertion `commit an "
	                          "already committed command buffer'");
	checkDies("commit-and-wait-after-commit", "commit an already committed command buffer");
}

// An event call with an encoder of the buffer open ends the process at the call with Metal's words,
// as Metal does on the M3 Max, the AMD 5300M and the Intel 630 for a blit, compute, render and
// parallel render encoder, with a shared event or a plain one (oracle_cmdbuf evsig_open_*,
// evwait_open_* and schedsig_open; docs/graphics-kext/dgpu-oracle.md, Q53), before the buffer's
// stream reaches the host. (The stream used to go to the host with the event's op inside the
// encoder, which the host faulted.)
void test_an_event_call_with_an_encoder_open_ends_the_process()
{
	const char *signal = "-[MTLIOAccelCommandBuffer encodeSignalEvent:value:]: failed assertion "
	                     "`encodeSignalEvent:value: with uncommitted encoder'";
	const char *wait = "-[MTLIOAccelCommandBuffer encodeWaitForEvent:value:]: failed assertion "
	                   "`encodeWaitForEvent:value: with uncommitted encoder'";
	for (const char *kind : {"blit", "compute", "render", "parallel"}) {
		checkDies((std::string("signal-open-") + kind).c_str(), signal);
		checkDies((std::string("wait-open-") + kind).c_str(), wait);
	}
	checkDies("signal-open-plain", signal);
#if defined(__arm64__)
	checkDies("scheduled-open-blit", "encodeSignalEventScheduled:value: with uncommitted encoder'");
#endif
}

// A commit with an encoder of the buffer open ends the process with Metal's words, as Metal does on
// all three GPUs for each kind (oracle_cmdbuf open_commit_*), before the buffer's stream reaches
// the host; so does the commit after a parallel render encoder let go without its end, which Metal
// lets go (open_release_parallel). (The stream used to reach the host with the encoder open, which
// the host faulted at the stream's end.)
void test_a_commit_with_an_encoder_open_ends_the_process()
{
	const char *words = "-[MTLIOAccelCommandBuffer validate]: failed assertion `commit command "
	                    "buffer with uncommitted encoder'";
	for (const char *kind : {"blit", "compute", "render", "parallel"})
		checkDies((std::string("commit-open-") + kind).c_str(), words);
	checkDies("release-open-parallel", words);
}

// An encoder of any kind made while one of the buffer is open ends the process with the M3 Max's
// words, as the M3 Max and the Intel 630 end the two pairs measured (oracle_cmdbuf
// open_newblit_blit and open_newcompute_render; the AMD 5300M makes the encoder), before the
// buffer's stream reaches the host. (The stream used to reach the host with the second encoder
// begun inside the first, which the host faulted.)
void test_an_encoder_made_with_another_open_ends_the_process()
{
	auto words = [](const char *maker) {
		return std::string("-[AGXG15XFamilyCommandBuffer ") + maker +
		       "]: failed assertion `A command encoder is already encoding to this command buffer'";
	};
	checkDies("blit-in-blit", words("blitCommandEncoder").c_str());
	checkDies("compute-in-render", words("computeCommandEncoder").c_str());
	checkDies("render-in-compute", words("renderCommandEncoderWithDescriptor:").c_str());
	checkDies("parallel-in-blit", words("parallelRenderCommandEncoderWithDescriptor:").c_str());
	checkDies("blit-in-parallel", words("blitCommandEncoder").c_str());
}

// An encoder let go without its end ends the process with Metal's words, as Metal does on all
// three GPUs for a blit, compute and render encoder (oracle_cmdbuf open_release_*), before the
// buffer's stream reaches the host. A parallel render encoder's sub-encoder let go so ends it at
// its parallel encoder's end, as on the M3 Max (open_release_sub; the x86 Macs end it at its
// release). (The buffer used to go to the host with the encoder open, which the host faulted.)
void test_an_encoder_let_go_without_its_end_ends_the_process()
{
	const char *words = "-[_MTLCommandEncoder dealloc]: failed assertion `Command encoder released "
	                    "without endEncoding'";
	for (const char *kind : {"blit", "compute", "render", "sub"})
		checkDies((std::string("release-open-") + kind).c_str(), words);
}

// The region's blocks, placed one after another past the floor up to `limit`, and those live.
struct Blocks {
	uint64_t next = RGFX_ALLOCATIONS_OFFSET;
	uint64_t limit = 0;
	uint64_t made = 0;
	std::vector<uint64_t> live;
	static bool alloc(void *c, uint64_t size, uint64_t align, uint64_t *offset)
	{
		Blocks *b = static_cast<Blocks *>(c);
		const uint64_t at = (b->next + align - 1) & ~(align - 1);
		if (at + size > b->limit)
			return false;
		b->next = at + size;
		b->made++;
		b->live.push_back(at);
		*offset = at;
		return true;
	}
	static void release(void *c, uint64_t offset)
	{
		std::vector<uint64_t> &live = static_cast<Blocks *>(c)->live;
		for (auto it = live.begin(); it != live.end(); ++it) {
			if (*it == offset) {
				live.erase(it);
				return;
			}
		}
		CHECK(false); // a block released twice, or never placed
	}
};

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

// A buffer that writes only surfaces in place retires its writes as the completion thread takes
// its completion, before its handlers, which run behind the queue's earlier ones: a CPU lock
// waiting for its writes goes on there, as Metal's waits only for the GPU. Its delivery retires
// nothing more. A buffer that writes a copy retires once the queue's write-back queue has written
// the copy back, and so does a later buffer of its queue that writes only surfaces in place,
// behind it, as the kext retires a queue's writes up to a seqno: the copy's would otherwise
// retire before its write-back. Neither waits for the handlers before them, so a handler that
// locks a surface a later buffer of its queue writes waits only for that buffer's write-back;
// their deliveries wait for it. (They used to retire at their deliveries, behind the handlers:
// such a lock waited out the kext's 2 s, then went on without the results.) A held buffer (one
// that waits on an event below its value) that writes the copy and completes with no
// CB_SCHEDULED, its accesses not yet named, has its writes named there, once, before they
// retire there too, and its scheduling at its delivery names none: one named after its retire
// would hold the surface's CPU locks for good.
void test_in_place_writes_retire_at_the_take()
{
	struct Source {
		uint64_t inPlace = RGFX_ALLOCATIONS_OFFSET + 0x40000;
		uint64_t copy = RGFX_ALLOCATIONS_OFFSET + 0x60000;
		uint32_t inPlaceId = 0;
		std::atomic<int> given{0};
		std::mutex lock;
		std::vector<uint64_t> retired; // the seqnos, in the calls' order
		std::vector<uint64_t> named;   // the seqnos whose writes are named to the kext
		bool retiredUnnamed = false;   // whether any retired before it was named
		// The copied surface, once set, and its first byte at each retire after that.
		IOSurfaceRef copied = nullptr;
		std::vector<uint8_t> copiedAtRetire;
		static RgfxRegion::PagesAnswer pages(void *c, const void *, uint64_t, uint64_t,
		                                     uint32_t surfaceId, bool,
		                                     const RgfxSurfacePagesLayout *, uint64_t *offset,
		                                     uint64_t *serial, bool *fresh, bool *cached)
		{
			Source *src = static_cast<Source *>(c);
			if (surfaceId != src->inPlaceId)
				return RgfxRegion::kPagesRefused;
			src->given++;
			*offset = src->inPlace;
			*serial = 9;
			*fresh = true;
			*cached = false;
			return RgfxRegion::kPagesGiven;
		}
		static bool acquire(void *c, const void *, uint64_t, uint64_t, uint64_t *offset,
		                    uint64_t *serial, bool *fresh)
		{
			*offset = static_cast<Source *>(c)->copy;
			*serial = 10;
			*fresh = true;
			return true;
		}
		static void release(void *, uint64_t) {}
		static void writes(void *c, uint64_t, uint64_t seqno, const uint64_t *, uint32_t)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->named.push_back(seqno);
		}
		bool namedAt(uint64_t seqno)
		{
			std::lock_guard<std::mutex> hold(lock);
			return std::find(named.begin(), named.end(), seqno) != named.end();
		}
		long timesNamed(uint64_t seqno)
		{
			std::lock_guard<std::mutex> hold(lock);
			return std::count(named.begin(), named.end(), seqno);
		}
		static void retire(void *c, uint64_t, uint64_t seqno)
		{
			Source *src = static_cast<Source *>(c);
			std::lock_guard<std::mutex> hold(src->lock);
			src->retired.push_back(seqno);
			if (std::find(src->named.begin(), src->named.end(), seqno) == src->named.end())
				src->retiredUnnamed = true;
			if (src->copied != nullptr)
				src->copiedAtRetire.push_back(
				    *static_cast<const uint8_t *>(IOSurfaceGetBaseAddress(src->copied)));
		}
		std::vector<uint8_t> seenCopied()
		{
			std::lock_guard<std::mutex> hold(lock);
			return copiedAtRetire;
		}
		std::vector<uint64_t> seen()
		{
			std::lock_guard<std::mutex> hold(lock);
			return retired;
		}
	};
	@autoreleasepool {
		// Three slots: the test takes all three back once the completion thread has taken the
		// three buffers it holds, which it gives back at each take, after the retire's choice.
		Queue q(true, 3);
		int &calls = *new int(0);
		q.ids.setResourceIdSource(&fourIdChunks, &calls);
		// Never freed, as the rings: the textures may outlive the test.
		std::vector<uint8_t> &mem = *new std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x100000, 0);
		RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
		Source &src = *new Source();
		region.setSurfaceSource(&Source::acquire, &Source::release, &src);
		region.setSurfacePagesSource(&Source::pages, 16, &src);
		region.setSurfaceWriteSource(&Source::writes, &Source::retire, &src);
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
			                                       serializer:&q.ser];
		};
		RgfxIOSurfaceTexture *tp = over(inPlace);
		RgfxIOSurfaceTexture *tc = over(copied);
		CHECK(tp != nil && tc != nil && src.given == 1);
		auto draw = [&](id<MTLTexture> t) {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = t;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
			return cb;
		};
		// A buffer whose completed handler holds the queue's later records back until let go.
		dispatch_semaphore_t held = dispatch_semaphore_create(0);
		dispatch_semaphore_t letGo = dispatch_semaphore_create(0);
		auto holding = [&]() {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
				(void)c;
				dispatch_semaphore_signal(held);
				waitFor(letGo, 10);
			}];
			return cb;
		};
		auto retiredBecomes = [&](const std::vector<uint64_t> &want) {
			for (int i = 0; i < 5000 && src.seen() != want; i++)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			return src.seen() == want;
		};
		Driven driven({&q});

		// In place: retired at the take, while the handler before it holds its delivery.
		id<MTLCommandBuffer> hold = holding();
		[hold commit];
		const uint64_t sh = nextSeqno(q);
		id<MTLCommandBuffer> a = draw(tp);
		[a commit];
		const uint64_t sa = nextSeqno(q);
		hostComplete(q, *driven.kext, sh, hold);
		CHECK(waitFor(held, 5) == 0);
		hostComplete(q, *driven.kext, sa, a);
		CHECK(retiredBecomes({sa}));
		CHECK(a.status != MTLCommandBufferStatusCompleted);
		dispatch_semaphore_signal(letGo);
		[a waitUntilCompleted];
		CHECK(a.status == MTLCommandBufferStatusCompleted);
		CHECK(src.seen() == std::vector<uint64_t>({sa}));

		// A copy, then in place: both retire in order once the copy is written back, while the
		// handler before them holds their deliveries.
		hold = holding();
		[hold commit];
		const uint64_t sh2 = nextSeqno(q);
		id<MTLCommandBuffer> b = draw(tc);
		[b commit];
		const uint64_t sb = nextSeqno(q);
		id<MTLCommandBuffer> c = draw(tp);
		[c commit];
		const uint64_t sc = nextSeqno(q);
		{
			std::lock_guard<std::mutex> g(src.lock);
			src.copied = copied;
		}
		// What the GPU drew into the copy: its first row.
		std::memset(&mem[src.copy], 0x5a, 16 * 4);
		hostComplete(q, *driven.kext, sh2, hold);
		CHECK(waitFor(held, 5) == 0);
		hostComplete(q, *driven.kext, sb, b);
		hostComplete(q, *driven.kext, sc, c);
		CHECK(retiredBecomes({sa, sb, sc}));
		CHECK(src.seenCopied() == std::vector<uint8_t>({0x5a, 0x5a}));
		CHECK(b.status != MTLCommandBufferStatusCompleted &&
		      c.status != MTLCommandBufferStatusCompleted);
		dispatch_semaphore_signal(letGo);
		[c waitUntilCompleted];
		CHECK(b.status == MTLCommandBufferStatusCompleted &&
		      c.status == MTLCommandBufferStatusCompleted);
		CHECK(src.seen() == std::vector<uint64_t>({sa, sb, sc}));

		// Held, writing the copy: not named at its post; its completion, with no CB_SCHEDULED,
		// named, written back and retired while the handler before it holds its delivery;
		// scheduled at its delivery, naming nothing more; and the queue holds no buffer after it,
		// whose writes are named at its post.
		RgfxSharedEvent *gate = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                              device:nil
		                                                          serializer:&q.ser];
		CHECK(gate != nil);
		hold = holding();
		[hold commit];
		const uint64_t sh3 = nextSeqno(q);
		id<MTLCommandBuffer> d = [q.queue commandBuffer];
		[d encodeWaitForEvent:gate value:1];
		{
			MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = tc;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			[[d renderCommandEncoderWithDescriptor:rp] endEncoding];
		}
		[d commit];
		const uint64_t sd = nextSeqno(q);
		CHECK(src.namedAt(sb) && !src.namedAt(sd));
		std::memset(&mem[src.copy], 0x6b, 16 * 4);
		hostComplete(q, *driven.kext, sh3, hold);
		CHECK(waitFor(held, 5) == 0);
		hostComplete(q, *driven.kext, sd, d);
		CHECK(retiredBecomes({sa, sb, sc, sd}));
		CHECK(src.seenCopied() == std::vector<uint8_t>({0x5a, 0x5a, 0x6b}));
		CHECK(d.status != MTLCommandBufferStatusCompleted);
		dispatch_semaphore_signal(letGo);
		[d waitUntilCompleted];
		CHECK(d.status == MTLCommandBufferStatusCompleted);
		CHECK(src.timesNamed(sd) == 1);
		id<MTLCommandBuffer> e = draw(tp);
		[e commit];
		const uint64_t se = nextSeqno(q);
		CHECK(src.namedAt(se));
		hostComplete(q, *driven.kext, se, e);
		[e waitUntilCompleted];
		CHECK(e.status == MTLCommandBufferStatusCompleted && src.timesNamed(sd) == 1);
		std::lock_guard<std::mutex> g(src.lock);
		CHECK(!src.retiredUnnamed);
	}
}

// App memory of 0x4000 bytes at 0x11 under a no-copy buffer of `q`'s that the host does not use in
// place, and its GPU copy, a block of the region.
struct NoCopyBuffer {
	uint8_t *p = nullptr;
	RgfxBuffer *b = nil;
	uint8_t *block = nullptr;

	explicit NoCopyBuffer(Queue &q)
	{
		int &calls = *new int(0);
		q.ids.setResourceIdSource(&fourIdChunks, &calls);
		std::vector<uint8_t> &mem = *new std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x200000, 0);
		RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
		RgfxRegionSlabSource &slabSource = *new RgfxRegionSlabSource(region, q.ser);
		RgfxSlabs &slabs = *new RgfxSlabs(slabSource);
		vm_address_t app = 0;
		CHECK(vm_allocate(mach_task_self(), &app, 0x4000, VM_FLAGS_ANYWHERE) == KERN_SUCCESS);
		p = reinterpret_cast<uint8_t *>(app);
		std::memset(p, 0x11, 0x4000);
		b = [RgfxBuffer bufferWithBytesNoCopy:p
		                               length:0x4000
		                              options:MTLResourceStorageModeShared
		                          deallocator:nil
		                            maxLength:0
		                               region:&region
		                                slabs:&slabs
		                               device:nil
		                           serializer:&q.ser];
		CHECK(b != nil && [b rgfxShadow] != nullptr);
		// Its GPU copy: a range of a slab, a heap over a block of the region.
		RgfxHeapOverHostMemory heap = {};
		RgfxBufferAtOffset create = {};
		{
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			bool sawHeap = false, sawBuffer = false;
			while ((!sawHeap || !sawBuffer) && q.control.next(&h, &bytes)) {
				if (h.type == RGFX_CMD_HEAP_OVER_HOST_MEMORY && bytes.size() == sizeof(heap)) {
					std::memcpy(&heap, bytes.data(), sizeof(heap));
					sawHeap = true;
				} else if (h.type == RGFX_CMD_BUFFER_AT_OFFSET && bytes.size() == sizeof(create)) {
					std::memcpy(&create, bytes.data(), sizeof(create));
					sawBuffer = true;
				}
			}
			CHECK(sawHeap && sawBuffer && create.obj_id == b.rgfxObjId);
		}
		block = mem.data() + heap.region_offset + create.offset;
		CHECK(std::memcmp(block, p, 0x4000) == 0);
	}
};

// A buffer that writes app memory under a no-copy buffer (its GPU copy a block of the region)
// writes the copy back into the memory as its completion is taken, on its queue's write-back
// queue, while a handler before it on the queue still holds its delivery: the CPU sees the GPU's
// write as the buffer is done, as on Metal's shared memory, not once the handlers before it have
// run. Its delivery, its status and its waiters come after the write-back.
void test_no_copy_write_backs_land_at_the_take()
{
	@autoreleasepool {
		Queue q(true, 3);
		NoCopyBuffer app(q);
		RgfxBuffer *b = app.b;
		uint8_t *p = app.p, *block = app.block;
		dispatch_semaphore_t held = dispatch_semaphore_create(0);
		dispatch_semaphore_t letGo = dispatch_semaphore_create(0);
		Driven driven({&q});

		id<MTLCommandBuffer> hold = [q.queue commandBuffer];
		[hold addCompletedHandler:^(id<MTLCommandBuffer> c) {
			(void)c;
			dispatch_semaphore_signal(held);
			waitFor(letGo, 10);
		}];
		[hold commit];
		const uint64_t sh = nextSeqno(q);
		id<MTLCommandBuffer> fill = [q.queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [fill blitCommandEncoder];
		[blit fillBuffer:b range:NSMakeRange(0x100, 0x10) value:0x77];
		[blit endEncoding];
		[fill commit];
		const uint64_t sf = nextSeqno(q);
		// What the host's fill wrote into the GPU's copy.
		std::memset(block + 0x100, 0x77, 0x10);
		hostComplete(q, *driven.kext, sh, hold);
		CHECK(waitFor(held, 5) == 0);
		hostComplete(q, *driven.kext, sf, fill);
		bool landed = false;
		for (int i = 0; i < 5000 && !landed; i++) {
			landed = __atomic_load_n(&p[0x10f], __ATOMIC_ACQUIRE) == 0x77;
			if (!landed)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		CHECK(landed && p[0x100] == 0x77 && p[0x110] == 0x11);
		CHECK(fill.status != MTLCommandBufferStatusCompleted);
		dispatch_semaphore_signal(letGo);
		[fill waitUntilCompleted];
		CHECK(fill.status == MTLCommandBufferStatusCompleted);
	}
}

#if RgfxMakesResidencySets
// App memory under a no-copy buffer that only a residency set names: a command buffer that uses the
// set takes what the CPU wrote into the GPU's copy at its commit, and what the GPU wrote is in the
// memory as the buffer completes, as for one whose encoders name the buffer.
void test_no_copy_bytes_of_a_residency_set()
{
	@autoreleasepool {
		Queue q(true, 3);
		NoCopyBuffer app(q);
		RgfxResidencySet *set = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		[set addAllocation:app.b];
		[set commit];
		Driven driven({&q});
		app.p[0x20] = 0x42;
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		[cb useResidencySet:set];
		[[cb computeCommandEncoder] endEncoding];
		[cb commit];
		const uint64_t seqno = nextSeqno(q);
		CHECK(app.block[0x20] == 0x42);
		std::memset(app.block + 0x100, 0x77, 0x10); // a kernel's write through the address
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		CHECK(app.p[0x100] == 0x77 && app.p[0x10f] == 0x77 && app.p[0x110] == 0x11);
		CHECK(app.p[0x20] == 0x42);
	}
}
#endif

// A command buffer that waited by an event for one of another queue may have its completion taken
// first. What the other wrote in app memory under a no-copy buffer is in the memory all the same
// once the waiter is seen complete, as on Metal, where the memory is the buffer: the waiter's
// completion writes back the copies of the buffers in flight. The other's own completion, taken
// later, leaves what the CPU wrote since.
void test_a_waiter_s_end_writes_back_what_the_buffer_it_waited_for_wrote()
{
	@autoreleasepool {
		Queue a(true), b(true);
		NoCopyBuffer app(a);
		Driven driven({&a, &b});
		for (bool handler : {false, true}) {
			RgfxEvent *ev = [RgfxEvent eventWithDevice:nil serializer:&a.ser];
			const uint8_t value = handler ? 0x78 : 0x77;
			id<MTLCommandBuffer> writer = [a.queue commandBuffer];
			id<MTLBlitCommandEncoder> blit = [writer blitCommandEncoder];
			[blit fillBuffer:app.b range:NSMakeRange(0x100, 0x10) value:value];
			[blit endEncoding];
			[writer encodeSignalEvent:ev value:1];
			[writer commit];
			const uint64_t sw = nextSeqno(a);
			id<MTLCommandBuffer> waiter = [b.queue commandBuffer];
			[waiter encodeWaitForEvent:ev value:1];
			std::atomic<int> &seen = *new std::atomic<int>(-1);
			const uint8_t *p = app.p;
			if (handler) {
				[waiter addCompletedHandler:^(id<MTLCommandBuffer> c) {
					(void)c;
					seen = p[0x10f];
				}];
			}
			[waiter commit];
			const uint64_t sb = nextSeqno(b);
			// What the host's fill wrote into the GPU's copy.
			std::memset(app.block + 0x100, value, 0x10);
			hostComplete(b, *driven.kext, sb, waiter);
			[waiter waitUntilCompleted];
			CHECK(app.p[0x100] == value && app.p[0x10f] == value && app.p[0x110] == 0x11);
			CHECK(seen == (handler ? value : -1));
			CHECK(writer.status != MTLCommandBufferStatusCompleted);
			app.p[0x101] = 0x55; // the app's, between the two
			hostComplete(a, *driven.kext, sw, writer);
			[writer waitUntilCompleted];
			CHECK(app.p[0x100] == value && app.p[0x101] == 0x55);
		}
	}
}

// A command buffer that signals a shared event in its middle has what it wrote before in the app
// memory under a no-copy buffer as the event's value shows, in signaledValue and in a listener's
// block. A program may then free the memory: what its next owner writes there stays, whatever the
// command buffer's completion writes back after.
void test_a_shared_event_s_value_shows_what_was_written_before_it()
{
	@autoreleasepool {
		Queue q(true);
		NoCopyBuffer app(q);
		Driven driven({&q});
		RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                             device:nil
		                                                         serializer:&q.ser];
		id<MTLCommandBuffer> writer = [q.queue commandBuffer];
		id<MTLBlitCommandEncoder> blit = [writer blitCommandEncoder];
		[blit fillBuffer:app.b range:NSMakeRange(0x100, 0x10) value:0x77];
		[blit endEncoding];
		[writer encodeSignalEvent:ev value:1];
		[writer commit];
		const uint64_t sw = nextSeqno(q);
		std::memset(app.block + 0x100, 0x77, 0x10); // what the host's fill wrote
		CHECK(app.p[0x100] == 0x11);
		const uint8_t *p = app.p;
		std::atomic<int> &seen = *new std::atomic<int>(-1);
		dispatch_semaphore_t told = dispatch_semaphore_create(0);
		MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] init];
		[ev notifyListener:listener
		           atValue:1
		             block:^(id<MTLSharedEvent> e, uint64_t value) {
			             (void)e;
			             (void)value;
			             seen = p[0x10f];
			             dispatch_semaphore_signal(told);
		             }];
		[ev rgfxRaiseTo:1]; // the host's EVENT_SIGNALLED
		CHECK(ev.signaledValue == 1 && app.p[0x100] == 0x77 && app.p[0x10f] == 0x77);
		CHECK(waitFor(told, 5) == 0 && seen == 0x77);
		CHECK(writer.status != MTLCommandBufferStatusCompleted);
		std::memset(app.p + 0x100, 0x33, 0x20); // the memory's next owner
		hostComplete(q, *driven.kext, sw, writer);
		[writer waitUntilCompleted];
		for (size_t i = 0x100; i < 0x120; i++)
			CHECK(app.p[i] == 0x33);
	}
}

// A command buffer let go with no completion gives back the region block its message lies in, as
// its completion does: one posted out of line on a queue whose completion ring nothing reads.
// Buffer after buffer reuse one block, and the queue's going gives it back to the region; one
// encoded past what its queue's ring takes and never committed takes none, its message copied
// into a block only at the commit. (A buffer let go so used to keep its block, and the region
// lost one a buffer.)
void test_buffers_let_go_give_their_blocks_back()
{
	std::vector<uint8_t> mem(RGFX_ALLOCATIONS_OFFSET + 0x400000, 0);
	RgfxRegion region(mem.data(), mem.size());
	Blocks blocks;
	blocks.limit = mem.size();
	region.setBlockSource(&Blocks::alloc, &Blocks::release, &blocks);
	__weak RgfxCommandQueue *weakQueue = nil;
	@autoreleasepool {
		Queue q; // no reader: no completion comes
		q.queue.region = &region;
		weakQueue = q.queue;
		// Far past half the 32 KiB ring.
		auto encode = [&q] {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			for (int i = 0; i < 2000; i++)
				[blit fillBuffer:handle(40)
				           range:NSMakeRange(4 * static_cast<NSUInteger>(i), 4)
				           value:static_cast<uint8_t>(i)];
			[blit endEncoding];
			return cb;
		};
		const int n = 16;
		for (int i = 0; i < n; i++) {
			@autoreleasepool {
				(void)encode();
			}
		}
		CHECK(blocks.made == 0);
		for (int i = 0; i < n; i++) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = encode();
				[cb commit];
				RgfxMsgHeader h = {};
				std::vector<uint8_t> bytes;
				CHECK(q.submit.next(&h, &bytes) && h.type == RGFX_CMD_COMMAND_BUFFER_IN_REGION);
			}
		}
		CHECK(blocks.made == 1);
		CHECK(blocks.live.size() == 1);
	}
	CHECK(weakQueue == nil);
	CHECK(blocks.live.empty());
}

} // namespace

// The submission ring of the open-encoder case running (openEncoderCase): its SIGABRT handler
// exits kAborted only where nothing reached the ring, so a case whose buffer's stream went to the
// host fails its check.
static TestRing *g_openSubmit = nullptr;

// The buffer's encoder of `kind`: blit, compute, render or parallel (a parallel render encoder).
static id<MTLCommandEncoder> openEncoderOf(id<MTLCommandBuffer> cb, const char *kind)
{
	if (std::strcmp(kind, "compute") == 0)
		return [cb computeCommandEncoder];
	if (std::strcmp(kind, "render") == 0)
		return [cb renderCommandEncoderWithDescriptor:pass()];
	if (std::strcmp(kind, "parallel") == 0)
		return [cb parallelRenderCommandEncoderWithDescriptor:pass()];
	return [cb blitCommandEncoder];
}

// Runs the open-encoder case `name`, where it is one, and answers whether it was. CALL-open-KIND
// makes KIND's encoder and, with it open: signals a shared event (signal; KIND plain signals a
// plain event with a blit encoder open), waits for one (wait), signals one at the buffer's
// scheduling (scheduled, arm64), or commits (commit); release lets the encoder go without its end,
// then commits (KIND sub lets a parallel encoder's sub-encoder go, then ends the parallel
// encoder). NEW-in-KIND makes NEW's encoder with KIND's open. Each ends the process at that call,
// before the buffer's stream reaches the host; else it ends its encoders and commits.
static bool openEncoderCase(Queue &q, const char *name)
{
	char call[16] = {0}, kind[16] = {0};
	const bool open = std::sscanf(name, "%15[a-z]-open-%15[a-z]", call, kind) == 2;
	const bool second = !open && std::sscanf(name, "%15[a-z]-in-%15[a-z]", call, kind) == 2;
	if (!open && !second)
		return false;
	g_openSubmit = &q.submit;
	signal(SIGABRT, [](int) { _exit(g_openSubmit->producer() == 0 ? kAborted : 3); });
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	if (second) {
		id<MTLCommandEncoder> first = openEncoderOf(cb, kind);
		id<MTLCommandEncoder> made = openEncoderOf(cb, call);
		[made endEncoding];
		[first endEncoding];
	} else if (std::strcmp(call, "release") == 0) {
		if (std::strcmp(kind, "sub") == 0) {
			id<MTLParallelRenderCommandEncoder> parallel =
			    (id<MTLParallelRenderCommandEncoder>)openEncoderOf(cb, "parallel");
			@autoreleasepool {
				(void)[parallel renderCommandEncoder];
			}
			[parallel endEncoding];
		} else {
			@autoreleasepool {
				(void)openEncoderOf(cb, kind);
			}
		}
	} else {
		const bool plain = std::strcmp(kind, "plain") == 0;
		id<MTLCommandEncoder> e = openEncoderOf(cb, plain ? "blit" : kind);
		id<MTLEvent> ev = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                         device:nil
		                                                     serializer:&q.ser];
		if (plain)
			ev = [RgfxEvent eventWithDevice:nil serializer:&q.ser];
		if (std::strcmp(call, "signal") == 0)
			[cb encodeSignalEvent:ev value:1];
		else if (std::strcmp(call, "wait") == 0)
			[cb encodeWaitForEvent:ev value:1];
#if defined(__arm64__)
		else if (std::strcmp(call, "scheduled") == 0)
			[(id<QueueTestScheduledSignalSPI>)cb encodeSignalEventScheduled:ev value:1];
#endif
		else if (std::strcmp(call, "commit") == 0) {
			[cb commit];
			return true;
		}
		[e endEncoding];
	}
	[cb commit];
	return true;
}

#if defined(__arm64__)
int rgfxQueueDiesScheduledPlain();
#endif

int rgfxQueueDiesCase(const char *name)
{
#if defined(__arm64__)
	if (std::strcmp(name, "scheduled-signal-plain") == 0)
		return rgfxQueueDiesScheduledPlain();
#endif
	signal(SIGABRT, [](int) { _exit(kAborted); });
	@autoreleasepool {
		if (std::strcmp(name, "function-handle") == 0) {
			// It ends the process before anything of the function is read.
			id function = [RgfxFunction alloc];
			[(id<QueueTestFunctionSPI>)function functionHandle];
			return 0;
		}
		Queue q(true);
		if (openEncoderCase(q, name))
			return 0;
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		if (std::strcmp(name, "enqueue-twice") == 0) {
			[cb enqueue];
			[cb enqueue];
			return 0;
		}
		[cb commit];
		if (std::strcmp(name, "enqueue-after-commit") == 0)
			[cb enqueue];
		if (std::strcmp(name, "commit-twice") == 0)
			[cb commit];
		if (std::strcmp(name, "commit-and-wait-after-commit") == 0)
			[(id<MTLCommandBufferSPI>)cb commitAndWaitUntilSubmitted];
		auto late = [&](bool completedFirst, void (^add)(void)) {
			if (completedFirst)
				complete(q, cb);
			add();
		};
		if (std::strcmp(name, "completed-after-commit") == 0 ||
		    std::strcmp(name, "completed-after-completion") == 0)
			late(std::strcmp(name, "completed-after-completion") == 0, ^{
				[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
					(void)c;
				}];
			});
		if (std::strcmp(name, "scheduled-after-commit") == 0 ||
		    std::strcmp(name, "scheduled-after-completion") == 0)
			late(std::strcmp(name, "scheduled-after-completion") == 0, ^{
				[cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
					(void)c;
				}];
			});
		if (std::strcmp(name, "present-after-commit") == 0)
			[cb presentDrawable:(id<MTLDrawable>)[NSObject new]];
	}
	return 0;
}

#if defined(__arm64__)
// A scheduled signal of a plain event, on a buffer not yet committed: it ends the process.
int rgfxQueueDiesScheduledPlain()
{
	signal(SIGABRT, [](int) { _exit(kAborted); });
	@autoreleasepool {
		Queue q(true);
		id<MTLCommandBuffer> cb = [q.queue commandBufferWithUnretainedReferences];
		RgfxEvent *plain = [RgfxEvent eventWithDevice:nil serializer:&q.ser];
		[(id<QueueTestScheduledSignalSPI>)cb encodeSignalEventScheduled:plain value:1];
	}
	return 0;
}
#endif

// A command buffer's signal of a shared event that the host posts while the buffer runs, ahead of
// its CB_SCHEDULED, reaches the process through the completion thread: a thread waiting on the
// CPU for it wakes while the buffer is still Committed, and the value it then sets goes to the
// host (SHARED_EVENT_SET_VALUE), which lets the buffer's later wait for that value go; the buffer
// then completes. Metal's CPU sees such a signal while the buffer runs, and the pattern ends on
// all three GPUs (docs/graphics-kext/dgpu-oracle.md, Q18).
void test_a_mid_buffer_signal_wakes_a_cpu_wait_before_the_buffer_ends()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                             device:nil
		                                                         serializer:&q.ser];
		CHECK(ev != nil);
		[ev rgfxRegisterWithReplyReader:[q.queue sharedReplyReader].get()];
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		[[cb blitCommandEncoder] endEncoding];
		[cb encodeSignalEvent:ev value:1];
		[cb encodeWaitForEvent:ev value:2];
		[[cb blitCommandEncoder] endEncoding];
		[cb commit];
		const uint64_t seqno = nextSeqno(q);

		// The app's thread: it waits for 1, then sets 2.
		std::atomic<int> woke{0};
		std::atomic<long> statusAtWake{-1};
		std::thread app([ev, cb, &woke, &statusAtWake] {
			const BOOL got = [ev waitUntilSignaledValue:1 timeoutMS:5000];
			statusAtWake = static_cast<long>(cb.status);
			woke = got ? 1 : -1;
			ev.signaledValue = 2;
		});
		// The host's GPU reaches the signal: its value goes ahead of any record of the buffer's.
		RgfxEventSignalled sig = {};
		sig.header.type = RGFX_EVT_EVENT_SIGNALLED;
		sig.header.size = sizeof(sig);
		sig.obj_id = ev.rgfxObjId;
		sig.value = 1;
		hostPost(q.completion, *driven.kext, &sig, sizeof(sig));
		// The set comes on the control ring.
		bool set = false;
		for (int i = 0; i < 5000 && !set; i++) {
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			while (!set && q.control.next(&h, &bytes)) {
				RgfxSharedEventSetValue m = {};
				if (h.type == RGFX_CMD_SHARED_EVENT_SET_VALUE && bytes.size() >= sizeof(m)) {
					std::memcpy(&m, bytes.data(), sizeof(m));
					set = m.obj_id == ev.rgfxObjId && m.value == 2;
				}
			}
			if (!set)
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		app.join();
		CHECK(woke == 1);
		CHECK(statusAtWake == static_cast<long>(MTLCommandBufferStatusCommitted));
		CHECK(set);
		CHECK(ev.signaledValue == 2);
		// The host's wait is let go: the buffer is scheduled and completes.
		hostScheduled(q, *driven.kext, seqno, cb);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
	}
}

// The host posts the value a command buffer signals a shared event to with that buffer's records,
// and the records of one of another queue that waited for it may come first. As the waiter
// completes, the event is at the value it waited for, a plain event too, before its handlers run:
// a read of signaledValue sees it, as on Metal, where the value is the GPU's own, and a listener at
// the value is told. The signal's record, which comes after, tells it no second time and leaves the
// value. A waiter's end never lowers a value, and one that ends in error raises none.
void test_a_waiter_s_end_raises_the_events_it_waited_for()
{
	@autoreleasepool {
		Queue a(true), b(true);
		Driven driven({&a, &b});
		RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:0
		                                                            device:nil
		                                                        serializer:&a.ser];
		RgfxEvent *plain = [RgfxEvent eventWithDevice:nil serializer:&a.ser];
		CHECK(ev != nil && plain != nil);
		[ev rgfxRegisterWithReplyReader:[a.queue sharedReplyReader].get()];
		dispatch_queue_t told = dispatch_queue_create("told", DISPATCH_QUEUE_SERIAL);
		MTLSharedEventListener *listener =
		    [[MTLSharedEventListener alloc] initWithDispatchQueue:told];
		std::atomic<int> &at3 = *new std::atomic<int>(0), &at4 = *new std::atomic<int>(0);
		[ev notifyListener:listener
		           atValue:3
		             block:^(id<MTLSharedEvent> e, uint64_t value) {
			             CHECK(e == ev && value == 3);
			             at3++;
		             }];
		[ev notifyListener:listener
		           atValue:4
		             block:^(id<MTLSharedEvent> e, uint64_t value) {
			             (void)e;
			             (void)value;
			             at4++;
		             }];
		// What waits on `b` for each event at a value, and how it ends.
		std::atomic<uint64_t> &seen = *new std::atomic<uint64_t>(0);
		auto waits = [&](uint64_t shared, uint64_t value, bool fails) {
			id<MTLCommandBuffer> cb = [b.queue commandBuffer];
			[cb encodeWaitForEvent:ev value:shared];
			[cb encodeWaitForEvent:plain value:value];
			[[cb blitCommandEncoder] endEncoding];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				seen = ev.signaledValue;
			}];
			[cb commit];
			RgfxCbComplete done = {};
			done.header.type = RGFX_EVT_CB_COMPLETE;
			done.header.size = sizeof(done);
			done.header.seqno = nextSeqno(b);
			done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
			done.status = fails ? RGFX_CB_INTERNAL : RGFX_CB_OK;
			done.error_code = fails ? static_cast<uint32_t>(MTLCommandBufferErrorInternal) : 0;
			hostPost(b.completion, *driven.kext, &done, sizeof(done));
			[cb waitUntilCompleted];
			CHECK((cb.status == MTLCommandBufferStatusError) == fails);
		};

		id<MTLCommandBuffer> writer = [a.queue commandBuffer];
		[[writer blitCommandEncoder] endEncoding];
		[writer encodeSignalEvent:ev value:3];
		[writer encodeSignalEvent:plain value:7];
		[writer commit];
		const uint64_t sw = nextSeqno(a);
		waits(3, 7, false);
		CHECK(seen == 3 && ev.signaledValue == 3 && plain.rgfxSignalledValue == 7);
		dispatch_sync(told, ^{
			CHECK(at3 == 1 && at4 == 0);
		});
		// The writer's records, late.
		RgfxEventSignalled sig = {};
		sig.header.type = RGFX_EVT_EVENT_SIGNALLED;
		sig.header.size = sizeof(sig);
		sig.obj_id = ev.rgfxObjId;
		sig.value = 3;
		hostPost(a.completion, *driven.kext, &sig, sizeof(sig));
		hostComplete(a, *driven.kext, sw, writer);
		[writer waitUntilCompleted];
		waits(2, 6, false);
		waits(4, 8, true);
		CHECK(ev.signaledValue == 3 && plain.rgfxSignalledValue == 7);
		dispatch_sync(told, ^{
			CHECK(at3 == 1 && at4 == 0);
		});
	}
}

// The guest's share of a command buffer's scheduling and completion: how long after the host
// posts a buffer's CB_SCHEDULED, then its CB_COMPLETE, its handlers run and its waits return,
// through the queue's reader, the completion thread (woken by a stand-in of the kext's wait, as
// the kext wakes it) and the queue's completion queue, the host's post made by this thread.
// `rounds` buffers of each kind: one with a scheduled and a completed handler, one with a completed
// handler alone, one with none; each record posted 2 ms after the last, so the threads sleep in
// between as between a client's frames. Prints the median, 90th and 99th percentiles and the most,
// in microseconds: a measurement, run by hand (`shell_tests --queue-timing [rounds]`), never in
// `make test`.
int rgfxQueueTimings(int rounds)
{
	using Clock = std::chrono::steady_clock;
	auto us = [](Clock::time_point from, Clock::time_point to) {
		return std::chrono::duration<double, std::micro>(to - from).count();
	};
	auto print = [](const char *name, std::vector<double> v) {
		std::sort(v.begin(), v.end());
		const size_t n = v.size();
		if (n == 0)
			return;
		std::printf("queue-timing: %s: p50 %.1f p90 %.1f p99 %.1f max %.1f us (n %zu)\n", name,
		            v[n / 2], v[n * 9 / 10], v[n * 99 / 100], v[n - 1], n);
	};
	std::vector<double> schedHandler, schedWaitBoth, schedWaitCompleted, doneHandler,
	    doneWaitBoth, doneWaitCompleted, doneWaitNone;
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		for (int round = 0; round < rounds; round++) {
			for (int kind = 0; kind < 3; kind++) {
				@autoreleasepool {
					__block Clock::time_point scheduledRan, completedRan;
					id<MTLCommandBuffer> cb = [q.queue commandBuffer];
					if (kind == 0) {
						[cb addScheduledHandler:^(id<MTLCommandBuffer> x) {
							(void)x;
							scheduledRan = Clock::now();
						}];
					}
					if (kind <= 1) {
						[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
							(void)x;
							completedRan = Clock::now();
						}];
					}
					[cb commit];
					const uint64_t seqno = nextSeqno(q);
					std::this_thread::sleep_for(std::chrono::milliseconds(2));
					const Clock::time_point scheduledAt = Clock::now();
					hostScheduled(q, *driven.kext, seqno, cb);
					[cb waitUntilScheduled];
					const Clock::time_point scheduledSeen = Clock::now();
					std::this_thread::sleep_for(std::chrono::milliseconds(2));
					const Clock::time_point completedAt = Clock::now();
					hostComplete(q, *driven.kext, seqno, cb);
					[cb waitUntilCompleted];
					const Clock::time_point completedSeen = Clock::now();
					CHECK(cb.status == MTLCommandBufferStatusCompleted);
					if (kind == 0) {
						schedHandler.push_back(us(scheduledAt, scheduledRan));
						schedWaitBoth.push_back(us(scheduledAt, scheduledSeen));
						doneHandler.push_back(us(completedAt, completedRan));
						doneWaitBoth.push_back(us(completedAt, completedSeen));
					} else if (kind == 1) {
						schedWaitCompleted.push_back(us(scheduledAt, scheduledSeen));
						doneWaitCompleted.push_back(us(completedAt, completedSeen));
					} else {
						doneWaitNone.push_back(us(completedAt, completedSeen));
					}
				}
			}
		}
	}
	print("CB_SCHEDULED to its scheduled handler", schedHandler);
	print("CB_SCHEDULED to waitUntilScheduled, both handlers", schedWaitBoth);
	print("CB_SCHEDULED to waitUntilScheduled, a completed handler alone", schedWaitCompleted);
	print("CB_COMPLETE to its completed handler", doneHandler);
	print("CB_COMPLETE to waitUntilCompleted, both handlers", doneWaitBoth);
	print("CB_COMPLETE to waitUntilCompleted, a completed handler alone", doneWaitCompleted);
	print("CB_COMPLETE to waitUntilCompleted, no handler", doneWaitNone);
	return 0;
}

namespace {

// The waits Metal's Swift overlay awaits (scheduled(), completed()): a block given before the
// buffer gets there runs after its handlers of that stage, in the order given, on the queue's
// completion queue; one given after runs at once, on the caller's thread.
void test_async_waits_run_after_their_handlers()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		std::mutex lock;
		std::mutex *logLock = &lock;
		std::vector<std::string> log;
		std::vector<std::string> *logp = &log;
		auto note = [logLock, logp](const char *what) {
			std::lock_guard<std::mutex> hold(*logLock);
			logp->push_back(what);
		};
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		id<QueueTestCommandBufferSPI> spi = (id<QueueTestCommandBufferSPI>)cb;
		CHECK([cb respondsToSelector:@selector(__waitUntilScheduledAsync:)] &&
		      [cb respondsToSelector:@selector(__waitUntilCompletedAsync:)]);
		[spi __waitUntilCompletedAsync:^(id<MTLCommandBuffer> x) {
			CHECK(x == cb && x.status == MTLCommandBufferStatusCompleted);
			note("wc1");
		}];
		[spi __waitUntilScheduledAsync:^(id<MTLCommandBuffer> x) {
			CHECK(x == cb);
			note("ws1");
		}];
		[cb addScheduledHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			note("s");
		}];
		[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			note("c");
		}];
		[cb commit];
		[spi __waitUntilCompletedAsync:^(id<MTLCommandBuffer> x) {
			(void)x;
			note("wc2");
		}];
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		for (int i = 0; i < 5000; i++) {
			{
				std::lock_guard<std::mutex> hold(lock);
				if (log.size() >= 5)
					break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		{
			std::lock_guard<std::mutex> hold(lock);
			std::vector<std::string> want = {"s", "ws1", "c", "wc1", "wc2"};
			CHECK(log == want);
		}
		bool ranHere = false;
		bool *ranp = &ranHere;
		[spi __waitUntilScheduledAsync:^(id<MTLCommandBuffer> x) {
			(void)x;
			*ranp = true;
		}];
		CHECK(ranHere);
		ranHere = false;
		[spi __waitUntilCompletedAsync:^(id<MTLCommandBuffer> x) {
			(void)x;
			*ranp = true;
		}];
		CHECK(ranHere);
	}
}

#if RgfxMakesResidencySets
// Whether `body` raises the NSInvalidArgumentException of a counted set given nil to insert, as
// Metal's queue and command buffer raise at a nil residency set (measured: the M3 Max, macOS
// 27.0.1, oracle_residency). Only where the device makes residency sets.
bool raisesInsertingNil(void (^body)(void))
{
	@try {
		body();
	} @catch (NSException *e) {
		return [e.name isEqualToString:NSInvalidArgumentException] &&
		       [e.reason isEqualToString:@"*** -[NSCountedSet addObject:]: attempt to insert nil"];
	}
	return false;
}
#endif

// The SPI's state a buffer keeps, as Metal's base buffer keeps it, and the answers a fresh buffer
// of the AMD 5300M's and the Intel 630's gives; profilingResults times each stage the buffer
// reached while profiling was enabled, under Metal's keys.
void test_command_buffer_spi_state()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		id<QueueTestCommandBufferSPI> spi = (id<QueueTestCommandBufferSPI>)cb;
		CHECK(spi.privateData == nil && spi.privateDataOffset == 0 && spi.privateLoggingBuffer == nil);
		CHECK(!spi.sharedIndirectionTable && !spi.isProfilingEnabled && spi.profilingResults == nil);
		CHECK(spi.getListIndex == 0 && spi.deadlineProfile == nil);
		NSUInteger length = 7;
		CHECK([spi debugBufferContentsWithLength:&length] == nullptr && length == 0);
		CHECK([spi sampledBlitCommandEncoder:0 capacity:16] == nil &&
		      [spi sampledComputeCommandEncoderWithProgramInfoBuffer:0 capacity:16] == nil);
		NSObject *data = [NSObject new];
		spi.privateData = data;
		spi.privateDataOffset = 48;
		spi.privateLoggingBuffer = data;
		spi.sharedIndirectionTable = YES;
		CHECK(spi.privateData == data && spi.privateDataOffset == 48 &&
		      spi.privateLoggingBuffer == data && spi.sharedIndirectionTable);
		NSArray *logs = @[];
		[spi setLogs:logs];
		CHECK((id)cb.logs == logs);
		[spi configWithCommandBufferDescriptor:[MTLCommandBufferDescriptor new]];
		const int tasks[] = {1, 2};
		[spi setResponsibleTaskIDs:tasks count:2];
		// Metal's own residency sets are used as the caller's: none, and nothing logged; nil
		// raises where the device makes sets, as on the M3 Max (oracle_residency's
		// cb-use-internal-nil).
		id noSets[1] = {nil};
		[spi useInternalResidencySets:noSets count:0];
#if RgfxMakesResidencySets
		CHECK(raisesInsertingNil(^{
			[spi useInternalResidencySet:nil];
		}));
#else
		[spi useInternalResidencySet:nil];
#endif
		CHECK(!RgfxUnsupportedWasLogged([RgfxCmdBuffer class], @selector(useResidencySet:)) &&
		      !RgfxUnsupportedWasLogged([RgfxCmdBuffer class], @selector(useResidencySets:count:)));
		[spi setProfilingEnabled:YES];
		CHECK(spi.isProfilingEnabled);
		[cb commit];
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		NSDictionary *results = spi.profilingResults;
		NSArray *keys = @[
			@"MTLCommandBufferCreationTime", @"MTLCommandBufferEnqueueTime", @"MTLCommandBufferCommitTime",
			@"MTLCommandBufferSubmitToKernelTime", @"MTLCommandBufferKernelScheduledTime",
			@"MTLCommandBufferSubmitToHWTime", @"MTLCommandBufferCompletionInterruptTime",
			@"MTLCommandBufferKernelCompleteTime", @"MTLCommandBufferCompletionHandlerEnqueueTime",
			@"MTLCommandBufferCompletionHandlerExecutionTime"
		];
		CHECK(results.count == keys.count);
		uint64_t last = 0;
		for (NSString *key in keys) {
			const uint64_t at = [results[key] unsignedLongLongValue];
			CHECK(at != 0 && at >= last);
			last = at;
		}
	}
}

// The SPI's state a queue keeps, as Metal's base queue keeps it, and what a fresh queue of the AMD
// 5300M's and the Intel 630's answers; buffers made once the queue profiles profile, as Metal's
// take the switch from their queue as they are made.
void test_command_queue_spi_state()
{
	@autoreleasepool {
		Queue q(true);
		id<QueueTestCommandQueueSPI> spi = (id<QueueTestCommandQueueSPI>)q.queue;
		CHECK(spi.qosLevel == 2 && spi.commitQueue == nil && !spi.commitSynchronously &&
		      !spi.commitsWithQoS && !spi.disableCrossQueueHazardTracking && !spi.isOpenGLQueue);
		CHECK(spi.backgroundTrackingPID == getpid() && spi.executionEnabled && !spi.skipRender);
		CHECK(!spi.isProfilingEnabled && !spi.isStatEnabled && spi.StatOptions == 0 &&
		      spi.getStatLocations == 0 && spi.numRequestedCounters == 0 &&
		      spi.numInternalSampleCounters == 0 && spi.counterInfo == nil);
		CHECK(spi.availableCounters != nil && spi.availableCounters.count == 0 &&
		      spi.getRequestedCounters == nil && [spi requestCounters:@[ @"counter" ]] == -1);
		NSArray *list = @[ @"a", @"b" ];
		NSArray *lists = [spi subdivideCounterList:list];
		CHECK(lists.count == 1 && lists[0] == list);
		[spi dispatchAvailableCompletionNotifications];
		spi.backgroundTrackingPID = 7;
		[spi setStatOptions:3];
		[spi setStatLocations:5];
		spi.numRequestedCounters = 2;
		spi.numInternalSampleCounters = 4;
		NSMutableDictionary *info = [NSMutableDictionary dictionary];
		spi.counterInfo = info;
		CHECK(spi.backgroundTrackingPID == 7 && spi.StatOptions == 3 && spi.getStatOptions == 3 &&
		      spi.StatLocations == 5 && spi.getStatLocations == 5 && spi.numRequestedCounters == 2 &&
		      spi.numInternalSampleCounters == 4 && spi.counterInfo == info);
		id<MTLCommandBuffer> before = [q.queue commandBuffer];
		[spi setProfilingEnabled:YES];
		id<MTLCommandBuffer> after = [q.queue commandBuffer];
		CHECK(spi.isProfilingEnabled);
		CHECK(![(id<QueueTestCommandBufferSPI>)before isProfilingEnabled] &&
		      [(id<QueueTestCommandBufferSPI>)after isProfilingEnabled]);
	}
}

// The priorities a new queue reads back, and what each setter leaves, as on the AMD 5300M and the
// Intel 630 (measured, macOS 26.7.1, oracle_prio's readback, docs/graphics-kext/dgpu-oracle.md
// Q50): GPU priority 1 and background priority 2; every setter answers YES; a GPU priority set
// reads back, its offset form's too, and a background priority set of 2 leaves both as they were.
void test_queue_priorities_read_back_as_metals()
{
	@autoreleasepool {
		Queue a, b, c, d;
		id<QueueTestPrioritySPI> first = (id<QueueTestPrioritySPI>)a.queue;
		CHECK(first.getGPUPriority == 1 && first.GPUPriority == 1 &&
		      first.getBackgroundGPUPriority == 2);
		CHECK([first setBackgroundGPUPriority:2]);
		CHECK(first.getGPUPriority == 1 && first.getBackgroundGPUPriority == 2);
		CHECK([first setGPUPriority:2]);
		CHECK(first.getGPUPriority == 2 && first.GPUPriority == 2 &&
		      first.getBackgroundGPUPriority == 2);

		id<QueueTestPrioritySPI> second = (id<QueueTestPrioritySPI>)b.queue;
		CHECK([second setGPUPriority:0]);
		CHECK(second.getGPUPriority == 0 && second.getBackgroundGPUPriority == 2);

		id<QueueTestPrioritySPI> third = (id<QueueTestPrioritySPI>)c.queue;
		CHECK([third setGPUPriority:2 offset:1]);
		CHECK(third.getGPUPriority == 2 && third.getBackgroundGPUPriority == 2);

		id<QueueTestPrioritySPI> fourth = (id<QueueTestPrioritySPI>)d.queue;
		CHECK([fourth setBackgroundGPUPriority:2 offset:1]);
		CHECK(fourth.getGPUPriority == 1 && fourth.getBackgroundGPUPriority == 2);
	}
}

// What a descriptor names beyond the command buffer count the queue takes, as Metal's base queue
// does: its quality of service, its commit queue and switches, and its completion queue, where
// its buffers' handlers then run.
void test_queue_takes_its_descriptor()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		MTLCommandQueueDescriptor *descriptor = [MTLCommandQueueDescriptor new];
		CHECK([descriptor respondsToSelector:@selector(setQosLevel:)] &&
		      [descriptor respondsToSelector:@selector(setIsOpenGLQueue:)] &&
		      [descriptor respondsToSelector:@selector(setCompletionQueue:)]);
		id<QueueTestQueueDescriptorSPI> named = (id<QueueTestQueueDescriptorSPI>)descriptor;
		dispatch_queue_t commits = dispatch_queue_create("queue-test.commits", DISPATCH_QUEUE_SERIAL);
		dispatch_queue_t completions =
		    dispatch_queue_create("queue-test.completions", DISPATCH_QUEUE_SERIAL);
		static int completionsKey;
		dispatch_queue_set_specific(completions, &completionsKey, &completionsKey, nullptr);
		[named setQosLevel:4];
		[named setCommitQueue:commits];
		[named setCommitSynchronously:YES];
		[named setCommitsWithQoS:YES];
		[named setDisableCrossQueueHazardTracking:YES];
		[named setIsOpenGLQueue:YES];
		[named setCompletionQueue:completions];
		[q.queue rgfxTakeDescriptor:descriptor];
		id<QueueTestCommandQueueSPI> spi = (id<QueueTestCommandQueueSPI>)q.queue;
		CHECK(spi.qosLevel == 4 && spi.commitQueue == commits && spi.commitSynchronously &&
		      spi.commitsWithQoS && spi.disableCrossQueueHazardTracking && spi.isOpenGLQueue &&
		      spi.completionQueue == completions);
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		std::atomic<bool> onIt{false};
		std::atomic<bool> *onItp = &onIt;
		[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			onItp->store(dispatch_get_specific(&completionsKey) == &completionsKey);
		}];
		[cb commit];
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		CHECK(onIt.load());
	}
}

// finish returns once every buffer committed before it has completed and run its completed
// handlers, as Metal's waits for its buffers; with none in flight, at once.
void test_finish_waits_for_committed_buffers()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		id<QueueTestCommandQueueSPI> spi = (id<QueueTestCommandQueueSPI>)q.queue;
		[spi finish];
		std::atomic<int> ran{0};
		std::atomic<int> *ranp = &ran;
		id<MTLCommandBuffer> first = [q.queue commandBuffer];
		id<MTLCommandBuffer> second = [q.queue commandBuffer];
		for (id<MTLCommandBuffer> cb in @[ first, second ]) {
			[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
				ranp->fetch_add(1);
			}];
			[cb commit];
		}
		const uint64_t firstSeqno = nextSeqno(q);
		const uint64_t secondSeqno = nextSeqno(q);
		std::atomic<bool> finished{false};
		std::atomic<int> ranAtFinish{-1};
		std::thread waiter([&] {
			[spi finish];
			ranAtFinish.store(ran.load());
			finished.store(true);
		});
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		CHECK(!finished.load());
		hostScheduled(q, *driven.kext, firstSeqno, first);
		hostComplete(q, *driven.kext, firstSeqno, first);
		[first waitUntilCompleted];
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		CHECK(!finished.load());
		hostScheduled(q, *driven.kext, secondSeqno, second);
		hostComplete(q, *driven.kext, secondSeqno, second);
		waiter.join();
		CHECK(finished.load() && ranAtFinish.load() == 2);
	}
}

// Where no thread drives the queue's ring (none could be made, or it was destroyed), finish takes
// the ring itself, as a buffer's waits do, and returns at the completions the host put there. (It
// waited for good: nothing took the ring.)
void test_finish_takes_the_ring_where_no_thread_drives_it()
{
	@autoreleasepool {
		Queue q(true);
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		[cb commit];
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = nextSeqno(q);
		done.cb_obj_id = ((RgfxResource *)cb).rgfxObjId;
		done.status = RGFX_CB_OK;
		CHECK(q.completion.postFromHost(&done, sizeof(done)));
		dispatch_semaphore_t finished = dispatch_semaphore_create(0);
		RgfxCommandQueue *queue = q.queue;
		std::thread([queue, finished] {
			@autoreleasepool {
				[(id<QueueTestCommandQueueSPI>)queue finish];
			}
			dispatch_semaphore_signal(finished);
		}).detach();
		CHECK(waitFor(finished, 5) == 0);
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
	}
}

// The device's stop (the kext closes the process's completions, which ends the completion
// thread's wait: FakeKext::close) leaves no completion to come and the rings perhaps gone from the
// process: each command buffer in flight fails then, as a GPU recovery's victim does on a Mac
// (MTLCommandBufferStatusError, MTLCommandBufferErrorInternal, Discarded), its scheduled and
// completed handlers run, and each wait for it returns: waitUntilCompleted, waitUntilScheduled, the
// queue's finish, and its commandBuffer waiting for the slot the two buffers held. A buffer
// committed after the stop fails at its commit, with nothing put on its ring, and its
// commitAndWaitUntilSubmitted returns. (Each waited for good: the readers went undriven at the
// stop, and the waiters took rings no record would come on.)
void test_the_device_s_stop_ends_the_waits_for_its_buffers()
{
	@autoreleasepool {
		Queue q(true, 2);
		Driven driven({&q});
		std::atomic<int> scheduled{0}, completed{0};
		std::atomic<int> *scheduledp = &scheduled, *completedp = &completed;
		auto make = [&] {
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			[cb addScheduledHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				scheduledp->fetch_add(1);
			}];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
				(void)x;
				completedp->fetch_add(1);
			}];
			return cb;
		};
		id<MTLCommandBuffer> a = make();
		[a commit];
		(void)nextSeqno(q);
		id<MTLCommandBuffer> b = make();
		[b commit];
		(void)nextSeqno(q);

		// Each wait on a thread of its own.
		dispatch_semaphore_t returned = dispatch_semaphore_create(0);
		RgfxCommandQueue *queue = q.queue;
		id<MTLCommandBuffer> third = nil;
		id<MTLCommandBuffer> __strong *thirdp = &third;
		std::vector<std::function<void()>> waits = {
		    [a] { [a waitUntilCompleted]; },
		    [b] { [b waitUntilScheduled]; },
		    [queue] { [(id<QueueTestCommandQueueSPI>)queue finish]; },
		    [queue, thirdp] { *thirdp = [queue commandBuffer]; }, // both slots are held
		};
		for (const std::function<void()> &wait : waits) {
			std::thread([wait, returned] {
				@autoreleasepool {
					wait();
				}
				dispatch_semaphore_signal(returned);
			}).detach();
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		CHECK(waitFor(returned, 0) != 0); // nothing completed them

		driven.kext->close(); // the device stops
		for (size_t i = 0; i < waits.size(); i++)
			CHECK(waitFor(returned, 5) == 0);
		for (id<MTLCommandBuffer> cb in @[ a, b ]) {
			CHECK(cb.status == MTLCommandBufferStatusError);
			CHECK([cb.error.domain isEqualToString:MTLCommandBufferErrorDomain]);
			CHECK(cb.error.code == MTLCommandBufferErrorInternal);
			CHECK([cb.error.localizedDescription
			    hasPrefix:@"Discarded (victim of GPU error/recovery)"]);
		}
		// finish and waitUntilCompleted returned after the handlers they wait for.
		CHECK(completed.load() == 2 && scheduled.load() == 2);

		// After the stop: a commit fails at once, unposted, and one that waits for its submission
		// returns.
		CHECK(third != nil);
		dispatch_semaphore_t thirdDone = dispatch_semaphore_create(0);
		[third addCompletedHandler:^(id<MTLCommandBuffer> x) {
			(void)x;
			dispatch_semaphore_signal(thirdDone);
		}];
		[third commit];
		CHECK(waitFor(thirdDone, 5) == 0);
		CHECK(third.status == MTLCommandBufferStatusError &&
		      third.error.code == MTLCommandBufferErrorInternal);
		id<MTLCommandBuffer> fourth = [q.queue commandBuffer];
		(void)[(id<MTLCommandBufferSPI>)fourth commitAndWaitUntilSubmitted];
		[fourth waitUntilCompleted];
		CHECK(fourth.status == MTLCommandBufferStatusError &&
		      fourth.error.code == MTLCommandBufferErrorInternal);
		// On the ring since the two buffers: the waitUntilScheduled's ask alone.
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		while (q.submit.next(&h, &bytes))
			CHECK(h.type == RGFX_CMD_SCHEDULED_ASK);
	}
}

// The device's stop ends a commit's wait for room on its queue's full ring (RgfxRingWriter::post,
// whose room events the queue's reader stops): the commit returns, and the buffer fails as a GPU
// recovery's victim, with nothing more put on the ring. (It waited for good: no room comes once
// the device stopped, and the ring may be gone from the process.)
void test_the_device_s_stop_ends_a_commit_s_wait_for_room()
{
	@autoreleasepool {
		Queue q(true);
		auto room = std::make_shared<RgfxRingRoomEvents>();
		[q.queue sharedReplyReader]->setRoomEvents(room);
		q.submitWriter.setRoomEvents(room);
		Driven driven({&q});
		uint8_t filler[256] = {};
		while (q.submitWriter.tryPost(RGFX_CMD_COMMAND_BUFFER, filler, sizeof(filler), nullptr)) {
		}
		const uint64_t full = q.submit.producer();
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		dispatch_semaphore_t committed = dispatch_semaphore_create(0);
		std::thread([cb, committed] {
			@autoreleasepool {
				[cb commit];
			}
			dispatch_semaphore_signal(committed);
		}).detach();
		CHECK(waitFor(committed, 0.05) != 0); // it waits for room

		driven.kext->close(); // the device stops
		CHECK(waitFor(committed, 5) == 0);
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusError &&
		      cb.error.code == MTLCommandBufferErrorInternal);
		CHECK(q.submit.producer() == full);
	}
}

#if RgfxMakesResidencySets
// The arm64 device's queue holds a residency set as many times as it was added, and its command
// buffer holds the sets it uses, and those its render and compute encoders are given, until it
// completes, as Metal's do on the M3 Max (oracle_residency's queue, retain, hold, cb and
// render-use and compute-use cases). A nil set raises the counted set's
// NSInvalidArgumentException at the queue and the buffer, and the encoders pass over it.
void test_residency_sets_are_held_until_let_go()
{
	Queue q(true);
	__weak id held = nil;
	@autoreleasepool {
		RgfxResidencySet *set = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		held = set;
		[q.queue addResidencySet:set];
		[q.queue addResidencySet:set];
	}
	CHECK(held != nil);
	@autoreleasepool {
		[q.queue removeResidencySet:held];
	}
	CHECK(held != nil);
	@autoreleasepool {
		[q.queue removeResidencySet:held];
	}
	CHECK(held == nil);
	@autoreleasepool {
		RgfxResidencySet *a = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		RgfxResidencySet *b = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		held = a;
		id<MTLResidencySet> both[] = {a, b};
		[q.queue removeResidencySet:a]; // never added: nothing
		[q.queue addResidencySets:both count:2];
		[q.queue addResidencySets:both count:0];
		[q.queue removeResidencySets:both count:0];
		[q.queue removeResidencySets:both count:2];
		[q.queue removeResidencySets:both count:2];
	}
	CHECK(held == nil);
	CHECK(raisesInsertingNil(^{
		[q.queue addResidencySet:(id<MTLResidencySet> _Nonnull)nil];
	}));
	@try {
		[q.queue removeResidencySet:(id<MTLResidencySet> _Nonnull)nil];
		CHECK(false);
	} @catch (NSException *e) {
		CHECK([e.name isEqualToString:NSInvalidArgumentException] &&
		      [e.reason isEqualToString:@"*** -[NSCountedSet removeObject:]: attempt to remove nil"]);
	}

	__weak id used = nil, viaRender = nil, viaCompute = nil;
	id<MTLCommandBuffer> cb = [q.queue commandBuffer];
	@autoreleasepool {
		RgfxResidencySet *u = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		RgfxResidencySet *r = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		RgfxResidencySet *c = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
		used = u;
		viaRender = r;
		viaCompute = c;
		[cb useResidencySet:u];
		id<MTLResidencySet> twice[] = {u, u};
		[cb useResidencySets:twice count:2];
		id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:pass()];
		id renderSPI = renc;
		((void (*)(id, SEL, id))objc_msgSend)(renderSPI, @selector(useResidencySet:), nil);
		((void (*)(id, SEL, id))objc_msgSend)(renderSPI, @selector(useResidencySet:), r);
		[renc endEncoding];
		id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
		id<MTLResidencySet> withNil[] = {c, nil};
		((void (*)(id, SEL, const id *, NSUInteger))objc_msgSend)(
		    cenc, @selector(useResidencySets:count:), withNil, 2);
		[cenc endEncoding];
	}
	CHECK(used != nil && viaRender != nil && viaCompute != nil);
	CHECK(raisesInsertingNil(^{
		[cb useResidencySet:(id<MTLResidencySet> _Nonnull)nil];
	}));
	@autoreleasepool {
		[cb commit];
	}
	CHECK(used != nil && viaRender != nil && viaCompute != nil);
	complete(q, cb);
	CHECK(used == nil && viaRender == nil && viaCompute == nil);
	CHECK(!RgfxUnsupportedWasLogged([RgfxCmdBuffer class], @selector(useResidencySet:)) &&
	      !RgfxUnsupportedWasLogged([RgfxCommandQueue class], @selector(addResidencySet:)));
}
#endif

// The obj_ids of the OBJECT_DESTROYs on `control`, in the order sent; every message is taken off
// the ring.
std::vector<uint64_t> destroysOn(TestRing &control)
{
	std::vector<uint64_t> ids;
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	while (control.next(&h, &bytes)) {
		RgfxObjectDestroy m = {};
		if (h.type != RGFX_CMD_OBJECT_DESTROY || bytes.size() < sizeof(m))
			continue;
		std::memcpy(&m, bytes.data(), sizeof(m));
		ids.push_back(m.obj_id);
	}
	return ids;
}

// How a case of test_buffers_keep_what_they_name_until_completed makes its command buffer.
enum class KeepCase { kUnretained, kUnretainedDescriptor, kRetained };

// One case of test_buffers_keep_what_they_name_until_completed: a buffer made as `made` says.
void keepsWhatItNamesUntilCompleted(KeepCase made)
{
	TestRing *control = nullptr;
	std::vector<uint64_t> named;
	@autoreleasepool {
		Queue q(true);
		control = &q.control;
		int &calls = *new int(0);
		q.ids.setResourceIdSource(&fourIdChunks, &calls);
		MTLTextureDescriptor *desc =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:8
		                                                      height:8
		                                                   mipmapped:NO];
		desc.storageMode = MTLStorageModePrivate;
		auto makeTexture = [&] {
			RgfxTexture *t = [RgfxTexture textureWithDescriptor:desc
			                                               heap:RGFX_OBJ_NONE
			                                         heapOffset:0
			                                             device:nil
			                                         serializer:&q.ser];
			CHECK(t != nil);
			return t;
		};
		auto makeBuffer = [&] {
			RgfxBuffer *b = [RgfxBuffer bufferWithLength:256
			                                     options:MTLResourceStorageModePrivate
			                                      device:nil
			                                  serializer:&q.ser];
			CHECK(b != nil);
			return b;
		};
		id<MTLCommandBuffer> cb = nil;
		switch (made) {
		case KeepCase::kUnretained:
			cb = [q.queue commandBufferWithUnretainedReferences];
			break;
		case KeepCase::kUnretainedDescriptor: {
			MTLCommandBufferDescriptor *d = [MTLCommandBufferDescriptor new];
			d.retainedReferences = NO;
			cb = [q.queue commandBufferWithDescriptor:d];
			break;
		}
		case KeepCase::kRetained:
			cb = [q.queue commandBuffer];
			break;
		}
		CHECK(cb != nil && cb.retainedReferences == (made == KeepCase::kRetained));
		// Its handler, added before the commit as Metal requires, takes what was destroyed by then.
		bool handled = false;
		std::vector<uint64_t> atHandler;
		bool *handledp = &handled;
		std::vector<uint64_t> *atHandlerp = &atHandler;
		[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
			(void)c;
			*handledp = true;
			*atHandlerp = destroysOn(*control);
		}];
		std::vector<uint64_t> resourceIds;
		@autoreleasepool {
			// A blit names a buffer and a texture; a compute pass binds an argument buffer and
			// makes resident a texture only it reaches (useResource:usage:).
			RgfxTexture *copied = makeTexture();
			RgfxBuffer *source = makeBuffer();
			RgfxBuffer *arguments = makeBuffer();
			RgfxTexture *resident = makeTexture();
			named = {copied.rgfxObjId, source.rgfxObjId, arguments.rgfxObjId, resident.rgfxObjId};
			resourceIds = {[copied gpuResourceID]._impl, [resident gpuResourceID]._impl};
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit copyFromBuffer:source
			           sourceOffset:0
			      sourceBytesPerRow:32
			    sourceBytesPerImage:256
			             sourceSize:MTLSizeMake(8, 8, 1)
			              toTexture:copied
			       destinationSlice:0
			       destinationLevel:0
			      destinationOrigin:MTLOriginMake(0, 0, 0)];
			[blit endEncoding];
			id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
			[compute setBuffer:arguments offset:0 atIndex:0];
			[compute useResource:resident usage:MTLResourceUsageRead];
			[compute endEncoding];
#if RgfxMakesResidencySets
			// The arm64 device's buffer also holds a residency set it uses, and with it a texture
			// committed to the set (test_residency_sets_are_held_until_let_go).
			RgfxResidencySet *set = [[RgfxResidencySet alloc] initWithDevice:nil descriptor:nil];
			RgfxTexture *inSet = makeTexture();
			named.push_back(inSet.rgfxObjId);
			resourceIds.push_back([inSet gpuResourceID]._impl);
			[set addAllocation:inSet];
			[set commit];
			[cb useResidencySet:set];
#endif
			[cb commit];
		} // the app lets them go while the buffer is in flight
		const std::vector<uint64_t> early = destroysOn(q.control);
		for (uint64_t obj : named)
			CHECK(std::count(early.begin(), early.end(), obj) == 0);
		// A texture made meanwhile takes another resource id, and goes at once.
		uint64_t otherId = 0;
		@autoreleasepool {
			RgfxTexture *other = makeTexture();
			otherId = other.rgfxObjId;
			const uint64_t otherResourceId = [other gpuResourceID]._impl;
			CHECK(std::count(resourceIds.begin(), resourceIds.end(), otherResourceId) == 0);
		}
		CHECK(destroysOn(q.control) == std::vector<uint64_t>{otherId});

		complete(q, cb);
		CHECK(handled);
		const std::vector<uint64_t> after = destroysOn(q.control);
		for (uint64_t obj : named) {
			CHECK(std::count(atHandler.begin(), atHandler.end(), obj) == 0);
			CHECK(std::count(after.begin(), after.end(), obj) == 1);
		}
	}
	// Once each: none of them is destroyed again as the buffer and its queue go.
	const std::vector<uint64_t> gone = destroysOn(*control);
	for (uint64_t obj : named)
		CHECK(std::count(gone.begin(), gone.end(), obj) == 0);
}

// A command buffer keeps what its encoders name until the host's completion of it is delivered,
// whether it retains references or not, so the host never sees an object's destroy, nor its
// resource id go to another, before a buffer that names it has run. Each object a buffer names
// (a buffer and a texture a blit names, an argument buffer a compute pass binds and a texture it
// makes resident with useResource:usage:, and on the arm64 device a texture committed to a
// residency set the buffer uses), let go by the app once the buffer is committed, reaches the
// host's OBJECT_DESTROY only after the buffer's completed handlers have run, and once; a texture
// made meanwhile takes another resource id. A buffer made with unretained references, by
// commandBufferWithUnretainedReferences or by a descriptor, keeps them as one made with retained
// references does, though it answers retainedReferences NO (RgfxCmdBuffer's
// commandBufferForQueue:, its keeper).
void test_buffers_keep_what_they_name_until_completed()
{
	keepsWhatItNamesUntilCompleted(KeepCase::kUnretained);
	keepsWhatItNamesUntilCompleted(KeepCase::kUnretainedDescriptor);
	keepsWhatItNamesUntilCompleted(KeepCase::kRetained);
}


#if defined(__arm64__)
// A shared event of `q`'s, registered with its queue's reader, at `initial`.
RgfxSharedEvent *queueEvent(Queue &q, uint64_t initial)
{
	RgfxSharedEvent *ev = [RgfxSharedEvent sharedEventWithInitialValue:initial
	                                                             device:nil
	                                                         serializer:&q.ser];
	CHECK(ev != nil);
	[ev rgfxRegisterWithReplyReader:[q.queue sharedReplyReader].get()];
	return ev;
}

// The values `q`'s control ring carries for `event` (SHARED_EVENT_SET_VALUE), in order; every
// message is taken off the ring.
std::vector<uint64_t> setsOf(Queue &q, RgfxObjId event)
{
	std::vector<uint64_t> values;
	RgfxMsgHeader h = {};
	std::vector<uint8_t> bytes;
	while (q.control.next(&h, &bytes)) {
		RgfxSharedEventSetValue m = {};
		if (h.type != RGFX_CMD_SHARED_EVENT_SET_VALUE || bytes.size() < sizeof(m))
			continue;
		std::memcpy(&m, bytes.data(), sizeof(m));
		if (m.obj_id == event)
			values.push_back(m.value);
	}
	return values;
}

void scheduleSignal(id<MTLCommandBuffer> cb, id<MTLEvent> event, uint64_t value)
{
	[(id<QueueTestScheduledSignalSPI>)cb encodeSignalEventScheduled:event value:value];
}

// An arm64 guest's command buffer answers an Apple GPU's SPI encodeSignalEventScheduled:value:,
// which MPSGraph sends with no respondsToSelector: check. Its shared event takes the value as
// the buffer's queue submits it, as Metal's does (measured on the M3 Max, macOS 27.0.1,
// oracle_cmdbuf schedsig): at the commit's post, before the buffer's work or its scheduling,
// whatever the buffer encoded before the call; the host is told first, as the CPU's set tells
// it, then this process's listeners and waits, and the scheduled handler reads the value. The
// value only rises: an event at 5 stays 5 after a signal of 3, and of two the higher stays, in
// either order. After the commit the call sets nothing.
void test_a_scheduled_signal_is_set_as_its_queue_submits_it()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		RgfxSharedEvent *ev = queueEvent(q, 0);
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		CHECK([(id)cb respondsToSelector:@selector(encodeSignalEventScheduled:value:)]);
		[[cb blitCommandEncoder] endEncoding];
		scheduleSignal(cb, ev, 3);
		std::atomic<uint64_t> inHandler{0};
		std::atomic<uint64_t> *inHandlerAt = &inHandler;
		[cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
			(void)c;
			inHandlerAt->store(ev.signaledValue);
		}];
		dispatch_semaphore_t heard = dispatch_semaphore_create(0);
		MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] init];
		[ev notifyListener:listener
		           atValue:3
		             block:^(id<MTLSharedEvent> e, uint64_t v) {
			             (void)e;
			             (void)v;
			             dispatch_semaphore_signal(heard);
		             }];
		CHECK(ev.signaledValue == 0);
		CHECK(setsOf(q, ev.rgfxObjId).empty());
		[cb commit];
		CHECK(ev.signaledValue == 3);
		CHECK((setsOf(q, ev.rgfxObjId) == std::vector<uint64_t>{3}));
		CHECK(waitFor(heard, 5) == 0);
		CHECK(cb.status == MTLCommandBufferStatusCommitted);
		const uint64_t seqno = nextSeqno(q);
		hostScheduled(q, *driven.kext, seqno, cb);
		[cb waitUntilScheduled];
		CHECK(inHandler == 3);
		hostComplete(q, *driven.kext, seqno, cb);
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
		CHECK(ev.signaledValue == 3);

		struct Case {
			uint64_t initial;
			std::vector<uint64_t> signals;
			uint64_t after;
		};
		const Case cases[] = {{5, {3}, 5}, {5, {7}, 7}, {5, {6, 8}, 8}, {5, {8, 6}, 8}};
		for (const Case &c : cases) {
			RgfxSharedEvent *e = queueEvent(q, c.initial);
			id<MTLCommandBuffer> b = [q.queue commandBuffer];
			for (uint64_t v : c.signals)
				scheduleSignal(b, e, v);
			[b commit];
			CHECK(e.signaledValue == c.after);
			CHECK(setsOf(q, e.rgfxObjId) == c.signals); // the host keeps the higher too
			const uint64_t s = nextSeqno(q);
			hostComplete(q, *driven.kext, s, b);
			[b waitUntilCompleted];
		}

		RgfxSharedEvent *late = queueEvent(q, 0);
		id<MTLCommandBuffer> b = [q.queue commandBuffer];
		[b commit];
		scheduleSignal(b, late, 1);
		const uint64_t s = nextSeqno(q);
		hostComplete(q, *driven.kext, s, b);
		[b waitUntilCompleted];
		CHECK(late.signaledValue == 0);
		CHECK(setsOf(q, late.rgfxObjId).empty());
		CHECK(b.status == MTLCommandBufferStatusCompleted);
	}
}

// A scheduled signal behind a wait the process does not know met, its buffer's own encoded
// before it or one of an earlier buffer of its queue, is set at its buffer's scheduling, before
// the scheduled handlers, as Metal's queue reaches it only once that wait is met (measured on
// the M3 Max, macOS 27.0.1, oracle_cmdbuf schedsig: 0.04 to 0.15 ms after the CPU set the
// event waited on, before the scheduled handler). One behind a wait met already, or ahead of a
// wait, is set at the post; a wait after it on its own event is then met, and the buffer holds
// up no later signal of its queue (Metal's buffer runs).
void test_a_scheduled_signal_behind_a_wait_is_set_at_its_scheduling()
{
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});

		RgfxSharedEvent *w = queueEvent(q, 0), *e = queueEvent(q, 0);
		id<MTLCommandBuffer> cb = [q.queue commandBuffer];
		[cb encodeWaitForEvent:w value:1];
		scheduleSignal(cb, e, 1);
		std::atomic<uint64_t> inHandler{0};
		std::atomic<uint64_t> *inHandlerAt = &inHandler;
		[cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
			(void)c;
			inHandlerAt->store(e.signaledValue);
		}];
		[cb commit];
		const uint64_t s1 = nextSeqno(q);
		CHECK(e.signaledValue == 0);
		CHECK(setsOf(q, e.rgfxObjId).empty());
		w.signaledValue = 1; // the host's wait goes
		hostScheduled(q, *driven.kext, s1, cb);
		[cb waitUntilScheduled];
		CHECK(inHandler == 1);
		CHECK(e.signaledValue == 1);
		CHECK((setsOf(q, e.rgfxObjId) == std::vector<uint64_t>{1}));
		hostComplete(q, *driven.kext, s1, cb);
		[cb waitUntilCompleted];

		// Behind an earlier buffer of its queue that waits.
		RgfxSharedEvent *w2 = queueEvent(q, 0), *e2 = queueEvent(q, 0);
		id<MTLCommandBuffer> a = [q.queue commandBuffer];
		[a encodeWaitForEvent:w2 value:1];
		[a commit];
		const uint64_t sa = nextSeqno(q);
		id<MTLCommandBuffer> b = [q.queue commandBuffer];
		scheduleSignal(b, e2, 1);
		[b commit];
		const uint64_t sb = nextSeqno(q);
		CHECK(e2.signaledValue == 0);
		CHECK(setsOf(q, e2.rgfxObjId).empty());
		w2.signaledValue = 1;
		hostScheduled(q, *driven.kext, sa, a);
		[a waitUntilScheduled];
		hostScheduled(q, *driven.kext, sb, b);
		[b waitUntilScheduled];
		CHECK(e2.signaledValue == 1);
		CHECK((setsOf(q, e2.rgfxObjId) == std::vector<uint64_t>{1}));
		hostComplete(q, *driven.kext, sa, a);
		hostComplete(q, *driven.kext, sb, b);
		[b waitUntilCompleted];

		// Behind a wait met already; and ahead of a wait on its own event, which it meets.
		RgfxSharedEvent *met = queueEvent(q, 1), *e3 = queueEvent(q, 0), *own = queueEvent(q, 0);
		id<MTLCommandBuffer> c = [q.queue commandBuffer];
		[c encodeWaitForEvent:met value:1];
		scheduleSignal(c, e3, 1);
		scheduleSignal(c, own, 2);
		[c encodeWaitForEvent:own value:2];
		[c commit];
		const uint64_t sc = nextSeqno(q);
		CHECK(e3.signaledValue == 1);
		CHECK(own.signaledValue == 2);
		// So the queue holds nothing: a later buffer's signal is set at its post.
		RgfxSharedEvent *e4 = queueEvent(q, 0);
		id<MTLCommandBuffer> d = [q.queue commandBuffer];
		scheduleSignal(d, e4, 1);
		[d commit];
		const uint64_t sd = nextSeqno(q);
		CHECK(e4.signaledValue == 1);
		hostComplete(q, *driven.kext, sc, c);
		hostComplete(q, *driven.kext, sd, d);
		[d waitUntilCompleted];
		CHECK(c.status == MTLCommandBufferStatusCompleted);
	}
}

// What the call does with no shared event, as Metal's does (measured on the M3 Max, macOS
// 27.0.1, oracle_cmdbuf schedsig_plain, schedsig_nil, schedsig_nil_unretained): a plain event
// ends the process with Metal's words; nil raises Metal's NSInvalidArgumentException on a buffer
// that retains its references, and fails one that retains none with Metal's error.
void test_a_scheduled_signal_takes_only_a_shared_event()
{
	checkDies("scheduled-signal-plain", "MTLEvent passed to API expecting MTLSharedEvent");
	@autoreleasepool {
		Queue q(true);
		Driven driven({&q});
		id<MTLCommandBuffer> retained = [q.queue commandBuffer];
		bool raised = false;
		@try {
			scheduleSignal(retained, nil, 1);
		} @catch (NSException *ex) {
			raised = [ex.name isEqualToString:NSInvalidArgumentException] &&
			         [ex.reason isEqualToString:@"*** -[__NSArrayM insertObject:atIndex:]: object "
			                                    @"cannot be nil"];
		}
		CHECK(raised);
		[retained commit];
		const uint64_t sr = nextSeqno(q);
		hostComplete(q, *driven.kext, sr, retained);
		[retained waitUntilCompleted];
		CHECK(retained.status == MTLCommandBufferStatusCompleted);

		id<MTLCommandBuffer> unretained = [q.queue commandBufferWithUnretainedReferences];
		scheduleSignal(unretained, nil, 1);
		[unretained commit];
		const uint64_t su = nextSeqno(q);
		hostComplete(q, *driven.kext, su, unretained);
		[unretained waitUntilCompleted];
		CHECK(unretained.status == MTLCommandBufferStatusError);
		CHECK([unretained.error.domain isEqualToString:MTLCommandBufferErrorDomain]);
		CHECK(unretained.error.code == MTLCommandBufferErrorInternal);
		CHECK([unretained.error.localizedDescription
		    isEqualToString:@"Invalid Input (0000000a:kIOGPUCommandBufferCallbackErrorInvalidInput)"]);
	}
}
#endif

// AN APP'S LOCKS. An app may take @synchronized on an object Metal hands it and hold it while
// it waits for Metal's work on that object: a 2D game on a common engine holds its command
// buffer's across the buffer's commit and waitUntilCompleted. The bundle takes no lock on an
// object an app can reach, so each wait below returns, its work done on another thread: the
// buffer's completion, a buffer of the queue made, encoded, committed and completed, the
// function's bitcode hash, and the device's queue for the CPU's texture copies. Each case
// (rgfxQueueLockCase) runs in a process of its own, which must end within 10 s: a case that
// deadlocks is that case's timeout, not a stuck run.
constexpr int kLockCaseSeconds = 10;

bool lockCaseFinishes(const char *name)
{
	char *args[] = {const_cast<char *>(g_self), const_cast<char *>("--queue-lock"),
	                const_cast<char *>(name), nullptr};
	pid_t pid = 0;
	CHECK(posix_spawn(&pid, g_self, nullptr, nullptr, args, *_NSGetEnviron()) == 0);
	const auto start = std::chrono::steady_clock::now();
	int status = 0;
	pid_t ended = 0;
	while (ended == 0 &&
	       std::chrono::steady_clock::now() - start < std::chrono::seconds(kLockCaseSeconds)) {
		ended = waitpid(pid, &status, WNOHANG);
		if (ended == 0)
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	const long ms = static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                      std::chrono::steady_clock::now() - start)
	                                      .count());
	if (ended == 0) {
		kill(pid, SIGKILL);
		waitpid(pid, &status, 0);
		std::fprintf(stderr, "queue-lock %s: TIMEOUT, no end within %d s (killed)\n", name,
		             kLockCaseSeconds);
		return false;
	}
	const bool ok = ended == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
	std::fprintf(stderr, "queue-lock %s: %s in %ld ms (status %d)\n", name,
	             ok ? "finished" : "FAILED", ms, status);
	return ok;
}

void test_an_apps_locks_hold_nothing_of_the_bundle()
{
	bool ok = true;
	for (const char *name : {"buffer", "buffer-handler", "queue", "function", "device"})
		ok = lockCaseFinishes(name) && ok;
	CHECK(ok);
}

} // namespace

// The tests of the waits that end where nothing else takes the ring or at the device's stop alone
// (shell_tests --waits), which rgfxQueueTests runs among the rest.
void rgfxQueueWaitTests(const char *self)
{
	g_self = self;
	test_finish_takes_the_ring_where_no_thread_drives_it();
	test_the_device_s_stop_ends_the_waits_for_its_buffers();
	test_the_device_s_stop_ends_a_commit_s_wait_for_room();
}

void rgfxQueueLockTests(const char *self)
{
	g_self = self;
	test_an_apps_locks_hold_nothing_of_the_bundle();
}

// The cases of test_an_apps_locks_hold_nothing_of_the_bundle: the calling thread holds the
// object's lock and waits for work another thread does, which is started inside the lock.
int rgfxQueueLockCase(const char *name)
{
	@autoreleasepool {
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		std::thread other;
		const bool handler = std::strcmp(name, "buffer-handler") == 0;
		if (handler || std::strcmp(name, "buffer") == 0) {
			// The buffer's commit and wait under its lock, the host completing it meanwhile;
			// with a completed handler, its completion runs on the queue's completion queue.
			Queue q(true);
			Driven driven({&q});
			id<MTLCommandBuffer> cb = [q.queue commandBuffer];
			std::atomic<bool> ran{false};
			std::atomic<bool> *ranp = &ran;
			if (handler) {
				[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
					(void)x;
					ranp->store(true);
				}];
			}
			@synchronized(cb) {
				other = std::thread([&] {
					const uint64_t seqno = nextSeqno(q);
					hostScheduled(q, *driven.kext, seqno, cb);
					hostComplete(q, *driven.kext, seqno, cb);
				});
				[cb commit];
				[cb waitUntilCompleted];
			}
			other.join();
			CHECK(cb.status == MTLCommandBufferStatusCompleted);
			CHECK(ran.load() == handler);
			return 0;
		}
		if (std::strcmp(name, "queue") == 0) {
			// A buffer of the queue, made, encoded, committed and completed on another thread.
			Queue q(true);
			Driven driven({&q});
			id<MTLCommandQueue> queue = q.queue;
			MTLCommandBufferStatus status = MTLCommandBufferStatusNotEnqueued;
			@synchronized(queue) {
				other = std::thread([&] {
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue commandBuffer];
						[[cb blitCommandEncoder] endEncoding];
						[cb commit];
						hostComplete(q, *driven.kext, nextSeqno(q), cb);
						[cb waitUntilCompleted];
						status = cb.status;
					}
					dispatch_semaphore_signal(done);
				});
				dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
			}
			other.join();
			CHECK(status == MTLCommandBufferStatusCompleted);
			return 0;
		}
		if (std::strcmp(name, "function") == 0) {
			// The function's bitcode hash, which a binary archive's key reads.
			RgfxFunction *fn = [RgfxFunction functionWithLibrary:nil
			                                                name:@"f"
			                                           constants:nullptr
			                                               count:0
			                                              device:nil
			                                          serializer:nullptr];
			const RgfxBitCodeHash *hash = nullptr;
			@synchronized(fn) {
				other = std::thread([&] {
					hash = [fn bitCodeHash];
					dispatch_semaphore_signal(done);
				});
				dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
			}
			other.join();
			CHECK(hash != nullptr && hash == [fn bitCodeHash]);
			return 0;
		}
		if (std::strcmp(name, "device") == 0) {
			// The device's copy queue, which a CPU copy into or out of a texture takes first.
			Queue q(true);
			QueueTestCopyDevice *device = [QueueTestCopyDevice new];
			device.queue = q.queue;
			id<MTLDevice> asDevice = (id<MTLDevice>)device;
			id<MTLCommandQueue> got = nil;
			@synchronized(device) {
				other = std::thread([&] {
					got = rgfxCopyQueue(asDevice);
					dispatch_semaphore_signal(done);
				});
				dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
			}
			other.join();
			CHECK(got == q.queue);
			CHECK(rgfxCopyQueue(asDevice) == q.queue); // kept with the device
			return 0;
		}
	}
	std::fprintf(stderr, "queue-lock: no case %s\n", name);
	return 1;
}

namespace {

// A process with a copy queue and one of its app's, whose host the test plays: it takes each
// queue's buffers off its ring, runs their copies on texels of its own, and completes them.
struct Uploads {
	TestRing &control = *new TestRing(0x10000);
	RgfxRingWriter &controlWriter = *new RgfxRingWriter(
	    control.base(), control.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(controlWriter, ids);
	std::vector<uint8_t> &mem =
	    *new std::vector<uint8_t>(RGFX_ALLOCATIONS_OFFSET + 0x400000, 0);
	RgfxRegion &region = *new RgfxRegion(mem.data(), mem.size());
	std::shared_ptr<RgfxTextureUploads> uploads = std::make_shared<RgfxTextureUploads>();
	struct Ring {
		TestRing &submit = *new TestRing(0x8000);
		RgfxRingWriter &writer =
		    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
		TestRing &completion = *new TestRing(0x8000);
		RgfxCommandQueue *queue = nil;
	} copy, app;
	QueueTestUploadDevice *device = [QueueTestUploadDevice new];
	RgfxTexture *texture = nil;
	std::vector<uint8_t> texels; // the host's texture, 4 texels wide
	std::map<uint64_t, uint64_t> buffers;                             // region offsets by id

	explicit Uploads(NSUInteger height = 4) : texels(4 * 4 * height, 0)
	{
		control.setConsumerIdle(1);
		for (Ring *r : {&copy, &app}) {
			r->submit.setConsumerIdle(1);
			r->queue = [RgfxCommandQueue queueWithSubmitRing:&r->writer
			                                    submitOffset:0
			                                  completeOffset:0
			                                completeDataSize:0
			                                             ids:&ids
			                                        maxCount:0
			                                          device:nil
			                                      serializer:&ser];
			[r->queue adoptReplyReader:new RgfxReplyReader(r->completion.base(),
			                                               r->completion.dataSize)];
			r->queue.region = &region;
			[r->queue rgfxSetTextureUploads:uploads];
		}
		device.queue = copy.queue;
		device.textureUploads = uploads;
		device.region = &region;
		device.serializer = &ser;
		MTLTextureDescriptor *d =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                       width:4
		                                                      height:height
		                                                   mipmapped:NO];
		d.storageMode = MTLStorageModeShared;
		texture = [RgfxTexture textureWithDescriptor:d
		                                        heap:RGFX_OBJ_NONE
		                                  heapOffset:0
		                                      device:(id<MTLDevice>)device
		                                  serializer:&ser];
		CHECK(texture != nil);
	}

	void replace(RgfxTexture *t, const std::vector<uint8_t> &bytes)
	{
		[t replaceRegion:MTLRegionMake2D(0, 0, 4, 4)
		     mipmapLevel:0
		       withBytes:bytes.data()
		     bytesPerRow:16];
	}

	// A buffer off `ring`, its copies run: its ids, whether it holds the order's op, and what
	// that names.
	struct Taken {
		uint64_t seqno = 0, cb = 0;
		bool order = false;
		std::vector<std::pair<uint64_t, uint64_t>> named;
		uint64_t rowsRead = 0; // by its copies out of the texture
	};
	Taken take(Ring &ring)
	{
		RgfxMsgHeader h = {};
		std::vector<uint8_t> bytes;
		bool got = ring.submit.next(&h, &bytes);
		for (int i = 0; i < 5000 && !got; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
			got = ring.submit.next(&h, &bytes);
		}
		CHECK(got && h.type == RGFX_CMD_COMMAND_BUFFER);
		RgfxMsgHeader ch = {};
		std::vector<uint8_t> message;
		while (control.next(&ch, &message)) {
			if (ch.type != RGFX_CMD_BUFFER_OVER_HOST_MEMORY)
				continue;
			RgfxBufferOverHostMemory over = {};
			std::memcpy(&over, message.data(), sizeof(over));
			buffers[over.obj_id] = over.region_offset;
		}
		RgfxCommandBuffer head = {};
		std::memcpy(&head, bytes.data(), sizeof(head));
		Taken out;
		out.seqno = h.seqno;
		out.cb = head.cb_obj_id;
		for (size_t at = RGFX_COMMAND_BUFFER_OPS_OFFSET; at + sizeof(RgfxOpHeader) <= bytes.size();) {
			RgfxOpHeader op = {};
			std::memcpy(&op, bytes.data() + at, sizeof(op));
			CHECK(op.len >= RGFX_OP_BODY_OFFSET && at + op.len <= bytes.size());
			const uint8_t *body = bytes.data() + at + RGFX_OP_BODY_OFFSET;
			if (op.tag == RGFX_OP_SURFACE_ORDER) {
				CHECK(!out.order);
				out.order = true;
				for (size_t i = 0; i < (op.len - RGFX_OP_BODY_OFFSET) / sizeof(RgfxSurfaceOrderWait); i++) {
					RgfxSurfaceOrderWait w = {};
					std::memcpy(&w, body + i * sizeof(w), sizeof(w));
					out.named.push_back({w.queue_obj_id, w.seqno});
				}
			} else if (op.tag == RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE) {
				RgfxBlitOpCopyBufferToTexture c = {};
				std::memcpy(&c, body, sizeof(c));
				CHECK(buffers.count(c.source_buffer_obj_id) == 1 && c.source_bytes_per_row == 16);
				std::memcpy(texels.data(),
				            mem.data() + buffers[c.source_buffer_obj_id] + c.source_offset,
				            texels.size());
			} else if (op.tag == RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER) {
				RgfxBlitOpCopyTextureToBuffer c = {};
				std::memcpy(&c, body, sizeof(c));
				const uint64_t row = c.source_size_width * 4;
				CHECK(buffers.count(c.destination_buffer_obj_id) == 1 &&
				      c.destination_bytes_per_row == row);
				CHECK((c.source_origin_y + c.source_size_height) * 16 <= texels.size());
				for (uint64_t r = 0; r < c.source_size_height; r++)
					std::memcpy(mem.data() + buffers[c.destination_buffer_obj_id] +
					                c.destination_offset + r * row,
					            texels.data() + (c.source_origin_y + r) * 16 + c.source_origin_x * 4,
					            row);
				out.rowsRead += c.source_size_height;
			}
			at += op.len;
		}
		return out;
	}
	void complete(Ring &ring, const Taken &t)
	{
		RgfxCbComplete done = {};
		done.header.type = RGFX_EVT_CB_COMPLETE;
		done.header.size = sizeof(done);
		done.header.seqno = t.seqno;
		done.cb_obj_id = t.cb;
		done.status = RGFX_CB_OK;
		CHECK(ring.completion.postFromHost(&done, sizeof(done)));
	}
	// An empty buffer of the app's queue, committed: what it carries.
	Taken commit()
	{
		[[app.queue commandBuffer] commit];
		return take(app);
	}
	// Whether replaceRegion: of `t` waits for its blit, which the host runs and completes on
	// another thread: one no call waits for holds the order's op, and one it waits for is
	// complete as the call returns.
	bool waits(RgfxTexture *t, const std::vector<uint8_t> &bytes)
	{
		std::atomic<bool> completed{false};
		bool order = false;
		std::thread host([&] {
			const Taken blit = take(copy);
			order = blit.order;
			completed.store(true);
			complete(copy, blit);
		});
		replace(t, bytes);
		const bool done = completed.load();
		host.join();
		[copy.queue replyReader]->pump();
		CHECK(done || order);
		return !order;
	}
};

std::vector<uint8_t> uploadBytes(uint8_t from)
{
	std::vector<uint8_t> b(4 * 4 * 4);
	for (size_t i = 0; i < b.size(); i++)
		b[i] = static_cast<uint8_t>(from + i);
	return b;
}

// replaceRegion: of a texture with no CPU copy returns with its blit on the copy queue's ring and
// the caller's bytes staged. The next buffer of another queue runs after it (it names it in its
// SURFACE_ORDER, once a queue), a second upload to the same texels runs after the first and each
// writes its own bytes, and once the uploads are done nothing names them.
void test_an_upload_is_waited_for_by_the_buffers_after_it()
{
	Uploads u;
	@autoreleasepool {
		CHECK(!u.commit().order);
		const std::vector<uint8_t> one = uploadBytes(1), two = uploadBytes(101);
		std::vector<uint8_t> bytes = one;
		u.replace(u.texture, bytes);
		bytes = two;
		u.replace(u.texture, bytes);
		std::fill(bytes.begin(), bytes.end(), 0);
		const Uploads::Taken app = u.commit();
		CHECK(!u.commit().order);
		const Uploads::Taken first = u.take(u.copy);
		CHECK(first.order && first.named.empty() && u.texels == one);
		const Uploads::Taken second = u.take(u.copy);
		CHECK(second.order && second.named.empty() && u.texels == two);
		CHECK(app.order && app.named.size() == 1);
		CHECK(app.named[0] == std::make_pair([u.copy.queue rgfxObjId], second.seqno));
		// One more, beside those: named in its turn.
		u.replace(u.texture, one);
		const Uploads::Taken next = u.commit();
		const Uploads::Taken third = u.take(u.copy);
		CHECK(next.order && next.named.size() == 1 && next.named[0].second == third.seqno);
		// Done with, an upload is named by none.
		u.replace(u.texture, two);
		const Uploads::Taken fourth = u.take(u.copy);
		for (const Uploads::Taken &t : {first, second, third, fourth})
			u.complete(u.copy, t);
		[u.copy.queue replyReader]->pump();
		CHECK(!u.commit().order);
	}
}

// getBytes: after an upload no call waited for reads the upload's bytes: its blit is behind the
// upload's on the copy queue, and the call waits for it.
void test_get_bytes_after_an_upload_reads_it()
{
	Uploads u;
	@autoreleasepool {
		const std::vector<uint8_t> in = uploadBytes(7);
		u.replace(u.texture, in);
		std::thread host([&] {
			for (int i = 0; i < 2; i++)
				u.complete(u.copy, u.take(u.copy));
		});
		std::vector<uint8_t> out(in.size(), 0);
		[u.texture getBytes:out.data()
		        bytesPerRow:16
		         fromRegion:MTLRegionMake2D(0, 0, 4, 4)
		        mipmapLevel:0];
		host.join();
		CHECK(out == in);
	}
}

// The uploads a call still waits for: while a posted buffer is held by an event, which the app may
// signal once the call returned; past the bytes that may be in flight; and on a device whose host
// orders no queue after another.
void test_uploads_a_call_waits_for()
{
	Uploads u;
	@autoreleasepool {
		const std::vector<uint8_t> in = uploadBytes(3);
		CHECK(!u.waits(u.texture, in));
		RgfxEvent *event = [RgfxEvent eventWithDevice:nil serializer:&u.ser];
		id<MTLCommandBuffer> held = [u.app.queue commandBuffer];
		[held encodeWaitForEvent:event value:1];
		[held commit];
		const Uploads::Taken waiter = u.take(u.app);
		CHECK(u.waits(u.texture, in) && u.texels == in);
		u.complete(u.app, waiter);
		[u.app.queue replyReader]->pump();
		CHECK(!u.waits(u.texture, in));

		CHECK(u.uploads->begin(RgfxTextureUploads::kMostBytes));
		CHECK(u.waits(u.texture, in));
		u.uploads->finished(RgfxTextureUploads::kMostBytes);
		CHECK(!u.waits(u.texture, in));

		[u.device setTextureUploads:nullptr];
		CHECK(u.waits(u.texture, in));
	}
}

// A process that reads a texture of 256 rows back, whose host takes the copy queue's buffers on a
// thread of its own as they come: how many rows each copy read.
struct Reads : Uploads {
	std::vector<uint64_t> copies;

	Reads() : Uploads(256) { paint(1); }

	// The GPU's bytes of the texture, told apart by `by`.
	void paint(uint8_t by)
	{
		for (size_t i = 0; i < texels.size(); i++)
			texels[i] = static_cast<uint8_t>(i / 16 * by + i % 16 + by);
	}
	// getBytes: of `width` texels of `rows` rows from (`x`, `y`): that it gives the GPU's bytes, and
	// how many copies it made.
	size_t read(uint64_t y, uint64_t rows = 1, uint64_t x = 0, uint64_t width = 4)
	{
		std::vector<uint8_t> out(rows * 20, 0xee);
		std::atomic<bool> returned{false};
		const size_t before = copies.size();
		std::thread host([&] {
			while (!returned.load()) {
				if (copy.submit.consumed >= copy.submit.producer()) {
					std::this_thread::yield();
					continue;
				}
				const Taken t = take(copy);
				copies.push_back(t.rowsRead);
				complete(copy, t);
			}
		});
		[texture getBytes:out.data()
		      bytesPerRow:20
		       fromRegion:MTLRegionMake2D(x, y, width, rows)
		      mipmapLevel:0];
		returned.store(true);
		host.join();
		for (uint64_t r = 0; r < rows; r++) {
			CHECK(std::memcmp(out.data() + r * 20, texels.data() + (y + r) * 16 + x * 4,
			                  width * 4) == 0);
			for (uint64_t i = width * 4; i < 20; i++)
				CHECK(out[r * 20 + i] == 0xee);
		}
		return copies.size() - before;
	}
	void finish(const Taken &t)
	{
		complete(app, t);
		[app.queue replyReader]->pump();
	}
};

// A picture read back a row at a time, as WebKit's readPixels reads one, takes a copy for the first
// row and one for each run of rows read ahead, 16, 32, 64 and 128, down the picture and up it, with
// the bytes of each row its own. Metal reads memory there: a copy a row stood a page for 100 ms and
// more.
void test_rows_read_in_turn_are_read_ahead()
{
	@autoreleasepool {
		Reads down;
		for (uint64_t y = 0; y < 256; y++)
			down.read(y);
		CHECK((down.copies == std::vector<uint64_t>{1, 16, 32, 64, 128, 15}));

		Reads up;
		for (uint64_t y = 256; y-- > 0;)
			up.read(y);
		CHECK((up.copies == std::vector<uint64_t>{1, 16, 32, 64, 128, 15}));

		// In bands of several rows, the last a shorter one.
		Reads bands;
		for (uint64_t y = 0; y < 256; y += 6)
			bands.read(y, std::min<uint64_t>(6, 256 - y));
		CHECK((bands.copies == std::vector<uint64_t>{6, 96, 154}));
	}
}

// A read that does not go on from the last one reads what it was asked: a pixel here and there, a
// row again, the next row of other columns, and rows further on.
void test_a_read_elsewhere_reads_what_it_is_asked()
{
	Reads r;
	@autoreleasepool {
		for (uint64_t y : {40, 7, 200, 9, 9, 100})
			CHECK(r.read(y, 1, y % 4, 1) == 1);
		CHECK(r.read(101, 1, 1, 1) == 1); // the next row, another column than 100's
		CHECK(r.read(102) == 1);          // the next row, all its columns
		CHECK(r.read(110, 2) == 1);       // further on
		CHECK((r.copies == std::vector<uint64_t>{1, 1, 1, 1, 1, 1, 1, 1, 2}));
	}
}

// The rows kept are the texture's as of each call. None outlive a commit of the process, whose
// buffer may write the texture, though it is not done and the app has heard nothing; none are kept
// while one runs, as the GPU's writes may be seen before its end, by a shared event's value or a
// word in a Shared buffer; nor past a replaceRegion:. A run goes on from there as from its start.
void test_rows_read_ahead_are_never_older_than_the_call()
{
	Reads r;
	@autoreleasepool {
		CHECK(r.read(0) == 1 && r.read(1) == 1 && r.read(2) == 0);
		CHECK(r.copies.back() == 16);

		// Committed, and what it writes seen before its end.
		const Uploads::Taken running = r.commit();
		r.paint(3);
		CHECK(r.read(3) == 1 && r.copies.back() == 1);
		r.paint(5);
		CHECK(r.read(4) == 1 && r.copies.back() == 1);
		r.paint(7);
		CHECK(r.read(5) == 1 && r.copies.back() == 1);
		// Done: the next reads ahead again.
		r.finish(running);
		CHECK(r.read(6) == 1 && r.copies.back() == 16);
		CHECK(r.read(7) == 0);

		// Committed and done between two reads.
		const Uploads::Taken between = r.commit();
		r.paint(9);
		r.finish(between);
		CHECK(r.read(8) == 1 && r.copies.back() == 1);
		CHECK(r.read(9) == 1 && r.copies.back() == 16);

		// The CPU's write, a copy of its own on the copy queue.
		const std::vector<uint8_t> row = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
		std::thread host([&] {
			RgfxMsgHeader h = {};
			std::vector<uint8_t> bytes;
			while (!r.copy.submit.next(&h, &bytes))
				std::this_thread::yield();
			RgfxCommandBuffer head = {};
			std::memcpy(&head, bytes.data(), sizeof(head));
			Uploads::Taken t;
			t.seqno = h.seqno;
			t.cb = head.cb_obj_id;
			std::copy(row.begin(), row.end(), r.texels.begin() + 10 * 16);
			r.complete(r.copy, t);
		});
		[r.texture replaceRegion:MTLRegionMake2D(0, 10, 4, 1)
		             mipmapLevel:0
		               withBytes:row.data()
		             bytesPerRow:16];
		host.join();
		[r.copy.queue replyReader]->pump();
		CHECK(r.read(10) == 1 && r.copies.back() == 1);
	}
}

// What the texture's reads ahead rest on, in turns no thread's timing decides: a write told of
// (a Managed texture's replaceRegion:, which commits nothing) lets the rows go, a read the device
// fails keeps none, and a call while another thread's reads is told to read for itself.
void test_the_read_ahead_s_own_rules()
{
	RgfxReadAhead ahead;
	uint8_t gpu = 1;
	int reads = 0;
	bool works = true;
	auto read = [&](const RgfxReadAhead::Rows &rows, uint8_t *to) {
		reads++;
		std::memset(to, gpu, rows.rows * rows.rowBytes);
		return works;
	};
	auto row = [](uint64_t y) { return RgfxReadAhead::Rows{7, 0, 0, 0, 0, 4, y, 1}; };
	uint8_t out[4] = {};
	auto take = [&](uint64_t y) { return ahead.take(row(y), 1000, out, 4, read); };
	CHECK(!take(0) && take(1) && take(2) && reads == 1 && out[3] == 1);
	gpu = 2;
	ahead.wrote();
	CHECK(!take(3) && take(4) && reads == 2 && out[0] == 2);

	works = false;
	ahead.wrote();
	CHECK(!take(5) && !take(6) && reads == 3);
	works = true;
	CHECK(take(7) && reads == 4);

	auto held = [&](const RgfxReadAhead::Rows &rows, uint8_t *to) {
		std::thread([&] { CHECK(!take(9)); }).join();
		return read(rows, to);
	};
	ahead.wrote();
	CHECK(!take(8));
	CHECK(ahead.take(row(9), 1000, out, 4, held) && reads == 5);

	// No more than kMostBytes at once, and none where the call asks as much itself.
	const uint64_t wide = RgfxReadAhead::kMostBytes / 20;
	uint64_t most = 0;
	auto measure = [&](const RgfxReadAhead::Rows &rows, uint8_t *) {
		most = std::max(most, rows.rows * rows.rowBytes);
		return true;
	};
	std::vector<uint8_t> image(RgfxReadAhead::kMostBytes);
	for (uint64_t y = 0; y < 100; y++)
		(void)ahead.take({8, 0, 0, 0, 0, wide, y, 1}, 100, image.data(), wide, measure);
	CHECK(most > 0 && most <= RgfxReadAhead::kMostBytes);
	for (uint64_t y = 0; y < 100; y += 20)
		CHECK(!ahead.take({9, 0, 0, 0, 0, wide, y, 20}, 100, image.data(), wide, measure));
}

} // namespace

void rgfxQueueTests(const char *self)
{
	g_self = self;
	test_an_upload_is_waited_for_by_the_buffers_after_it();
	test_get_bytes_after_an_upload_reads_it();
	test_uploads_a_call_waits_for();
	test_rows_read_in_turn_are_read_ahead();
	test_a_read_elsewhere_reads_what_it_is_asked();
	test_rows_read_ahead_are_never_older_than_the_call();
	test_the_read_ahead_s_own_rules();
	test_an_apps_locks_hold_nothing_of_the_bundle();
	test_a_shared_heap_lies_in_the_gpus_memory_until_it_is_asked();
	test_a_handler_asks_while_a_later_buffer_runs();
	test_what_keeps_a_shared_heap_in_the_pool();
	test_a_shared_heap_goes_once_nothing_waits();
	test_a_process_that_reads_its_heaps_back_keeps_them_in_the_pool(); // the last to move one
	test_encoder_keeps_its_buffer_until_it_ends();
	test_encoder_spi_members();
	test_handlers_release_their_captures_in_turn();
	test_handlers_accept_a_global_block_without_a_class();
	test_what_the_validation_layer_asks();
	test_a_wait_under_the_capture_layer_encodes_once();
	test_handlers_after_commit_end_the_process();
	test_handlers_of_queues_wait_for_each_other();
	test_the_completion_thread_is_user_interactive();
	test_handlers_run_on_the_completion_queue();
	test_buffers_without_handlers_complete_where_seen();
	test_a_wait_returns_before_what_its_buffer_kept_goes();
	test_scheduling_without_a_scheduled_handler_runs_where_seen();
	test_one_queues_handlers_run_in_order();
	test_slots_wait_for_handlers_and_submission_does_not();
	test_a_handler_that_stands_holds_its_queue_at_its_count();
	test_buffers_run_in_enqueue_order();
	test_threads_commit_in_enqueue_order();
	test_submitted_waits_for_the_buffers_before();
	test_resources_wait_for_their_buffers_in_flight();
	test_a_buffer_counts_its_resources_in_flight_asking_no_class();
	test_reach_submitted_runs_once_from_both_threads();
	test_buffers_keep_what_they_name_until_completed();
	test_enqueue_and_commit_are_once();
	test_an_event_call_with_an_encoder_open_ends_the_process();
	test_a_commit_with_an_encoder_open_ends_the_process();
	test_an_encoder_made_with_another_open_ends_the_process();
	test_an_encoder_let_go_without_its_end_ends_the_process();
	test_buffers_let_go_give_their_blocks_back();
	test_in_place_writes_retire_at_the_take();
	test_no_copy_write_backs_land_at_the_take();
#if RgfxMakesResidencySets
	test_no_copy_bytes_of_a_residency_set();
#endif
	test_a_waiter_s_end_writes_back_what_the_buffer_it_waited_for_wrote();
	test_a_shared_event_s_value_shows_what_was_written_before_it();
	test_a_mid_buffer_signal_wakes_a_cpu_wait_before_the_buffer_ends();
	test_a_waiter_s_end_raises_the_events_it_waited_for();
	test_async_waits_run_after_their_handlers();
	test_command_buffer_spi_state();
	test_command_queue_spi_state();
	test_queue_priorities_read_back_as_metals();
	test_queue_takes_its_descriptor();
	test_finish_waits_for_committed_buffers();
	test_finish_takes_the_ring_where_no_thread_drives_it();
	test_the_device_s_stop_ends_the_waits_for_its_buffers();
	test_the_device_s_stop_ends_a_commit_s_wait_for_room();
#if RgfxMakesResidencySets
	test_residency_sets_are_held_until_let_go();
#endif
#if defined(__arm64__)
	test_a_scheduled_signal_is_set_as_its_queue_submits_it();
	test_a_scheduled_signal_behind_a_wait_is_set_at_its_scheduling();
	test_a_scheduled_signal_takes_only_a_shared_event();
#endif
}
