/*
 * RgfxMetalDevice: see RgfxMetalDevice.h for the class's role and the category
 * split. This file has init, identity, and the limit/feature getters,
 * answered from RgfxCaps. The resource/pipeline/command-buffer/sync selectors live
 * in the category files the header names.
 *
 * Our own ObjC++; the only Apple-private names are the forward-declarations in
 * RgfxMetalPrivate.h.
 */

#import "RgfxMetalDevice.h"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"

#import "RgfxBinaryArchive.h"
#import "RgfxBuffer.h"
#import "RgfxInterop.h"
#import "RgfxIOSurface.h"
#import "RgfxSharedEvent.h"
#import "RgfxTexture.h"
#import "RgfxUploads.h"
#import "RgfxUnsupported.h"

#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurfaceRef.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <memory>
#include <mutex>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#include "RgfxAllocationCount.hpp"
#include "RgfxCallerImage.hpp"
#include "RgfxCommitOrder.hpp"
#include "RgfxTextureUploads.hpp"
#include "RgfxCompletionThread.hpp"
#include "RgfxFeatureProfile.hpp"
#include "RgfxFormatTable.hpp"
#include "RgfxHeapSizes.hpp"
#include "RgfxKextMessage.hpp"
#include "RgfxKnownPipelines.hpp"
#include "RgfxLibraryStream.hpp"
#include "RgfxGLCaller.hpp"
#include "RgfxGodotCaller.hpp"
#include "RgfxMpsCaller.hpp"
#include "RgfxPipelineAwaits.hpp"
#include "RgfxRegion.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"
#include "RgfxVideoChannel.hpp"
#include "RgfxWireRoom.hpp"

// The accelerator's user-client protocol, the kext's own header: its type, its selectors and
// the kext's own feature bits.
#include "../../kext/src/RgfxDeferCarry.hpp"
#include "../../kext/src/RgfxQueuePublish.hpp"
#include "../../kext/src/RgfxUserClientABI.hpp"
#include "RgfxDoorbellPage.hpp"

// The process's GPU time not yet handed to the kext (RgfxCommandObjects.mm).
extern std::atomic<uint64_t> gRgfxGpuNsPending;

namespace {
// What the lifecycle's forward reaches: the user client, and the reader its replies go to. A
// pipeline create posted without waiting (rgfxKextSubmitDeferred) has its answer kept by the
// kext until the process takes it (rgfxKextAwaitAnswer, rgfxKextDrainAnswers), one take at a
// time (`takeLock`), so a thread that waits for an answer another is handing on waits for that.
struct RgfxKextLink {
	io_connect_t conn = IO_OBJECT_NULL;
	// The kext's own features (kRgfxKextFeature*).
	uint64_t kextFeatures = 0;
	// Where a message too large for the control ring goes, null where the kext takes none in a block
	// (RgfxKextMessage).
	RgfxRegion *messageBlocks = nullptr;
	RgfxReplyReader *reader = nullptr;
	std::mutex takeLock;
	std::atomic<uint32_t> deferredPosts{0};
	// The process's awaits of its pipelines' compiles, whose answers a take hands on; null where the
	// kext takes none.
	RgfxPipelineAwaits *awaits = nullptr;
	// The control ring, whose held destroys (RgfxRingWriter::postLater) go before any other call
	// of the process's into the kext (rgfxKextConn); null until it is made.
	RgfxRingWriter *control = nullptr;
	// The serializer, whose writes waiting go nowhere once the device stopped
	// (rgfxKextWaitCompletions); null until it is made.
	RgfxSerializer *serializer = nullptr;
};

// The connection of the link at `context`, for a call into the kext, once the destroys the
// control ring holds are posted: every call of the process's comes after them, as each of its
// posts does (RgfxRingWriter::postLater). The kext's answer to a call may hang on what a held
// destroy lets go of (a block's free, a queue's close), and the host's on the order of the ring.
io_connect_t rgfxKextConn(void *context)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	if (link->control != nullptr)
		link->control->flushLater();
	return link->conn;
}

// The one call that hands the kext a message of the process's (kRgfxAccelMethodSubmit): every sender
// below makes its RgfxKextMessage, which finds a message too large for the ring its block, or logs
// that it cannot go (kIOReturnMessageTooLarge). tests/kext_message_check.sh keeps it the one.
kern_return_t rgfxKextSubmitMessage(io_connect_t conn, const RgfxKextMessage &message,
                                    const uint64_t *in, uint32_t inCount, uint64_t *out,
                                    uint32_t *outCount, void *reply, size_t *replySize)
{
	if (message.bytes() == nullptr)
		return kIOReturnMessageTooLarge;
	return IOConnectCallMethod(conn, kRgfxAccelMethodSubmit, in, inCount, message.bytes(),
	                           message.size(), out, outCount, reply, replySize);
}

// The answers to deferred creates one take carries at most: an inline struct out (4 KiB).
constexpr size_t kAnswersMax = 4096;
// Every this many deferred posts, the answers the process has not asked for are taken, so they
// never hold the kext's slots (64 a context) while the process makes more.
constexpr uint32_t kDrainEvery = 32;

// Takes the answers the kext keeps for the process's deferred creates and awaits, after waiting for
// the one at `waitFor` (0: none), and hands a create's to the lifecycle reader and an await's to the
// awaits: how many came. With `link`'s take lock held.
uint32_t rgfxKextTakeAnswers(RgfxKextLink *link, uint64_t waitFor)
{
	uint8_t answers[kAnswersMax];
	size_t size = sizeof(answers);
	uint64_t count = 0;
	uint32_t outCount = 1;
	if (IOConnectCallMethod(rgfxKextConn(link), kRgfxAccelMethodTakeAnswers, &waitFor, 1, nullptr,
	                        0, &count, &outCount, answers, &size) != KERN_SUCCESS)
		return 0;
	for (size_t at = 0; at + sizeof(RgfxMsgHeader) <= size;) {
		RgfxMsgHeader header = {};
		std::memcpy(&header, answers + at, sizeof(header));
		if (header.size < sizeof(header) || header.size > size - at)
			break;
		if (header.type == RGFX_EVT_COMPLETE) {
			if (link->awaits)
				link->awaits->answered(header.seqno);
		} else if (link->reader) {
			link->reader->deliver(answers + at, header.size);
		}
		at += header.size;
	}
	return static_cast<uint32_t>(count);
}

// Takes every answer the kext keeps for the process, waiting first for the one at `waitFor`.
void rgfxKextTakeAll(RgfxKextLink *link, uint64_t waitFor)
{
	while (rgfxKextTakeAnswers(link, waitFor) != 0)
		waitFor = 0;
}

// The answers no one asked for, taken where no other take runs (a waiter takes them then).
void rgfxKextDrainAnswers(RgfxKextLink *link)
{
	std::unique_lock<std::mutex> take(link->takeLock, std::try_to_lock);
	if (take.owns_lock())
		rgfxKextTakeAll(link, 0);
}

// The control ring's deferred post (RgfxRingWriter::setDeferred): a pipeline create equal to one
// the device accepted, posted with kRgfxSubmitDeferred, which returns once it is posted. Where the
// kext kept no slot for its answer, it posted and answered it as any create, and the answer goes
// to the reader as rgfxKextSubmit's.
bool rgfxKextSubmitDeferred(void *context, const void *message, uint32_t size,
                            uint64_t *out_seqno, bool *out_deferred)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	const uint64_t flags = kRgfxSubmitDeferred;
	uint64_t seqno = 0;
	uint32_t outCount = 1;
	uint8_t reply[128];
	size_t replySize = sizeof(reply);
	const RgfxKextMessage carried(link->messageBlocks, message, size);
	kern_return_t kr = rgfxKextSubmitMessage(link->conn, carried, &flags, 1, &seqno, &outCount,
	                                         reply, &replySize);
	if (kr != KERN_SUCCESS)
		return false;
	*out_seqno = seqno;
	*out_deferred = replySize == 0;
	if (!*out_deferred) {
		if (replySize >= sizeof(RgfxMsgHeader) && link->reader)
			link->reader->deliver(reply, static_cast<uint32_t>(replySize));
		// Every slot was held: the answers no one asked for free them.
		rgfxKextDrainAnswers(link);
	} else if (link->deferredPosts.fetch_add(1, std::memory_order_relaxed) % kDrainEvery ==
	           kDrainEvery - 1) {
		rgfxKextDrainAnswers(link);
	}
	return true;
}

// The control ring's shared post (RgfxRingWriter::setShared): a pipeline create posted with
// kRgfxSubmitShared and its pipeline key, which returns at once with the answer the kext keeps for
// an equal create of any process, its own answer then kept as a deferred create's. Where the kext
// keeps none, or no slot for the answer, it posted and answered it as any create, and the answer
// goes to the reader as rgfxKextSubmit's.
bool rgfxKextSubmitShared(void *context, const void *message, uint32_t size, const uint8_t *key,
                          uint64_t *out_seqno, bool *out_deferred,
                          RgfxPipelineReflection *out_reflection)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	uint64_t in[1 + kRgfxSubmitKeyWords] = {kRgfxSubmitShared};
	std::memcpy(&in[1], key, kRgfxSubmitKeyWords * sizeof(uint64_t));
	uint64_t out[2] = {};
	uint32_t outCount = 2;
	uint8_t reply[128];
	size_t replySize = sizeof(reply);
	const RgfxKextMessage carried(link->messageBlocks, message, size);
	kern_return_t kr = rgfxKextSubmitMessage(link->conn, carried, in, 1 + kRgfxSubmitKeyWords, out,
	                                         &outCount, reply, &replySize);
	if (kr != KERN_SUCCESS)
		return false;
	*out_seqno = out[0];
	*out_deferred = outCount == 2 && out[1] == 1 && replySize >= sizeof(RgfxPipelineReflection);
	if (*out_deferred) {
		std::memcpy(out_reflection, reply, sizeof(*out_reflection));
		if (link->deferredPosts.fetch_add(1, std::memory_order_relaxed) % kDrainEvery ==
		    kDrainEvery - 1)
			rgfxKextDrainAnswers(link);
	} else if (replySize >= sizeof(RgfxMsgHeader) && link->reader) {
		link->reader->deliver(reply, static_cast<uint32_t>(replySize));
	}
	return true;
}

// The control ring's answer wait (RgfxRingWriter::setDeferred): every answer the kext keeps for
// the process, after the one at `seqno`, handed to the reader. True once taken; whether the one
// at `seqno` came is its state's to see.
bool rgfxKextAwaitAnswer(void *context, uint64_t seqno)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	std::lock_guard<std::mutex> take(link->takeLock);
	rgfxKextTakeAll(link, seqno);
	return true;
}

// The awaits' route (RgfxAwaitRoute): a PIPELINE_AWAIT, posted with kRgfxSubmitDeferred after what the
// control ring holds, the create it follows being posted already.
RgfxAwaitPost rgfxKextPostAwait(void *context, uint64_t obj_id, uint64_t *out_seqno)
{
	RgfxPipelineAwait message = {};
	message.header.type = RGFX_CMD_PIPELINE_AWAIT;
	message.header.size = sizeof(message);
	message.obj_id = obj_id;
	const uint64_t flags = kRgfxSubmitDeferred;
	uint32_t outCount = 1;
	uint8_t reply[128];
	size_t replySize = sizeof(reply);
	const RgfxKextMessage carried(nullptr, &message, sizeof(message));
	const kern_return_t kr = rgfxKextSubmitMessage(rgfxKextConn(context), carried, &flags, 1,
	                                               out_seqno, &outCount, reply, &replySize);
	return kr == KERN_SUCCESS             ? RgfxAwaitPost::kPosted
	       : kr == kIOReturnNoResources ? RgfxAwaitPost::kFull
	                                    : RgfxAwaitPost::kRefused;
}

// And the wait for any answer, which takes none, so it holds no take lock and a thread that asks for
// one create's answer does not wait behind it.
RgfxAwaitWait rgfxKextWaitAnyAnswer(void *context)
{
	for (;;) {
		const uint64_t any = kRgfxTakeAnyAnswer;
		uint64_t count = 0;
		uint32_t outCount = 1;
		const kern_return_t kr = IOConnectCallScalarMethod(
		    rgfxKextConn(context), kRgfxAccelMethodTakeAnswers, &any, 1, &count, &outCount);
		if (kr == kIOReturnAborted)
			continue; // a signal broke the sleep
		const RgfxAwaitWait end = rgfxAwaitWaitOf(kr);
		static char refused;
		if (end == RgfxAwaitWait::kRefused && rgfxLogFirst(&refused))
			rgfxLogLine(@"RGFX: the kext refused the wait for a pipeline's compile (0x%x): "
			            @"asynchronous creates call their handlers before it ends",
			            kr);
		return end;
	}
}

// And the take, under the take lock: an answer another thread took before is handed on by then.
void rgfxKextTakeAwaited(void *context)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	std::lock_guard<std::mutex> take(link->takeLock);
	rgfxKextTakeAll(link, 0);
}

// The serializer's lifecycle route: the kext posts the message on the control ring, stamping
// its seqno, and hands back the answer the device owes it: a pipeline create's reflection, which
// goes to the reply reader, or a library create's or lookup's COMPLETE, whose status is
// `*out_status`.
bool rgfxKextSubmit(void *context, const void *message, uint32_t size, uint64_t *out_seqno,
                    uint32_t *out_status)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	uint64_t seqno = 0;
	uint32_t outCount = 1;
	uint8_t reply[128];
	size_t replySize = sizeof(reply);
	const RgfxKextMessage carried(link->messageBlocks, message, size);
	kern_return_t kr = rgfxKextSubmitMessage(link->conn, carried, nullptr, 0, &seqno, &outCount,
	                                         reply, &replySize);
	if (kr != KERN_SUCCESS)
		return false;
	RgfxMsgHeader header = {};
	if (replySize >= sizeof(header))
		std::memcpy(&header, reply, sizeof(header));
	if (header.type == RGFX_EVT_COMPLETE && replySize >= sizeof(RgfxComplete)) {
		RgfxComplete complete = {};
		std::memcpy(&complete, reply, sizeof(complete));
		if (out_status)
			*out_status = complete.status;
	} else if (replySize >= sizeof(RgfxMsgHeader) && link->reader) {
		link->reader->deliver(reply, static_cast<uint32_t>(replySize));
	}
	*out_seqno = seqno;
	return true;
}

// The control ring's answered post (RgfxRingWriter::setAnswered): a texture over a pages buffer,
// posted with kRgfxSubmitAnswered, which returns once the device made it, so the process writes
// the buffer's bytes only after the make (the kext's RgfxSurfaceHold.hpp). Its COMPLETE is the
// create's alone, handed to no reader.
bool rgfxKextSubmitAnswered(void *context, const void *message, uint32_t size,
                            uint64_t *out_seqno, uint32_t *out_status)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	const uint64_t flags = kRgfxSubmitAnswered;
	uint64_t seqno = 0;
	uint32_t outCount = 1;
	RgfxComplete complete = {};
	size_t replySize = sizeof(complete);
	const RgfxKextMessage carried(link->messageBlocks, message, size);
	if (rgfxKextSubmitMessage(link->conn, carried, &flags, 1, &seqno, &outCount, &complete,
	                          &replySize) != KERN_SUCCESS)
		return false;
	if (out_status)
		*out_status = replySize >= sizeof(complete) ? complete.status : kRgfxNoAnswer;
	*out_seqno = seqno;
	return true;
}

// How many messages a SubmitBatch that answered `out` posted, the memory the device has left handed
// to the serializer (rgfxSubmitBatchOut).
uint32_t rgfxKextBatchPosted(RgfxKextLink *link, uint64_t out)
{
	if (link->serializer != nullptr)
		link->serializer->setMemoryRoom(rgfxSubmitBatchRoom(out));
	return rgfxSubmitBatchPosted(out);
}

// The control ring's batch (RgfxRingWriter::setBatch): the messages it held (destroys, and the
// creates and writes no one waits for that name no block), posted in one call
// (kRgfxAccelMethodSubmitBatch), which they go before: how many the kext posted, from the first.
uint32_t rgfxKextSubmitBatch(void *context, const void *messages, uint32_t bytes)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	uint64_t posted = 0;
	uint32_t outCount = 1;
	if (IOConnectCallMethod(link->conn, kRgfxAccelMethodSubmitBatch, nullptr, 0, messages, bytes,
	                        &posted, &outCount, nullptr, nullptr) != KERN_SUCCESS ||
	    outCount != 1)
		return 0;
	return rgfxKextBatchPosted(link, posted);
}

// The control ring's batch with a queue's publish after it (RgfxRingWriter::setBatchPublish):
// SubmitBatch with the queue, its producer and the publish's flags in, the kext publishing once it
// posted every message (RgfxQueuePublish.hpp), the surfaces its buffer writes named after it: how
// many it posted, `*out_published` whether it published.
uint32_t rgfxKextSubmitBatchPublish(void *context, const void *messages, uint32_t bytes,
                                    const RgfxQueuePublish &publish, bool *out_published)
{
	RgfxKextLink *link = static_cast<RgfxKextLink *>(context);
	uint64_t in[4 + 2 * kRgfxPublishWrites] = {
	    publish.queue, publish.producer,
	    (publish.answered ? uint64_t(kRgfxPublishAnswered) : 0) |
	        (publish.asks ? uint64_t(kRgfxPublishAsks) : 0),
	    publish.seqno};
	const uint32_t writes = std::min<uint32_t>(publish.writeCount, kRgfxPublishWrites);
	std::copy_n(publish.writes, 2 * writes, in + 4);
	uint64_t out[2] = {};
	uint32_t outCount = 2;
	*out_published = false;
	if (IOConnectCallMethod(link->conn, kRgfxAccelMethodSubmitBatch, in,
	                        writes != 0 ? 4 + 2 * writes : 3, messages, bytes, out, &outCount,
	                        nullptr, nullptr) != KERN_SUCCESS ||
	    outCount != 2)
		return 0;
	*out_published = out[1] == 1;
	return rgfxKextBatchPosted(link, out[0]);
}

// The serializer's queries: the kext posts the message on the control ring, stamping its seqno,
// and hands back the device's answer, whole. `context` is the kext link (rgfxKextConn).
bool rgfxKextAsk(void *context, const void *message, uint32_t size, void *reply,
                 uint32_t capacity, uint32_t *reply_size)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t seqno = 0;
	uint32_t outCount = 1;
	size_t replySize = capacity;
	const RgfxKextMessage carried(static_cast<RgfxKextLink *>(context)->messageBlocks, message, size);
	if (rgfxKextSubmitMessage(conn, carried, nullptr, 0, &seqno, &outCount, reply, &replySize) !=
	    KERN_SUCCESS)
		return false;
	*reply_size = static_cast<uint32_t>(replySize);
	return true;
}

// The kext's blocks, as RgfxRegion's block source; `context` is the kext link (rgfxKextConn).
bool rgfxKextAlloc(void *context, uint64_t size, uint64_t align, uint64_t *offset)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t in[2] = {size, align};
	uint32_t outCount = 1;
	return IOConnectCallScalarMethod(conn, kRgfxAccelMethodAlloc, in, 2, offset, &outCount) ==
	       KERN_SUCCESS;
}

// The region's write-combined source (RgfxRegion::setWriteCombinedSource): the kext's Alloc with
// its third input, the byte the block's write-combined part starts at
// (kRgfxKextFeatureWriteCombined).
bool rgfxKextAllocWriteCombined(void *context, uint64_t size, uint64_t align,
                                uint64_t writeCombinedFrom, uint64_t *offset)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t in[3] = {size, align, writeCombinedFrom};
	uint32_t outCount = 1;
	return IOConnectCallScalarMethod(conn, kRgfxAccelMethodAlloc, in, 3, offset, &outCount) ==
	       KERN_SUCCESS;
}

// What the process keeps for reuse, as RgfxRegion's reclaim; `context` is the RgfxSlabs: the
// slabs' empty and cached blocks, and the IOSurface views the keep holds, a cache that costs no
// refusal (a texture over one of their surfaces then asks the kext for its block, as with no
// keep).
bool rgfxRegionReclaim(void *context)
{
	const bool slabs = static_cast<RgfxSlabs *>(context)->reclaim();
	const bool views = rgfxIOSurfaceKeepReclaim();
	return slabs || views;
}

// The slabs' reuse counts (RgfxSlabs, CHURN), one line a process at most every
// RgfxSlabs::kChurnLogMs once they changed: what the slabs' sources would serve with no empty or
// cached slab kept.
static void rgfxLogSlabChurn(void *pool, const RgfxSlabs::Churn &c)
{
	// The wall clock, so a run places each line in its own steps.
	struct timespec now = {};
	clock_gettime(CLOCK_REALTIME, &now);
	os_log(rgfxLog(),
	       "RGFX slab churn at %lld.%03ld s: small slabs made %llu (%llu KiB), emptied %llu, "
	       "refilled while kept %llu (%llu KiB), empty let go %llu; large slabs made %llu, taken "
	       "from the cache %llu (%llu KiB)",
	       static_cast<long long>(now.tv_sec), now.tv_nsec / 1000000, c.classMade,
	       c.classMadeBytes >> 10, c.emptied, c.refilled, c.refilledBytes >> 10,
	       c.emptyLetGo, c.dedicatedMade, c.dedicatedReused, c.dedicatedReusedBytes >> 10);
	// The Shared pool's takes, where its blocks are the slabs (`pool`, the RgfxPoolSlabSource):
	// how long the threads that made the slabs waited for the host.
	if (pool == nullptr)
		return;
	const RgfxPoolSlabSource::Takes t = static_cast<RgfxPoolSlabSource *>(pool)->takes();
	os_log(rgfxLog(),
	       "RGFX pool takes at %lld.%03ld s: %llu taken (%llu KiB), %llu refused, %llu us waited, "
	       "longest %llu us; %llu given back; %llu heaps at the host's addresses",
	       static_cast<long long>(now.tv_sec), now.tv_nsec / 1000000, t.taken, t.takenBytes >> 10,
	       t.refused, t.waitUs, t.longestUs, t.given, t.addressed);
}

// The kext's chunks of texture resource ids, as RgfxIdSpace's chunk source; `context` is the
// kext link (rgfxKextConn). False once every chunk of the guest's pool is held.
bool rgfxKextResourceIds(void *context, uint64_t *first_id)
{
	uint32_t outCount = 1;
	return IOConnectCallScalarMethod(rgfxKextConn(context), kRgfxAccelMethodResourceIds, nullptr,
	                                 0, first_id, &outCount) == KERN_SUCCESS &&
	       outCount == 1;
}

// The kext's Private blocks, as RgfxIdSpace's Private block source
// (RGFX_FEATURE_PRIVATE_BLOCKS); `context` is the kext link (rgfxKextConn). The take answers a
// block of at least `size` bytes, its GPU address and length; false where the host refused it. What
// the block `holds` goes with it to a kext that passes it on (kRgfxKextFeaturePrivateHolds), and
// `*mixes`, whether the host's blocks hold anything all the same, comes from one that hands it on
// (kRgfxKextFeaturePrivateMixes), else no.
static bool rgfxKextPrivateTake(void *context, uint64_t size, RgfxPrivateHolds holds,
                                uint64_t *gpu_address, uint64_t *length, bool *mixes)
{
	const uint64_t kext = static_cast<RgfxKextLink *>(context)->kextFeatures;
	io_connect_t conn = rgfxKextConn(context);
	const uint64_t in[2] = {size, static_cast<uint32_t>(holds)};
	uint64_t out[3] = {};
	const uint32_t outs = (kext & kRgfxKextFeaturePrivateMixes) != 0 ? 3 : 2;
	uint32_t outCount = outs;
	if (IOConnectCallScalarMethod(conn, kRgfxAccelMethodPrivateTake, in,
	                              (kext & kRgfxKextFeaturePrivateHolds) != 0 ? 2 : 1, out,
	                              &outCount) != KERN_SUCCESS ||
	    outCount != outs || out[0] == 0 || out[1] < size)
		return false;
	*gpu_address = out[0];
	*length = out[1];
	*mixes = out[2] == RGFX_PRIVATE_MIXES;
	return true;
}

// The give of a Private block no object of the process's lies in any more; its held destroys
// go first (rgfxKextConn), so the host sees the block empty.
static void rgfxKextPrivateGive(void *context, uint64_t gpu_address, uint64_t length)
{
	io_connect_t conn = rgfxKextConn(context);
	const uint64_t in[2] = {gpu_address, length};
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodPrivateGive, in, 2, nullptr, nullptr);
}

// The completion thread's wait: the kext returns once a completion ring of the process's holds
// records its last pass did not see (the wake count differs from `last`), or at once where it
// already does. `context` is the kext link (rgfxKextConn).
RgfxCompletionThread::WaitResult rgfxKextWaitCompletions(void *context, uint64_t last,
                                                         uint64_t *now)
{
	io_connect_t conn = rgfxKextConn(context);
	uint32_t outCount = 1;
	// The GPU time completed since the last wait goes with it. The kext charges it before it
	// sleeps, so a wait a signal breaks has charged it too.
	const uint64_t in[2] = {last, gRgfxGpuNsPending.exchange(0)};
	kern_return_t kr = IOConnectCallScalarMethod(conn, kRgfxAccelMethodWaitCompletions, in, 2, now,
	                                             &outCount);
	if (kr == KERN_SUCCESS)
		return RgfxCompletionThread::kWoke;
	if (kr == kIOReturnAborted)
		return RgfxCompletionThread::kRetry; // a signal broke the sleep
	os_log_error(rgfxLog(),
	             "RGFX: the completion wait ended kr=0x%x: the command buffers in flight fail, "
	             "and no ring is read again",
	             kr);
	// The kext closed the process's completions (the device's stop, or the context's release):
	// the thread stops its readers, failing the command buffers in flight (RgfxCompletionThread).
	// A resource's wait has no ring to take: it waits no more. No library chunk's ack comes
	// either: the streams' waits for them end (RgfxLibraryStream.hpp). The writes waiting are
	// never posted, and their timer ends (RgfxSerializer::stopWaitingWrites).
	RgfxResourceWaitsStop();
	rgfxStreamsStop();
	if (RgfxSerializer *serializer = static_cast<RgfxKextLink *>(context)->serializer)
		serializer->stopWaitingWrites();
	return RgfxCompletionThread::kStop;
}

// A waiting thread's wait in the kext (RgfxReplyReader::setKextWait), for a command buffer's
// submission: as the completion thread's, but it hands over no GPU time, which the completion
// thread's wait charges to the thread that makes it, and does none of the stop's work, which the
// completion thread does as its own wait ends the same way.
RgfxCompletionThread::WaitResult rgfxKextWaitCompletionsAsWaiter(void *context, uint64_t last,
                                                                 uint64_t *now)
{
	io_connect_t conn = rgfxKextConn(context);
	uint32_t outCount = 1;
	kern_return_t kr =
	    IOConnectCallScalarMethod(conn, kRgfxAccelMethodWaitCompletions, &last, 1, now, &outCount);
	if (kr == KERN_SUCCESS)
		return RgfxCompletionThread::kWoke;
	return kr == kIOReturnAborted ? RgfxCompletionThread::kRetry : RgfxCompletionThread::kStop;
}

void rgfxKextRelease(void *context, uint64_t offset)
{
	io_connect_t conn = rgfxKextConn(context);
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodFree, &offset, 1, nullptr, nullptr);
}

// The kext's shared blocks of surface planes, as RgfxRegion's surface source: the block every
// process that holds the plane's surface gets, found by the pages it maps at `plane`.
bool rgfxKextSurfaceBlock(void *context, const void *plane, uint64_t length, uint64_t size,
                          uint64_t *offset, uint64_t *serial, bool *fresh)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t in[3] = {reinterpret_cast<uintptr_t>(plane), length, size};
	uint64_t out[4] = {};
	uint32_t outCount = 4;
	if (IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceBlock, in, 3, out, &outCount) !=
	        KERN_SUCCESS ||
	    outCount != 4) {
		return false;
	}
	if (out[1] != size) {
		IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceBlockRelease, &out[0], 1, nullptr,
		                          nullptr);
		return false;
	}
	*offset = out[0];
	*serial = out[2];
	*fresh = out[3] != 0;
	return true;
}

// The resident pages of the surface the process maps at `base`, `length` bytes, in the task's
// pages, which are the kernel's: true where 1 to kRgfxCarryPagesMost are, listed in `resident`
// (RgfxDeferCarry.hpp); false where none or more are, or the query fails. It stops at the first
// page past those. It goes through every page of an empty surface, about 0.2 ms for each 4 MiB, so
// it is made only where the kext asks for the list (rgfxAskCarrying).
bool rgfxResidentPagesAt(const void *base, uint64_t length, RgfxSurfaceResident *resident)
{
	const uint64_t page = vm_page_size;
	const uint64_t pages = (length + page - 1) / page;
	constexpr uint64_t kBatch = 1024;
	int dispositions[kBatch];
	*resident = {};
	for (uint64_t at = 0; at < pages; at += kBatch) {
		mach_vm_size_t count = std::min(kBatch, pages - at);
		if (mach_vm_page_range_query(mach_task_self(),
		                             reinterpret_cast<uintptr_t>(base) + at * page, count * page,
		                             reinterpret_cast<mach_vm_address_t>(dispositions),
		                             &count) != KERN_SUCCESS)
			return false;
		for (uint64_t i = 0; i < count; i++)
			if ((dispositions[i] & VM_PAGE_QUERY_PAGE_PRESENT) != 0 &&
			    !rgfxResidentAdd(*resident, (at + i) * page, page))
				return false;
	}
	return resident->count != 0;
}

// The kext's shared blocks of surfaces in place, as RgfxRegion's surface pages source: the
// block every process that holds the surface gets, found by the whole allocation it maps at
// `base`, the device's GPU using those pages, and cached where the kext made it so (six inputs,
// the surface's IOSurfaceID and whether it may be cached; a fifth output), the surface's layout
// its struct input where given. Unsupported where the device lacks the feature or refused the
// pages; no room where the kext had none, in the region (kIOReturnNoSpace) or its tables
// (kIOReturnNoResources); refused for any other answer, among them a kext that takes fewer inputs.
//
// A cacheable ask with its layout offers to list the surface's resident pages, for a deferral that
// carries them (RGFX_FEATURE_SURFACE_DEFERRED_CARRY): only where the kext asks for them does the
// process look at them, and it asks again with 1 to kRgfxCarryPagesMost of them, which the kext
// proves (rgfxAskCarrying, RgfxDeferCarry.hpp). Measured, VTDecoderXPCService writes page 0 of each
// new decoder output before its first decode, the rest not resident; a window's new surface has
// none resident, and its look, made at each process's first ask, was a quarter of Chess's main
// thread's time as its window was resized at 3840 by 2160.
RgfxRegion::PagesAnswer rgfxKextSurfacePages(void *context, const void *base, uint64_t length,
                                             uint64_t size, uint32_t surfaceId, bool cacheable,
                                             const RgfxSurfacePagesLayout *layout,
                                             uint64_t *offset, uint64_t *serial, bool *fresh,
                                             bool *cached)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t out[5] = {};
	uint32_t outCount = 5;
	auto ask = [&](bool offers, const RgfxSurfaceResident *resident) {
		const uint64_t caches = !cacheable                    ? 0u
		                        : offers && layout != nullptr ? kRgfxSurfaceCacheableLists
		                                                      : kRgfxSurfaceCacheable;
		uint64_t in[6] = {reinterpret_cast<uintptr_t>(base), length, size, 1, surfaceId, caches};
		uint8_t given[sizeof(RgfxSurfacePagesLayout) + sizeof(RgfxSurfaceResident)] = {};
		size_t givenSize = 0;
		if (layout != nullptr) {
			memcpy(given, layout, sizeof(*layout));
			givenSize = sizeof(*layout);
			if (resident != nullptr) {
				memcpy(given + sizeof(*layout), resident, sizeof(*resident));
				givenSize += sizeof(*resident);
			}
		}
		outCount = 5;
		return IOConnectCallMethod(conn, kRgfxAccelMethodSurfaceBlock, in, 6,
		                           givenSize != 0 ? given : nullptr, givenSize, out, &outCount,
		                           nullptr, nullptr);
	};
	const kern_return_t kr =
	    rgfxAskCarrying(static_cast<kern_return_t>(kRgfxReturnListResident), ask,
	                    [&](RgfxSurfaceResident *resident) {
		                    return rgfxResidentPagesAt(base, length, resident);
	                    });
	if (kr == kIOReturnUnsupported)
		return RgfxRegion::kPagesUnsupported;
	if (kr == kIOReturnNoSpace || kr == kIOReturnNoResources)
		return RgfxRegion::kPagesNoRoom;
	if (kr != KERN_SUCCESS || outCount != 5)
		return RgfxRegion::kPagesRefused;
	if (out[1] != size) {
		IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceBlockRelease, &out[0], 1, nullptr,
		                          nullptr);
		return RgfxRegion::kPagesRefused;
	}
	*offset = out[0];
	*serial = out[2];
	*fresh = out[3] != 0;
	*cached = out[4] != 0;
	return RgfxRegion::kPagesGiven;
}

// The region's ways of a pages block's memory are the kext's (kRgfxAccelMethodPagesBlock's third
// input).
static_assert(RgfxRegion::kPagesWritable == kRgfxPagesWritable &&
                  RgfxRegion::kPagesUnchanging == kRgfxPagesUnchanging &&
                  RgfxRegion::kPagesCopyOnWrite == kRgfxPagesCopyOnWrite &&
                  RgfxRegion::kPagesSoleHolder == kRgfxPagesSoleHolder &&
                  RgfxRegion::kPagesWhyShift == kRgfxPagesWhyShift,
              "the region's pages block ways are the kext's");

// Whether this process is WindowServer, which draws every program's windows.
bool rgfxInWindowServer()
{
	static const bool is = [] {
		const char *name = getprogname();
		return name != nullptr && strcmp(name, "WindowServer") == 0;
	}();
	return is;
}

// Whether the guest has room to wire `length` more bytes (RgfxWireRoom.hpp), waiting up to 2 s for
// it: the pages of a buffer let go of, or of a process that ended, are unwired once the device has
// let go of them. True where the kernel gives no count. WindowServer always has room.
bool rgfxRoomToWire(uint64_t length)
{
	static RgfxWireRoom &room = *new RgfxWireRoom(); // never destroyed
	static const uint64_t memory = [] {
		uint64_t bytes = 0;
		size_t size = sizeof(bytes);
		return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 ? bytes : 0;
	}();
	if (length < RgfxWireRoom::kLarge || memory == 0 || rgfxInWindowServer())
		return true;
	static const mach_port_t host = mach_host_self();
	for (int waits = 0;; waits++) {
		vm_statistics64_data_t counts = {};
		mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
		if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&counts),
		                      &count) != KERN_SUCCESS)
			return true;
		if (room.take(memory, static_cast<uint64_t>(counts.wire_count) * vm_kernel_page_size,
		              length))
			return true;
		if (waits == 20)
			return false;
		usleep(100000);
	}
}

// The region's pages block source (RgfxRegion::setPagesBlockSource): the kext's pages block of
// the process's own memory (kRgfxAccelMethodPagesBlock) with the GPU address the device gave the
// block's view (RgfxBuffer's bufferOverPagesOf places its buffers there), false where the kext
// makes none, for any reason, and the memory then takes a shadow; but where the guest has too
// little memory left to wire, the kext is asked for a block of memory that is wired already alone
// (kRgfxPagesWiredAlready), as another process's over memory both share is, and where it makes
// none, the app's buffer is nil. It is nil too where the kext answers that the host has no memory
// for its copy of read-only memory (kIOReturnCannotWire), after half a second of asking or, soon
// after another refusal, at once (RgfxCopyAsks).
bool rgfxKextPagesBlock(void *context, const void *address, uint64_t length, uint32_t how,
                        uint64_t *offset, uint64_t *size, uint64_t *gpuAddress)
{
	io_connect_t conn = rgfxKextConn(context);
	const bool room = rgfxRoomToWire(length);
	uint64_t in[3] = {reinterpret_cast<uintptr_t>(address), length,
	                  how | (room ? 0u : static_cast<uint32_t>(kRgfxPagesWiredAlready))};
	uint64_t out[3] = {};
	uint32_t outCount = 0;
	kern_return_t kr = KERN_FAILURE;
	static RgfxCopyAsks copies;
	// What the host may refuse for want of memory: a refusal of any other is the guest's own.
	const bool copied =
	    room && length >= RgfxWireRoom::kLarge && (how & RgfxRegion::kPagesWritable) == 0;
	for (int asks = 1;; asks++) {
		outCount = 3;
		kr = IOConnectCallScalarMethod(conn, kRgfxAccelMethodPagesBlock, in, 3, out, &outCount);
		if (!copied || (kr != KERN_SUCCESS && kr != kIOReturnCannotWire) ||
		    !copies.again(asks, kr == kIOReturnCannotWire,
		                  clock_gettime_nsec_np(CLOCK_UPTIME_RAW)))
			break;
		usleep(RgfxCopyAsks::kBetween);
	}
	if (kr != KERN_SUCCESS || outCount != 3) {
		*size = room && kr != kIOReturnCannotWire ? 0 : RgfxRegion::kPagesCannotWire;
		return false;
	}
	*offset = out[0];
	*size = out[1];
	*gpuAddress = out[2];
	return true;
}

// The region's chunked pages source (RgfxRegion::setChunkedPagesSource): the kext's chunks and
// their pages block (kRgfxAccelMethodPagesChunked), false where it makes none, for any reason.
bool rgfxKextPagesChunked(void *context, uint64_t length, uint8_t **bytes, uint64_t *offset,
                          uint64_t *size)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t out[3] = {};
	uint32_t outCount = 3;
	kern_return_t kr =
	    IOConnectCallScalarMethod(conn, kRgfxAccelMethodPagesChunked, &length, 1, out, &outCount);
	if (kr != KERN_SUCCESS || outCount != 3)
		return false;
	*bytes = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(out[0]));
	*offset = out[1];
	*size = out[2];
	return true;
}

// The pool source's memory (RgfxPoolMemory): a block of the Shared pool the kext maps into the
// process once the host answers its take, and its give; `context` is the kext link
// (rgfxKextConn, whose held destroys, a slab's heap's among them, go before the give). The take
// answers the block's address here, its pool offset, its length and its GPU address.
int kextPoolTake(void *context, uint64_t size, uint64_t flags, uint8_t **bytes, uint64_t *offset,
                 uint64_t *gpu_address)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t out[4] = {};
	uint32_t outCount = 4;
	const uint64_t in[2] = {size, flags};
	const kern_return_t kr = IOConnectCallScalarMethod(conn, kRgfxAccelMethodPoolTake, in,
	                                                   flags != 0 ? 2 : 1, out, &outCount);
	if (kr != KERN_SUCCESS)
		return kr;
	if (outCount != 4 || out[0] == 0)
		return KERN_FAILURE;
	if (out[2] != size) {
		// Not the block asked for (the kext answers the take's length): back at once.
		IOConnectCallScalarMethod(conn, kRgfxAccelMethodPoolGive, &out[1], 1, nullptr, nullptr);
		return KERN_FAILURE;
	}
	*bytes = reinterpret_cast<uint8_t *>(out[0]);
	*offset = out[1];
	*gpu_address = out[3]; // 0 where the device gave none
	return KERN_SUCCESS;
}

int rgfxKextPoolTake(void *context, uint64_t size, uint8_t **bytes, uint64_t *offset,
                     uint64_t *gpu_address)
{
	return kextPoolTake(context, size, 0, bytes, offset, gpu_address);
}

int rgfxKextPoolTakeWriteCombined(void *context, uint64_t size, uint8_t **bytes, uint64_t *offset,
                                  uint64_t *gpu_address)
{
	return kextPoolTake(context, size, kRgfxPoolTakeWriteCombined, bytes, offset, gpu_address);
}

void rgfxKextPoolGive(void *context, uint64_t offset)
{
	io_connect_t conn = rgfxKextConn(context);
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodPoolGive, &offset, 1, nullptr, nullptr);
}

void rgfxKextSurfaceRelease(void *context, uint64_t offset)
{
	io_connect_t conn = rgfxKextConn(context);
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceBlockRelease, &offset, 1, nullptr,
	                          nullptr);
}

// The region's surface write source (RgfxRegion::setSurfaceWriteSource): a command buffer's
// writes of surfaces' shared blocks to the kext, which keeps a CPU lock of one of them waiting
// until they retire. A write the kext could not keep is its to log; the buffer runs alike.
void rgfxKextSurfaceWrites(void *context, uint64_t queue, uint64_t seqno, const uint64_t *writes,
                           uint32_t count)
{
	io_connect_t conn = rgfxKextConn(context);
	std::vector<uint64_t> words;
	words.reserve(3 + 2 * static_cast<size_t>(count));
	words.push_back(queue);
	words.push_back(seqno);
	words.push_back(count);
	words.insert(words.end(), writes, writes + 2 * static_cast<size_t>(count));
	kern_return_t r = IOConnectCallStructMethod(conn, kRgfxAccelMethodSurfaceWrites, words.data(),
	                                            words.size() * sizeof(uint64_t), nullptr, nullptr);
	// A refusal leaves the surfaces' CPU locks waiting for nothing; the kext logs it too.
	static std::atomic<int> refusals{0};
	if (r != KERN_SUCCESS && refusals.fetch_add(1) < 4)
		rgfxLogLine(@"RGFX: the kext refused the naming of %u surface writes of queue %llu's buffer %llu "
		            @"(0x%x)",
		            count, (unsigned long long)queue, (unsigned long long)seqno, r);
}

void rgfxKextSurfaceRetire(void *context, uint64_t queue, uint64_t seqno)
{
	io_connect_t conn = rgfxKextConn(context);
	const uint64_t in[2] = {queue, seqno};
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceRetire, in, 2, nullptr, nullptr);
}

// The region's surface seeds source (RgfxRegion::setSurfaceSeedsSource): a surface's lock and
// unlock seeds from the kext (kRgfxAccelMethodSurfaceSeeds), false where it answers none.
bool rgfxKextSurfaceSeeds(void *context, uint32_t surfaceId, uint32_t *lockSeed,
                          uint32_t *unlockSeed)
{
	io_connect_t conn = rgfxKextConn(context);
	const uint64_t in = surfaceId;
	uint64_t out[2] = {};
	uint32_t outCount = 2;
	if (IOConnectCallScalarMethod(conn, kRgfxAccelMethodSurfaceSeeds, &in, 1, out, &outCount) !=
	        KERN_SUCCESS ||
	    outCount != 2)
		return false;
	*lockSeed = static_cast<uint32_t>(out[0]);
	*unlockSeed = static_cast<uint32_t>(out[1]);
	return true;
}

// The serializer's queue closer: the kext stops watching the queue's completion ring and posts
// its destroy on the control ring, behind the process's messages before it.
void rgfxKextQueueCloser(void *context, RgfxObjId objId)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t in = objId;
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodQueueDestroy, &in, 1, nullptr, nullptr);
}

// The serializer's queue opener: the kext posts the queue's create on the control ring and
// returns once the device has its rings. Each queue asks to be quiet (RGFX_QUEUE_QUIET_SCHEDULED),
// a thread that waits for one of its quiet records having it raise (RGFX_CMD_SCHEDULED_ASK); the
// kext answers the flags granted, written to `granted`. The queue's count goes with it.
bool rgfxKextQueueOpener(void *context, const RgfxQueueCreate &q, uint32_t maxCommandBufferCount,
                         uint32_t *granted)
{
	io_connect_t conn = rgfxKextConn(context);
	uint64_t in[8] = {q.obj_id,
	                  q.submit_offset,
	                  q.complete_offset,
	                  q.submit_data_size,
	                  q.complete_data_size,
	                  q.priority,
	                  RGFX_QUEUE_QUIET_SCHEDULED,
	                  maxCommandBufferCount};
	uint64_t out[2] = {~0ull, 0};
	uint32_t outCount = 2;
	kern_return_t kr =
	    IOConnectCallScalarMethod(conn, kRgfxAccelMethodQueueCreate, in, 8, out, &outCount);
	*granted = kr == KERN_SUCCESS ? static_cast<uint32_t>(out[1]) : 0;
	return kr == KERN_SUCCESS && out[0] == RGFX_STATUS_OK;
}
} // namespace

// The device's doorbell trampoline the queue submission rings ring: it forwards the
// ring id to the device, which (once BAR 0's registers are mapped) writes it to the
// DOORBELL register. `context` is the device, valid for each ring writer's life (the
// device owns them).
@interface RgfxMetalDevice () <RgfxCopyReserving, RgfxTextureUploading>
- (void)rgfxRingDoorbell:(uint32_t)ringId;
- (uint64_t)rgfxListenQueue;
@end

#if defined(__arm64__)
@interface RgfxMetalDevice () <RgfxAppleRulesDevice>
@end
#endif

namespace {
void rgfxDeviceDoorbell(void *context, uint32_t ring_id)
{
	[(__bridge RgfxMetalDevice *)context rgfxRingDoorbell:ring_id];
}

// What the serializer's sharer reaches (RgfxSerializer::setEventSharer): the process's context, and
// the device, whose queue takes the values other processes give its events.
struct RgfxEventShareLink {
	// The device's link, whose held destroys go before the token's calls (rgfxKextConn).
	RgfxKextLink *kext = nullptr;
	uint64_t context = 0;
	__weak RgfxMetalDevice *device = nil;
};

// The kext's calls of a token-named shared event (RgfxEventTokenCalls) on the device's own
// connection: the export of the process's event `event` (kRgfxAccelMethodSharedEventTokenExport)
// and the import of a new one (kRgfxAccelMethodSharedEventTokenImport), each by the token
// `surfaceId` in the process's context, the event's values from other processes going to its
// listen queue `listen`. A refusal, or an answer of other counts, is logged once per answer.
kern_return_t rgfxKextExportEventToken(void *context, uint64_t event, uint64_t listen,
                                       uint32_t surfaceId, uint64_t *status)
{
	RgfxEventShareLink *link = static_cast<RgfxEventShareLink *>(context);
	const uint64_t in[kRgfxEventTokenIns] = {link->context, event, listen, surfaceId};
	uint32_t outCount = kRgfxEventTokenExportOuts;
	kern_return_t kr =
	    IOConnectCallScalarMethod(rgfxKextConn(link->kext), kRgfxAccelMethodSharedEventTokenExport,
	                              in, kRgfxEventTokenIns, status, &outCount);
	if (kr == KERN_SUCCESS && outCount != kRgfxEventTokenExportOuts)
		kr = kIOReturnUnderrun;
	if (kr != KERN_SUCCESS || *status != RGFX_STATUS_OK) {
		static char site;
		if (rgfxLogFirst(&site, (static_cast<uint64_t>(kr) << 32) ^ *status))
			os_log_error(rgfxLog(), "RGFX: shared event 0x%llx: no token (kr=0x%x status %llu)",
			             (unsigned long long)event, kr, (unsigned long long)*status);
	}
	return kr;
}

kern_return_t rgfxKextImportEventToken(void *context, uint64_t event, uint64_t listen,
                                       uint32_t surfaceId, uint64_t *status, uint64_t *value)
{
	RgfxEventShareLink *link = static_cast<RgfxEventShareLink *>(context);
	const uint64_t in[kRgfxEventTokenIns] = {link->context, event, listen, surfaceId};
	uint64_t out[kRgfxEventTokenImportOuts] = {~0ull, 0};
	uint32_t outCount = kRgfxEventTokenImportOuts;
	kern_return_t kr =
	    IOConnectCallScalarMethod(rgfxKextConn(link->kext), kRgfxAccelMethodSharedEventTokenImport,
	                              in, kRgfxEventTokenIns, out, &outCount);
	if (kr == KERN_SUCCESS && outCount != kRgfxEventTokenImportOuts)
		kr = kIOReturnUnderrun;
	*status = out[0];
	*value = out[1];
	return kr;
}

uint64_t rgfxKextEventListenQueue(void *context)
{
	RgfxMetalDevice *device = static_cast<RgfxEventShareLink *>(context)->device;
	return [device rgfxListenQueue];
}

RgfxEventTokenCalls rgfxKextEventTokenCalls(RgfxEventShareLink *link)
{
	return {link, &rgfxKextExportEventToken, &rgfxKextImportEventToken, &rgfxKextEventListenQueue};
}

// A shared event's port, its token's (RgfxShareEventByToken, the token held for the event), its
// values from other processes going to the device's listen queue. MACH_PORT_NULL where the kext or
// the device refused it.
uint32_t rgfxKextShareEvent(void *context, RgfxObjId event)
{
	RgfxEventShareLink *link = static_cast<RgfxEventShareLink *>(context);
	const uint64_t listen = rgfxKextEventListenQueue(link);
	if (listen == 0)
		return MACH_PORT_NULL;
	const RgfxEventTokenCalls calls = rgfxKextEventTokenCalls(link);
	return RgfxShareEventByToken(&calls, event, listen);
}

// What a shared texture's kext calls reach (RgfxTextureShareLink): the device's connection, its
// link, whose held destroys go before each call (rgfxKextConn), and its context.
struct RgfxTextureShareKext {
	RgfxKextLink *kext = nullptr;
	uint64_t context = 0;
};

// Names the process's shared texture `texture` by its token, the IOSurface `surfaceId`
// (kRgfxAccelMethodSharedTextureExport): the device's status, kRgfxShareNoStatus where the kext
// answered none.
uint32_t rgfxKextExportTexture(void *context, uint64_t texture, uint32_t surfaceId)
{
	RgfxTextureShareKext *k = static_cast<RgfxTextureShareKext *>(context);
	const uint64_t in[3] = {k->context, texture, surfaceId};
	uint64_t status = kRgfxShareNoStatus;
	uint32_t outCount = 1;
	const kern_return_t kr = IOConnectCallScalarMethod(
	    rgfxKextConn(k->kext), kRgfxAccelMethodSharedTextureExport, in, 3, &status, &outCount);
	if (kr != KERN_SUCCESS || outCount != 1 || status != RGFX_STATUS_OK) {
		static char site;
		if (rgfxLogFirst(&site, (static_cast<uint64_t>(kr) << 32) ^ status))
			os_log_error(rgfxLog(), "RGFX: shared texture 0x%llx: no handle (kr=0x%x status %llu)",
			             (unsigned long long)texture, kr, (unsigned long long)status);
		return kr == KERN_SUCCESS && outCount == 1 ? static_cast<uint32_t>(status)
		                                           : kRgfxShareNoStatus;
	}
	return RGFX_STATUS_OK;
}

// Opens the texture the token `surfaceId` names as the process's new texture `texture` at
// `resourceId` (kRgfxAccelMethodSharedTextureImport), its descriptor in `*desc`: the device's
// status, kRgfxShareNoStatus where the kext answered none (the process holds no such token, or it
// names no texture).
uint32_t rgfxKextImportTexture(void *context, uint64_t texture, uint64_t resourceId,
                               uint32_t surfaceId, RgfxTextureDescriptor *desc)
{
	RgfxTextureShareKext *k = static_cast<RgfxTextureShareKext *>(context);
	const uint64_t in[4] = {k->context, texture, resourceId, surfaceId};
	uint64_t status = kRgfxShareNoStatus;
	uint32_t outCount = 1;
	size_t descSize = sizeof(*desc);
	const kern_return_t kr =
	    IOConnectCallMethod(rgfxKextConn(k->kext), kRgfxAccelMethodSharedTextureImport, in, 4,
	                        nullptr, 0, &status, &outCount, desc, &descSize);
	if (kr != KERN_SUCCESS || outCount != 1 || descSize != sizeof(*desc)) {
		static char site;
		if (rgfxLogFirst(&site, static_cast<uint64_t>(kr)))
			os_log_error(rgfxLog(), "RGFX: shared texture handle of token %u: nothing opened "
			                        "(kr=0x%x)",
			             surfaceId, kr);
		return kRgfxShareNoStatus;
	}
	return static_cast<uint32_t>(status);
}

// The process's new shared event `event` made of the one the port another process's event (or
// this one's) gave names (RgfxTakeEventByToken), its values from the other holders going to the
// device's listen queue: the event's value in `*value`. False where the port is no token's, or the
// kext or the device made nothing. The port is looked up and never called on: an IOKit call made
// on a send right of another process's own port would kill the process (oracle_events connect).
bool rgfxKextTakeEvent(void *context, uint32_t port, RgfxObjId event, uint64_t *value)
{
	const RgfxEventTokenCalls calls =
	    rgfxKextEventTokenCalls(static_cast<RgfxEventShareLink *>(context));
	return RgfxTakeEventByToken(&calls, port, event, value);
}
} // namespace

// The device's `architecture`: Metal's class, whose name is the host's answer in the caps blob.
@interface RgfxArchitecture : MTLArchitecture
- (instancetype)initWithArchitectureName:(NSString *)name;
@end

@implementation RgfxArchitecture {
	NSString *_rgfxName;
}

RGFX_LOG_UNRECOGNIZED

- (instancetype)initWithArchitectureName:(NSString *)name
{
	self = [super init];
	if (self)
		_rgfxName = [name copy];
	return self;
}

RGFX_ANSWERS(NSString *, name, _rgfxName)

- (id)copyWithZone:(NSZone *)zone
{
	return self; // immutable
}
@end

namespace {

// The device's GPU compiler target, which `targetDeviceArchitecture` answers (it says why).
constexpr uint32_t kRgfxTargetCpuType = 0x0100'5247;
constexpr uint32_t kRgfxTargetSubType = 0;
constexpr uint64_t kRgfxTargetDriverVersion = 0x1'0000;

// Metal's MTLTargetDeviceArchVersion, `{MTLTargetDeviceArchVersion=SCC}` (measured: its setter's
// type on macOS 26.7.1 and 27.0.1): a 16-bit and two 8-bit fields, which its versionCombined
// answers as field_00 << 16 | field_02 << 8 | field_03 (tests/inherited_tests.mm reads it back).
struct RgfxTargetArchVersion {
	uint16_t field_00;
	uint8_t field_02;
	uint8_t field_03;
};
static_assert(sizeof(RgfxTargetArchVersion) == 4, "MTLTargetDeviceArchVersion is 4 bytes");

constexpr RgfxTargetArchVersion kRgfxTargetVersion = {1, 0, 0};

// Whether `cls` has the instance method `sel` of the type encoding `types`.
bool rgfxHasMethod(Class cls, SEL sel, const char *types)
{
	Method m = class_getInstanceMethod(cls, sel);
	return m != nullptr && std::strcmp(method_getTypeEncoding(m), types) == 0;
}

// An MTLTargetDeviceArchitecture naming the device's target; nil where the guest's Metal has no
// such class, or its setters are not the ones this sets.
id rgfxTargetDeviceArchitecture()
{
	Class cls = objc_getClass("MTLTargetDeviceArchitecture");
	if (cls == Nil || !rgfxHasMethod(cls, @selector(setCpuType:), "v20@0:8I16") ||
	    !rgfxHasMethod(cls, @selector(setSubType:), "v20@0:8I16") ||
	    !rgfxHasMethod(cls, @selector(setDriverVersion:), "v24@0:8Q16") ||
	    !rgfxHasMethod(cls, @selector(setVersion:), "v20@0:8{MTLTargetDeviceArchVersion=SCC}16")) {
		os_log_error(rgfxLog(), "RGFX: the guest's Metal has no MTLTargetDeviceArchitecture of the "
		                        "setters the device sets; targetDeviceArchitecture answers nil");
		return nil;
	}
	id a = [[cls alloc] init];
	((void (*)(id, SEL, uint32_t))objc_msgSend)(a, @selector(setCpuType:), kRgfxTargetCpuType);
	((void (*)(id, SEL, uint32_t))objc_msgSend)(a, @selector(setSubType:), kRgfxTargetSubType);
	((void (*)(id, SEL, uint64_t))objc_msgSend)(a, @selector(setDriverVersion:),
	                                            kRgfxTargetDriverVersion);
	((void (*)(id, SEL, RgfxTargetArchVersion))objc_msgSend)(a, @selector(setVersion:),
	                                                         kRgfxTargetVersion);
	return a;
}

} // namespace

@implementation RgfxMetalDevice {
	RgfxCaps _caps;              // host device caps; invalid until the region is read
	RgfxVideoCaps _videoCaps;    // the host's video codecs; none until the region is read
	RgfxIdSpace _ids;            // this device's id/address/resource-id lines
	RgfxSerializer *_serializer; // the create route; null until the ring transport lands
	mach_port_t _acceleratorPort;
	RgfxRegion *_region;         // BAR-region allocator; null until the handshake maps it
	RgfxReplyReader *_replyReader; // the lifecycle's replies, from the kext; null until the handshake
	std::unique_ptr<RgfxCompletionThread> _completions; // the queues' completions; null until then
	RgfxKextLink _link;          // the lifecycle's route to the kext
	std::shared_ptr<RgfxKnownPipelines> _knownPipelines; // null until the control ring is made
	std::unique_ptr<RgfxPipelineAwaits> _pipelineAwaits; // null where the kext takes no await
	// The order of its command buffers across its queues (RgfxCommitOrder.hpp), made with it.
	std::shared_ptr<RgfxCommitOrder> _commitOrder;
	// Its uploads into textures no call waits for (RgfxTextureUploads.hpp), made with it.
	std::shared_ptr<RgfxTextureUploads> _textureUploads;
	std::vector<std::unique_ptr<RgfxRingWriter>> _queueRings; // owned queue submit-ring writers
	std::mutex _queueRingsLock;  // queues are made and end on any thread
	io_connect_t _conn;          // our accelerator user client (BAR-2 region map + doorbell)
	std::unique_ptr<RgfxRingWriter> _controlRing; // the lifecycle, forwarded to the kext
	// The context's doorbell page in this process (RgfxDoorbellPage.hpp): null where the kext
	// mapped none, and the kext's doorbell call rings.
	volatile uint32_t *_doorbellPage;
	std::atomic<bool> _metalAssertions; // setMetalAssertionsEnabled:'s, read back
	std::atomic<bool> _maximizeCompilation; // setShouldMaximizeConcurrentCompilation:'s, read back
	RgfxStateCache *_stateCache; // samplers and depth/stencil states; nil until the handshake
	// The slabs Shared and Managed buffers lie in, and their source: the Shared pool's where the
	// device has one, else the region's; null until then.
	std::unique_ptr<RgfxRegionSlabSource> _slabSource;
	std::unique_ptr<RgfxPoolSlabSource> _poolSource;
	std::unique_ptr<RgfxSlabs> _slabs;
	// Shared events across processes: the sharer's link, and the queue whose completion ring
	// takes the values other processes give the device's shared events, made at the first port
	// asked or taken (rgfxListenQueue), under _listenLock.
	RgfxEventShareLink _shareLink;
	// Shared textures across processes: the kext's calls, which the device takes where the kext
	// offers them (rgfxTextureShare), and what they reach.
	RgfxTextureShareLink _textureShare;
	RgfxTextureShareKext _textureShareKext;
	std::mutex _listenLock;
	id<MTLCommandQueue> _listenQueue;
	// The bytes its resources take in this process (currentAllocatedSize), made with it.
	std::shared_ptr<RgfxAllocationCount> _allocationCount;
	// The reserve for the CPU's copies whose staging buffer is refused, made as it starts.
	std::unique_ptr<RgfxCopyReserve> _copyReserve;
}

RGFX_LOG_UNRECOGNIZED

- (instancetype)initWithAcceleratorPort:(mach_port_t)port
{
	self = [super initWithAcceleratorPort:port];
	if (self == nil) {
		// Apple's IOGPU base declined the accelerator: its own device calls (RgfxIOGPUReplies.hpp)
		// failed in this process, or its sandbox refused them.
		os_log_error(rgfxLog(),
		             "RGFX: the IOGPU base declined the accelerator; no Metal device in this "
		             "process");
		return nil;
	}
	_acceleratorPort = port;
	_allocationCount = std::make_shared<RgfxAllocationCount>();
	_conn = IO_OBJECT_NULL;
	_serializer = nullptr;
	_region = nullptr;
	_replyReader = nullptr;
	_doorbellPage = nullptr;

	// Wire transport handshake: open our own user client on the accelerator, take the kext's
	// features and selector map, read the caps blob the host wrote, open the process's context,
	// whose window is where its part of the device region (BAR 2) lies in this task, and build the
	// region allocator over the window and the device submission ring (RgfxSerializer) + device
	// completion ring (RgfxReplyReader); the resource / command-queue / command-buffer categories
	// route over our wire. A step that fails refuses the device, logged: the process has no Metal
	// device, the answer every Metal client handles, where a device that works by guesses fails
	// later and elsewhere (a texture's id the kext never granted, a call another kext numbers
	// otherwise).
	kern_return_t kr = IOServiceOpen(port, mach_task_self(), kRgfxAccelUserClientType, &_conn);
	if (kr != KERN_SUCCESS) {
		os_log_error(rgfxLog(),
		             "RGFX: IOServiceOpen(type=%u) failed kr=0x%x; no Metal device in this "
		             "process",
		             kRgfxAccelUserClientType, kr);
		_conn = IO_OBJECT_NULL;
		return nil;
	}

	// The device's feature word, the kext's own and the kext's selector map, first: a kext of
	// another map, or a sandbox that refuses the call, leaves no number of this bundle's sure to
	// mean its call there (RgfxUserClientABI.hpp).
	uint64_t features[3] = {};
	uint32_t featuresCount = 3;
	kr = IOConnectCallScalarMethod(_conn, kRgfxAccelMethodFeatures, nullptr, 0, features,
	                               &featuresCount);
	if (!_caps.takeFeatures(kr, featuresCount, features)) {
		os_log_error(rgfxLog(),
		             "RGFX: the features call (selector %u) answered kr=0x%x, %u words, selector "
		             "map %llu, where this bundle's map is %u: a kext of another selector map, or "
		             "a sandbox that refuses the call; no Metal device in this process",
		             (unsigned)kRgfxAccelMethodFeatures, kr, featuresCount,
		             (unsigned long long)features[2], (unsigned)kRgfxSelectorMap);
		IOServiceClose(_conn);
		_conn = IO_OBJECT_NULL;
		return nil;
	}

	// The caps blob the host wrote (read once at init), which the kext reads for us: its page
	// is no process's to map. The video caps follow it; where the host wrote them in another
	// version, the device has no video codec.
	struct {
		RgfxDeviceInfo info;
		RgfxVideoCaps video;
	} blob = {};
	static_assert(offsetof(decltype(blob), video) == sizeof(RgfxDeviceInfo), "no padding");
	size_t infoSize = sizeof(blob);
	kr = IOConnectCallStructMethod(_conn, kRgfxAccelMethodDeviceInfo, nullptr, 0, &blob,
	                               &infoSize);
	if (kr != KERN_SUCCESS || infoSize != sizeof(blob) || !_caps.load(blob.info)) {
		os_log_error(rgfxLog(),
		             "RGFX: the device info was not read (kr=0x%x, %zu of %zu bytes) or is of "
		             "version %u, where this bundle reads %u; no Metal device in this process",
		             kr, infoSize, sizeof(blob), (unsigned)blob.info.version,
		             (unsigned)RGFX_DEVICE_INFO_VERSION);
		IOServiceClose(_conn);
		_conn = IO_OBJECT_NULL;
		return nil;
	}
	if (blob.video.version == RGFX_VIDEO_CAPS_VERSION) {
		_videoCaps = blob.video;
		if (_videoCaps.codec_count > RGFX_VIDEO_CAPS_CODECS)
			_videoCaps.codec_count = RGFX_VIDEO_CAPS_CODECS;
	} else if (blob.video.version == 0) {
		// A host with no hardware video writes no caps: a macOS host, whose library has no
		// video arm, or a Linux host where neither NVDEC nor VA-API opens on the GPU.
		os_log(rgfxLog(),
		       "RGFX: the host has no hardware video; this process's device has no video codec");
	} else {
		os_log_error(rgfxLog(),
		             "RGFX: the host's video caps are of version %u, where this bundle reads %u; "
		             "this process's device has no video codec",
		             (unsigned)blob.video.version, (unsigned)RGFX_VIDEO_CAPS_VERSION);
	}
	// So a texture's upload is waited for by the command buffers after it, not by the call
	// (RgfxTextureUploads.hpp).
	_textureUploads = std::make_shared<RgfxTextureUploads>();
	// The host commits in the order the process's queues put their buffers on their rings, which
	// each queue takes part in (newCommandQueue; RgfxCommitOrder.hpp).
	_commitOrder = std::make_shared<RgfxCommitOrder>();

	// The process's context: its id and address ranges, its window, its blocks and its chunks
	// of texture resource ids, from the kext, so no two processes' rings, blocks or numbers
	// meet, and this one maps nothing of the region but its own. The span of its GPU addresses
	// comes sixth, and its doorbell page seventh (RgfxDoorbellPage.hpp).
	uint64_t ctx[7] = {};
	uint32_t ctxCount = 7;
	kr = IOConnectCallScalarMethod(_conn, kRgfxAccelMethodOpenContext, nullptr, 0, ctx, &ctxCount);
	if (kr == kIOReturnNoResources) {
		// The kext has no range of GPU addresses left for another process: no device here, the
		// answer every Metal client handles, where a device whose every create answers nil
		// stops the frameworks that make their first objects at its open.
		os_log_error(rgfxLog(),
		             "RGFX: OPEN_CONTEXT refused: the device holds as many processes as it "
		             "can; no Metal device in this one");
		IOServiceClose(_conn);
		_conn = IO_OBJECT_NULL;
		return nil;
	}
	if (kr != KERN_SUCCESS || ctxCount != 7 || ctx[3] == 0 ||
	    ctx[4] < RGFX_ALLOCATIONS_OFFSET || ctx[5] == 0) {
		os_log_error(rgfxLog(),
		             "RGFX: OPEN_CONTEXT failed kr=0x%x (window 0x%llx, %llu bytes); no Metal "
		             "device in this process",
		             kr, (unsigned long long)ctx[3], (unsigned long long)ctx[4]);
		IOServiceClose(_conn);
		_conn = IO_OBJECT_NULL;
		return nil;
	}
	const mach_vm_address_t addr = ctx[3];
	const mach_vm_size_t mapSize = ctx[4];
	_doorbellPage = rgfxDoorbellPageOf(ctx);
	volatile uint8_t *base = reinterpret_cast<volatile uint8_t *>(addr);
	_ids.setBases(ctx[1], ctx[2], ctx[5]);
	// The kext's calls go through the link (rgfxKextConn), after the destroys the control ring
	// holds once it is made.
	_link.conn = _conn;
	_link.kextFeatures = _caps.kextFeatures();
	void *connContext = &_link;
	_ids.setResourceIdSource(&rgfxKextResourceIds, connContext);
	// Private objects' addresses lie in blocks the host gives (RgfxObjectModel.hpp).
	_ids.setPrivateBlockSource(&rgfxKextPrivateTake, &rgfxKextPrivateGive, connContext);
	_region = new RgfxRegion(base, mapSize);
	_region->setBlockSource(&rgfxKextAlloc, &rgfxKextRelease, connContext);
	// The bytes the process only writes in write-combined parts of their blocks, where the kext
	// maps them so (RgfxRegion.hpp, WRITE-COMBINED PARTS).
	if ((_caps.kextFeatures() & kRgfxKextFeatureWriteCombined) != 0)
		_region->setWriteCombinedSource(&rgfxKextAllocWriteCombined);
	_region->setSurfaceSource(&rgfxKextSurfaceBlock, &rgfxKextSurfaceRelease, connContext);
	_region->setSurfacePagesSource(&rgfxKextSurfacePages, _caps.linearTextureAlignment(),
	                               connContext);
	_region->setSurfaceWriteSource(&rgfxKextSurfaceWrites, &rgfxKextSurfaceRetire, connContext);
	// A copy synced while a CPU held its surface locked for writing syncs again at the unlock,
	// where the kext reads IOSurface's unlock seed (RgfxIOSurface.h).
	const bool seeds = (_caps.kextFeatures() & kRgfxKextFeatureSurfaceSeeds) != 0;
	if (seeds)
		_region->setSurfaceSeedsSource(&rgfxKextSurfaceSeeds, connContext);
	rgfxIOSurfaceNoteSurfaceSeeds(seeds);
	// So does a cached surface's device cache filled while such a lock was held, where the host
	// fills one again when a command buffer's use asks it (RGFX_SURFACE_USE_REFILL).
	rgfxIOSurfaceSetRefill(seeds && (_caps.features() & RGFX_FEATURE_SURFACE_REFILL) != 0);
	// Where the device caches every surface the kext gives in place, a view that is a copy is a
	// fallback, logged by its reason.
	rgfxIOSurfaceSetCacheEvery((_caps.features() & RGFX_FEATURE_SURFACE_CACHE_EVERY) != 0);
	// A refusal of a block in place is counted by its reason, which the kext's answer and this
	// tell apart (RgfxSurfaceCopyReason).
	rgfxIOSurfaceSetPagesTaken((_caps.features() & RGFX_FEATURE_SURFACE_PAGES) != 0);
	// No-copy buffers over the process's own pages, where the host took the feature that maps
	// them.
	if ((_caps.features() & RGFX_FEATURE_PAGES_BUFFERS) != 0) {
#if defined(__arm64__)
		// Whole 16 KiB pages where the kext took PAGES_16K, as it rounds the blocks' ranges then.
		_region->setPagesPage((_caps.features() & RGFX_FEATURE_PAGES_16K) != 0 ? 0x4000 : 0x1000);
#endif
		_region->setPagesBlockSource(&rgfxKextPagesBlock, connContext);
		// Read-only memory that cannot change, which the host reads once, where it took the
		// feature (RgfxFilePages.hpp); it offers it with READ_ONLY_PAGES.
		_region->setUnchangingPages(
		    (_caps.features() & (RGFX_FEATURE_UNCHANGING_PAGES | RGFX_FEATURE_READ_ONLY_PAGES)) ==
		        (RGFX_FEATURE_UNCHANGING_PAGES | RGFX_FEATURE_READ_ONLY_PAGES));
		// Anonymous memory the app's mapping alone holds among it: the kext checks no writable
		// block of its own covers it.
		_region->setSoleHolderPages(_region->unchangingPages());
		// Slabs of the kext's chunks first.
		_region->setChunkedPagesSource(&rgfxKextPagesChunked, connContext);
	}

	// The object lifecycle goes to the kext, which posts it on the control ring and hands back
	// the replies (a pipeline's reflection).
	_replyReader = new RgfxReplyReader();
	_link.reader = _replyReader;
	_controlRing = std::make_unique<RgfxRingWriter>(&rgfxKextSubmit, &_link, kRgfxRingMessageMax);
	if ((_caps.kextFeatures() & kRgfxKextFeatureMessageInBlock) != 0)
		_link.messageBlocks = _region;
	// The process's destroys, and its creates and writes no one waits for that name no block, go
	// together in one call (RgfxRingWriter::postLater).
	_controlRing->setBatch(&rgfxKextSubmitBatch, kRgfxSubmitBatchBytes);
	_link.control = _controlRing.get();
	// A commit behind held messages hands its buffer's publish to them, which the kext makes after
	// them (RgfxQueuePublish.hpp): one call, not the held and then the doorbell.
	_controlRing->setBatchPublish(&rgfxKextSubmitBatchPublish);
	// A pipeline create equal to one the device accepted is posted without waiting: the kext keeps
	// its answer for later (RgfxKnownPipelines.hpp).
	_controlRing->setDeferred(&rgfxKextSubmitDeferred, &rgfxKextAwaitAnswer, &_link);
	_knownPipelines = std::make_shared<RgfxKnownPipelines>();
	// An equal create of another process is posted without waiting too, by its pipeline key, where
	// the host gives the answers (RgfxSharedPipelines.hpp).
	_controlRing->setShared(&rgfxKextSubmitShared);
	// An asynchronous create's handler is called once the device has compiled its pipeline, where
	// the kext takes the ask and the host answers it (RgfxPipelineAwaits.hpp).
	if ((_caps.kextFeatures() & kRgfxKextFeaturePipelineAwait) != 0) {
		_pipelineAwaits = std::make_unique<RgfxPipelineAwaits>(RgfxAwaitRoute{
		    &rgfxKextPostAwait, &rgfxKextWaitAnyAnswer, &rgfxKextTakeAwaited, &_link});
		_link.awaits = _pipelineAwaits.get();
	}
	// A texture over a pages buffer waits for the device's make, where the kext took the device's
	// hold (kRgfxKextFeatureAnsweredCreates): a make over pages may copy their bytes out and
	// back, and a write of the creating thread's after the create is the program's.
	if ((_caps.kextFeatures() & kRgfxKextFeatureAnsweredCreates) != 0)
		_controlRing->setAnswered(&rgfxKextSubmitAnswered);
	_serializer = new RgfxSerializer(*_controlRing, _ids);
	_link.serializer = _serializer;
	_serializer->setQueueOpener(&rgfxKextQueueOpener, connContext);
	_serializer->setQueueCloser(&rgfxKextQueueCloser, connContext);
	_serializer->setAsker(&rgfxKextAsk, connContext);
	_serializer->setCarriesPrivateRenderState((_caps.features() & RGFX_FEATURE_PRIVATE_RENDER_STATE) !=
	                                          0);
	// Textures over buffers name their creator, and every tiled one's changes are told, where the
	// kext took TEXTURE_CREATOR (RgfxSerializer::carriesTextureCreator).
	_serializer->setCarriesTextureCreator((_caps.kextFeatures() & kRgfxKextFeatureTextureCreator) !=
	                                      0);
	// Which Managed textures are two copies is the host's pick, asked of it where a CPU read needs
	// it, where the kext took MANAGED_PLACE (RgfxSerializer::managedTexturePlace).
	_serializer->setAsksManagedPlace((_caps.kextFeatures() & kRgfxKextFeatureManagedPlace) != 0);
	_serializer->setCarriesRateMaps((_caps.features() & RGFX_FEATURE_RATE_MAPS) != 0);
	_serializer->setSharesPipelines(_controlRing->shares());
	_serializer->setManagedAtCopy((_caps.features() & RGFX_FEATURE_MANAGED_AT_COPY) != 0);
	// Buffers over pages blocks at the host's address, asked where it is read, where the host
	// answers a block before its view has one (RgfxBuffer's bufferOverPagesOf).
	_serializer->setPagesLater((_caps.features() & RGFX_FEATURE_IMPORT_ADDRESSES_LATER) != 0);
	// Shared events cross processes by their tokens, which the kext names their events by.
	_shareLink.kext = &_link;
	_shareLink.context = ctx[0];
	_shareLink.device = self;
	_serializer->setEventSharer(&rgfxKextShareEvent, &rgfxKextTakeEvent, &_shareLink);
	// Shared textures cross processes by their tokens through the kext, where it offers the
	// calls (rgfxOfferedTextureShare).
	_textureShareKext.kext = &_link;
	_textureShareKext.context = ctx[0];
	_textureShare.exportTexture = &rgfxKextExportTexture;
	_textureShare.importTexture = &rgfxKextImportTexture;
	_textureShare.context = &_textureShareKext;
	_stateCache = [[RgfxStateCache alloc] initWithDevice:self serializer:_serializer];
	_slabSource = std::make_unique<RgfxRegionSlabSource>(*_region, *_serializer);
	_slabSource->setZeroedBlocks((_caps.kextFeatures() & kRgfxKextFeatureZeroedBlocks) != 0);
	// Every slab is a block of the Shared pool, where the device has one and the kext maps its
	// blocks: the pool is the slabs' one source, with no region behind it, so a buffer the pool
	// has no block for is nil (RgfxSlabs.hpp, THE SOURCE); else every slab is the region's.
	if ((_caps.kextFeatures() & kRgfxKextFeaturePool) != 0 &&
	    (_caps.features() & RGFX_FEATURE_POOL) != 0) {
		// Its blocks' heaps lie at the GPU addresses the host gives them.
		RgfxPoolMemory memory;
		memory.context = connContext;
		memory.take = &rgfxKextPoolTake;
		memory.give = &rgfxKextPoolGive;
		if ((_caps.kextFeatures() & kRgfxKextFeaturePoolWriteCombined) != 0)
			memory.takeWriteCombined = &rgfxKextPoolTakeWriteCombined;
		// Its cache of slabs is sized by the guest's RAM.
		_poolSource = std::make_unique<RgfxPoolSlabSource>(
		    *_region, *_serializer, memory, [NSProcessInfo processInfo].physicalMemory);
		_slabs = std::make_unique<RgfxSlabs>(*_poolSource);
	} else {
		_slabs = std::make_unique<RgfxSlabs>(*_slabSource);
	}
	_slabs->setChurnLog(&rgfxLogSlabChurn, _poolSource.get());
	if (!_slabs->start())
		os_log_error(rgfxLog(),
		             "RGFX: no slab thread; creates zero and frees let slabs go themselves");
	// A block the kext has no room for is asked again once the slabs the process keeps went.
	_region->setReclaim(&rgfxRegionReclaim, _slabs.get());
	// The queues' completions, taken as the kext wakes the thread for them.
	_completions = std::make_unique<RgfxCompletionThread>(&rgfxKextWaitCompletions, connContext,
	                                                      &rgfxKextWaitCompletionsAsWaiter);
	if (!_completions->start()) {
		os_log_error(rgfxLog(), "RGFX: no completion thread; waiters take the rings");
		RgfxResourceWaitsStop();
		_completions.reset();
	}
	// The reserve for the CPU's copies whose staging buffer the Shared pool refuses, made now,
	// where it takes nothing from a full pool, and asked of the host (RgfxCopyReserve).
	_copyReserve = std::make_unique<RgfxCopyReserve>(_region, _serializer, self, _slabs.get(),
	                                                 _poolSource.get());
	return self;
}

// RgfxCopyReserving: the copy runs holding the reserve (RgfxCopyReserve::use), which ends the
// process where the reserve was refused at the start and again now.
- (void)rgfxUseCopyReserveFor:(uint64_t)staging
                         body:(NS_NOESCAPE void (^)(id<MTLBuffer> buffer, uint8_t *bytes,
                                                     uint64_t size))body
{
	// Made by every start that answers a device (each other start answers nil).
	_copyReserve->use(staging, [&](id<MTLBuffer> buffer, uint8_t *bytes, uint64_t size) {
		body(buffer, bytes, size);
	});
}

// The queue whose completion ring takes the values other processes give this process's shared
// events (SHARED_EVENT_NAME's listen queue): a queue of the device's own, which no command buffer
// uses, made at the first ask and kept. Its id; 0 where none could be made.
- (uint64_t)rgfxListenQueue
{
	std::lock_guard<std::mutex> hold(_listenLock);
	if (_listenQueue == nil)
		_listenQueue = [self newCommandQueue];
	return _listenQueue != nil ? [(RgfxResource *)_listenQueue rgfxObjId] : 0;
}

// --- accessors the category slices route through -----------------------------

RGFX_ANSWERS(RgfxSerializer *, serializer, _serializer)

- (const RgfxTextureShareLink *)rgfxTextureShare
{
	return _textureShare.exportTexture != nullptr
	           ? rgfxOfferedTextureShare(_caps.kextFeatures(), &_textureShare)
	           : nullptr;
}

// YES where the device makes shared textures and their handles (rgfxTextureShare), as Metal's
// devices answer (measured: tools/oracle/oracle_shtex.m, the M3 Max and the AMD 5300M and Intel
// 630); NO where the kext or the host carries none.
RGFX_ANSWERS(BOOL, supportsSharedTextureHandles, [self rgfxTextureShare] != nullptr)
RGFX_ANSWERS(std::shared_ptr<RgfxKnownPipelines>, knownPipelines, _knownPipelines)
RGFX_ANSWERS(RgfxPipelineAwaits *, rgfxPipelineAwaits, _pipelineAwaits.get())
RGFX_ANSWERS(RgfxIdSpace *, ids, &_ids)
RGFX_ANSWERS(std::shared_ptr<RgfxCommitOrder>, commitOrder, _commitOrder)
RGFX_ANSWERS(std::shared_ptr<RgfxTextureUploads>, textureUploads, _textureUploads)
RGFX_ANSWERS(RgfxStateCache *, stateCache, _stateCache)
RGFX_ANSWERS(const RgfxVideoCaps *, videoCaps, &_videoCaps)
RGFX_ANSWERS(const RgfxCaps *, caps, &_caps)
RGFX_ANSWERS(RgfxRegion *, region, _region)
RGFX_ANSWERS(RgfxSlabs *, slabs, _slabs.get())
RGFX_ANSWERS(RgfxPoolSlabSource *, rgfxPool, _poolSource.get())

// A texture over a legacy IOAccel surface: none, as the accelerator makes no such surface.
- (id<MTLTexture>)newTextureWithSurface:(NSUInteger)surfaceId buffer:(NSUInteger)buffer
{
	return nil;
}

RGFX_ANSWERS(RgfxReplyReader *, replyReader, _replyReader)
RGFX_ANSWERS(RgfxCompletionThread *, completionThread, _completions.get())

- (RgfxRingWriter *)addQueueSubmitRingAtOffset:(uint64_t)regionOffset dataSize:(uint32_t)dataSize
{
	if (_region == nullptr) {
		return nullptr;
	}
	// The host keys a per-queue ring's doorbell by its submission ring's region offset
	// (device.rs `ring_doorbell` -> `by_ring`, keyed on `submit_offset`), the control
	// ring's id being its offset 0. So the doorbell id is the region offset itself, not a
	// serial counter, or the host finds no ring for the wake and the queue never runs.
	uint32_t ringId = static_cast<uint32_t>(regionOffset);
	auto writer = std::make_unique<RgfxRingWriter>(_region->base() + regionOffset, dataSize, ringId,
	                                               &rgfxDeviceDoorbell, (__bridge void *)self);
	RgfxRingWriter *raw = writer.get();
	std::lock_guard<std::mutex> hold(_queueRingsLock);
	_queueRings.push_back(std::move(writer));
	return raw;
}

- (void)dropQueueSubmitRing:(RgfxRingWriter *)ring
{
	std::unique_ptr<RgfxRingWriter> dropped;
	{
		std::lock_guard<std::mutex> hold(_queueRingsLock);
		auto it = std::find_if(_queueRings.begin(), _queueRings.end(),
		                       [ring](const std::unique_ptr<RgfxRingWriter> &w) { return w.get() == ring; });
		if (it == _queueRings.end())
			return;
		dropped = std::move(*it);
		_queueRings.erase(it);
	}
}

- (void)rgfxRingDoorbell:(uint32_t)ringId
{
	if (_conn == IO_OBJECT_NULL)
		return;
	// After the destroys the control ring holds, as every call of the process's into the kext.
	const io_connect_t conn = rgfxKextConn(&_link);
	// At the context's doorbell page, where the kext mapped one: a store the host takes, waking
	// its consumer of the ring, with no call into the kext (RgfxDoorbellPage.hpp).
	if (_doorbellPage != nullptr) {
		rgfxDoorbellPageRing(_doorbellPage, ringId);
		return;
	}
	// Else through our accelerator user client: the kext writes `ringId` to RGFX_REG_DOORBELL in
	// BAR 0.
	uint64_t scalar = ringId;
	IOConnectCallScalarMethod(conn, kRgfxAccelMethodDoorbell, &scalar, 1, nullptr, nullptr);
}

// --- identity ----------------------------------------------------------------

// The host's name of its GPU, as the device info carries it, or "reims-graphics" where it
// carries none: the name an arm64 guest's device answers, and the one the arm64e kext states as
// the GPU's `model`, which System Information shows (the kext's RgfxDeviceName.hpp).
static NSString *rgfxHostNameOf(const RgfxCaps &caps)
{
	if (caps.valid() && caps.name()[0] != '\0') {
		return [NSString stringWithUTF8String:caps.name()];
	}
	return @"reims-graphics";
}

// The device's name for the code at `caller`, its return address, on Darwin release `darwinMajor`
// (`name`, below).
NSString *rgfxDeviceNameFor(const RgfxCaps &caps, const void *caller, int darwinMajor)
{
	if (rgfxMpsNameOnRelease(darwinMajor) && rgfxCalledByMps(caller))
		return [NSString stringWithUTF8String:rgfxMpsNameOf(caps.name()).c_str()];
#if defined(__x86_64__)
	return [NSString stringWithUTF8String:rgfxMetalNameOf(caps.name()).c_str()];
#else
	return rgfxHostNameOf(caps);
#endif
}

// On an x86-64 guest the x86-64 name, the kext's `model` there (rgfxMetalNameOf): "AMD - " and the
// host's name without "Intel" and "NVIDIA", on every type of GPU: "AMD - GeForce RTX 3090",
// "AMD - Iris(R) Xe Graphics (RPL-P)", and no prefix on a name that begins with the word AMD:
// "AMD Radeon 780M Graphics (RADV PHOENIX)". On an arm64 guest the host's name.
//
// An odd behaviour, on either guest: code of Metal Performance Shaders gets another name, from
// macOS 15 on (rgfxMpsNameOnRelease), the host's without "AMD", "Intel" and "NVIDIA" ("Radeon 780M
// Graphics (RADV PHOENIX)"), as MPS takes the width of the GPU's SIMD groups from those words, and
// ours are 32 wide on every host. Under "AMD" its matrix products came out as half their sums
// (RgfxMpsCaller.hpp). Held by checkMpsName (tests/inherited_tests.mm).
RGFX_ANSWERS(NSString *, name,
             rgfxDeviceNameFor(_caps, __builtin_return_address(0), rgfx::video::darwinRelease()))

#if defined(__arm64__)
static bool rgfxIsSkyLightImage(const char *path)
{
	static const char kFramework[] = "/System/Library/PrivateFrameworks/SkyLight.framework/";
	return path != nullptr && strncmp(path, kFramework, sizeof(kFramework) - 1) == 0;
}

// Whether the code at `caller`, its return address, is told the device draws into the two-plane
// Y'CbCr formats (`supportsYCBCRFormats12`, below).
bool rgfxRecordsInYCbCrFor(const void *caller)
{
	return rgfxCalledByImage<rgfxIsSkyLightImage>(caller);
}
#endif

// The device's class name for the code at `caller`, its return address, where it is `own`
// (`className`, below).
NSString *rgfxDeviceClassNameFor(const RgfxCaps &caps, const void *caller, NSString *own)
{
	if (caps.valid() && caps.flag(kRgfxFlagSupportsGLRasterModes) && rgfxCalledByGLRenderer(caller))
		return [NSString stringWithUTF8String:kRgfxGLClassName];
	return own;
}

// Foundation's, the class's own name, for every caller but one.
//
// An odd behaviour: the system's OpenGL renderer gets the class name it takes AMD's settings by,
// where the host draws under GL's provoking vertex and point fill mode (RgfxGLCaller.hpp), as it
// else rewrites the indices of every draw of triangles with a dispatch. Held by checkGLClassName
// (tests/inherited_tests.mm).
RGFX_ANSWERS(NSString *, className,
             rgfxDeviceClassNameFor(_caps, __builtin_return_address(0), [super className]))

// The MTLDeviceSPI family name, from the host's name (rgfxFamilyNameOf), on either guest:
// "GeForce RTX" for "NVIDIA GeForce RTX 5080 Laptop GPU". Metal's devices answer the name without
// the vendor and the model number, each its own, so the answer is the lane's choice inside what
// they give (dgpu-oracle.md class 2); the IOGPU base answered "", which no Mac does.
- (NSString *)familyName
{
	const std::string name = rgfxFamilyNameOf(rgfxHostNameOf(_caps).UTF8String);
	return [NSString stringWithUTF8String:name.c_str()];
}

// The MTLDeviceSPI vendor name, the vendor of the name the device answers (rgfxVendorNameOf): on
// an x86-64 guest "AMD" on every host, as its name says (rgfxMetalVendorNameOf); on an arm64 guest
// the host GPU's vendor, "NVIDIA" for "NVIDIA GeForce RTX 5080 Laptop GPU". The IOGPU base
// answered "Apple", on which the system's GL renderer ends every process that makes a GL context.
- (NSString *)vendorName
{
#if defined(__x86_64__)
	const std::string name = rgfxMetalVendorNameOf(_caps.name());
#else
	const std::string name = rgfxVendorNameOf(rgfxHostNameOf(_caps).UTF8String);
#endif
	return [NSString stringWithUTF8String:name.c_str()];
}

- (uint64_t)registryID
{
	// The guest's own accelerator's registry entry ID: WindowServer finds the Metal device
	// that drives a display by matching this against the accelerator the display's
	// framebuffer names, so the host GPU's ID would match no display. The host's ID is
	// the answer only where the accelerator has none.
	uint64_t entryId = 0;
	if (_acceleratorPort != MACH_PORT_NULL &&
	    IORegistryEntryGetRegistryEntryID(_acceleratorPort, &entryId) == KERN_SUCCESS && entryId != 0)
		return entryId;
	return _caps.valid() ? _caps.registryId() : 0;
}

- (MTLSize)maxThreadsPerThreadgroup
{
	if (_caps.valid()) {
		return MTLSizeMake(_caps.maxThreadsPerThreadgroup(0), _caps.maxThreadsPerThreadgroup(1),
		                   _caps.maxThreadsPerThreadgroup(2));
	}
	return MTLSizeMake(1024, 1024, 1024);
}

// Every identity and capability getter below answers the caps blob's value, which the host
// writes from its platform's answers (and the lane's, where its device can do less); 0 or NO
// where the blob is invalid or the host has no answer.

- (MTLArchitecture *)architecture
{
	if (_caps.valid() && _caps.architectureName()[0] != '\0') {
		NSString *name = [NSString stringWithUTF8String:_caps.architectureName()];
		return [[RgfxArchitecture alloc] initWithArchitectureName:name];
	}
	// No answer from the host: the base's own, where it has one, else an empty name.
	Class base = class_getSuperclass([RgfxMetalDevice class]);
	if (class_getInstanceMethod(base, @selector(architecture)) != nullptr) {
		struct objc_super sup = {self, base};
		return ((MTLArchitecture * (*)(struct objc_super *, SEL)) objc_msgSendSuper)(
		    &sup, @selector(architecture));
	}
	return [[RgfxArchitecture alloc] initWithArchitectureName:@""];
}

// The device's GPU compiler target, MTLDeviceSPI's `targetDeviceArchitecture`: an object of
// Metal's own class, MTLTargetDeviceArchitecture, as every Mac's device answers (measured:
// tools/oracle/oracle_archtype.m on the AMD 5300M, the Intel 630 and the M3 Max,
// docs/graphics-kext/dgpu-oracle.md Q42). nil, which the IOGPU base answered, is outside that:
// Metal's loader ends the process at it (+[MTLLoader sliceIDForDevice:legacyDriverVersion:
// airntDriverVersion:], macOS 27), and MTLAssetUpgraderD, which asks Metal's
// archive reader about every .metallib of an app it is told of for every device, ended with
// SIGABRT at each app installed in the guest. Each Mac's answer names its own compiler's
// target, so the device's names its own:
// - cpuType 0x01005247: CPU_ARCH_ABI64 with the device's PCI device id, 0x5247. No Metal slice
//   carries it (Apple's GPUs are 0x01000013, AMD's 0x01000014, Intel's 0x01000015, AIR
//   0x01000017), so no archive or dynamic library holds a slice Metal reads as this device's:
//   the device makes its pipelines from AIR on the host, and its archives are of its own format
//   (RgfxBinaryArchiveFile.hpp).
// - subType 0: the device has one target, whatever the host's GPU.
// - version 1.0.0, versionCombined 0x10000, and driverVersion 0x10000, the same value, as the M3
//   Max (0x30000) and the Intel 630 (0x1a0701) answer theirs.
// Where the guest's Metal has no such class, nil.
- (id)targetDeviceArchitecture
{
	static id answer = rgfxTargetDeviceArchitecture();
	return answer;
}

RGFX_ANSWERS(BOOL, hasUnifiedMemory,
             _caps.valid() && _caps.identityFlag(kRgfxIdentityHasUnifiedMemory))
RGFX_ANSWERS(BOOL, isLowPower, _caps.valid() && _caps.identityFlag(kRgfxIdentityIsLowPower))
RGFX_ANSWERS(BOOL, isHeadless, _caps.valid() && _caps.identityFlag(kRgfxIdentityIsHeadless))
RGFX_ANSWERS(BOOL, isRemovable, _caps.valid() && _caps.identityFlag(kRgfxIdentityIsRemovable))
RGFX_ANSWERS(MTLDeviceLocation, location,
             static_cast<MTLDeviceLocation>(_caps.size(kRgfxSizeLocation)))
RGFX_ANSWERS(NSUInteger, locationNumber, _caps.size(kRgfxSizeLocationNumber))
RGFX_ANSWERS(uint64_t, maxTransferRate, _caps.size(kRgfxSizeMaxTransferRate))
RGFX_ANSWERS(uint64_t, peerGroupID, _caps.size(kRgfxSizePeerGroupId))
RGFX_ANSWERS(uint32_t, peerIndex, static_cast<uint32_t>(_caps.size(kRgfxSizePeerIndex)))
RGFX_ANSWERS(uint32_t, peerCount, static_cast<uint32_t>(_caps.size(kRgfxSizePeerCount)))

// The bytes the device's resources take in this process: each one it makes counts its
// allocatedSize while it lives, a heap its size (RgfxAllocationCount.hpp, RgfxCounted).
RGFX_ANSWERS(NSUInteger, currentAllocatedSize,
             _allocationCount ? static_cast<NSUInteger>(_allocationCount->bytes()) : 0)
RGFX_ANSWERS(std::shared_ptr<RgfxAllocationCount>, rgfxAllocationCount, _allocationCount)
RGFX_ANSWERS(uint64_t, recommendedMaxWorkingSetSize,
             _caps.size(kRgfxSizeRecommendedMaxWorkingSetSize))

// The guest's own logical processor count, at either state of
// shouldMaximizeConcurrentCompilation (rgfxConcurrentCompilationTaskCount, RgfxCaps.hpp, which
// says why), never the host's.
RGFX_ANSWERS(NSUInteger, maximumConcurrentCompilationTaskCount,
             static_cast<NSUInteger>(rgfxConcurrentCompilationTaskCount()))

// NO in each new device, then what setShouldMaximizeConcurrentCompilation: set; the count above
// does not follow it.
RGFX_ANSWERS(BOOL, shouldMaximizeConcurrentCompilation,
             _maximizeCompilation.load(std::memory_order_relaxed))

// Kept per device, and passed on to _MTLDevice's setter where the base has it (MTLDevice's from
// macOS 13.3; RgfxMetalPrivate.h), which took every call before the device kept its own: whatever
// the base does with it, which is not measured, it still does. The device's source libraries
// compile through the base, in Metal's compiler service (RgfxCompileOverMetal).
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)maximize
{
	_maximizeCompilation.store(maximize, std::memory_order_relaxed);
	if ([IOGPUMetalDevice instancesRespondToSelector:_cmd])
		[super setShouldMaximizeConcurrentCompilation:maximize];
}

// --- limits (RgfxCaps) -------------------------------------------------------

// The longest buffer the host makes, for every caller but the system's OpenGL renderer, which gets the
// length OpenCL's largest allocation follows (rgfxGLBufferLength, RgfxGLCaller.hpp): every create past
// the host's still answers nil, by the bundle's own calls here. Held by checkGLBufferLength
// (tests/inherited_tests.mm).
uint64_t rgfxMaxBufferLengthFor(const RgfxCaps &caps, const void *caller)
{
	const uint64_t length = caps.size(kRgfxSizeMaxBufferLength);
	if (!rgfxCalledByGLRenderer(caller))
		return length;
	return rgfxGLBufferLength(length, caps.size(kRgfxSizeRecommendedMaxWorkingSetSize));
}

RGFX_ANSWERS(NSUInteger, maxBufferLength,
             static_cast<NSUInteger>(rgfxMaxBufferLengthFor(_caps, __builtin_return_address(0))))
RGFX_ANSWERS(NSUInteger, maxThreadgroupMemoryLength,
             _caps.valid() ? _caps.limit(kRgfxLimitMaxThreadgroupMemoryLength) : 32768)

// The SPI's threadgroup memory, from the device info, where Metal's base answered its feature
// profile's 65536 whatever the host takes: for an x86-64 guest the device's
// maxThreadgroupMemoryLength, as the AMD 5300M and the Intel 630 answer the two alike (65536
// each, macOS 26.7.1, oracle_caps); for an arm64 guest the M3 Max's 65536 against its 32768 (the
// host's device_info.rs, lane_limits).
RGFX_ANSWERS(NSUInteger, maxComputeThreadgroupMemory,
             _caps.valid() ? _caps.limit(kRgfxLimitMaxComputeThreadgroupMemory) : 32768)
RGFX_ANSWERS(NSUInteger, maxArgumentBufferSamplerCount,
             _caps.size(kRgfxSizeMaxArgumentBufferSamplerCount))
RGFX_ANSWERS(MTLArgumentBuffersTier, argumentBuffersSupport,
             static_cast<MTLArgumentBuffersTier>(_caps.size(kRgfxSizeArgumentBuffersSupport)))
RGFX_ANSWERS(MTLReadWriteTextureTier, readWriteTextureSupport,
             static_cast<MTLReadWriteTextureTier>(_caps.size(kRgfxSizeReadWriteTextureSupport)))
RGFX_ANSWERS(NSUInteger, sparseTileSizeInBytes, _caps.size(kRgfxSizeSparseTileSizeInBytes))

- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format
{
	return _caps.textureBufferAlignment(static_cast<uint64_t>(format));
}

// The format's own linear alignment, the host GPU's (RgfxCaps::minimumLinearTextureAlignment),
// for the formats the x86-64 Macs answer (both answer 256 for each), or in an arm64 guest those
// the M3 Max answers (16 for each); Metal ends the process at every other
// (rgfxEndAtUnalignableLinearFormat). The bundle's own callers ask
// rgfxLinearTextureAlignmentForPixelFormat:, which ends nothing, as Metal's own texture creators
// over a buffer do not end it there.
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
	rgfxEndAtUnalignableLinearFormat(format, self);
	return [self rgfxLinearTextureAlignmentForPixelFormat:format];
}

- (NSUInteger)rgfxLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
	return _caps.minimumLinearTextureAlignment(static_cast<uint64_t>(format));
}

RGFX_ANSWERS(NSUInteger, linearTextureAlignmentBytes,
             _caps.limit(kRgfxLimitLinearTextureAlignmentBytes))
RGFX_ANSWERS(NSUInteger, deviceLinearTextureAlignmentBytes,
             _caps.limit(kRgfxLimitDeviceLinearTextureAlignmentBytes))

// Metal's 16 for both, never the host's answer (kRgfxIOSurfaceTextureAlignmentBytes says why):
// CoreAnimation makes no texture of a surface whose rows are not at a multiple of it, and other
// code's surfaces carry rows at IOSurface's own alignment, 64 bytes. CoreAnimation also rounds the
// rows of its own backing stores' IOSurfaces to iosurfaceTextureAlignmentBytes, to no less than 64
// bytes, so on a GPU that takes a linear image in place only at rows a multiple of 256 (RADV) many
// of them are the runtime's shadows: measured in a macOS 11.7.11 guest on a Radeon 780M, 1399
// textures over a cold boot and a 15 s Safari scroll, and 11 answering 512.
RGFX_ANSWERS(NSUInteger, iosurfaceTextureAlignmentBytes, kRgfxIOSurfaceTextureAlignmentBytes)
RGFX_ANSWERS(NSUInteger, iosurfaceReadOnlyTextureAlignmentBytes,
             kRgfxIOSurfaceTextureAlignmentBytes)

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize
{
	// The host answers one tile for every texture type, as Metal does.
	uint64_t tile[3];
	_caps.sparseTile(static_cast<uint64_t>(pixelFormat), sampleCount,
	                 static_cast<int64_t>(sparsePageSize), tile);
	return MTLSizeMake(tile[0], tile[1], tile[2]);
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
{
	// Pages of 16 KiB, as Metal's query without a page size.
	return [self sparseTileSizeWithTextureType:textureType
	                               pixelFormat:pixelFormat
	                               sampleCount:sampleCount
	                            sparsePageSize:MTLSparsePageSize16];
}

// --- feature flags (RgfxCaps) ------------------------------------------------

RGFX_ANSWERS(BOOL, areProgrammableSamplePositionsSupported,
             _caps.valid() && _caps.flag(kRgfxFlagSupportsProgrammableSamplePositions))
RGFX_ANSWERS(BOOL, areRasterOrderGroupsSupported,
             _caps.valid() && _caps.flag(kRgfxFlagAreRasterOrderGroupsSupported))
RGFX_ANSWERS(BOOL, isDepth24Stencil8PixelFormatSupported,
             _caps.valid() && _caps.flag(kRgfxFlagIsDepth24Stencil8PixelFormatSupported))
RGFX_ANSWERS(BOOL, isFramebufferReadSupported,
             _caps.valid() && _caps.flag(kRgfxFlagIsFramebufferReadSupported))

// Programmable blending, a fragment function reading its own colour attachments, is answered as
// framebuffer reads are: Metal's devices give both the same answer, YES on the M3 Max and the
// Intel UHD 630 and NO on the AMD Radeon Pro 5300M (measured with respondsToSelector: and the
// method). So it follows the host's isFramebufferReadSupported flag, which the host gives an
// arm64 guest from its GPU and an x86-64 guest as NO.
RGFX_ANSWERS(BOOL, supportsProgrammableBlending, [self isFramebufferReadSupported])
RGFX_ANSWERS(BOOL, supportsTileShaders, _caps.valid() && _caps.flag(kRgfxFlagSupportsTileShaders))
RGFX_ANSWERS(BOOL, supportsNonSquareTileShaders,
             _caps.valid() && _caps.flag(kRgfxFlagSupportsNonSquareTileShaders))
RGFX_ANSWERS(BOOL, supportsImageBlocks, _caps.valid() && _caps.flag(kRgfxFlagSupportsImageBlocks))
RGFX_ANSWERS(BOOL, supports32BitFloatFiltering,
             _caps.identityFlag(kRgfxIdentitySupports32BitFloatFiltering))
RGFX_ANSWERS(BOOL, supports32BitMSAA, _caps.identityFlag(kRgfxIdentitySupports32BitMSAA))
RGFX_ANSWERS(BOOL, supportsQueryTextureLOD,
             _caps.identityFlag(kRgfxIdentitySupportsQueryTextureLOD))
RGFX_ANSWERS(BOOL, supportsBCTextureCompression,
             _caps.identityFlag(kRgfxIdentitySupportsBCTextureCompression))
RGFX_ANSWERS(BOOL, supportsPullModelInterpolation,
             _caps.identityFlag(kRgfxIdentitySupportsPullModelInterpolation))
RGFX_ANSWERS(BOOL, areBarycentricCoordsSupported,
             _caps.identityFlag(kRgfxIdentityAreBarycentricCoordsSupported))
RGFX_ANSWERS(BOOL, supportsShaderBarycentricCoordinates,
             _caps.identityFlag(kRgfxIdentitySupportsShaderBarycentricCoordinates))
RGFX_ANSWERS(BOOL, supportsDynamicLibraries,
             _caps.identityFlag(kRgfxIdentitySupportsDynamicLibraries))
RGFX_ANSWERS(BOOL, supportsRenderDynamicLibraries,
             _caps.identityFlag(kRgfxIdentitySupportsRenderDynamicLibraries))
RGFX_ANSWERS(BOOL, supportsRaytracing, _caps.identityFlag(kRgfxIdentitySupportsRaytracing))

// The host's answer: it makes a compute pipeline's handles and tables.
RGFX_ANSWERS(BOOL, supportsFunctionPointers,
             _caps.identityFlag(kRgfxIdentitySupportsFunctionPointers))

// NO: the bundle carries no render stage's handles or tables (a render pipeline's are
// RGFX_UNSUPPORTED), as the AMD Radeon Pro 5300M answers (measured: macOS 26.7.1, oracle_fnptr).
RGFX_ANSWERS(BOOL, supportsFunctionPointersFromRender, NO)

// The device's private compile of a visible function (`v40@0:8@16@24^@32`,
// `v48@0:8@16@24@32^@40`, `v40@0:8@16@24@?32`), as the AMD 5300M and the Intel 630 answer it
// (measured: macOS 26.7.1, tools/oracle/oracle_binfn.m; RgfxBinaryArchive's
// rgfxCompileVisibleFunction:descriptor:archive:): no error, whatever the function and the
// descriptor; the archive form keeps the function in the archive; the handler form calls its
// handler, of one argument, with nil on the caller's thread before it returns. Metal's library
// sends it for MTLFunctionOptionCompileToBinary, and Metal's own link of Core Image's kernels on
// macOS 12 and 13. Where the host makes no function pointers (supportsFunctionPointers NO), each
// answers the unsupported error as before.
- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
                         error:(NSError **)error
{
	if (![self supportsFunctionPointers]) {
		RGFX_UNSUPPORTED_ERROR(error, "function pointers, where the host makes none");
		return;
	}
	[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:nil];
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
      destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                         error:(NSError **)error
{
	if (![self supportsFunctionPointers]) {
		RGFX_UNSUPPORTED_ERROR(error, "function pointers, where the host makes none");
		return;
	}
	[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:archive];
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
             completionHandler:(id)completionHandler
{
	NSError *error = nil;
	if (![self supportsFunctionPointers])
		RGFX_UNSUPPORTED_ERROR(&error, "function pointers, where the host makes none");
	else
		[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:nil];
	if (completionHandler != nil)
		((void (^)(NSError *))completionHandler)(error);
}

// A function's handle of the device (macOS 26's functionHandleWithFunction:, and the SPI's at a
// resource index, `@32@0:8@16Q24`): the AMD 5300M's and the Intel 630's devices raise an
// unrecognized selector at each, answering respondsToSelector: YES (measured: macOS 26.7.1,
// tools/oracle/oracle_binfn.m), and so does this.
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                      resourceIndex:(NSUInteger)resourceIndex
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

RGFX_ANSWERS(BOOL, supportsRaytracingFromRender,
             _caps.identityFlag(kRgfxIdentitySupportsRaytracingFromRender))
RGFX_ANSWERS(BOOL, supportsPrimitiveMotionBlur,
             _caps.identityFlag(kRgfxIdentitySupportsPrimitiveMotionBlur))
RGFX_ANSWERS(BOOL, supportsPlacementSparse,
             _caps.identityFlag(kRgfxIdentitySupportsPlacementSparse))

#if defined(__arm64__)
static bool rgfxIsCoreAnimation(const char *path, const char *)
{
	static const char kFramework[] = "/System/Library/Frameworks/QuartzCore.framework/";
	return path != nullptr && strncmp(path, kFramework, sizeof(kFramework) - 1) == 0;
}

// Whether the code at `caller` asks for `family` as WindowServer looks what layers it can draw. It
// draws one of BGR10_XR or BGRA10_XR, which apps are told they can give theirs
// (supportsExtendedXR10Formats), only on an Apple GPU: CoreAnimation asks for Apple2, and Metal's
// table of formats, which it reads, for each family that has them. Told no, it leaves the layer
// out, and the app's window stays empty (measured: macOS 27.3.1). All else is told the host's
// families, WindowServer's other questions too, as they say what a GPU's shaders can do.
static bool rgfxAsksOfLayers(MTLGPUFamily family, const void *caller)
{
	return family >= MTLGPUFamilyApple1 && family <= MTLGPUFamilyApple7 && rgfxInWindowServer() &&
	       (rgfxCalledBy<rgfxIsFormatTable>(caller) ||
	        (family == MTLGPUFamilyApple2 && rgfxCalledBy<rgfxIsCoreAnimation>(caller)));
}
#endif

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily
{
#if defined(__arm64__)
	if (rgfxAsksOfLayers(gpuFamily, __builtin_return_address(0)))
		return YES;
	// An odd behaviour: YES to Metal's table of formats for the 8-bit sRGB ones, where MPS reads it
	// (RgfxFormatTable.hpp says why). Held by checkSRGBWrites (tests/inherited_tests.mm).
	if (rgfxTableWritesSRGB(self, _caps, static_cast<int64_t>(gpuFamily), __builtin_frame_address(0),
	                        rgfxCalledByMps))
		return YES;
	// An odd behaviour: YES to Godot's Metal renderer for Apple1 to Apple5 (RgfxGodotCaller.hpp says
	// why, and when it goes). Held by checkGodotsFamilies (tests/inherited_tests.mm).
	if (rgfxGodotAsksFamily(static_cast<int64_t>(gpuFamily), __builtin_return_address(0)))
		return YES;
#endif
	// By raw value: the blob lists every family of the host's SDK and -1009, the device-info
	// bit the host reports among them; any other value names no family, and is no.
	return _caps.supportsFamily(static_cast<int64_t>(gpuFamily));
}

#if defined(__arm64__)
// In an arm64 guest, Metal's rules are an Apple GPU's (RgfxAppleRulesDevice): textures, over a
// surface too, views, Shared heaps and linear alignments (rgfxAppleGPU; dgpu-oracle.md, Q34).
RGFX_ANSWERS(BOOL, rgfxAppleRules, YES)

// An odd behaviour: YES to SkyLight's code alone, and NO to the rest. WindowServer asks it before
// it makes the textures of a screen recording's surfaces. At a NO it makes none for a two-plane
// surface other than '420v', '420f', '444v' and '444f', and its assertion ends it at the
// recording's first frame, and so the user's session, whatever app asked for the recording ('x420',
// '422v' and 'xf44' measured: macOS 26.6.2). At a YES it draws each two-plane recording into one
// texture over both planes, as on an Apple GPU, which an arm64 guest's Metal rules are. A pass into
// a format the host draws into none of is skipped there, and that recording's frames stay empty
// (docs/accuracy-ledger.md, rt-unbuilt-iosurface-texture). Held by checkRecordingFormats
// (tests/inherited_tests.mm).
RGFX_ANSWERS(BOOL, supportsYCBCRFormats12, rgfxRecordsInYCbCrFor(__builtin_return_address(0)))

// As Apple's GPUs answer, and the host makes the formats. Photos gives its layer one on a Display P3
// screen without asking, and CoreAnimation ends a process that does so on a GPU without them
// (measured: macOS 27.3.1).
RGFX_ANSWERS(BOOL, supportsExtendedXR10Formats, YES)
#endif

- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet
{
	return _caps.supportsFeatureSet(static_cast<uint64_t>(featureSet));
}

// The device samples no GPU counters. Says in the log, once a process, that it asked by `call`: a
// program that does may time its passes, and does without.
static void rgfxNoteCountersAsked(const char *call)
{
	static char site;
	if (rgfxLogFirst(&site))
		rgfxLogLine(@"RGFX: %s was asked: the device samples no GPU counters", call);
}

// As the IOGPU base answers it.
- (NSArray<id<MTLCounterSet>> *)counterSets
{
	rgfxNoteCountersAsked("counterSets");
	return nil;
}

- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint
{
	rgfxNoteCountersAsked("supportsCounterSampling:");
	return _caps.supportsCounterSampling(static_cast<uint64_t>(samplingPoint));
}

- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count
{
	// Metal takes every count from 0 up to its largest.
	uint64_t largest = _caps.valid() ? _caps.size(kRgfxSizeLargestVertexAmplificationCount) : 1;
	return count <= largest;
}

// The layer counts the host makes maps of, where it makes them (its RATE_MAPS feature taken).
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount
{
	if ((_caps.features() & RGFX_FEATURE_RATE_MAPS) == 0)
		return NO;
	return layerCount >= 1 && layerCount <= _caps.size(kRgfxSizeLargestRasterizationRateMapLayerCount);
}

- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount
{
	return _caps.valid() && _caps.supportsSampleCount(static_cast<uint32_t>(sampleCount));
}

// Where a pass of `count` samples that sets no positions has them, sample i at i. They are Metal's
// (measured: the M3 Max at 1, 2 and 4 samples, tools/samplepos_probe.m, and the AMD 5300M at 8), and
// where the host draws, whose GPU has Vulkan's standard sample locations, the same ones. A count the
// device makes no texture of writes nothing: Metal's own devices end the process there.
- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count
{
	static const MTLSamplePosition kOne[] = {{0.5f, 0.5f}};
	static const MTLSamplePosition kTwo[] = {{0.75f, 0.75f}, {0.25f, 0.25f}};
	static const MTLSamplePosition kFour[] = {{0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}};
	static const MTLSamplePosition kEight[] = {{0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f},
	                                           {0.3125f, 0.1875f}, {0.1875f, 0.8125f}, {0.0625f, 0.4375f},
	                                           {0.6875f, 0.9375f}, {0.9375f, 0.0625f}};
	if (positions == nullptr || ![self supportsTextureSampleCount:count])
		return;
	const MTLSamplePosition *from = count == 1 ? kOne : count == 2 ? kTwo : count == 4 ? kFour : kEight;
	std::copy_n(from, count, positions);
}

// --- MTLDeviceSPI (overridden; forward-declared in RgfxMetalPrivate.h) --------

RGFX_ANSWERS(NSUInteger, maxVertexSamplers,
             _caps.valid() ? _caps.limit(kRgfxLimitMaxVertexSamplers) : 16)
RGFX_ANSWERS(NSUInteger, maxFragmentTextures,
             _caps.valid() ? _caps.limit(kRgfxLimitMaxFragmentTextures) : 128)
RGFX_ANSWERS(NSUInteger, maxComputeTextures,
             _caps.valid() ? _caps.limit(kRgfxLimitMaxComputeTextures) : 128)
RGFX_ANSWERS(NSUInteger, maxVertexAmplificationCount,
             _caps.valid() ? _caps.maxVertexAmplificationCount() : 1)

- (BOOL)supportsPrimitiveType:(NSUInteger)primitiveType
{
	return _caps.valid() && _caps.supportsPrimitiveType(static_cast<uint32_t>(primitiveType));
}

// --- MTLDeviceSPI feature queries ----------------------------------------------------------
// The IOGPU base answers each `supports*` query of MTLDeviceSPI from the IOGPU device info, which
// the kext gives all zero, so it answered NO to every one where the M3 Max, the AMD 5300M and the
// Intel UHD 630 all answer YES (measured, tools/base_answers_probe.m; aud-tests-04). The device
// answers those the lane carries out, from the host's answers (RgfxCaps::spiFeature says which
// and why), and leaves the others to the base's NO (tests/protocol_members.txt says why for each).

RGFX_ANSWERS(BOOL, supportsArgumentBuffers, _caps.spiFeature(kRgfxSpiArgumentBuffers))
RGFX_ANSWERS(BOOL, supportsBaseVertexInstanceDrawing,
             _caps.spiFeature(kRgfxSpiBaseVertexInstanceDrawing))
RGFX_ANSWERS(BOOL, supportsBinaryArchives, _caps.spiFeature(kRgfxSpiBinaryArchives))
RGFX_ANSWERS(BOOL, supportsBlackOrWhiteSamplerBorderColors,
             _caps.spiFeature(kRgfxSpiBlackOrWhiteSamplerBorderColors))
RGFX_ANSWERS(BOOL, supportsCombinedMSAAStoreAndResolveAction,
             _caps.spiFeature(kRgfxSpiCombinedMSAAStoreAndResolveAction))
RGFX_ANSWERS(BOOL, supportsComputeMemoryBarrier, _caps.spiFeature(kRgfxSpiComputeMemoryBarrier))
RGFX_ANSWERS(BOOL, supportsConcurrentComputeDispatch,
             _caps.spiFeature(kRgfxSpiConcurrentComputeDispatch))
RGFX_ANSWERS(BOOL, supportsCountingOcclusionQuery, _caps.spiFeature(kRgfxSpiCountingOcclusionQuery))
RGFX_ANSWERS(BOOL, supportsDepthClipMode, _caps.spiFeature(kRgfxSpiDepthClipMode))

// Render and compute indirect command buffers, which the host makes, as Metal's devices answer YES
// (measured: M3 Max, AMD 5300M, Intel 630).
RGFX_ANSWERS(BOOL, supportsGFXIndirectCommandBuffers, YES)
RGFX_ANSWERS(BOOL, supportsCMPIndirectCommandBuffers, YES)

// Whether the host makes mesh render pipelines and draws them (RgfxMeshPipelineDevice): its
// MESH_PIPELINES feature taken.
RGFX_ANSWERS(BOOL, rgfxMakesMeshPipelines, (_caps.features() & RGFX_FEATURE_MESH_PIPELINES) != 0)
RGFX_ANSWERS(BOOL, rgfxMakesOpenCLModePipelines, (_caps.features() & RGFX_FEATURE_OPENCL_MODE) != 0)

// Mesh shaders where the host makes mesh pipelines, as the M3 Max, the AMD 5300M and the Intel 630
// answer YES (measured, tools/base_answers_probe.m, 11-05). Their SPI's supportsMeshShadersInICB
// the x86 Macs answer NO and the M3 Max YES; the device leaves it to the base's NO, as no mesh
// pipeline of it supports indirect command buffers, and requiresMeshShaderEmulation, which the
// x86 Macs answer YES and the M3 Max NO, to the base's NO: the host's GPU draws mesh shaders.
RGFX_ANSWERS(BOOL, supportsMeshShaders, [self rgfxMakesMeshPipelines])
RGFX_ANSWERS(BOOL, supportsIndirectDrawAndDispatch,
             _caps.spiFeature(kRgfxSpiIndirectDrawAndDispatch))
RGFX_ANSWERS(BOOL, supportsIndirectStageInRegion, _caps.spiFeature(kRgfxSpiIndirectStageInRegion))
RGFX_ANSWERS(BOOL, supportsIndirectTessellation, _caps.spiFeature(kRgfxSpiIndirectTessellation))
RGFX_ANSWERS(BOOL, supportsLayeredRendering, _caps.spiFeature(kRgfxSpiLayeredRendering))
RGFX_ANSWERS(BOOL, supportsLinearTextureFromSharedBuffer,
             _caps.spiFeature(kRgfxSpiLinearTextureFromSharedBuffer))
RGFX_ANSWERS(BOOL, supportsMSAADepthResolve, _caps.spiFeature(kRgfxSpiMSAADepthResolve))
RGFX_ANSWERS(BOOL, supportsMSAADepthResolveFilter, _caps.spiFeature(kRgfxSpiMSAADepthResolveFilter))
RGFX_ANSWERS(BOOL, supportsMSAAStencilResolve, _caps.spiFeature(kRgfxSpiMSAAStencilResolve))
RGFX_ANSWERS(BOOL, supportsMSAAStencilResolveFilter,
             _caps.spiFeature(kRgfxSpiMSAAStencilResolveFilter))
RGFX_ANSWERS(BOOL, supportsMirrorClampToEdgeSamplerMode,
             _caps.spiFeature(kRgfxSpiMirrorClampToEdgeSamplerMode))
RGFX_ANSWERS(BOOL, supportsNonUniformThreadgroupSize,
             _caps.spiFeature(kRgfxSpiNonUniformThreadgroupSize))
RGFX_ANSWERS(BOOL, supportsRenderPassWithoutRenderTarget,
             _caps.spiFeature(kRgfxSpiRenderPassWithoutRenderTarget))
RGFX_ANSWERS(BOOL, supportsResourceHeaps, _caps.spiFeature(kRgfxSpiResourceHeaps))

// NO, as the AMD 5300M and the Intel 630 answer (measured: macOS 26.7.1, tools/base_answers_probe.m
// and oracle_caps), where the IOGPU base answered YES here (measured: the x86-64 guest's device,
// tools/base_answers_probe.m) and the M3 Max answers YES: the device's heaps neither detach nor
// replace their backing (RgfxHeap's detachBacking and replaceBackingWithRanges:readOnly: raise an
// unrecognized selector, as Metal's base heap), so a caller told YES that sends them would end.
RGFX_ANSWERS(BOOL, supportsResourceDetachBacking, NO)
RGFX_ANSWERS(BOOL, supportsSamplerCompareFunction, _caps.spiFeature(kRgfxSpiSamplerCompareFunction))
RGFX_ANSWERS(BOOL, supportsTessellation, _caps.spiFeature(kRgfxSpiTessellation))
RGFX_ANSWERS(BOOL, supportsTextureSwizzle, _caps.spiFeature(kRgfxSpiTextureSwizzle))
RGFX_ANSWERS(BOOL, supportsViewportAndScissorArray,
             _caps.spiFeature(kRgfxSpiViewportAndScissorArray))
RGFX_ANSWERS(BOOL, supportsArrayOfSamplers, _caps.spiFeature(kRgfxSpiArrayOfSamplers))
RGFX_ANSWERS(BOOL, supportsArrayOfTextures, _caps.spiFeature(kRgfxSpiArrayOfTextures))
RGFX_ANSWERS(BOOL, supportsFragmentBufferWrites, _caps.spiFeature(kRgfxSpiFragmentBufferWrites))
RGFX_ANSWERS(BOOL, supportsInt64, _caps.spiFeature(kRgfxSpiInt64))
RGFX_ANSWERS(BOOL, supportsInvariantVertexPosition,
             _caps.spiFeature(kRgfxSpiInvariantVertexPosition))
RGFX_ANSWERS(BOOL, supportsQuadGroup, _caps.spiFeature(kRgfxSpiQuadGroup))
RGFX_ANSWERS(BOOL, supportsQuadShufflesAndBroadcast,
             _caps.spiFeature(kRgfxSpiQuadShufflesAndBroadcast))
RGFX_ANSWERS(BOOL, supportsRenderTextureWrites, _caps.spiFeature(kRgfxSpiRenderTextureWrites))
RGFX_ANSWERS(BOOL, supportsSIMDGroup, _caps.spiFeature(kRgfxSpiSIMDGroup))
RGFX_ANSWERS(BOOL, supportsSIMDShufflesAndBroadcast,
             _caps.spiFeature(kRgfxSpiSIMDShufflesAndBroadcast))
RGFX_ANSWERS(BOOL, supportsShaderMinLODClamp, _caps.spiFeature(kRgfxSpiShaderMinLODClamp))
RGFX_ANSWERS(BOOL, supportsStencilFeedback, _caps.spiFeature(kRgfxSpiStencilFeedback))
RGFX_ANSWERS(BOOL, supportsTextureCubeArray, _caps.spiFeature(kRgfxSpiTextureCubeArray))
RGFX_ANSWERS(BOOL, supportsDynamicAttributeStride, _caps.spiFeature(kRgfxSpiDynamicAttributeStride))
RGFX_ANSWERS(BOOL, supportsRasterOrderGroups, _caps.spiFeature(kRgfxSpiRasterOrderGroups))
RGFX_ANSWERS(BOOL, supportsSIMDReduction, _caps.spiFeature(kRgfxSpiSIMDReduction))
RGFX_ANSWERS(BOOL, supportsTexture2DMultisampleArray,
             _caps.spiFeature(kRgfxSpiTexture2DMultisampleArray))
RGFX_ANSWERS(BOOL, supportsReadWriteTextureArguments,
             _caps.spiFeature(kRgfxSpiReadWriteTextureArguments))

// --- what Apple's frameworks send the device beyond MTLDevice (RgfxInterop.h) --------
// SkyLight, Core Image and MPS send these; each answers what Metal's device answers, measured
// on the M3 Max (macOS 27), unless it says otherwise.

// The feature profile is the x86 Macs' that the guest's Metal knows (RgfxFeatureProfile.hpp), on
// every host. The others are the host's answers, from the device info: its Metal device's own,
// or, where no Metal device stands for its GPU, the M3 Max's (the Vulkan platform's), and 0 for a
// Metal device that does not respond to one. Measured on the M3 Max (macOS 27): FP configs 0xe
// (half), 0x54 (single) and 0 (double), 40 cores.
- (NSUInteger)featureProfile
{
	static const bool metalHasArchitecture = objc_getClass("MTLArchitecture") != Nil;
	const uint64_t profile = rgfx_profile::forGuest(metalHasArchitecture);
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true)) {
		rgfxLogLine(@"RGFX: feature profile %llu: the guest's Metal %s the MTLArchitecture class "
		            @"(logged once a process)",
		            (unsigned long long)profile, metalHasArchitecture ? "has" : "lacks");
	}
	return profile;
}

RGFX_ANSWERS(NSUInteger, halfFPConfig, _caps.size(kRgfxSizeHalfFpConfig))
RGFX_ANSWERS(NSUInteger, singleFPConfig, _caps.size(kRgfxSizeSingleFpConfig))
RGFX_ANSWERS(NSUInteger, doubleFPConfig, _caps.size(kRgfxSizeDoubleFpConfig))

// `unsigned int`, as Metal's (`I16@0:8`): the host's count, 0 where it has none, on an Apple GPU,
// an arm64 guest's device. Elsewhere, an x86-64 guest's, the device does not respond to it
// (rgfxAnswersGpuCoreCount), as the AMD 5300M's and the Intel 630's do not, and a call raises an
// unrecognized selector, as it does there.
- (unsigned int)gpuCoreCount
{
	if (!rgfxAnswersGpuCoreCount(self)) {
		[self doesNotRecognizeSelector:_cmd];
		return 0;
	}
	return static_cast<unsigned int>(_caps.gpuCoreCount());
}

- (BOOL)respondsToSelector:(SEL)selector
{
	if (selector == @selector(gpuCoreCount))
		return rgfxAnswersGpuCoreCount(self);
	return [super respondsToSelector:selector];
}

// As supportsTextureSampleCount: (the same for each count from 1 to 16).
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount
{
	return [self supportsTextureSampleCount:sampleCount];
}

// NO until set, then what was set.
RGFX_ANSWERS(BOOL, metalAssertionsEnabled, _metalAssertions.load(std::memory_order_relaxed))

- (void)setMetalAssertionsEnabled:(BOOL)enabled
{
	_metalAssertions.store(enabled, std::memory_order_relaxed);
}

// A resource type's patching kind: Metal's answers for types 0 to 11, and 0 from 14 on. Types
// 12 and 13 answer values that look read from past the table; 0 here.
- (NSUInteger)resourcePatchingTypeForResourceType:(NSUInteger)resourceType
{
	static const uint8_t kPatching[] = {1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0};
	return resourceType < sizeof(kPatching) ? kPatching[resourceType] : 0;
}

// Metal's writes nothing to `indices` (types 0, 1 and 2 tried), and neither does this.
- (void)reserveResourceIndicesForResourceType:(NSUInteger)resourceType
                                      indices:(uint64_t *)indices
                                   indexCount:(NSUInteger)indexCount
{
}

// As the public query, whose page size this takes first.
- (MTLSize)tileSizeWithSparsePageSize:(MTLSparsePageSize)sparsePageSize
                          textureType:(MTLTextureType)textureType
                          pixelFormat:(MTLPixelFormat)pixelFormat
                          sampleCount:(NSUInteger)sampleCount
{
	return [self sparseTileSizeWithTextureType:textureType
	                               pixelFormat:pixelFormat
	                               sampleCount:sampleCount
	                            sparsePageSize:sparsePageSize];
}

// The IOSurface properties a surface backing a texture of `descriptor` needs, which SkyLight
// adds its own to: a mutable dictionary of its IOSurfaceAllocSize, the bytes the texture takes
// in the device's layout, as Metal answers in its own. The AMD 5300M and the Intel 630 under
// macOS 26.7.1 answer each a mutable dictionary of IOSurfaceAllocSize and keys of their drivers'
// own (kAMDMTL_*, kIntel*), which only their textures read: AMD's size its GPU's layout's, at a
// page; Intel's the texture's linear rows, with no padding past them (oracle_bundle iosurf.props
// and props2: 18 shapes, formats, usages, mipmaps and arrays). The device's textures read a
// surface's rows in place where they are multiples of the host's linear alignment
// (RgfxIOSurface.h), so its size is the texture's linear rows at that alignment
// (rgfxSurfaceTextureAllocSize). nil for no descriptor, or one no texture has.
- (NSDictionary *)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor *)descriptor
{
	if (descriptor == nil)
		return nil;
	const uint64_t align = _caps.linearTextureAlignment();
	uint64_t size = 0;
	if (!rgfxSurfaceTextureAllocSize(static_cast<uint32_t>(descriptor.pixelFormat),
	                                 static_cast<uint32_t>(descriptor.textureType), descriptor.width,
	                                 descriptor.height, descriptor.depth,
	                                 static_cast<uint32_t>(descriptor.mipmapLevelCount),
	                                 descriptor.arrayLength, descriptor.sampleCount,
	                                 align != 0 ? align : 256, &size))
		return nil;
	return [NSMutableDictionary dictionaryWithObject:@(size)
	                                          forKey:(__bridge NSString *)kIOSurfaceAllocSize];
}

// No buffer over an IOSurface, as both x86 Macs answer: the AMD 5300M and the Intel 630 under
// macOS 26.7.1 answer nil for 64 x 64 and 100 x 7 BGRA surfaces and a two-plane 420v one
// (oracle_bundle iosurf.buffer). So no buffer of the device lies over a surface, and each
// answers iosurface NULL (RgfxBuffer).
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface
{
	return nil;
}

// A buffer of the descriptor's length and options, its bytes copied from `contents` where it
// names some. What the device's buffers cannot be (a pinned or parent GPU address, address
// ranges, a pointer tag, sparse placement, an alignment past the GPU addresses' 32 KiB, an
// IOSurface, or no-copy contents, whose deallocator the descriptor does not answer) is refused.
- (id<MTLBuffer>)newBufferWithDescriptor:(id)descriptor
{
	id<RgfxBufferDescriptorFields> d = descriptor;
	if (d == nil)
		return nil;
	if (rgfxPlacesBuffer(d)) {
		RGFX_UNSUPPORTED("buffer descriptors placing a buffer at a GPU address");
		return nil;
	}
	if (d.alignment > 0x8000 ||
	    (d.contents != nullptr && [d respondsToSelector:@selector(noCopy)] && d.noCopy)) {
		RGFX_UNSUPPORTED("buffer descriptors with an alignment past 32 KiB or no-copy contents");
		return nil;
	}
	if (d.contents != nullptr)
		return [self newBufferWithBytes:d.contents length:d.length options:d.resourceOptions];
	return [self newBufferWithLength:d.length options:d.resourceOptions];
}

// As the public create, with the index range Metal's takes nothing from.
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:
                                    (MTLIndirectCommandBufferDescriptor *)descriptor
                                                              maxCount:(NSUInteger)maxCount
                                                               options:(MTLResourceOptions)options
{
	return [self newIndirectCommandBufferWithDescriptor:descriptor
	                                    maxCommandCount:maxCount
	                                            options:options];
}

// Nil, as Metal's answers.
- (id)newIndirectComputeCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
	RGFX_UNSUPPORTED("indirect command encoders (the bundle answers nil, as Metal's device does)");
	return nil;
}

- (id)newIndirectRenderCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
	RGFX_UNSUPPORTED("indirect command encoders (the bundle answers nil, as Metal's device does)");
	return nil;
}

- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor
{
	RGFX_UNSUPPORTED("visible function tables (function pointers)");
	return nil;
}

// As the public creates, with no options.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:
                                  (MTLTileRenderPipelineDescriptor *)descriptor
                                                                 error:(NSError **)error
{
	return [self newRenderPipelineStateWithTileDescriptor:descriptor
	                                              options:MTLPipelineOptionNone
	                                           reflection:nil
	                                                error:error];
}

- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                               completionHandler:
                                   (MTLNewRenderPipelineStateCompletionHandler)completionHandler
{
	[self newRenderPipelineStateWithTileDescriptor:descriptor
	                                       options:MTLPipelineOptionNone
	                             completionHandler:^(id<MTLRenderPipelineState> state,
	                                                 MTLRenderPipelineReflection *reflection,
	                                                 NSError *error) {
		  (void)reflection;
		  if (completionHandler)
			  completionHandler(state, error);
	  }];
}

// Metal answers objects of its GPU driver's own classes, which the device has no counterpart of.
- (id)newResourceGroupFromResources:(const id<MTLResource> _Nonnull *)resources
                              count:(NSUInteger)count
{
	RGFX_UNSUPPORTED("resource groups");
	return nil;
}

- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)descriptor
                isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked
{
	RGFX_UNSUPPORTED("texture layouts");
	return nil;
}

// Shader profiling's sample buffers: none.
- (BOOL)mapShaderSampleBufferWithBuffer:(void *)buffer
                               capacity:(NSUInteger)capacity
                                   size:(NSUInteger)size
{
	RGFX_UNSUPPORTED("shader sample buffers (shader profiling)");
	return NO;
}

- (void)unmapShaderSampleBuffer
{
}

@end
