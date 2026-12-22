/*
 * RgfxAcceleratorUserClient's context selectors (RgfxAccelerator.hpp names them): the Metal
 * process's context, its region blocks, its chunks of texture resource ids and its command
 * queues, all released when the client closes or its process dies (releaseContext): its queues
 * are closed, then its context (the device drops its objects), then its chunks and blocks are
 * freed, so no block or id is handed out again while the device still holds what used it.
 *
 * Our own code; it names only SDK-public IOKit calls.
 */

#include "RgfxAcceleratorUserClient.hpp"
#include "ReimsGraphics.hpp"
#include "RgfxContextSlots.hpp"
#include "RgfxFeatures.hpp"
#include "RgfxPat.hpp"
#include "RgfxRegionSpans.hpp"
#include "RgfxSharedEventPorts.hpp"
#include "RgfxSharedEventUserClient.hpp"
#include "RgfxSharedTextureNames.hpp"
#include "RgfxSubmitGate.hpp"
#include "RgfxSurfaceHold.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>
#include <kern/task.h>
#include <libkern/version.h>
#include <sys/proc.h>

#include "RgfxGpuTime.hpp"

// The kext imports no ml_gpu_stat_update, the kernel's charge of a thread's GPU counter: it is no
// KPI a third-party kext links, and a weak kernel import is none OpenCore can bind absent
// (docs/lessons.md; it keeps the kext out of a kernel that lacks it, and one bound to 0 is rebased
// by the collection's slide). The time goes to the registry (the client's AppUsage and the
// accelerator's statistics), and to the calling thread through RgfxGate where RgfxGate found the
// function (rgfxChargeThreadGpu).

bool rgfxGpuTimeKernel()
{
	return rgfxGpuTimeRelease(version_major);
}

namespace {
// The uptime, in nanoseconds.
uint64_t rgfxUptimeNs()
{
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
	return ns;
}

// AppUsage's period: at most one publish a second for each client.
constexpr uint64_t kRgfxAppUsagePeriodNs = 1000000000;

// RgfxGate's service and the name of its GPU-time function (kRgfxGpuStatFunction), found once,
// at the first charge, and kept (retained) for the kext's life; null where it was not found. One
// look only: RgfxGate matches IOResources at boot, long before a Metal process charges.
IOService *gRgfxGate = nullptr;
const OSSymbol *gRgfxGpuStat = nullptr;
uint32_t gRgfxGateLooked = 0;

// Charges `ns` of GPU time to the calling thread, the process's completion thread, through
// RgfxGate (ml_gpu_stat_update, which the task's power info sums and Activity Monitor's GPU
// columns read); nothing where RgfxGate or the function is absent.
void rgfxChargeThreadGpu(uint64_t ns)
{
	if (__atomic_exchange_n(&gRgfxGateLooked, 1u, __ATOMIC_ACQ_REL) == 0) {
		const OSSymbol *name = OSSymbol::withCString(kRgfxGpuStatFunction);
		OSDictionary *match = IOService::serviceMatching("RgfxGate");
		IOService *gate = match && name ? IOService::copyMatchingService(match) : nullptr;
		OSSafeReleaseNULL(match);
		if (!gate)
			OSSafeReleaseNULL(name);
		gRgfxGpuStat = name;
		__atomic_store_n(&gRgfxGate, gate, __ATOMIC_RELEASE);
	}
	IOService *gate = __atomic_load_n(&gRgfxGate, __ATOMIC_ACQUIRE);
	if (gate && gRgfxGpuStat)
		gate->callPlatformFunction(gRgfxGpuStat, false, reinterpret_cast<void *>(ns), nullptr,
		                           nullptr, nullptr);
}
} // namespace

namespace {
// How a create, a query and a take of a context's answers wait for the device: until the host
// answers (ReimsGraphics::kLifecycleUntilAnswered, RgfxAnswerWait.hpp), as Metal's own calls wait
// for the GPU's driver. The host compiles a pipeline first, which takes seconds cold and longer
// on a slow host, behind whatever was posted before it. The wait ends unanswered only at the
// device's stop or at the thread's abort, its process ending.
constexpr UInt32 kAnswerWait = ReimsGraphics::kLifecycleUntilAnswered;
// A lifecycle message's obj_id follows its header.
constexpr UInt32 kObjIdOffset = sizeof(RgfxMsgHeader);
} // namespace

IOReturn RgfxAcceleratorUserClient::contextMethod(uint32_t selector,
                                                  IOExternalMethodArguments *a)
{
	if (!owner)
		return kIOReturnNotReady;
	const uint64_t *in = a->scalarInput;
	uint64_t *out = a->scalarOutput;
	switch (selector) {
	case kRgfxAccelMethodOpenContext: {
		// Five outputs, a sixth of the span (kRgfxKextFeatureContextSpan), or with it a seventh
		// of the doorbell page (kRgfxKextFeatureDoorbellPage). A bundle that asks for five picks
		// through RGFX_CONTEXT_VA_SPAN, so its context holds that span.
		const bool pageAsked = a->scalarOutputCount == 7;
		const bool spanAsked = a->scalarOutputCount == 6 || pageAsked;
		if (a->scalarOutputCount != 5 && !spanAsked)
			return kIOReturnBadArgument;
		IOLockLock(queueLock);
		// None once the client's close has begun.
		IOLockLock(listLock);
		const bool closing = asks.closing;
		IOLockUnlock(listLock);
		if (closing) {
			IOLockUnlock(queueLock);
			return kIOReturnNotOpen;
		}
		if (!hasContext) {
			// The window first: a context with no window is never opened.
			UInt32 opened = 0, openedFirst = 0, openedUnits = 0;
			IOReturn r = openWindow();
			if (r == kIOReturnSuccess) {
				r = owner->openContext(&opened, !spanAsked, windowServer, &openedFirst,
				                       &openedUnits);
				if (r != kIOReturnSuccess)
					closeWindow();
			}
			if (r != kIOReturnSuccess) {
				IOLockUnlock(queueLock);
				return r;
			}
			IOLockLock(listLock);
			context = opened;
			firstUnit = openedFirst;
			units = openedUnits;
			hasContext = true;
			numberHeld = true;
			IOLockUnlock(listLock);
			// Bound to the context before the process learns of either; a context with none
			// rings through the doorbell call.
			if (pageAsked)
				openDoorbellPage();
		}
		const uint64_t span = static_cast<uint64_t>(units) * RGFX_CONTEXT_VA_UNIT;
		// A context opened with a span asked for, asked again for five: its span is less than
		// the one the asker would pick through.
		if (!spanAsked && span < RGFX_CONTEXT_VA_SPAN) {
			IOLockUnlock(queueLock);
			return kIOReturnBadArgument;
		}
		out[0] = context;
		out[1] = static_cast<uint64_t>(context) << RGFX_CONTEXT_OBJ_ID_SHIFT;
		out[2] = rgfxContextBase(firstUnit);
		IOLockLock(windowLock);
		out[3] = windowBase;
		out[4] = windowSize;
		IOLockUnlock(windowLock);
		if (spanAsked)
			out[5] = span;
		if (pageAsked) {
			IOLockLock(listLock);
			out[6] = doorbellAddress;
			IOLockUnlock(listLock);
		}
		IOLockUnlock(queueLock);
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodDeviceInfo:
		return deviceInfoMethod(a);
	case kRgfxAccelMethodSharedTextureExport: {
		if (a->scalarInputCount != 3 || a->scalarOutputCount != 1 || in[2] > UINT32_MAX)
			return kIOReturnBadArgument;
		UInt32 status = RGFX_STATUS_REFUSED;
		const IOReturn r = owner->exportSharedTexture(this, task, in[0], in[1],
		                                              static_cast<UInt32>(in[2]), &status);
		out[0] = status;
		return r;
	}
	case kRgfxAccelMethodSharedTextureImport: {
		if (a->scalarInputCount != 4 || a->scalarOutputCount != 1 || in[3] > UINT32_MAX ||
		    a->structureOutputDescriptor || !a->structureOutput ||
		    a->structureOutputSize != sizeof(RgfxTextureDescriptor))
			return kIOReturnBadArgument;
		RgfxTextureDescriptor desc = {};
		UInt32 status = RGFX_STATUS_REFUSED;
		const IOReturn r = owner->importSharedTexture(this, task, in[0], in[1], in[2],
		                                              static_cast<UInt32>(in[3]), &status, &desc);
		out[0] = status;
		memcpy(a->structureOutput, &desc, sizeof(desc));
		return r;
	}
	case kRgfxAccelMethodSharedEventTokenExport: {
		if (!rgfxEventTokenCall(selector, a->scalarInputCount, a->scalarOutputCount, in))
			return kIOReturnBadArgument;
		UInt32 status = RGFX_STATUS_REFUSED;
		const IOReturn r = owner->exportSharedEventToken(this, task, in[0], in[1], in[2],
		                                                 static_cast<UInt32>(in[3]), &status);
		out[0] = status;
		return r;
	}
	case kRgfxAccelMethodSharedEventTokenImport: {
		if (!rgfxEventTokenCall(selector, a->scalarInputCount, a->scalarOutputCount, in))
			return kIOReturnBadArgument;
		UInt32 status = RGFX_STATUS_REFUSED;
		UInt64 value = 0;
		const IOReturn r = owner->importSharedEventToken(
		    this, task, in[0], in[1], in[2], static_cast<UInt32>(in[3]), &status, &value);
		out[0] = status;
		out[1] = value;
		return r;
	}
	case kRgfxAccelMethodCpuPats:
		return cpuPatsMethod(a);
	case kRgfxAccelMethodResourceIds: {
		// The chunk's first id, and, where asked, how many ids it holds.
		if (a->scalarOutputCount != 1 && a->scalarOutputCount != 2)
			return kIOReturnBadArgument;
		// An ask, so a chunk is never taken for a context releaseContext has closed: no grant
		// follows its CONTEXT_CLOSE, and no chunk outlives its freeIdChunks.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		UInt64 first = 0, ids = 0;
		IOReturn r =
		    ask.begun ? owner->takeIdChunk(this, ctx, &first, &ids) : kIOReturnBadArgument;
		out[0] = first;
		if (a->scalarOutputCount == 2)
			out[1] = ids;
		return r;
	}
	case kRgfxAccelMethodAlloc: {
		// Two inputs, or a third of the block's write-combined part (kRgfxKextFeatureWriteCombined).
		if ((a->scalarInputCount != 2 && a->scalarInputCount != 3) || a->scalarOutputCount != 1)
			return kIOReturnBadArgument;
		// An ask, so no block is made for a context releaseContext has closed.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		if (!ask.begun)
			return kIOReturnBadArgument;
		UInt64 offset = 0;
		const UInt64 writeCombinedFrom = a->scalarInputCount == 3 ? in[2] : UINT64_MAX;
		IOReturn r = owner->allocBlock(this, ctx, in[0], in[1], writeCombinedFrom, &offset);
		out[0] = offset;
		return r;
	}
	case kRgfxAccelMethodFree:
		if (a->scalarInputCount != 1)
			return kIOReturnBadArgument;
		// The kext publishes on no ring in the block from here (RgfxQueuePublish.hpp).
		dropQueueHeaders(kDropBlock, in[0]);
		return owner->freeBlock(this, in[0]);
	case kRgfxAccelMethodQueueCreate: {
		// Six inputs, or a seventh of the flags the process wants with a second output of the
		// flags granted, or an eighth after it, the queue's maxCommandBufferCount as the bundle
		// holds its command buffers to it (kRgfxKextFeatureQueueCount), 1 to UINT32_MAX, which
		// the create carries where the framebuffer took QUEUE_COUNT (rgfxQueueTail). A queue of
		// WindowServer's is also made unshared where the host took the feature
		// (rgfxQueueFlagsSent), whatever the process asked: the second output answers only what
		// it asked for and was granted.
		const bool counted = a->scalarInputCount == 8;
		const bool flagged = a->scalarInputCount == 7 || counted;
		if ((a->scalarInputCount != 6 && !flagged) || a->scalarOutputCount != (flagged ? 2u : 1u))
			return kIOReturnBadArgument;
		if (flagged && in[6] > UINT32_MAX)
			return kIOReturnBadArgument;
		if (counted && (in[7] == 0 || in[7] > UINT32_MAX))
			return kIOReturnBadArgument;
		const uint32_t count = counted ? static_cast<uint32_t>(in[7]) : 0;
		// An ask, so no queue is made or watched for a context releaseContext has closed.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		if (!ask.begun)
			return kIOReturnBadArgument;
		const uint64_t word = owner->featureWord();
		const UInt32 granted = flagged ? rgfxQueueFlagsGranted(static_cast<uint32_t>(in[6]), word) : 0;
		RgfxQueueCreate open = {};
		open.obj_id = in[0];
		open.submit_offset = in[1];
		open.complete_offset = in[2];
		open.submit_data_size = static_cast<uint32_t>(in[3]);
		open.complete_data_size = static_cast<uint32_t>(in[4]);
		open.priority = static_cast<uint32_t>(in[5]);
		open.vector = RGFX_CONTROL_VECTOR;
		// The queue's id is in the context's range, and each of its rings lies in one of the
		// client's own blocks, so a process names nothing of another's. The blocks stay pinned
		// until the device has answered the create, so neither is freed under it.
		if ((open.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) != ctx)
			return kIOReturnBadArgument;
		RgfxBlockPin pins[2];
		if (!owner->pinRange(this, open.submit_offset,
		                     RGFX_RING_HEADER_SIZE + static_cast<uint64_t>(open.submit_data_size),
		                     &pins[0]))
			return kIOReturnBadArgument;
		if (!owner->pinRange(this, open.complete_offset,
		                     RGFX_RING_HEADER_SIZE + static_cast<uint64_t>(open.complete_data_size),
		                     &pins[1])) {
			owner->unpinBlock(pins[0]);
			return kIOReturnBadArgument;
		}
		auto unpin = [&] {
			owner->unpinBlock(pins[0]);
			owner->unpinBlock(pins[1]);
		};
		// Under the queue lock among the client's queue creates and destroys: the list's room is
		// taken and filled under one hold, and a destroy of this id waits for the create.
		IOLockLock(queueLock);
		if (!rgfxQueueAdmitted(queueCount)) {
			IOLockUnlock(queueLock);
			unpin();
			return kIOReturnNoResources;
		}
		// Watched before the device has it, so no completion comes before the watch.
		IOReturn watch = owner->watchQueue(this, open.obj_id, open.complete_offset);
		if (watch != kIOReturnSuccess) {
			IOLockUnlock(queueLock);
			unpin();
			return watch;
		}
		// Named in the making, so a destroy of its id meanwhile waits for the create
		// (destroyQueueIfTracked).
		IOLockLock(listLock);
		creatingQueue = open.obj_id;
		IOLockUnlock(listLock);
		const UInt32 sent = rgfxQueueFlagsSent(granted, windowServer, word);
		const RgfxQueueCreateFlags tail = rgfxQueueTail(sent, owner->featureExtTaken(), count);
		UInt32 status = owner->openQueue(open, tail);
		IOLockLock(listLock);
		if (status == RGFX_STATUS_OK)
			queues[queueCount++] = open.obj_id;
		creatingQueue = 0;
		IOLockUnlock(listLock);
		if (status != RGFX_STATUS_OK)
			owner->unwatchQueue(this, open.obj_id);
		// Its submission ring's header, which SubmitBatch publishes its buffers on, kept while
		// the ring's block is still pinned, so no free of it comes first (RgfxQueuePublish.hpp).
		else
			keepQueueHeader(open.obj_id, pins[0].offset, open.submit_offset);
		IOLockUnlock(queueLock);
		unpin();
		out[0] = status;
		if (flagged)
			out[1] = granted;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodQueueDestroy: {
		if (a->scalarInputCount != 1)
			return kIOReturnBadArgument;
		destroyQueueIfTracked(in[0]);
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodSubmit:
		return submitMethod(a);
	case kRgfxAccelMethodSubmitBatch:
		return submitBatchMethod(a);
	case kRgfxAccelMethodTakeAnswers:
		return takeAnswersMethod(a);
	case kRgfxAccelMethodWaitCompletions:
		return waitCompletionsMethod(a);
	case kRgfxAccelMethodSurfaceScanout: {
		if (a->scalarInputCount != 2 || a->scalarOutputCount != 5)
			return kIOReturnBadArgument;
		// The surface's one buffer.
		if (in[0] == 0 || in[0] > UINT32_MAX || in[1] != 0)
			return kIOReturnBadArgument;
		// An ask, so no grant outlives the close's revokeGrants.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		if (!ask.begun)
			return kIOReturnBadArgument;
		RgfxAccelerator::Scanout scanout = {};
		IOReturn r = owner->grantSurfaceScanout(this, ctx, task, static_cast<UInt32>(in[0]),
		                                        &scanout);
		if (r != kIOReturnSuccess)
			return r;
		a->scalarOutput[0] = scanout.offset;
		a->scalarOutput[1] = scanout.length;
		a->scalarOutput[2] = scanout.width;
		a->scalarOutput[3] = scanout.height;
		a->scalarOutput[4] = scanout.rowBytes;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodSurfaceBlock: {
		// Three inputs ask for a copy block; a fourth of 1, for one in place; a fifth and a
		// sixth name the surface and whether it may be cached, and a struct input with them is
		// the surface's layout, followed by the surface's resident pages the asker found in
		// its mapping where it lists them (RgfxDeferCarry.hpp). A fifth output says whether
		// it is.
		const UInt32 inputs = a->scalarInputCount;
		if ((inputs < 3 || inputs > 6 || inputs == 5) ||
		    (a->scalarOutputCount != 4 && a->scalarOutputCount != 5))
			return kIOReturnBadArgument;
		RgfxSurfacePagesLayout given = {};
		RgfxSurfaceResident resident = {};
		const bool laidOut = a->structureInputSize != 0 || a->structureInputDescriptor;
		const bool listed = a->structureInputSize == sizeof(given) + sizeof(resident);
		if (laidOut && (inputs != 6 || a->structureInputDescriptor || !a->structureInput ||
		                (a->structureInputSize != sizeof(given) && !listed)))
			return kIOReturnBadArgument;
		if (laidOut)
			memcpy(&given, a->structureInput, sizeof(given));
		if (listed)
			memcpy(&resident,
			       static_cast<const uint8_t *>(a->structureInput) + sizeof(given),
			       sizeof(resident));
		bool inPlace = inputs >= 4 && in[3] != 0;
		if (inputs >= 4 && in[3] > 1)
			return kIOReturnBadArgument;
		if (inputs == 6 && (in[4] > UINT32_MAX || in[5] > 1))
			return kIOReturnBadArgument;
		const uint32_t surfaceId = inputs == 6 ? static_cast<uint32_t>(in[4]) : 0;
		const bool cacheable = inputs == 6 && in[5] != 0;
		// An ask, so no hold is made for a context releaseContext has closed: every hold of the
		// client's goes in its dropSurfaceBlocks.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		RgfxAccelerator::SurfaceBlock block = {};
		IOReturn r = ask.begun ? owner->acquireSurfaceBlock(this, ctx, task, in[0], in[1], in[2],
		                                                    inPlace, surfaceId, cacheable,
		                                                    laidOut ? &given : nullptr,
		                                                    listed ? &resident : nullptr, &block)
		                       : kIOReturnBadArgument;
		if (r != kIOReturnSuccess)
			return r;
		out[0] = block.offset;
		out[1] = block.size;
		out[2] = block.serial;
		out[3] = block.fresh ? 1 : 0;
		if (a->scalarOutputCount == 5)
			out[4] = block.cached ? 1 : 0;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodSurfaceBlockRelease:
		if (a->scalarInputCount != 1)
			return kIOReturnBadArgument;
		return owner->releaseSurfaceBlock(this, in[0]);
	case kRgfxAccelMethodPagesBlock: {
		// A third output, the view's GPU address, where the bundle asks for it
		// (kRgfxKextFeatureImportAddresses). The third input's bits are pagesBlock's to check
		// (rgfxPagesWiring).
		if (a->scalarInputCount != 3 || a->scalarOutputCount < 2 || a->scalarOutputCount > 3)
			return kIOReturnBadArgument;
		// An ask, so no pages block is made for a context releaseContext has closed: every block
		// of the client's goes after its close.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		UInt64 offset = 0, size = 0, gpuAddress = 0;
		IOReturn r = ask.begun ? owner->pagesBlock(this, ctx, task, in[0], in[1], in[2], &offset,
		                                           &size, &gpuAddress)
		                       : kIOReturnBadArgument;
		if (r != kIOReturnSuccess)
			return r;
		out[0] = offset;
		out[1] = size;
		if (a->scalarOutputCount == 3)
			out[2] = gpuAddress;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodPagesChunked: {
		if (a->scalarInputCount != 1 || a->scalarOutputCount != 3)
			return kIOReturnBadArgument;
		// An ask, as PagesBlock's.
		UInt32 ctx = 0;
		Ask ask = {this, beginAsk(&ctx)};
		UInt64 address = 0, offset = 0, size = 0;
		IOReturn r = ask.begun ? owner->pagesChunked(this, ctx, task, in[0], &address, &offset,
		                                             &size)
		                       : kIOReturnBadArgument;
		if (r != kIOReturnSuccess)
			return r;
		out[0] = address;
		out[1] = offset;
		out[2] = size;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodSurfaceWrites:
		return surfaceWritesMethod(a);
	case kRgfxAccelMethodSurfaceSeeds: {
		if (a->scalarInputCount != 1 || a->scalarOutputCount != 2 || in[0] > UINT32_MAX)
			return kIOReturnBadArgument;
		uint32_t lockSeed = 0, unlockSeed = 0;
		IOReturn r = rgfxSurfaceLocksSeeds(owner, task, static_cast<uint32_t>(in[0]), &lockSeed,
		                                   &unlockSeed);
		if (r != kIOReturnSuccess)
			return r;
		out[0] = lockSeed;
		out[1] = unlockSeed;
		return kIOReturnSuccess;
	}
	case kRgfxAccelMethodSurfaceRetire:
		if (a->scalarInputCount != 2 || !ownsQueue(in[0]))
			return kIOReturnBadArgument;
		owner->retireSurfaceWrites(in[0], in[1]);
		return kIOReturnSuccess;
	case kRgfxAccelMethodPoolTake:
		return poolTakeMethod(a);
	case kRgfxAccelMethodPoolGive:
		return poolGiveMethod(a);
	case kRgfxAccelMethodPrivateTake:
		return privateTakeMethod(a);
	case kRgfxAccelMethodPrivateGive:
		return privateGiveMethod(a);
	case kRgfxAccelMethodFeatures: {
		if (a->scalarInputCount != 0 || a->scalarOutputCount != 3)
			return kIOReturnBadArgument;
		out[0] = owner->featureWord();
		uint64_t kext = kRgfxKextFeatureWord;
		if (!rgfxSurfaceUnlockSeedExported())
			kext &= ~static_cast<uint64_t>(kRgfxKextFeatureSurfaceSeeds);
		if (!owner->poolMemory())
			kext &= ~static_cast<uint64_t>(kRgfxKextFeaturePool |
			                               kRgfxKextFeaturePoolAddresses);
		if (!rgfxGpuTimeRelease(version_major))
			kext &= ~static_cast<uint64_t>(kRgfxKextFeatureGpuTime);
		kext = rgfxHoldKextWord(rgfxShtexKextWord(kext, owner->featureExt()),
		                        owner->surfaceHold() ? RGFX_FEATURE_EXT_SURFACE_HOLD : 0);
		const uint32_t taken = owner->featureExtTaken();
		out[1] = rgfxManagedPlaceKextWord(
		    rgfxManagedTwoCopiesKextWord(rgfxCreatorKextWord(kext, taken), taken), taken);
		out[2] = kRgfxSelectorMap;
		return kIOReturnSuccess;
	}
	default:
		return kIOReturnUnsupported;
	}
}

// MARK: - Shared events' ports

namespace {
// How a shared event's name or import waits for the device: until the host answers
// (ReimsGraphics::kLifecycleUntilAnswered), which it does on the caller's context's lane, behind
// what the context posted before it, a pipeline's compile among them.
constexpr UInt32 kShareWait = ReimsGraphics::kLifecycleUntilAnswered;
} // namespace

IOReturn RgfxAcceleratorUserClient::connectClient(IOUserClient *client)
{
	RgfxSharedEventUserClient *port = OSDynamicCast(RgfxSharedEventUserClient, client);
	const bool share = ucType == kRgfxAccelUserClientType && port &&
	                   rgfxPortIsShareOf(port->acceleratorOf(), owner);
	return share ? kIOReturnSuccess : kIOReturnBadArgument;
}

bool RgfxAcceleratorUserClient::holdsContext(task_t caller, UInt64 ctx)
{
	if (ucType != kRgfxAccelUserClientType)
		return false;
	IOLockLock(listLock);
	const bool holds = !asks.closing && rgfxPortCallerHolds(task, caller, hasContext, context, ctx);
	IOLockUnlock(listLock);
	return holds;
}

IOReturn RgfxAcceleratorUserClient::exportSharedEvent(UInt64 ctx, UInt64 eventId, UInt64 listen,
                                                      UInt64 name, UInt32 *status, bool *posted)
{
	*posted = false;
	// An ask, so the name is posted before the context's CONTEXT_CLOSE, never after it.
	UInt32 asked = 0;
	Ask ask = {this, beginAsk(&asked)};
	if (!ask.begun || asked != ctx || !ownsQueue(listen))
		return kIOReturnBadArgument;
	RgfxSharedEventName m = rgfxSharedEventNameMessage(eventId, name, listen);
	UInt8 reply[ReimsGraphics::kLifecycleReplyMax];
	UInt32 length = 0;
	UInt64 seqno = 0;
	IOReturn r = owner->postLifecycle(RGFX_CMD_SHARED_EVENT_NAME, &m, sizeof(m), RGFX_EVT_COMPLETE,
	                                  reply, sizeof(reply), &length, &seqno, kShareWait);
	// Posted, answered or not: unanswered where the wait ended at the thread's abort.
	*posted = r == kIOReturnSuccess || r == kIOReturnAborted;
	if (r != kIOReturnSuccess)
		return r;
	RgfxComplete complete = {};
	if (length < sizeof(complete))
		return kIOReturnInternalError;
	memcpy(&complete, reply, sizeof(complete));
	*status = complete.status;
	return kIOReturnSuccess;
}

IOReturn RgfxAcceleratorUserClient::importSharedEvent(UInt64 ctx, UInt64 eventId, UInt64 listen,
                                                      UInt64 name, UInt32 *status, UInt64 *value)
{
	// An ask, so the new event is made before the context's CONTEXT_CLOSE, never after it.
	UInt32 asked = 0;
	Ask ask = {this, beginAsk(&asked)};
	if (!ask.begun || asked != ctx || !ownsQueue(listen))
		return kIOReturnBadArgument;
	RgfxSharedEventImport m = rgfxSharedEventImportMessage(eventId, name, listen);
	UInt8 reply[ReimsGraphics::kLifecycleReplyMax];
	UInt32 length = 0;
	UInt64 seqno = 0;
	IOReturn r = owner->postLifecycle(RGFX_CMD_SHARED_EVENT_IMPORT, &m, sizeof(m),
	                                  RGFX_EVT_SHARED_EVENT_VALUE, reply, sizeof(reply), &length,
	                                  &seqno, kShareWait);
	if (r == kIOReturnAborted) {
		// Posted and not answered, its thread aborted: the process takes the import as failed,
		// and the device keeps nothing of it, the destroy following the import on the ring.
		RgfxObjectDestroy destroy = {};
		destroy.header.type = RGFX_CMD_OBJECT_DESTROY;
		destroy.obj_id = eventId;
		owner->postLifecycle(RGFX_CMD_OBJECT_DESTROY, &destroy, sizeof(destroy), 0, nullptr, 0,
		                     nullptr, nullptr, 0);
	}
	if (r != kIOReturnSuccess)
		return r;
	RgfxSharedEventValue answer = {};
	if (length < sizeof(answer))
		return kIOReturnInternalError;
	memcpy(&answer, reply, sizeof(answer));
	*status = answer.status;
	*value = answer.value;
	return kIOReturnSuccess;
}

IOReturn RgfxAcceleratorUserClient::exportSharedTexture(UInt64 ctx, UInt64 objId, UInt64 name,
                                                        UInt32 *status, bool *posted)
{
	*posted = false;
	// An ask, so the name is posted before the context's CONTEXT_CLOSE, never after it.
	UInt32 asked = 0;
	Ask ask = {this, beginAsk(&asked)};
	if (!ask.begun || asked != ctx)
		return kIOReturnBadArgument;
	RgfxSharedTextureName m = rgfxSharedTextureNameMessage(objId, name);
	UInt8 reply[ReimsGraphics::kLifecycleReplyMax];
	UInt32 length = 0;
	UInt64 seqno = 0;
	IOReturn r = owner->postLifecycle(RGFX_CMD_SHARED_TEXTURE_NAME, &m, sizeof(m),
	                                  RGFX_EVT_COMPLETE, reply, sizeof(reply), &length, &seqno,
	                                  kShareWait);
	// Posted, answered or not: unanswered where the wait ended at the thread's abort.
	*posted = r == kIOReturnSuccess || r == kIOReturnAborted;
	if (r != kIOReturnSuccess)
		return r;
	RgfxComplete complete = {};
	if (length < sizeof(complete))
		return kIOReturnInternalError;
	memcpy(&complete, reply, sizeof(complete));
	*status = complete.status;
	return kIOReturnSuccess;
}

IOReturn RgfxAcceleratorUserClient::importSharedTexture(UInt64 ctx, UInt64 objId,
                                                        UInt64 resourceId, UInt64 name,
                                                        UInt32 *status,
                                                        RgfxTextureDescriptor *desc)
{
	// An ask, so the new texture is made before the context's CONTEXT_CLOSE, never after it.
	UInt32 asked = 0;
	Ask ask = {this, beginAsk(&asked)};
	if (!ask.begun || asked != ctx)
		return kIOReturnBadArgument;
	RgfxSharedTextureImport m = rgfxSharedTextureImportMessage(objId, name, resourceId);
	UInt8 reply[ReimsGraphics::kLifecycleReplyMax];
	UInt32 length = 0;
	UInt64 seqno = 0;
	IOReturn r = owner->postLifecycle(RGFX_CMD_SHARED_TEXTURE_IMPORT, &m, sizeof(m),
	                                  RGFX_EVT_SHARED_TEXTURE, reply, sizeof(reply), &length,
	                                  &seqno, kShareWait);
	if (r == kIOReturnAborted) {
		// Posted and not answered, its thread aborted: the process takes the import as failed,
		// and the device keeps nothing of it, the destroy following the import on the ring.
		RgfxObjectDestroy destroy = {};
		destroy.header.type = RGFX_CMD_OBJECT_DESTROY;
		destroy.obj_id = objId;
		owner->postLifecycle(RGFX_CMD_OBJECT_DESTROY, &destroy, sizeof(destroy), 0, nullptr, 0,
		                     nullptr, nullptr, 0);
	}
	if (r != kIOReturnSuccess)
		return r;
	RgfxSharedTexture answer = {};
	if (length < sizeof(answer))
		return kIOReturnInternalError;
	memcpy(&answer, reply, sizeof(answer));
	*status = answer.status;
	*desc = answer.desc;
	return kIOReturnSuccess;
}

// Whether a LIBRARY_FROM_REGION message is its library's last chunk, the one the device answers:
// its end reaches the library's length, or overflows. A message too short to be one is not.
static bool lastLibraryChunk(const UInt8 *message, UInt64 size)
{
	RgfxLibraryFromRegion chunk;
	if (size < sizeof(chunk))
		return false;
	memcpy(&chunk, message, sizeof(chunk));
	const UInt64 end = chunk.chunk_offset + chunk.byte_length;
	return end < chunk.chunk_offset || end >= chunk.total_length;
}

// kRgfxAccelMethodSubmit (RgfxUserClientABI.hpp): one create or destroy of the client's onto the
// control ring, and the device's answer back where the create has one: a pipeline's reflection,
// a sampler's or an indirect command buffer's state, a library create's or lookup's COMPLETE, an
// argument layout's COMPLETE. A pipeline create with kRgfxSubmitDeferred is posted without
// waiting where a deferred slot is free (postDeferred), its answer then taken through
// kRgfxAccelMethodTakeAnswers; one with kRgfxSubmitShared is so posted where the kext keeps an
// equal create's answer by its pipeline key (RgfxSharedPipelines.hpp), which it answers at once.
// Every answer to a pipeline create the kext waited for that carries a made pipeline's key is
// kept so, and a kept answer whose equal create the device then refuses is forgotten.
IOReturn RgfxAcceleratorUserClient::submitMethod(IOExternalMethodArguments *a)
{
	const uint64_t flags = a->scalarInputCount >= 1 ? a->scalarInput[0] : 0;
	// The context as it is now, read under the list lock that releaseContext closes it under,
	// to tell after the post whether it closed meanwhile (rgfxSubmitDestroysBehind). An answered
	// create is an ask (rgfxSubmitOpen), which the close waits for: it goes before the context's
	// CONTEXT_CLOSE, never after it, where the host would answer it no more.
	bool asked = false;
	IOLockLock(listLock);
	const bool open = rgfxSubmitOpen(asks, hasContext, flags, &asked);
	const UInt32 ctx = context;
	IOLockUnlock(listLock);
	Ask ask = {this, asked};
	const bool sharedAsked = (flags & kRgfxSubmitShared) != 0;
	const bool deferAsked = (flags & kRgfxSubmitDeferred) != 0;
	const bool answeredAsked = (flags & kRgfxSubmitAnswered) != 0;
	// One output, and the flags alone, or a shared create's: its key after the flags and two
	// outputs, not deferred besides.
	const bool shaped =
	    sharedAsked ? a->scalarInputCount == 1 + kRgfxSubmitKeyWords && a->scalarOutputCount == 2 &&
	                      !deferAsked
	                : a->scalarInputCount <= 1 && a->scalarOutputCount == 1;
	if (!open || !shaped ||
	    (flags & ~uint64_t{kRgfxSubmitDeferred | kRgfxSubmitShared | kRgfxSubmitAnswered}) != 0 ||
	    (answeredAsked && (deferAsked || sharedAsked)))
		return kIOReturnBadArgument;
	IOMemoryDescriptor *desc = a->structureInputDescriptor;
	UInt64 size = desc ? desc->getLength() : a->structureInputSize;
	if (size < kObjIdOffset + sizeof(UInt64) || size % 8 ||
	    size > ReimsGraphics::kLifecycleMessageMax)
		return kIOReturnBadArgument;
	UInt8 *message = static_cast<UInt8 *>(IOMalloc(size));
	if (!message)
		return kIOReturnNoMemory;
	IOReturn r = kIOReturnSuccess;
	if (desc) {
		r = desc->prepare(kIODirectionOut);
		if (r == kIOReturnSuccess) {
			if (desc->readBytes(0, message, size) != size)
				r = kIOReturnBadArgument;
			desc->complete(kIODirectionOut);
		}
	} else {
		memcpy(message, a->structureInput, size);
	}
	UInt32 type = 0;
	UInt64 objId = 0;
	memcpy(&type, message, sizeof(type));
	memcpy(&objId, message + kObjIdOffset, sizeof(objId));
	// Creates and destroys of the client's own objects only: QUEUE_CREATE goes through its own
	// selector (its rings are checked), CONTEXT_CLOSE is the kext's (RgfxSubmitGate.hpp).
	const bool pipeline = rgfxSubmitIsPipelineCreate(type);
	if (r == kIOReturnSuccess &&
	    (!rgfxSubmitAdmitted(type) || (objId >> RGFX_CONTEXT_OBJ_ID_SHIFT) != ctx ||
	     ((deferAsked || sharedAsked) && !pipeline) ||
	     (answeredAsked && !rgfxSubmitAnsweredAdmitted(type, owner->surfaceHold()))))
		r = kIOReturnBadArgument;
	// An OBJECT_DESTROY of one of the client's command queues is the one accepted message that
	// changes the kext's own tracking: the kext watches the queue's completion ring and lists it.
	// Route it the way QUEUE_DESTROY goes (stop watching, drop it, post the destroy once), so the
	// kext never keeps watching a queue the host has torn down, nor scans a completion ring whose
	// block the client then frees and another process takes. A destroy of any other object names
	// one only the host tracks, and is posted as it is.
	if (r == kIOReturnSuccess && rgfxSubmitRoutesQueueDestroy(type) && destroyQueueIfTracked(objId)) {
		IOFree(message, size);
		a->scalarOutput[0] = 0;
		a->structureOutputSize = 0;
		return kIOReturnSuccess;
	}
	// The region the message names lies in the client's own blocks: a process places its heaps,
	// buffers and library chunks in no one else's memory, nor in the rings or the scanout. Each
	// block stays pinned until the message is posted and answered, so none is freed, and given
	// to another process, between this check and the device carrying the message out.
	RgfxRegionSpan spans[kRgfxMaxRegionSpans];
	RgfxBlockPin pins[kRgfxMaxRegionSpans];
	int pinned = 0;
	int spanCount = r == kIOReturnSuccess ? rgfxRegionSpans(type, message, size, spans) : 0;
	if (spanCount < 0)
		r = kIOReturnBadArgument;
	for (int i = 0; i < spanCount && r == kIOReturnSuccess; i++) {
		if (owner->pinRange(this, spans[i].offset, spans[i].length, &pins[pinned]))
			pinned++;
		else
			r = kIOReturnBadArgument;
	}
	// The answers the client waits for: a pipeline create's reflection, a heap texture size
	// query's SIZE_AND_ALIGN, a sampler create's SAMPLER_STATE and an indirect command buffer
	// create's ICB_STATE (each its resource id), a rate map create's or reset's RATE_MAP_STATE,
	// a rate map query's RATE_MAP_ANSWER, a function handle or table create's
	// FUNCTION_POINTER_STATE, and the
	// COMPLETE of a library create or lookup (a library's last region chunk is its create), of a
	// dynamic library create, of an argument layout, whose layout the device writes into the
	// client's block before it, or of a pages buffer's address query, an RgfxPagesAnswer
	// (IMPORT_ADDRESSES_LATER), or of the ask of a Managed texture's place (MANAGED_PLACE), which
	// make nothing, so none is destroyed behind them; and the
	// COMPLETE of a texture over a pages buffer posted answered (kRgfxSubmitAnswered), which the
	// device gives once the texture is made, so the process writes the buffer only after the make
	// (RgfxSurfaceHold.hpp).
	UInt32 replyType = 0;
	if (pipeline)
		replyType = RGFX_EVT_PIPELINE_REFLECTION;
	else if (type == RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN)
		replyType = RGFX_EVT_SIZE_AND_ALIGN;
	else if (type == RGFX_CMD_SAMPLER_CREATE)
		replyType = RGFX_EVT_SAMPLER_STATE;
	else if (type == RGFX_CMD_ICB_CREATE)
		replyType = RGFX_EVT_ICB_STATE;
	else if (type == RGFX_CMD_RATE_MAP_CREATE || type == RGFX_CMD_RATE_MAP_RESET)
		replyType = RGFX_EVT_RATE_MAP_STATE;
	else if (type == RGFX_CMD_RATE_MAP_QUERY)
		replyType = RGFX_EVT_RATE_MAP_ANSWER;
	else if (type == RGFX_CMD_FUNCTION_HANDLE_CREATE || type == RGFX_CMD_FUNCTION_TABLE_CREATE)
		replyType = RGFX_EVT_FUNCTION_POINTER_STATE;
	else if (type == RGFX_CMD_LIBRARY_CREATE || type == RGFX_CMD_LIBRARY_LOOKUP ||
	         type == RGFX_CMD_ARGUMENT_LAYOUT || type == RGFX_CMD_DYNAMIC_LIBRARY_CREATE ||
	         type == RGFX_CMD_PAGES_BUFFER_ADDRESS || type == RGFX_CMD_MANAGED_TEXTURE_PLACE ||
	         (type == RGFX_CMD_LIBRARY_FROM_REGION && lastLibraryChunk(message, size)) ||
	         answeredAsked)
		replyType = RGFX_EVT_COMPLETE;
	UInt8 reply[ReimsGraphics::kLifecycleReplyMax];
	UInt32 replyLength = 0;
	UInt64 seqno = 0;
	const bool checked = r == kIOReturnSuccess;
	// A deferred create, where a slot is free; with none it is posted and waited for as any. A
	// shared create is deferred where an equal create's answer is kept, which answers it.
	bool deferred = false, sharedHit = false;
	RgfxPipelineReflection kept;
	UInt8 key[kRgfxSubmitKeyWords * sizeof(uint64_t)];
	if (sharedAsked)
		memcpy(key, &a->scalarInput[1], sizeof(key));
	if (checked && (deferAsked || (sharedAsked && owner->findSharedPipeline(key, 0, objId, &kept)))) {
		r = owner->postDeferred(ctx, type, message, static_cast<UInt32>(size), &seqno,
		                        sharedAsked ? key : nullptr);
		deferred = r == kIOReturnSuccess;
		if (r == kIOReturnNoResources)
			r = kIOReturnSuccess;
		if (deferred && sharedAsked) {
			sharedHit = true;
			kept.header.seqno = seqno;
			memcpy(reply, &kept, sizeof(kept));
			replyLength = sizeof(kept);
		}
	}
	if (checked && !deferred && r == kIOReturnSuccess) {
		r = owner->postLifecycle(type, message, static_cast<UInt32>(size), replyType, reply,
		                         sizeof(reply), &replyLength, &seqno, kAnswerWait);
		if (r == kIOReturnSuccess && pipeline)
			owner->learnSharedPipeline(reply, replyLength);
	}
	IOFree(message, size);
	// Posted where postLifecycle answered, or where its wait for the answer ended at the thread's
	// abort (kIOReturnAborted: its process is ending). Whether the context closed since the check:
	// its CONTEXT_CLOSE may then have gone before this create, which the device's close then never
	// dropped.
	const bool unanswered = r == kIOReturnAborted;
	const bool posted = checked && (r == kIOReturnSuccess || unanswered);
	IOLockLock(listLock);
	const bool closedSince = !hasContext || context != ctx;
	IOLockUnlock(listLock);
	if (rgfxSubmitDestroysBehind(type, posted, unanswered, closedSince)) {
		// Not answered, its thread aborted (the client takes the create as failed), or made for a
		// context that has closed: destroy it, so the device keeps nothing of it. The destroy
		// follows the create on the ring, and cancels it where it is still being made. A query or
		// a write into an object makes nothing, so nothing follows.
		RgfxObjectDestroy destroy = {};
		destroy.header.type = RGFX_CMD_OBJECT_DESTROY;
		destroy.obj_id = objId;
		owner->postLifecycle(RGFX_CMD_OBJECT_DESTROY, &destroy, sizeof(destroy), 0, nullptr, 0,
		                     nullptr, nullptr, 0);
	}
	// A deferred create's slot, taken after its context's close dropped the context's: freed
	// too, as no one takes it now. Its own slot alone, by its seqno: a new context may have the
	// number now.
	if (deferred && closedSince)
		owner->forgetDeferred(seqno);
	// A free of a block from here posts its release behind the message (and its destroy).
	for (int i = 0; i < pinned; i++)
		owner->unpinBlock(pins[i]);
	if (r != kIOReturnSuccess)
		return r;
	a->scalarOutput[0] = seqno;
	if (sharedAsked)
		a->scalarOutput[1] = sharedHit ? 1 : 0;
	UInt32 n = replyLength < a->structureOutputSize ? replyLength : a->structureOutputSize;
	if (n && a->structureOutput)
		memcpy(a->structureOutput, reply, n);
	a->structureOutputSize = n;
	return kIOReturnSuccess;
}

// kRgfxAccelMethodSubmitBatch (RgfxUserClientABI.hpp): the client's messages no one waits for
// that name no block (rgfxSubmitBatchSize), of its own objects, onto the control ring in one
// call, each checked as submitMethod checks one, all before any is posted, then posted in their
// order: the runs between its queues' destroys under one hold of the ring each
// (RgfxAccelerator::postRun), and each queue's destroy routed as submitMethod routes it
// (destroyQueueIfTracked) after the run before it. An object made for a context that closed
// since the check is destroyed behind it, as submitMethod does
// (rgfxSubmitDestroysBehind). The count out says how many went: all of them, but where a run met
// a ring that stayed full or a device that stopped. With a queue, its producer and the publish's
// flags in, the queue's ring is published after them once all went, and the second output says
// whether it was (RgfxQueuePublish.hpp).
IOReturn RgfxAcceleratorUserClient::submitBatchMethod(IOExternalMethodArguments *a)
{
	IOLockLock(listLock);
	const bool open = hasContext;
	const UInt32 ctx = context;
	IOLockUnlock(listLock);
	// An inline struct in, in kernel memory already: whole messages back to back.
	const UInt64 size = a->structureInputSize;
	const bool publishes = a->scalarInputCount == 3;
	if (!open || (a->scalarInputCount != 0 && !publishes) ||
	    a->scalarOutputCount != (publishes ? 2u : 1u) || a->structureInputDescriptor ||
	    !a->structureInput || size == 0 || size > kRgfxSubmitBatchBytes ||
	    (publishes && (a->scalarInput[2] & ~static_cast<uint64_t>(kRgfxPublishFlags)) != 0))
		return kIOReturnBadArgument;
	const UInt8 *messages = static_cast<const UInt8 *>(a->structureInput);
	// Each message of a type the batch takes, of that type's size, its obj_id the context's.
	UInt32 count = 0;
	for (UInt64 at = 0; at < size; count++) {
		RgfxMsgHeader header;
		if (size - at < sizeof(header))
			return kIOReturnBadArgument;
		memcpy(&header, messages + at, sizeof(header));
		UInt64 objId = 0;
		if (header.size == 0 || header.size != rgfxSubmitBatchSize(header.type) ||
		    header.size > size - at)
			return kIOReturnBadArgument;
		memcpy(&objId, messages + at + kObjIdOffset, sizeof(objId));
		if ((objId >> RGFX_CONTEXT_OBJ_ID_SHIFT) != ctx)
			return kIOReturnBadArgument;
		at += header.size;
	}
	auto typeAt = [&](UInt64 at) {
		UInt32 type = 0;
		memcpy(&type, messages + at, sizeof(type));
		return type;
	};
	auto sizeAt = [&](UInt64 at) {
		RgfxMsgHeader header;
		memcpy(&header, messages + at, sizeof(header));
		return header.size;
	};
	auto objIdAt = [&](UInt64 at) {
		UInt64 objId = 0;
		memcpy(&objId, messages + at + kObjIdOffset, sizeof(objId));
		return objId;
	};
	UInt32 done = 0, from = 0;
	UInt64 fromAt = 0, at = 0;
	IOReturn r = kIOReturnSuccess;
	for (UInt32 i = 0; i <= count && r == kIOReturnSuccess; i++) {
		if (i < count && !(rgfxSubmitRoutesQueueDestroy(typeAt(at)) && queueListed(objIdAt(at)))) {
			at += sizeAt(at);
			continue;
		}
		UInt32 posted = 0;
		if (i > from)
			r = owner->postRun(0, messages + fromAt, 0, i - from, &posted);
		done += posted;
		if (r == kIOReturnSuccess && i < count) {
			// A queue's, ended as Submit ends it; where another thread ended the queue since the
			// look, posted as it is, as Submit posts it then.
			if (!destroyQueueIfTracked(objIdAt(at))) {
				UInt32 one = 0;
				r = owner->postRun(0, messages + at, 0, 1, &one);
				done += one;
			} else {
				done++;
			}
		}
		if (i < count)
			at += sizeAt(at);
		from = i + 1;
		fromAt = at;
	}
	// The creates posted for a context that closed since the check: its CONTEXT_CLOSE may have
	// gone before them, which the device's close then never dropped.
	IOLockLock(listLock);
	const bool closedSince = !hasContext || context != ctx;
	IOLockUnlock(listLock);
	at = 0;
	for (UInt32 i = 0; i < done && closedSince; i++) {
		if (rgfxSubmitDestroysBehind(typeAt(at), true, false, true)) {
			RgfxObjectDestroy destroy = {};
			destroy.header.type = RGFX_CMD_OBJECT_DESTROY;
			destroy.obj_id = objIdAt(at);
			owner->postLifecycle(RGFX_CMD_OBJECT_DESTROY, &destroy, sizeof(destroy), 0, nullptr,
			                     0, nullptr, nullptr, 0);
		}
		at += sizeAt(at);
	}
	// The queue's buffer after every message, as the bundle would publish it once the call
	// returned; none where any message did not go, which the bundle then decides on.
	if (publishes) {
		a->scalarOutput[1] =
		    r == kIOReturnSuccess && done == count &&
		            publishQueue(a->scalarInput[0], a->scalarInput[1], a->scalarInput[2])
		        ? 1
		        : 0;
	}
	a->scalarOutput[0] = done;
	return kIOReturnSuccess;
}

// kRgfxAccelMethodTakeAnswers (RgfxAccelerator.hpp): the answers to the client's deferred
// pipeline creates the device has given, after waiting for the one asked for, until it is
// answered (kAnswerWait). Always succeeds with what it took, the answers' count out, so none is
// lost on a wait that ended first, at the device's stop or the thread's abort: the caller finds
// whether the one it waited for is among them.
IOReturn RgfxAcceleratorUserClient::takeAnswersMethod(IOExternalMethodArguments *a)
{
	IOLockLock(listLock);
	const bool open = hasContext;
	const UInt32 ctx = context;
	IOLockUnlock(listLock);
	if (!open || a->scalarInputCount != 1 || a->scalarOutputCount != 1 || !a->structureOutput)
		return kIOReturnBadArgument;
	UInt32 length = 0, count = 0;
	owner->takeDeferred(ctx, a->scalarInput[0], kAnswerWait,
	                    static_cast<UInt8 *>(a->structureOutput), a->structureOutputSize, &length,
	                    &count);
	a->scalarOutput[0] = count;
	a->structureOutputSize = length;
	return kIOReturnSuccess;
}

// Whether `queue` is one of the client's open queues.
bool RgfxAcceleratorUserClient::ownsQueue(UInt64 queue)
{
	IOLockLock(listLock);
	bool owns = false;
	for (UInt32 i = 0; i < queueCount && !owns; i++)
		owns = queues[i] == queue;
	IOLockUnlock(listLock);
	return owns;
}

bool RgfxAcceleratorUserClient::queueListed(UInt64 objId)
{
	IOLockLock(listLock);
	bool tracked = objId != 0 && objId == creatingQueue;
	for (UInt32 i = 0; i < queueCount && !tracked; i++)
		tracked = queues[i] == objId;
	IOLockUnlock(listLock);
	return tracked;
}

bool RgfxAcceleratorUserClient::destroyQueueIfTracked(UInt64 objId)
{
	// The destroy of any other object (most of them, posted through submit) is told at once from
	// the list: an id neither listed nor in the making is none of the client's queues, and
	// waits for no create under the queue lock.
	if (!queueListed(objId))
		return false;
	bool found = false;
	// The whole find, remove, unwatch and close under the queue lock, which QUEUE_CREATE watches
	// and lists a queue under, so a create of this id cannot slip between the check and the post.
	// Off the list first, so no surface write or retire named for it is taken from here.
	IOLockLock(queueLock);
	IOLockLock(listLock);
	for (UInt32 i = 0; i < queueCount; i++) {
		if (queues[i] == objId) {
			queues[i] = queues[--queueCount];
			found = true;
			break;
		}
	}
	IOLockUnlock(listLock);
	if (found) {
		dropQueueHeaders(kDropQueue, objId);
		owner->unwatchQueue(this, objId);
		owner->closeQueue(objId);
	}
	IOLockUnlock(queueLock);
	return found;
}

void RgfxAcceleratorUserClient::keepQueueHeader(UInt64 objId, UInt64 block, UInt64 ring)
{
	// Only a ring in a block of the client's own, which its free names (a shared surface's block
	// or a granted scanout goes another way), and whose offset is a doorbell id.
	if (ring > UINT32_MAX || !owner->ownsBlock(this, block))
		return;
	volatile UInt8 *header = nullptr;
	IOMemoryMap *map = owner->mapRingHeader(ring, &header);
	if (!map)
		return;
	const RgfxQueueHeader<IOMemoryMap> entry = {objId, block, static_cast<UInt32>(ring), map,
	                                            header};
	IOLockLock(listLock);
	const bool kept = rgfxQueueHeaderAdd(queueHeaders, entry);
	IOLockUnlock(listLock);
	if (!kept)
		map->release();
}

void RgfxAcceleratorUserClient::dropQueueHeaders(QueueHeaderDrop which, UInt64 key)
{
	IOMemoryMap *maps[kQueueHeaders];
	IOLockLock(listLock);
	const UInt32 n = which == kDropQueue   ? rgfxQueueHeaderDrop(queueHeaders, key, maps)
	                 : which == kDropBlock ? rgfxQueueHeaderDropBlock(queueHeaders, key, maps)
	                                       : rgfxQueueHeaderDropAll(queueHeaders, maps);
	IOLockUnlock(listLock);
	for (UInt32 i = 0; i < n; i++)
		maps[i]->release();
}

namespace {
// A kept submission ring header's fields, as the bundle's publish touches them.
struct KeptRing {
	volatile UInt8 *header;
	void storeProducer(uint64_t producer)
	{
		__atomic_store_n(reinterpret_cast<volatile UInt64 *>(
		                     header + __builtin_offsetof(RgfxRingHeader, producer)),
		                 producer, __ATOMIC_RELEASE);
	}
	void fullFence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
	uint32_t consumerIdle()
	{
		return __atomic_load_n(reinterpret_cast<const volatile UInt32 *>(
		                           header + __builtin_offsetof(RgfxRingHeader, consumer_idle)),
		                       __ATOMIC_ACQUIRE);
	}
};
} // namespace

bool RgfxAcceleratorUserClient::publishQueue(UInt64 objId, UInt64 producer, UInt64 flags)
{
	bool kept = false, ring = false;
	UInt32 word = 0, page = kRgfxNoDoorbellPage;
	// Under the list lock, which every drop of a header takes, so the header is the queue's,
	// in a block of the client's, for the whole publish.
	IOLockLock(listLock);
	if (const RgfxQueueHeader<IOMemoryMap> *q = rgfxQueueHeaderFind(queueHeaders, objId)) {
		KeptRing r = {q->header};
		kept = true;
		ring = rgfxQueuePublish(r, q->ring, producer, flags, &word);
		page = doorbellPage;
	}
	IOLockUnlock(listLock);
	// The doorbell as the bundle writes it, out of the lock: at the context's doorbell page,
	// where the host routes the queue's plain doorbell then, or as its doorbell call does
	// (doorbellMethod).
	if (ring) {
		if (page != kRgfxNoDoorbellPage)
			owner->ringDoorbellPage(page, word);
		else
			owner->ringDoorbell(word);
	}
	return kept;
}

// kRgfxAccelMethodSurfaceWrites (RgfxUserClientABI.hpp): the surfaces a command buffer of one of
// the client's queues writes, whose CPU locks wait for it from here.
IOReturn RgfxAcceleratorUserClient::surfaceWritesMethod(IOExternalMethodArguments *a)
{
	if (!hasContext || a->scalarInputCount != 0 || a->scalarOutputCount != 0)
		return kIOReturnBadArgument;
	IOMemoryDescriptor *desc = a->structureInputDescriptor;
	UInt64 size = desc ? desc->getLength() : a->structureInputSize;
	if (size < 3 * sizeof(UInt64) || size % sizeof(UInt64) || size > kMaxSurfaceWritesBytes)
		return kIOReturnBadArgument;
	UInt64 *words = static_cast<UInt64 *>(IOMalloc(size));
	if (!words)
		return kIOReturnNoMemory;
	IOReturn r = kIOReturnSuccess;
	if (desc) {
		r = desc->prepare(kIODirectionOut);
		if (r == kIOReturnSuccess) {
			if (desc->readBytes(0, words, size) != size)
				r = kIOReturnBadArgument;
			desc->complete(kIODirectionOut);
		}
	} else {
		memcpy(words, a->structureInput, size);
	}
	const UInt64 count = r == kIOReturnSuccess ? words[2] : 0;
	if (r == kIOReturnSuccess && (count != (size / sizeof(UInt64) - 3) / 2 ||
	                              size != (3 + 2 * count) * sizeof(UInt64) || !ownsQueue(words[0])))
		r = kIOReturnBadArgument;
	if (r == kIOReturnSuccess) {
		owner->noteSurfaceWrites(this, task, words[0], words[1], words + 3,
		                         static_cast<UInt32>(count));
	} else {
		// A refused naming leaves its surfaces' locks waiting for nothing: the first few say so.
		static UInt32 refusalsLogged;
		if (__atomic_fetch_add(&refusalsLogged, 1, __ATOMIC_RELAXED) < 8) {
			char name[32] = {};
			proc_name(proc_selfpid(), name, sizeof(name));
			IOLog("RgfxAccelerator: %s[%d]'s naming of a command buffer's surface writes "
			      "(%llu bytes) is refused (0x%x): their locks do not wait for them\n",
			      name, proc_selfpid(), size, r);
		}
	}
	IOFree(words, size);
	return r;
}

// kRgfxAccelMethodWaitCompletions (RgfxUserClientABI.hpp): the bundle's completion thread
// sleeps here, interruptibly, until a completion ring of the client's holds records for it.
IOReturn RgfxAcceleratorUserClient::waitCompletionsMethod(IOExternalMethodArguments *a)
{
	if ((a->scalarInputCount != 1 && a->scalarInputCount != 2) || a->scalarOutputCount != 1)
		return kIOReturnBadArgument;
	// The GPU time the bundle hands over (kRgfxKextFeatureGpuTime), charged before the wait and
	// before the spin lock, under which nothing may allocate or call out.
	if (a->scalarInputCount == 2)
		chargeGpu(a->scalarInput[1]);
	if (owner)
		owner->publishVectorCounts();
	IOReturn r = kIOReturnSuccess;
	// As IOWorkLoop's thread waits for its interrupt sources' signal: the wait is asserted under
	// the spin lock the wakers take, then the thread blocks with the lock dropped, so a wake
	// between the two ends the block at once, and none is lost.
	IOInterruptState is = IOSimpleLockLockDisableInterrupt(completionSpin);
	while (completionCount == a->scalarInput[0] && !completionsClosed) {
		wait_result_t woke = assert_wait(&completionCount, THREAD_ABORTSAFE);
		IOSimpleLockUnlockEnableInterrupt(completionSpin, is);
		if (woke == THREAD_WAITING)
			woke = thread_block(THREAD_CONTINUE_NULL);
		is = IOSimpleLockLockDisableInterrupt(completionSpin);
		if (woke != THREAD_AWAKENED) {
			r = kIOReturnAborted;
			break;
		}
	}
	if (completionsClosed)
		r = kIOReturnNotOpen;
	a->scalarOutput[0] = completionCount;
	IOSimpleLockUnlockEnableInterrupt(completionSpin, is);
	return r;
}

void RgfxAcceleratorUserClient::chargeGpu(uint64_t ns)
{
	if (ns == 0 || !rgfxGpuTimeRelease(version_major))
		return;
	const uint64_t now = rgfxUptimeNs();
	ns = rgfxGpuCharge(ns, now, &gpuChargedUntilNs);
	if (ns == 0)
		return;
	rgfxChargeThreadGpu(ns);
	OSAddAtomic64(static_cast<SInt64>(ns), &gpuChargedNs);
	if (owner)
		owner->addGpuBusy(ns);
	if (gpuLastPublishNs != 0 && now - gpuLastPublishNs < kRgfxAppUsagePeriodNs)
		return;
	gpuLastPublishNs = now;
	// AppUsage, as Apple's IOGPU clients publish it: the API and the GPU time it took.
	OSDictionary *usage = OSDictionary::withCapacity(3);
	OSArray *apps = OSArray::withCapacity(1);
	OSString *api = OSString::withCString("Metal");
	OSNumber *total = OSNumber::withNumber(static_cast<unsigned long long>(gpuChargedNs), 64);
	OSNumber *last = OSNumber::withNumber(static_cast<unsigned long long>(now), 64);
	if (usage && apps && api && total && last) {
		usage->setObject("API", api);
		usage->setObject("accumulatedGPUTime", total);
		usage->setObject("lastSubmittedTime", last);
		apps->setObject(usage);
		setProperty("AppUsage", apps);
	}
	OSSafeReleaseNULL(last);
	OSSafeReleaseNULL(total);
	OSSafeReleaseNULL(api);
	OSSafeReleaseNULL(apps);
	OSSafeReleaseNULL(usage);
}

void RgfxAcceleratorUserClient::wakeCompletions()
{
	IOInterruptState is = IOSimpleLockLockDisableInterrupt(completionSpin);
	completionCount++;
	thread_wakeup(&completionCount);
	IOSimpleLockUnlockEnableInterrupt(completionSpin, is);
}

bool RgfxAcceleratorUserClient::beginAsk(UInt32 *ctx)
{
	IOLockLock(listLock);
	const bool begun = rgfxAskBegin(asks, hasContext);
	*ctx = context;
	IOLockUnlock(listLock);
	return begun;
}

OSObject *RgfxAcceleratorUserClient::lookupSurfaceOfProcess(uint32_t surfaceId, bool *asked)
{
	UInt32 ctx = 0;
	Ask ask = {this, beginAsk(&ctx)};
	*asked = ask.begun && owner;
	return *asked ? rgfxSurfaceLocksLookup(owner, task, surfaceId) : nullptr;
}

void RgfxAcceleratorUserClient::endAsk()
{
	IOLockLock(listLock);
	if (rgfxAskEnd(asks))
		IOLockWakeup(listLock, &asks, false);
	IOLockUnlock(listLock);
}

void RgfxAcceleratorUserClient::releaseContext()
{
	if (!queueLock)
		return;
	// The completion waiters return, and no ring of the client's wakes it any more.
	IOInterruptState is = IOSimpleLockLockDisableInterrupt(completionSpin);
	completionsClosed = true;
	thread_wakeup(&completionCount);
	IOSimpleLockUnlockEnableInterrupt(completionSpin, is);
	// The asks in flight end first, and none begins from here (RgfxAskGate.hpp): what each made
	// is the context's, which the close lets go of below. Out of the queue lock, which a queue's
	// create, one of them, takes.
	IOLockLock(listLock);
	const uint64_t drainFrom = mach_absolute_time();
	const UInt32 inFlight = rgfxAskClose(asks);
	while (!rgfxAskDrained(asks))
		IOLockSleep(listLock, &asks, THREAD_UNINT);
	const UInt32 most = asks.most, asked = context;
	const bool opened = hasContext;
	IOLockUnlock(listLock);
	if (opened && (inFlight || most > 1)) {
		uint64_t ns = 0;
		absolutetime_to_nanoseconds(mach_absolute_time() - drainFrom, &ns);
		IOLog("RgfxAccelerator: context %u: %u asks at once at most; its close waited %llu us "
		      "for %u in flight\n",
		      asked, most, ns / 1000, inFlight);
	}
	IOLockLock(queueLock);
	// Closed to the readers first, before its CONTEXT_CLOSE is posted: a submit that finds it
	// open posts behind the close only to find it closed after (rgfxSubmitDestroysBehind), and
	// no surface write or retire is taken for its queues, whose writes the unwatch forgets. The
	// list's entries stay for the closes below: no create or destroy runs under the queue lock.
	IOLockLock(listLock);
	const bool had = hasContext;
	const UInt32 listed = queueCount;
	hasContext = false;
	queueCount = 0;
	IOLockUnlock(listLock);
	// The kext publishes on none of its rings from here (RgfxQueuePublish.hpp).
	dropQueueHeaders(kDropAll, 0);
	// The process reaches nothing of the region from here on: its window goes before anything
	// it held is freed, and given to another process. Its doorbell page goes with it: no ring is
	// published on from here.
	closeWindow();
	closeDoorbellPage();
	// Its pool blocks go out of the process too, before the CONTEXT_CLOSE that gives them back.
	closePoolBlocks();
	RgfxAccelerator *accel = owner;
	// Under the queue lock, which a QUEUE_CREATE watches its ring under, so none is left.
	if (accel)
		accel->unwatchClient(this);
	if (!had || !accel) {
		IOLockUnlock(queueLock);
		return;
	}
	for (UInt32 i = 0; i < listed; i++)
		accel->closeQueue(queues[i]);
	// What the context held goes only once the device has answered the close: it then holds
	// nothing of it, maps none of its resource ids or GPU addresses to an object, and the
	// context's command buffers have finished. A close answered late lets go of it then.
	int32_t late = -1;
	accel->holdBlocks(this);
	const RgfxAccelerator::CloseAnswer closed =
	    accel->closeContext(context, firstUnit, units, &late);
	// Its deferred creates' answers, taken by no one now; a waiter for one returns.
	accel->dropDeferred(context);
	switch (closed) {
	case RgfxAccelerator::kCloseAnswered:
		accel->freeIdChunks(this);
		accel->freeBlocks(this);
		accel->dropSurfaceBlocks(this, true);
		break;
	case RgfxAccelerator::kCloseLate:
		accel->parkClose(this, late);
		break;
	case RgfxAccelerator::kCloseRefused:
		accel->keepIdChunks(this);
		accel->keepBlocks(this);
		accel->dropSurfaceBlocks(this, false);
		break;
	}
	accel->revokeGrants(this);
	IOLockUnlock(queueLock);
	// The device dropped this context's objects at its close: a block whose release it refused
	// because an object lay in it may now be free to go.
	if (closed == RgfxAccelerator::kCloseAnswered)
		accel->retryRefusedBlocks();
}

// kRgfxAccelMethodPoolTake (RgfxUserClientABI.hpp, RgfxPoolBlocks.hpp): a block of the Shared
// pool, mapped into the process and listed as the client's. An ask, so no block is listed for a
// context releaseContext has closed: the close takes every listed block out of the process.
IOReturn RgfxAcceleratorUserClient::poolTakeMethod(IOExternalMethodArguments *a)
{
	// Four outputs from a bundle that asks for the block's GPU address too
	// (kRgfxKextFeaturePoolAddresses), three from one before it.
	if (a->scalarInputCount != 1 || (a->scalarOutputCount != 3 && a->scalarOutputCount != 4))
		return kIOReturnBadArgument;
	UInt32 ctx = 0;
	Ask ask = {this, beginAsk(&ctx)};
	if (!ask.begun)
		return kIOReturnBadArgument;
	RgfxHeldPoolBlock block = {};
	UInt64 gpuAddress = 0;
	IOReturn r = owner->takePoolBlock(ctx, task, a->scalarInput[0], &block, &gpuAddress);
	if (r != kIOReturnSuccess)
		return r;
	IOMemoryMap *map = static_cast<IOMemoryMap *>(block.map);
	const UInt64 address = map->getAddress();
	IOLockLock(listLock);
	// Grown where full, under the list's lock: an allocation of a few KiB, no wait for the device.
	bool listed = false;
	const uint32_t to = rgfxPoolBlocksGrowTo(poolBlocks);
	if (to == poolBlocks.capacity) {
		listed = rgfxPoolBlocksAdd(poolBlocks, block.offset, block.length, map);
	} else if (to) {
		auto *grown = static_cast<RgfxHeldPoolBlock *>(IOMalloc(to * sizeof(RgfxHeldPoolBlock)));
		if (grown) {
			const uint32_t had = poolBlocks.capacity;
			if (RgfxHeldPoolBlock *old = rgfxPoolBlocksGrow(poolBlocks, grown, to))
				IOFree(old, had * sizeof(RgfxHeldPoolBlock));
			listed = rgfxPoolBlocksAdd(poolBlocks, block.offset, block.length, map);
		}
	}
	const uint32_t held = poolBlocks.count;
	IOLockUnlock(listLock);
	if (!listed) {
		IOLog("RgfxAccelerator: context %u's pool block of 0x%llx bytes at 0x%llx is not listed "
		      "(%u held): it is given back\n",
		      ctx, block.length, block.offset, held);
		map->unmap();
		map->release();
		owner->givePoolBlock(ctx, block.offset, block.length);
		return kIOReturnNoResources;
	}
	a->scalarOutput[0] = address;
	a->scalarOutput[1] = block.offset;
	a->scalarOutput[2] = block.length;
	if (a->scalarOutputCount == 4)
		a->scalarOutput[3] = gpuAddress;
	return kIOReturnSuccess;
}

// kRgfxAccelMethodPoolGive (RgfxUserClientABI.hpp): the client's block goes off its list and out
// of the process before its POOL_GIVE is posted, so the host never takes back a block a process
// maps. An ask, as a take is, so the close never posts its CONTEXT_CLOSE between the two.
IOReturn RgfxAcceleratorUserClient::poolGiveMethod(IOExternalMethodArguments *a)
{
	if (a->scalarInputCount != 1 || a->scalarOutputCount != 0)
		return kIOReturnBadArgument;
	UInt32 ctx = 0;
	Ask ask = {this, beginAsk(&ctx)};
	if (!ask.begun)
		return kIOReturnBadArgument;
	RgfxHeldPoolBlock block = {};
	IOLockLock(listLock);
	const bool found = rgfxPoolBlocksTake(poolBlocks, a->scalarInput[0], &block);
	IOLockUnlock(listLock);
	if (!found)
		return kIOReturnNotFound;
	IOMemoryMap *map = static_cast<IOMemoryMap *>(block.map);
	map->unmap();
	map->release();
	return owner->givePoolBlock(ctx, block.offset, block.length);
}

// kRgfxAccelMethodPrivateTake (RgfxUserClientABI.hpp, RgfxPoolBlocks.hpp): a Private block's GPU
// address and length. An ask, so the close never posts its CONTEXT_CLOSE before the take, whose
// block the close then gives back.
IOReturn RgfxAcceleratorUserClient::privateTakeMethod(IOExternalMethodArguments *a)
{
	if (a->scalarInputCount != 1 || a->scalarOutputCount != 2)
		return kIOReturnBadArgument;
	UInt32 ctx = 0;
	Ask ask = {this, beginAsk(&ctx)};
	if (!ask.begun)
		return kIOReturnBadArgument;
	UInt64 gpuAddress = 0;
	UInt64 length = 0;
	IOReturn r = owner->takePrivateBlock(ctx, a->scalarInput[0], &gpuAddress, &length);
	if (r != kIOReturnSuccess)
		return r;
	a->scalarOutput[0] = gpuAddress;
	a->scalarOutput[1] = length;
	return kIOReturnSuccess;
}

// kRgfxAccelMethodPrivateGive (RgfxUserClientABI.hpp): the block's PRIVATE_GIVE, which the host
// checks against the context's blocks. An ask, as a take is, so the close never posts its
// CONTEXT_CLOSE between the process's last destroys and the give.
IOReturn RgfxAcceleratorUserClient::privateGiveMethod(IOExternalMethodArguments *a)
{
	if (a->scalarInputCount != 2 || a->scalarOutputCount != 0)
		return kIOReturnBadArgument;
	UInt32 ctx = 0;
	Ask ask = {this, beginAsk(&ctx)};
	if (!ask.begun)
		return kIOReturnBadArgument;
	return owner->givePrivateBlock(ctx, a->scalarInput[0], a->scalarInput[1]);
}

void RgfxAcceleratorUserClient::closePoolBlocks()
{
	if (!listLock)
		return;
	UInt32 closed = 0;
	UInt64 bytes = 0;
	for (;;) {
		RgfxHeldPoolBlock block = {};
		IOLockLock(listLock);
		const bool any = rgfxPoolBlocksTakeAny(poolBlocks, &block);
		IOLockUnlock(listLock);
		if (!any)
			break;
		IOMemoryMap *map = static_cast<IOMemoryMap *>(block.map);
		map->unmap();
		map->release();
		closed++;
		bytes += block.length;
	}
	if (closed)
		IOLog("RgfxAccelerator: context %u: %u pool blocks of 0x%llx bytes in all go with its "
		      "close\n",
		      context, closed, bytes);
}

// kRgfxAccelMethodCpuPats (RgfxUserClientABI.hpp): every online CPU's PAT, each read by its CPU
// into its own entry of a record sized to the kernel's CPU count (RgfxPat.hpp), for an
// administrator's process, as the read stops every CPU for a moment.
IOReturn RgfxAcceleratorUserClient::cpuPatsMethod(IOExternalMethodArguments *a)
{
#if defined(__x86_64__)
	if (a->scalarInputCount != 0 || a->scalarOutputCount != 3 || a->structureInputSize != 0 ||
	    a->structureOutputDescriptor || a->structureOutputSize % sizeof(uint64_t) != 0 ||
	    (a->structureOutputSize && !a->structureOutput))
		return kIOReturnBadArgument;
	if (IOUserClient::clientHasPrivilege(current_task(), kIOClientPrivilegeAdministrator) !=
	    kIOReturnSuccess)
		return kIOReturnNotPrivileged;
	const uint32_t count = rgfxPatCpuCount();
	const vm_size_t bytes = count * sizeof(uint64_t);
	uint64_t *pats = count ? static_cast<uint64_t *>(IOMalloc(bytes)) : nullptr;
	if (!pats)
		return kIOReturnNoMemory;
	RgfxCpuPats record = {pats, count, 0, 0};
	rgfxPatRead(&record);
	const uint32_t fit = static_cast<uint32_t>(a->structureOutputSize / sizeof(uint64_t));
	const uint32_t words = fit < count ? fit : count;
	if (words)
		memcpy(a->structureOutput, pats, words * sizeof(uint64_t));
	a->structureOutputSize = static_cast<uint32_t>(words * sizeof(uint64_t));
	a->scalarOutput[0] = record.answered;
	a->scalarOutput[1] = count;
	a->scalarOutput[2] = record.outside;
	IOFree(pats, bytes);
	return kIOReturnSuccess;
#else
	return kIOReturnUnsupported;
#endif
}

// kRgfxAccelMethodDeviceInfo (RgfxUserClientABI.hpp): the device info the host wrote, read from
// the region for the process, which maps no page of it; with the video caps after it
// (RGFX_VIDEO_CAPS_OFFSET) where the output has room for both.
IOReturn RgfxAcceleratorUserClient::deviceInfoMethod(IOExternalMethodArguments *a)
{
	// Larger than a message's inline bytes, it comes out through a descriptor, which IOKit
	// sizes apart from the inline output.
	const UInt64 outSize = a->structureOutputDescriptor ? a->structureOutputDescriptorSize
	                                                    : a->structureOutputSize;
	static_assert(RGFX_VIDEO_CAPS_OFFSET == RGFX_DEVICE_INFO_OFFSET + sizeof(RgfxDeviceInfo),
	              "the video caps follow the device info");
	const UInt64 size = sizeof(RgfxDeviceInfo) + sizeof(RgfxVideoCaps);
	if (a->scalarInputCount != 0 || a->scalarOutputCount != 0 || a->structureInputSize != 0 ||
	    (outSize != sizeof(RgfxDeviceInfo) && outSize != size))
		return kIOReturnBadArgument;
	const void *info = nullptr;
	IOMemoryMap *map = owner->mapDeviceInfo(outSize, &info);
	if (!map)
		return kIOReturnNoResources;
	// The descriptor where there is one: the inline buffer is there too, but holds less.
	IOReturn r = kIOReturnSuccess;
	if (IOMemoryDescriptor *desc = a->structureOutputDescriptor) {
		r = desc->prepare(kIODirectionIn);
		if (r == kIOReturnSuccess) {
			if (desc->writeBytes(0, info, outSize) != outSize)
				r = kIOReturnBadArgument;
			desc->complete(kIODirectionIn);
		}
	} else if (a->structureOutput && a->structureOutputSize == outSize) {
		memcpy(a->structureOutput, info, outSize);
	} else {
		r = kIOReturnBadArgument;
	}
	map->release();
	return r;
}
