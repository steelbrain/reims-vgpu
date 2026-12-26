/*
 * RgfxAcceleratorUserClient's window (RgfxAcceleratorUserClient.hpp): the one range of the
 * process's address space where the client's part of the region lies, each byte at the window's
 * base plus its region offset, as the bundle reaches it.
 *
 * The window is the region's size, made at the context's open over memory of the client's own:
 * a pageable buffer, mapped read-only anywhere in the process and nowhere else, which holds no
 * page until the process reads one there and then reads zeros. The buffer is purgeable, and never
 * made volatile, so the process's footprint grows by the window's pages it reads, and not by the
 * region's size at the open (RgfxWindowSpans.hpp, kRgfxWindowMemoryOptions, says why); the
 * region's spans are device memory, which no footprint counts. The process sees the region only
 * where the kext maps it in, over the window at the span's own offset (mapSpan): its blocks
 * and the shared blocks of the surface planes it holds. The kext maps a
 * span in before the process learns of it, and maps the window's own memory back over it,
 * read-only, before the span can go to anyone else (unmapSpan): a released span reads zeros and
 * a write there faults. So a process never maps a byte of the region that is not its own: no
 * ring, no device page, no other process's block.
 *
 * Placing a mapping at a fixed address takes IOKit's overwrite mapping, which IOKit never takes
 * down itself (an overwrite mapping made no room, so its unmap frees none, read from the public
 * xnu source: IOMemoryDescriptor::doUnmap). So each span's mapping is let go of as soon as it is
 * made, and only another overwrite mapping takes it back. The window's own mapping is an
 * ordinary one: letting it go at the close (closeWindow) frees the whole range, every span in it
 * with it, before the context's blocks are freed.
 *
 * Where the device goes while the process holds its connection (its PCI function pulled out), the
 * release hands the window to the process as it is (leaveMappings), every span still mapped in,
 * with the pool blocks and the doorbell page: a send right of the task's holds each mapping until
 * the process exits. IOKit lets go of a terminated client while its process runs on, and the
 * process goes on reading and writing its blocks and surfaces' shared blocks, as at a commit or a
 * texture's release WindowServer makes before it learns the device is gone: a range let go of
 * under it would fault it. The device is spent for the boot, so no span goes to anyone else.
 *
 * The context's doorbell page (openDoorbellPage) lies apart from the window, mapped anywhere in
 * the process, uncached: one page of BAR 4, not of the region, which holds nothing but the
 * context's own doorbell (RgfxDoorbellPages.hpp). It goes at the release with the window, and is
 * unbound before another context is given it.
 *
 * Every failure fails the asking op with an IOReturn: nothing here panics or stops the device.
 *
 * Our own code; it names only SDK-public IOKit calls.
 */

#include "RgfxAcceleratorUserClient.hpp"
#include "RgfxPoolBlocks.hpp"
#include "RgfxWindowSpans.hpp"

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <kern/clock.h>

static_assert(kRgfxWindowDirectionInOut == kIODirectionInOut, "the window's direction");
static_assert(kRgfxWindowPageable == kIOMemoryPageable, "the window's pageable bit");
static_assert(kRgfxWindowPurgeable == kIOMemoryPurgeable, "the window's purgeable bit");

namespace {
UInt64 nanosecondsSince(UInt64 start)
{
	UInt64 ns = 0;
	absolutetime_to_nanoseconds(mach_absolute_time() - start, &ns);
	return ns;
}
} // namespace

IOReturn RgfxAcceleratorUserClient::openWindow()
{
	if (!owner || !windowLock)
		return kIOReturnNotReady;
	IOLockLock(windowLock);
	if (windowMap) {
		IOLockUnlock(windowLock);
		return kIOReturnSuccess;
	}
	const UInt64 size = owner->windowSpan() & ~(kRgfxWindowPage - 1);
	// Made here, on the process's thread, so the process owns it and its footprint counts the
	// pages it reads there (RgfxWindowSpans.hpp).
	IOBufferMemoryDescriptor *memory = size ? IOBufferMemoryDescriptor::inTaskWithOptions(
	                                              TASK_NULL, kRgfxWindowMemoryOptions, size,
	                                              kRgfxWindowPage)
	                                        : nullptr;
	IOMemoryMap *map =
	    memory ? memory->createMappingInTask(task, 0, kIOMapAnywhere | kIOMapReadOnly, 0, size)
	           : nullptr;
	if (!map) {
		IOLockUnlock(windowLock);
		OSSafeReleaseNULL(memory);
		IOLog("RgfxAccelerator: no window of 0x%llx bytes for the context\n", size);
		return kIOReturnNoMemory;
	}
	windowMemory = memory;
	windowMap = map;
	windowBase = map->getAddress();
	windowSize = size;
	IOLockUnlock(windowLock);
	return kIOReturnSuccess;
}

void RgfxAcceleratorUserClient::closeWindow()
{
	if (!windowLock)
		return;
	IOLockLock(windowLock);
	IOMemoryMap *map = windowMap;
	IOBufferMemoryDescriptor *memory = windowMemory;
	windowMap = nullptr;
	windowMemory = nullptr;
	windowBase = 0;
	windowSize = 0;
	// The window's range goes, every span mapped in it with it.
	OSSafeReleaseNULL(map);
	OSSafeReleaseNULL(memory);
	const UInt64 n = grants, ns = grantNs, most = grantMaxNs, r = revokes, rns = revokeNs,
	             rmost = revokeMaxNs;
	grants = grantNs = grantMaxNs = revokes = revokeNs = revokeMaxNs = 0;
	IOLockUnlock(windowLock);
	if (n || r)
		IOLog("RgfxAccelerator: context %u's window: %llu spans mapped in (%llu us, max %llu us a "
		      "span), %llu taken back (%llu us, max %llu us a span)\n",
		      context, n, ns / 1000, most / 1000, r, rns / 1000, rmost / 1000);
}

void RgfxAcceleratorUserClient::leaveMappings()
{
	if (!windowLock || !listLock)
		return;
	IOLockLock(windowLock);
	IOMemoryMap *window = windowMap;
	IOBufferMemoryDescriptor *memory = windowMemory;
	windowMap = nullptr;
	windowMemory = nullptr;
	windowBase = 0;
	windowSize = 0;
	IOLockUnlock(windowLock);
	IOLockLock(listLock);
	IOMemoryMap *doorbell = doorbellMap;
	doorbellPage = kRgfxNoDoorbellPage;
	doorbellMap = nullptr;
	doorbellAddress = 0;
	IOLockUnlock(listLock);
	// A send right of the task's to each mapping holds it, and the mapping its memory; each
	// export consumes the client's reference. A task already past its exit takes none, and the
	// mapping then goes with the reference.
	io_object_t name = 0;
	OSSafeReleaseNULL(memory);
	if (window)
		exportObjectToClient(task, window, &name);
	if (doorbell)
		exportObjectToClient(task, doorbell, &name);
	UInt32 blocks = 0;
	for (;;) {
		RgfxHeldPoolBlock block = {};
		IOLockLock(listLock);
		const bool any = rgfxPoolBlocksTakeAny(poolBlocks, &block);
		IOLockUnlock(listLock);
		if (!any)
			break;
		exportObjectToClient(task, static_cast<IOMemoryMap *>(block.map), &name);
		blocks++;
	}
	if (window || doorbell || blocks)
		IOLog("RgfxAccelerator: context %u: the device went: its window (%s), its doorbell page "
		      "(%s) and %u pool blocks stay mapped in the process until it exits\n",
		      context, window ? "mapped" : "none", doorbell ? "mapped" : "none", blocks);
}

void RgfxAcceleratorUserClient::openDoorbellPage()
{
	IOMemoryMap *map = nullptr;
	const UInt32 page = owner ? owner->openDoorbellPage(context, task, &map) : kRgfxNoDoorbellPage;
	IOLockLock(listLock);
	doorbellPage = page;
	doorbellMap = map;
	doorbellAddress = map ? map->getAddress() : 0;
	IOLockUnlock(listLock);
}

void RgfxAcceleratorUserClient::closeDoorbellPage()
{
	if (!listLock)
		return;
	IOLockLock(listLock);
	const UInt32 page = doorbellPage;
	IOMemoryMap *map = doorbellMap;
	doorbellPage = kRgfxNoDoorbellPage;
	doorbellMap = nullptr;
	doorbellAddress = 0;
	IOLockUnlock(listLock);
	// Out of the process first; then unbound, and given back to the next context's open.
	OSSafeReleaseNULL(map);
	if (page != kRgfxNoDoorbellPage && owner)
		owner->closeDoorbellPage(page);
}

IOReturn RgfxAcceleratorUserClient::mapSpan(UInt64 offset, UInt64 length, bool writeCombined)
{
	if (!windowLock)
		return kIOReturnNotReady;
	// A write-combined span from the region's descriptor of its own, and every other span from
	// the region's (RgfxAccelerator::copyWriteCombinedRegion says why); where the first is
	// missing, as on arm64 (RgfxRegionMapping.hpp), the span is mapped write-back. A span from
	// RGFX_SCANOUTS_OFFSET, a scanout of display 1 and up, is BAR 5's, write-back.
	const bool tail = offset >= RGFX_SCANOUTS_OFFSET;
	IODeviceMemory *region = nullptr;
	if (owner && tail)
		region = owner->copyScanouts();
	else if (owner && writeCombined)
		region = owner->copyWriteCombinedRegion();
	const bool combined = !tail && region != nullptr;
	if (!region && !tail)
		region = owner ? owner->copyRegion() : nullptr;
	if (!region)
		return kIOReturnNotReady;
	const UInt64 from = tail ? offset - RGFX_SCANOUTS_OFFSET : offset;
	IOReturn r = kIOReturnSuccess;
	IOLockLock(windowLock);
	if (!windowMap) {
		r = kIOReturnNotOpen;
	} else if (!rgfxWindowSpan(windowSize, offset, length) || from + length > region->getLength()) {
		r = kIOReturnBadArgument;
	} else {
		const UInt64 start = mach_absolute_time();
		// The region's bytes over the window's: write-back as asked, which xnu's x86-64 pmap
		// maps through the guest PAT's entry 2 for a page it does not manage (PCD), write-back
		// as the kext set it (RgfxPat.hpp), and its arm64 pmap maps Normal write-back; or
		// write-combined (PCD and PAT, the guest PAT's WC).
		const IOOptionBits cache = combined ? kIOMapWriteCombineCache : kIOMapCopybackCache;
		IOMemoryMap *map = region->createMappingInTask(task, windowBase + offset,
		                                               kIOMapOverwrite | cache, from, length);
		if (map) {
			// The mapping stays: an overwrite mapping is never taken down by its release.
			map->release();
			grants++;
			const UInt64 took = nanosecondsSince(start);
			grantNs += took;
			if (took > grantMaxNs)
				grantMaxNs = took;
		} else {
			r = kIOReturnNoMemory;
		}
	}
	IOLockUnlock(windowLock);
	region->release();
	if (r != kIOReturnSuccess && r != kIOReturnNotOpen)
		IOLog("RgfxAccelerator: context %u: 0x%llx bytes at 0x%llx not mapped in: 0x%x\n",
		      context, length, offset, r);
	return r;
}

void RgfxAcceleratorUserClient::unmapSpan(UInt64 offset, UInt64 length)
{
	if (!windowLock)
		return;
	IOLockLock(windowLock);
	if (windowMap && rgfxWindowSpan(windowSize, offset, length)) {
		const UInt64 start = mach_absolute_time();
		// The window's own bytes, read-only, back over the span.
		IOMemoryMap *map = windowMemory->createMappingInTask(
		    task, windowBase + offset, kIOMapOverwrite | kIOMapReadOnly, offset, length);
		if (map) {
			map->release();
			revokes++;
			const UInt64 took = nanosecondsSince(start);
			revokeNs += took;
			if (took > revokeMaxNs)
				revokeMaxNs = took;
		} else {
			// The span stays mapped, and the process could reach what goes there next: its
			// window goes instead, and the process reaches nothing of the region from now on.
			IOLog("RgfxAccelerator: context %u: 0x%llx bytes at 0x%llx not taken back: the "
			      "window goes\n",
			      context, length, offset);
			IOMemoryMap *window = windowMap;
			IOBufferMemoryDescriptor *memory = windowMemory;
			windowMap = nullptr;
			windowMemory = nullptr;
			windowBase = 0;
			windowSize = 0;
			OSSafeReleaseNULL(window);
			OSSafeReleaseNULL(memory);
		}
	}
	IOLockUnlock(windowLock);
}
