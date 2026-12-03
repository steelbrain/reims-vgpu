/*
 * RgfxSharedTextures: the textures one process hands another by a token IOSurface
 * (RgfxSharedTextureNames.hpp): the accelerator's export and import of a name, the table of the
 * names it gave, and the device caches it watches each token by.
 *
 * The lock order (ContextState, RgfxAcceleratorContexts.cpp): IOSurface's own locks come before
 * the kext's. IOSurface calls a token's control function holding locks of its own (op 5 under the
 * one IOSurfaceRoot's lookupSurface takes), and the function takes `state.lock` alone, reading
 * only IOSurface's getters, which take no lock. So no thread holding `state.lock` calls into
 * IOSurface: the lookups, the device caches' making and the releases of tokens and caches, which
 * may free them inside IOSurface, all come out of it, the releases on the sweep's thread call.
 */
#include "RgfxAccelerator.hpp"
#include "RgfxAcceleratorUserClient.hpp"
#include "RgfxIOSurfaceKPI.hpp"
#include "RgfxSharedTextureNames.hpp"
#include "RgfxSurfaceLocks.hpp"
#include "RgfxTrace.hpp"

#include <IOKit/IOLib.h>
#include <libkern/c++/OSData.h>
#include <libkern/libkern.h>
#include <kern/thread_call.h>

namespace {
// One device, so one table, made at the first export and kept for the kernel's life.
struct SharedTextureState {
	IOLock *lock;
	RgfxShtexTable table;
	// What IOSurface knows this table's device caches by, apart from the accelerator the caches
	// of CPU locks are known by: an object of the kext's own, held for the kernel's life, and the
	// accelerator ID made for it. It is an object because the cache's making may cast the
	// accelerator it is given to IORegistryEntry (RgfxIOSurfaceKPI.hpp); one that is no registry
	// entry gives the cache no registry ID.
	OSObject *cacheKey;
	uint32_t cacheId;
	// The sweep (sweepTokens) and whether it is to let go of every entry (the device stopped).
	thread_call_t sweep;
	bool forgetAll;
	RgfxAccelerator *accelerator;
};
SharedTextureState state = {};
bool starting = false;
// The last name the export gave, 0 at the kext's start: one device, so one count.
UInt64 gSharedTextureNames = 0;

void sweepTokens(thread_call_param_t, thread_call_param_t);

// Makes the state at the first export: false where it could not be made.
bool startState(RgfxAccelerator *accel)
{
	if (__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE))
		return true;
	bool expected = false;
	if (!__atomic_compare_exchange_n(&starting, &expected, true, false, __ATOMIC_ACQ_REL,
	                                 __ATOMIC_ACQUIRE)) {
		while (!__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE) &&
		       __atomic_load_n(&starting, __ATOMIC_ACQUIRE))
			IOSleep(1);
		return __atomic_load_n(&state.lock, __ATOMIC_ACQUIRE) != nullptr;
	}
	void *root = rgfxSurfaceLocksRoot(accel);
	const size_t bytes = sizeof(RgfxShtexEntry) * kRgfxSharedTextureNamesMax;
	auto *entries = root ? static_cast<RgfxShtexEntry *>(IOMalloc(bytes)) : nullptr;
	if (entries)
		bzero(entries, bytes);
	OSData *key = entries ? OSData::withCapacity(1) : nullptr;
	thread_call_t sweep = key ? thread_call_allocate(&sweepTokens, nullptr) : nullptr;
	IOLock *lock = sweep ? IOLockAlloc() : nullptr;
	if (!lock) {
		if (sweep)
			thread_call_free(sweep);
		OSSafeReleaseNULL(key);
		if (entries)
			IOFree(entries, bytes);
		IOLog("RGFX: shared textures: no table: every export is refused\n");
		__atomic_store_n(&starting, false, __ATOMIC_RELEASE);
		return false;
	}
	accel->retain();
	state.accelerator = accel;
	state.table = RgfxShtexTable{entries, 0, kRgfxSharedTextureNamesMax, 0};
	state.cacheKey = key;
	state.cacheId = rgfxIOSurfaceRootAcceleratorID(root, key);
	state.sweep = sweep;
	__atomic_store_n(&state.lock, lock, __ATOMIC_RELEASE);
	return true;
}

// Lets go of what an entry taken out of the table holds: its name, then its device cache and its
// token, which may free them inside IOSurface. Under no lock of the kext's.
void letGo(const RgfxShtexEntry &gone, bool unname)
{
	if (unname && gone.name && state.accelerator)
		state.accelerator->unnameSharedTexture(gone.name);
	if (gone.cache)
		reinterpret_cast<OSObject *>(gone.cache)->release();
	if (gone.surface)
		static_cast<OSObject *>(gone.surface)->release();
}

// The control function of a token's device cache (RgfxIOSurfaceKPI.hpp): op 3 releases the
// reference IOSurface took for the call it ends, op 6 answers in its byte as the kext's other
// caches do, and op 5, a client of the token gone, marks the token to be looked at by the sweep
// once none is left: never in this call, which runs under IOSurface's own lock.
void tokenControl(void *, RgfxDeviceCache *cache, uint32_t op, uint64_t, uint64_t b)
{
	rgfxControlAnswer(op, b);
	if (rgfxControlReleases(op)) {
		reinterpret_cast<OSObject *>(cache)->release();
		return;
	}
	if (op != 5 || !__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE))
		return;
	IOLockLock(state.lock);
	bool look = false;
	if (const RgfxShtexEntry *e = rgfxShtexOfCache(state.table, cache)) {
		// IOSurface's getter under the lock, on purpose: it loads a field and takes no lock
		// (RgfxAcceleratorLocks.cpp's surfaceControl reads it so). IOSurface counts the client
		// out before it calls op 5.
		const int32_t clients = rgfxIOSurfaceClientCount(static_cast<const OSObject *>(e->surface));
		look = rgfxShtexClientGone(state.table, cache, clients);
	}
	IOLockUnlock(state.lock);
	if (look)
		thread_call_enter(state.sweep);
}

// Looks at the tokens marked (rgfxShtexLook), or, once the device stopped, lets go of every
// entry: the host forgot every name at its reset. At most a table's worth at a time; what is left
// waits for the next sweep.
void sweepOnce(bool *more)
{
	RgfxShtexEntry gone[16];
	uint32_t n = 0;
	bool unname = true;
	IOLockLock(state.lock);
	if (state.forgetAll) {
		// Every named entry; one whose export is under way is the export's to end.
		unname = false;
		for (uint32_t i = 0; i < state.table.count && n < 16;) {
			if (state.table.entries[i].name != 0)
				rgfxShtexTake(state.table, i, &gone[n++]);
			else
				i++;
		}
		state.forgetAll = n == 16;
	} else {
		for (uint32_t i = 0; i < state.table.count && n < 16;) {
			const RgfxShtexEntry &e = state.table.entries[i];
			const auto *surface = static_cast<const OSObject *>(e.surface);
			// Read under the lock: the getters take none, and the entry's reference keeps the
			// surface while it is in the table.
			const int32_t clients = e.look ? rgfxIOSurfaceClientCount(surface) : 1;
			const int32_t retains = e.look ? surface->getRetainCount() : 0;
			if (rgfxShtexLook(state.table, i, clients, retains, &gone[n]))
				n++;
			else
				i++;
		}
	}
	*more = n == 16;
	IOLockUnlock(state.lock);
	for (uint32_t i = 0; i < n; i++)
		letGo(gone[i], unname);
}

void sweepTokens(thread_call_param_t, thread_call_param_t)
{
	bool more = true;
	while (more)
		sweepOnce(&more);
}
} // namespace

uint32_t RgfxAccelerator::featureExt() const
{
	return readRegister(RGFX_REG_FEATURES_EXT);
}

bool RgfxAccelerator::surfaceHold() const
{
	return (readRegister(RGFX_REG_DRIVER_FEATURES_EXT) & RGFX_FEATURE_EXT_SURFACE_HOLD) != 0;
}

UInt64 RgfxAccelerator::sharedTextureRefusals()
{
	if (!__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE))
		return 0;
	IOLockLock(state.lock);
	const UInt64 n = state.table.refusedFull;
	IOLockUnlock(state.lock);
	return n;
}

void RgfxAccelerator::unnameSharedTexture(UInt64 name)
{
	RgfxSharedTextureUnname m = rgfxSharedTextureUnnameMessage(name);
	IOReturn r = postLifecycle(RGFX_CMD_SHARED_TEXTURE_UNNAME, &m, sizeof(m), 0, nullptr, 0,
	                           nullptr, nullptr, 0);
	// Once a boot per status (docs/conventions.md).
	static char site;
	if (r != kIOReturnSuccess && rgfxFirstCalls(&site, static_cast<UInt32>(r), 1))
		IOLog("RGFX: shared texture name %llu: its unname was not posted (0x%x)\n", name, r);
}

IOReturn RgfxAccelerator::exportSharedTexture(RgfxAcceleratorUserClient *client, task_t task,
                                              UInt64 ctx, UInt64 objId, UInt32 surfaceId,
                                              UInt32 *status)
{
	*status = RGFX_STATUS_REFUSED;
	if (!(featureExt() & RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES))
		return kIOReturnUnsupported;
	if (!rgfxShtexIdInContext(ctx, objId))
		return kIOReturnBadArgument;
	if (!startState(this))
		return kIOReturnNoResources;
	// The caller holds the token: the lookup finds it in the caller's task alone.
	OSObject *surface = rgfxSurfaceLocksLookup(this, task, surfaceId);
	if (!surface)
		return kIOReturnNotFound;
	// A token whose clients all went while a port carried it is looked at again here, so its
	// room comes back once the port is gone.
	bool more = true;
	while (more)
		sweepOnce(&more);
	IOLockLock(state.lock);
	const RgfxShtexBegin begun = rgfxShtexBegin(state.table, surfaceId, surface);
	IOLockUnlock(state.lock);
	if (begun != kRgfxShtexBegun) {
		surface->release();
		if (begun == kRgfxShtexTaken)
			return kIOReturnExclusiveAccess;
		// Each refusal is counted (sharedTextureRefusals), and logged at the first and at each
		// power of two after.
		const UInt64 refused = sharedTextureRefusals();
		if ((refused & (refused - 1)) == 0)
			IOLog("RGFX: shared textures: %u named already: an export is refused (%llu so far)\n",
			      kRgfxSharedTextureNamesMax, refused);
		return kIOReturnNoResources;
	}
	const UInt64 name = __atomic_add_fetch(&gSharedTextureNames, 1, __ATOMIC_RELAXED);
	bool posted = false;
	IOReturn r = client->exportSharedTexture(ctx, objId, name, status, &posted);
	const bool named = r == kIOReturnSuccess && *status == RGFX_STATUS_OK;
	// The token's device cache, of this table's own key and ID, which tells the kext as each
	// client of the token goes; made out of every lock of the kext's.
	RgfxDeviceCache *cache =
	    named ? rgfxIOSurfaceDeviceCache(surface, state.cacheKey, state.cacheId, 0) : nullptr;
	if (cache)
		rgfxDeviceCacheSetControl(cache, this, &tokenControl);
	RgfxShtexEntry gone;
	IOLockLock(state.lock);
	rgfxShtexEnd(state.table, surfaceId, cache ? name : 0, cache, &gone);
	IOLockUnlock(state.lock);
	if (named && !cache) {
		// No cache to watch the token by, so nothing would let go of the name: refused.
		static char uncached;
		if (rgfxFirstCalls(&uncached, 0, 1))
			IOLog("RGFX: shared texture token %u gave no device cache: its export is refused\n",
			      surfaceId);
		*status = RGFX_STATUS_REFUSED;
		r = kIOReturnNoResources;
	}
	// A name posted and not kept may still be taken (its answer lost to the thread's abort, or
	// its cache not made): let go of it behind the post, so the device holds nothing of it.
	if (posted && !(named && cache))
		unnameSharedTexture(name);
	letGo(gone, false);
	return r;
}

IOReturn RgfxAccelerator::importSharedTexture(RgfxAcceleratorUserClient *client, task_t task,
                                              UInt64 ctx, UInt64 objId, UInt64 resourceId,
                                              UInt32 surfaceId, UInt32 *status,
                                              RgfxTextureDescriptor *desc)
{
	*status = RGFX_STATUS_REFUSED;
	if (!(featureExt() & RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES))
		return kIOReturnUnsupported;
	if (!rgfxShtexIdInContext(ctx, objId))
		return kIOReturnBadArgument;
	if (!__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE))
		return kIOReturnNotReady;
	OSObject *surface = rgfxSurfaceLocksLookup(this, task, surfaceId);
	if (!surface)
		return kIOReturnNotFound;
	IOLockLock(state.lock);
	const UInt64 name = rgfxShtexNameOf(state.table, surfaceId);
	IOLockUnlock(state.lock);
	surface->release();
	if (!name)
		return kIOReturnNotReady;
	return client->importSharedTexture(ctx, objId, resourceId, name, status, desc);
}

void rgfxSharedTexturesStopped()
{
	if (!__atomic_load_n(&state.lock, __ATOMIC_ACQUIRE))
		return;
	IOLockLock(state.lock);
	state.forgetAll = state.table.count > 0;
	IOLockUnlock(state.lock);
	thread_call_enter(state.sweep);
}
