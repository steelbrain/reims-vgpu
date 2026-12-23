/*
 * RgfxSharedTextures: the textures, and the shared events, one process hands another by a token
 * IOSurface (RgfxSharedTextureNames.hpp): the accelerator's export and import of a name, the
 * tables of the names it gave, one for textures and one for shared events, and the device caches
 * it watches each token by. A shared event's token is its eventPort's IOSurface: the surface's
 * Mach port crosses XPC and Mach messages, where a connection's send right is immovable and ends
 * a sender with EXC_GUARD (design.md, "Shared events across processes").
 *
 * The lock order (ContextState, RgfxAcceleratorContexts.cpp): IOSurface's own locks come before
 * the kext's. IOSurface calls a token's control function holding locks of its own (op 5 under the
 * one IOSurfaceRoot's lookupSurface takes), and the function takes a table's lock alone, reading
 * only IOSurface's getters, which take no lock. So no thread holding a table's lock calls into
 * IOSurface: the lookups, the device caches' making and the releases of tokens and caches, which
 * may free them inside IOSurface, all come out of it, the releases on the sweep's thread call.
 */
#include "RgfxAccelerator.hpp"
#include "RgfxAcceleratorUserClient.hpp"
#include "RgfxIOSurfaceKPI.hpp"
#include "RgfxSharedEventNames.hpp"
#include "RgfxSharedTextureNames.hpp"
#include "RgfxSurfaceLocks.hpp"
#include "RgfxTrace.hpp"

#include <IOKit/IOLib.h>
#include <libkern/c++/OSData.h>
#include <libkern/libkern.h>
#include <kern/thread_call.h>

namespace {
// One device, so one table of each kind of token: the textures' and the shared events', each
// made at its first export and kept for the kernel's life.
struct TokenNames {
	IOLock *lock;
	RgfxShtexTable table;
	// What IOSurface knows this table's device caches by, apart from the accelerator the caches
	// of CPU locks are known by, and from the other table's: an object of the kext's own, held
	// for the kernel's life, and the accelerator ID made for it. It is an object because the
	// cache's making may cast the accelerator it is given to IORegistryEntry
	// (RgfxIOSurfaceKPI.hpp); one that is no registry entry gives the cache no registry ID.
	OSObject *cacheKey;
	uint32_t cacheId;
	// The sweep (sweepTokens) and whether it is to let go of every entry (the device stopped).
	thread_call_t sweep;
	bool forgetAll;
	RgfxAccelerator *accelerator;
	bool starting;
	// The log site of a token that gave no device cache (rgfxFirstCalls).
	char uncached;
};
TokenNames gTextureTokens = {};
TokenNames gEventTokens = {};
TokenNames *const kTables[] = {&gTextureTokens, &gEventTokens};

// Whether table `n`'s entries are shared events' names (unnameSharedEvent), else textures'
// (unnameSharedTexture), and what they name, for its log lines.
bool namesEvents(const TokenNames &n)
{
	return &n == &gEventTokens;
}
const char *namedOne(const TokenNames &n)
{
	return namesEvents(n) ? "shared event" : "shared texture";
}
const char *namedMany(const TokenNames &n)
{
	return namesEvents(n) ? "shared events" : "shared textures";
}
// The last names a texture's and a shared event's export gave, 0 at the kext's start: one device,
// so one count of each.
UInt64 gSharedTextureNames = 0;
UInt64 gSharedEventNames = 0;

void sweepTokens(thread_call_param_t, thread_call_param_t);

// Makes table `n` at its first export: false where it could not be made.
bool startState(TokenNames &n, RgfxAccelerator *accel)
{
	if (__atomic_load_n(&n.lock, __ATOMIC_ACQUIRE))
		return true;
	bool expected = false;
	if (!__atomic_compare_exchange_n(&n.starting, &expected, true, false, __ATOMIC_ACQ_REL,
	                                 __ATOMIC_ACQUIRE)) {
		while (!__atomic_load_n(&n.lock, __ATOMIC_ACQUIRE) &&
		       __atomic_load_n(&n.starting, __ATOMIC_ACQUIRE))
			IOSleep(1);
		return __atomic_load_n(&n.lock, __ATOMIC_ACQUIRE) != nullptr;
	}
	void *root = rgfxSurfaceLocksRoot(accel);
	const size_t bytes = sizeof(RgfxShtexEntry) * kRgfxSharedTextureNamesMax;
	auto *entries = root ? static_cast<RgfxShtexEntry *>(IOMalloc(bytes)) : nullptr;
	if (entries)
		bzero(entries, bytes);
	OSData *key = entries ? OSData::withCapacity(1) : nullptr;
	thread_call_t sweep = key ? thread_call_allocate(&sweepTokens, &n) : nullptr;
	IOLock *lock = sweep ? IOLockAlloc() : nullptr;
	if (!lock) {
		if (sweep)
			thread_call_free(sweep);
		OSSafeReleaseNULL(key);
		if (entries)
			IOFree(entries, bytes);
		IOLog("RGFX: %s: no table: every export is refused\n", namedMany(n));
		__atomic_store_n(&n.starting, false, __ATOMIC_RELEASE);
		return false;
	}
	accel->retain();
	n.accelerator = accel;
	n.table = RgfxShtexTable{entries, 0, kRgfxSharedTextureNamesMax, 0};
	n.cacheKey = key;
	n.cacheId = rgfxIOSurfaceRootAcceleratorID(root, key);
	n.sweep = sweep;
	__atomic_store_n(&n.lock, lock, __ATOMIC_RELEASE);
	return true;
}

// The SHARED_TEXTURE_UNNAME or SHARED_EVENT_UNNAME of a name of table `n`.
void unname(TokenNames &n, RgfxAccelerator *accel, UInt64 name)
{
	if (namesEvents(n))
		accel->unnameSharedEvent(name);
	else
		accel->unnameSharedTexture(name);
}

// Lets go of what an entry taken out of table `n` holds: its name, then its device cache and its
// token, which may free them inside IOSurface. Under no lock of the kext's.
void letGo(TokenNames &n, const RgfxShtexEntry &gone, bool unnamed)
{
	if (unnamed && gone.name && n.accelerator)
		unname(n, n.accelerator, gone.name);
	if (gone.cache)
		reinterpret_cast<OSObject *>(gone.cache)->release();
	if (gone.surface)
		static_cast<OSObject *>(gone.surface)->release();
}

// The control function of a token's device cache (RgfxIOSurfaceKPI.hpp): op 3 releases the
// reference IOSurface took for the call it ends, op 6 answers in its byte as the kext's other
// caches do, and op 5, a client of the token gone, marks the token to be looked at by its table's
// sweep once none is left: never in this call, which runs under IOSurface's own lock.
void tokenControl(void *, RgfxDeviceCache *cache, uint32_t op, uint64_t, uint64_t b)
{
	rgfxControlAnswer(op, b);
	if (rgfxControlReleases(op)) {
		reinterpret_cast<OSObject *>(cache)->release();
		return;
	}
	if (op != 5)
		return;
	for (TokenNames *n : kTables) {
		if (!__atomic_load_n(&n->lock, __ATOMIC_ACQUIRE))
			continue;
		IOLockLock(n->lock);
		bool look = false;
		const RgfxShtexEntry *e = rgfxShtexOfCache(n->table, cache);
		if (e) {
			// IOSurface's getter under the lock, on purpose: it loads a field and takes no lock
			// (RgfxAcceleratorLocks.cpp's surfaceControl reads it so). IOSurface counts the
			// client out before it calls op 5.
			const int32_t clients =
			    rgfxIOSurfaceClientCount(static_cast<const OSObject *>(e->surface));
			look = rgfxShtexClientGone(n->table, cache, clients);
		}
		IOLockUnlock(n->lock);
		if (look)
			thread_call_enter(n->sweep);
		if (e)
			return;
	}
}

// Looks at the tokens of table `n` marked (rgfxShtexLook), or, once the device stopped, lets go
// of every entry: the host forgot every name at its reset. At most a table's worth at a time;
// what is left waits for the next sweep.
void sweepOnce(TokenNames &n, bool *more)
{
	RgfxShtexEntry gone[16];
	uint32_t k = 0;
	bool unnamed = true;
	IOLockLock(n.lock);
	if (n.forgetAll) {
		// Every named entry; one whose export is under way is the export's to end.
		unnamed = false;
		for (uint32_t i = 0; i < n.table.count && k < 16;) {
			if (n.table.entries[i].name != 0)
				rgfxShtexTake(n.table, i, &gone[k++]);
			else
				i++;
		}
		n.forgetAll = k == 16;
	} else {
		for (uint32_t i = 0; i < n.table.count && k < 16;) {
			const RgfxShtexEntry &e = n.table.entries[i];
			const auto *surface = static_cast<const OSObject *>(e.surface);
			// Read under the lock: the getters take none, and the entry's reference keeps the
			// surface while it is in the table.
			const int32_t clients = e.look ? rgfxIOSurfaceClientCount(surface) : 1;
			const int32_t retains = e.look ? surface->getRetainCount() : 0;
			if (rgfxShtexLook(n.table, i, clients, retains, &gone[k]))
				k++;
			else
				i++;
		}
	}
	*more = k == 16;
	IOLockUnlock(n.lock);
	for (uint32_t i = 0; i < k; i++)
		letGo(n, gone[i], unnamed);
}

void sweepTokens(thread_call_param_t table, thread_call_param_t)
{
	TokenNames &n = *static_cast<TokenNames *>(table);
	bool more = true;
	while (more)
		sweepOnce(n, &more);
}

// An export's first half: the token `surfaceId` looked up in `task` (the caller holds it: the
// lookup finds it in the caller's task alone), table `n` swept, and the token's entry begun,
// which holds `*surface`. kIOReturnSuccess where it is begun; else the export's answer, with
// nothing held.
IOReturn beginExport(TokenNames &n, RgfxAccelerator *accel, task_t task, uint32_t surfaceId,
                     OSObject **surface)
{
	*surface = rgfxSurfaceLocksLookup(accel, task, surfaceId);
	if (!*surface)
		return kIOReturnNotFound;
	// A token whose clients all went while a port carried it is looked at again here, so its
	// room comes back once the port is gone.
	bool more = true;
	while (more)
		sweepOnce(n, &more);
	IOLockLock(n.lock);
	const RgfxShtexBegin begun = rgfxShtexBegin(n.table, surfaceId, *surface);
	const UInt64 refused = n.table.refusedFull;
	IOLockUnlock(n.lock);
	if (begun == kRgfxShtexBegun)
		return kIOReturnSuccess;
	(*surface)->release();
	*surface = nullptr;
	if (begun == kRgfxShtexTaken)
		return kIOReturnExclusiveAccess;
	// Each refusal is counted (the table's refusedFull), and logged at the first and at each
	// power of two after.
	if ((refused & (refused - 1)) == 0)
		IOLog("RGFX: %s: %u named already: an export is refused (%llu so far)\n", namedMany(n),
		      kRgfxSharedTextureNamesMax, refused);
	return kIOReturnNoResources;
}

// An export's second half, once the device answered the name `name` (`r`, `*status`): where it
// took it, the token's device cache, of the table's own key and ID, which tells the kext as each
// client of the token goes, made out of every lock of the kext's, and the entry keeps both; else,
// or where no cache could be made, the entry goes and the export is refused, and a name posted
// and not kept is let go of behind the post (its answer lost to the thread's abort, or its cache
// not made), so the device holds nothing of it. A kept entry whose token has no client left once
// it is in the table is marked to be looked at, as op 5 would have it: a client that went before
// the cache was there, or before the entry named the cache, told the kext nothing (IOSurface
// counts a client out before it calls op 5, and op 5 takes the table's lock). The export's
// answer.
IOReturn endExport(TokenNames &n, RgfxAccelerator *accel, OSObject *surface, uint32_t surfaceId,
                   UInt64 name, IOReturn r, bool posted, UInt32 *status)
{
	const bool named = r == kIOReturnSuccess && *status == RGFX_STATUS_OK;
	RgfxDeviceCache *cache =
	    named ? rgfxIOSurfaceDeviceCache(surface, n.cacheKey, n.cacheId, 0) : nullptr;
	if (cache)
		rgfxDeviceCacheSetControl(cache, accel, &tokenControl);
	RgfxShtexEntry gone;
	IOLockLock(n.lock);
	rgfxShtexEnd(n.table, surfaceId, cache ? name : 0, cache, &gone);
	// IOSurface's getter under the lock, as tokenControl reads it: it loads a field and takes no
	// lock, and the entry's reference keeps the surface.
	const int32_t clients = rgfxIOSurfaceClientCount(static_cast<const OSObject *>(surface));
	const bool look = cache && rgfxShtexClientGone(n.table, cache, clients);
	IOLockUnlock(n.lock);
	if (look)
		thread_call_enter(n.sweep);
	if (named && !cache) {
		// No cache to watch the token by, so nothing would let go of the name: refused.
		if (rgfxFirstCalls(&n.uncached, 0, 1))
			IOLog("RGFX: %s token %u gave no device cache: its export is refused\n", namedOne(n),
			      surfaceId);
		*status = RGFX_STATUS_REFUSED;
		r = kIOReturnNoResources;
	}
	if (posted && !(named && cache))
		unname(n, accel, name);
	letGo(n, gone, false);
	return r;
}

// The name of table `n` the token `surfaceId` that `task` holds gives an import: kIOReturnSuccess
// with it in `*name`; kIOReturnNotFound where the task holds no such surface, and
// kIOReturnNotReady where the token names nothing.
IOReturn tokenName(TokenNames &n, RgfxAccelerator *accel, task_t task, uint32_t surfaceId,
                   UInt64 *name)
{
	*name = 0;
	if (!__atomic_load_n(&n.lock, __ATOMIC_ACQUIRE))
		return kIOReturnNotReady;
	OSObject *surface = rgfxSurfaceLocksLookup(accel, task, surfaceId);
	if (!surface)
		return kIOReturnNotFound;
	IOLockLock(n.lock);
	*name = rgfxShtexNameOf(n.table, surfaceId);
	IOLockUnlock(n.lock);
	surface->release();
	return *name ? kIOReturnSuccess : kIOReturnNotReady;
}
} // namespace

uint32_t RgfxAccelerator::featureExt() const
{
	return readRegister(RGFX_REG_FEATURES_EXT);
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
	if (!startState(gTextureTokens, this))
		return kIOReturnNoResources;
	OSObject *surface = nullptr;
	const IOReturn begun = beginExport(gTextureTokens, this, task, surfaceId, &surface);
	if (begun != kIOReturnSuccess)
		return begun;
	const UInt64 name = __atomic_add_fetch(&gSharedTextureNames, 1, __ATOMIC_RELAXED);
	bool posted = false;
	const IOReturn r = client->exportSharedTexture(ctx, objId, name, status, &posted);
	return endExport(gTextureTokens, this, surface, surfaceId, name, r, posted, status);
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
	UInt64 name = 0;
	const IOReturn found = tokenName(gTextureTokens, this, task, surfaceId, &name);
	if (found != kIOReturnSuccess)
		return found;
	return client->importSharedTexture(ctx, objId, resourceId, name, status, desc);
}

void RgfxAccelerator::unnameSharedEvent(UInt64 name)
{
	RgfxSharedEventUnname m = rgfxSharedEventUnnameMessage(name);
	IOReturn r = postLifecycle(RGFX_CMD_SHARED_EVENT_UNNAME, &m, sizeof(m), 0, nullptr, 0, nullptr,
	                           nullptr, 0);
	// Once a boot per status (docs/conventions.md).
	static char site;
	if (r != kIOReturnSuccess && rgfxFirstCalls(&site, static_cast<UInt32>(r), 1))
		IOLog("RGFX: shared event name %llu: its unname was not posted (0x%x)\n", name, r);
}

IOReturn RgfxAccelerator::exportSharedEventToken(RgfxAcceleratorUserClient *client, task_t task,
                                                 UInt64 ctx, UInt64 eventId, UInt64 listen,
                                                 UInt32 surfaceId, UInt32 *status)
{
	*status = RGFX_STATUS_REFUSED;
	if (!(featureWord() & RGFX_FEATURE_SHARED_EVENT_NAMES))
		return kIOReturnUnsupported;
	if (!rgfxSharedEventIdsInContext(ctx, eventId, listen))
		return kIOReturnBadArgument;
	if (!startState(gEventTokens, this))
		return kIOReturnNoResources;
	OSObject *surface = nullptr;
	const IOReturn begun = beginExport(gEventTokens, this, task, surfaceId, &surface);
	if (begun != kIOReturnSuccess)
		return begun;
	const UInt64 name = __atomic_add_fetch(&gSharedEventNames, 1, __ATOMIC_RELAXED);
	bool posted = false;
	const IOReturn r = client->exportSharedEvent(ctx, eventId, listen, name, status, &posted);
	return endExport(gEventTokens, this, surface, surfaceId, name, r, posted, status);
}

IOReturn RgfxAccelerator::importSharedEventToken(RgfxAcceleratorUserClient *client, task_t task,
                                                 UInt64 ctx, UInt64 eventId, UInt64 listen,
                                                 UInt32 surfaceId, UInt32 *status, UInt64 *value)
{
	*status = RGFX_STATUS_REFUSED;
	*value = 0;
	if (!(featureWord() & RGFX_FEATURE_SHARED_EVENT_NAMES))
		return kIOReturnUnsupported;
	if (!rgfxSharedEventIdsInContext(ctx, eventId, listen))
		return kIOReturnBadArgument;
	UInt64 name = 0;
	const IOReturn found = tokenName(gEventTokens, this, task, surfaceId, &name);
	if (found != kIOReturnSuccess)
		return found;
	return client->importSharedEvent(ctx, eventId, listen, name, status, value);
}

void rgfxSharedTexturesStopped()
{
	for (TokenNames *n : kTables) {
		if (!__atomic_load_n(&n->lock, __ATOMIC_ACQUIRE))
			continue;
		IOLockLock(n->lock);
		n->forgetAll = n->table.count > 0;
		IOLockUnlock(n->lock);
		thread_call_enter(n->sweep);
	}
}
