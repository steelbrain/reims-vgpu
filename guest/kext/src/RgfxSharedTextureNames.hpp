// RgfxSharedTextureNames: the rules of the textures one process hands another (design.md,
// "Shared textures across processes"): the names the kext gives them, the table it keeps of
// them, and the messages it builds.
//
// A process hands its shared texture to another by a handle, Metal's MTLSharedTextureHandle,
// which carries an IOSurface over XPC. The bundle makes that IOSurface a token of the texture's:
// one page, holding no texels. The token is the capability: only a task that holds it reaches it
// by its IOSurfaceID (IOSurfaceRoot::lookupSurface, the caller's task), and every call below
// looks it up so before it names anything. Its calls, on the accelerator's own client:
//   - Export (kRgfxAccelMethodSharedTextureExport), by the process that made the texture, once
//     per token: the kext names the texture device-wide (SHARED_TEXTURE_NAME, a name from 1 the
//     kext never gives again) and keeps the name with the token;
//   - Import (kRgfxAccelMethodSharedTextureImport), by any process that holds the token: the kext
//     opens the name in the caller's context (SHARED_TEXTURE_IMPORT), answered the texture's
//     descriptor.
// Each names the caller's context and an id in it, and posts through the caller's own client of
// that context, so a process names and opens textures in no context but its own.
//
// The name holds the host's texture while any task holds the token: a process's client of it,
// or a mach port or an XPC object carrying it to another process (IOSurface counts each in the
// surface's references). The kext watches the token through a device cache of its own on it,
// known by an object and an accelerator ID of the kext's own, apart from the caches it keeps for
// surfaces' CPU locks: IOSurface calls the cache's control function at each client's going (op
// 5), and the kext then looks, out of that call, whether anything but the kext still holds the
// token (rgfxShtexUnheld). Once nothing does, no process can reach the token again, and the kext
// lets go of the name (SHARED_TEXTURE_UNNAME). A token whose clients all went while a port still
// carried it is looked at again at each later export, so a port dropped unread lets its name go
// then.
//
// A shared event's token (kRgfxAccelMethodSharedEventTokenExport and Import) follows the same
// rules in a table of its own (RgfxSharedTextures.cpp): its Mach port is the event's eventPort,
// and its names are the shared events' (SHARED_EVENT_NAME, SHARED_EVENT_IMPORT,
// SHARED_EVENT_UNNAME).
//
// The table holds at most kRgfxSharedTextureNamesMax names at once, device-wide: an export past
// it is refused (kRgfxShtexFull, which the kext answers kIOReturnNoResources and counts), and the
// bundle's handle is then nil, as for any refusal.
//
// Header-only and free of the kernel's headers, so its native test
// (tests/shared_texture_names_test.cpp) builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_SHARED_TEXTURE_NAMES_HPP_
#define RGFX_SHARED_TEXTURE_NAMES_HPP_

#include "RgfxUserClientABI.hpp"
#include "reims_graphics_wire.h"

#include <stdint.h>

// The most textures named at once, device-wide.
constexpr uint32_t kRgfxSharedTextureNamesMax = 1024;

// The references of a token the kext holds itself: the table's entry's, from the export's
// lookup, and its device cache's, which IOSurface's IOSurfaceDeviceCache::init retains its surface
// for (RgfxIOSurfaceKPI.hpp). A token retained past these is held by a process's client, a mach
// port or an XPC object.
constexpr int32_t kRgfxShtexEntryRef = 1;
constexpr int32_t kRgfxShtexDeviceCacheRef = 1;
constexpr int32_t kRgfxShtexKextRefs = kRgfxShtexEntryRef + kRgfxShtexDeviceCacheRef;

// Whether nothing but the kext holds a token of `clients` clients and `retains` references
// (IOSurface's counts): no process can reach it again, so its name goes.
inline bool rgfxShtexUnheld(int32_t clients, int32_t retains)
{
	return clients <= 0 && retains <= kRgfxShtexKextRefs;
}

// The kext's word the Features call answers (`kext`, kRgfxKextFeatureWord as the kext trims it)
// with kRgfxKextFeatureSharedTextures where the device offers shared texture names in
// FEATURES_EXT (`featuresExt`): a host that reads 0 there, one built before the register among
// them, gives the bundle no export or import to call, and its shared textures are nil.
inline uint64_t rgfxShtexKextWord(uint64_t kext, uint32_t featuresExt)
{
	return (featuresExt & RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) != 0
	           ? kext | kRgfxKextFeatureSharedTextures
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureSharedTextures);
}

// Whether an Export's or an Import's id lies in the caller's context `ctx`: an object of it, not
// its base.
inline bool rgfxShtexIdInContext(uint64_t ctx, uint64_t objId)
{
	const uint64_t within = (uint64_t{1} << RGFX_CONTEXT_OBJ_ID_SHIFT) - 1;
	return ctx != 0 && (objId >> RGFX_CONTEXT_OBJ_ID_SHIFT) == ctx && (objId & within) != 0;
}

// One named token.
struct RgfxShtexEntry {
	// The token's IOSurfaceID: no other surface has it while the entry holds the token.
	uint32_t surfaceId;
	// Its name, 0 while its export waits for the device.
	uint64_t name;
	// The token, and its device cache, which the entry holds a reference of each: opaque here.
	// The cache is null until the export is answered.
	void *surface;
	void *cache;
	// A client of the token went, and the entry is to be looked at (rgfxShtexUnheld) until a
	// look finds a client again or nothing but the kext holding it.
	bool look;
};

// The table: `capacity` entries at `entries`, the first `count` in use, and how many exports it
// refused for want of room.
struct RgfxShtexTable {
	RgfxShtexEntry *entries;
	uint32_t count;
	uint32_t capacity;
	uint64_t refusedFull;
};

// What an export's begin found.
enum RgfxShtexBegin : uint32_t {
	// The token's entry is made, its name to come.
	kRgfxShtexBegun,
	// The token has an entry already: named, or its export under way. A token names one texture.
	kRgfxShtexTaken,
	// The table holds kRgfxSharedTextureNamesMax names, or its capacity: refused, and counted.
	kRgfxShtexFull,
};

inline RgfxShtexEntry *rgfxShtexFind(RgfxShtexTable &t, uint32_t surfaceId)
{
	for (uint32_t i = 0; i < t.count; i++) {
		if (t.entries[i].surfaceId == surfaceId)
			return &t.entries[i];
	}
	return nullptr;
}

// The entry of the token whose device cache is `cache`, or null.
inline RgfxShtexEntry *rgfxShtexOfCache(RgfxShtexTable &t, const void *cache)
{
	for (uint32_t i = 0; i < t.count; i++) {
		if (cache != nullptr && t.entries[i].cache == cache)
			return &t.entries[i];
	}
	return nullptr;
}

// Begins the export of the token `surfaceId`, `surface` the reference the entry is to hold.
inline RgfxShtexBegin rgfxShtexBegin(RgfxShtexTable &t, uint32_t surfaceId, void *surface)
{
	if (rgfxShtexFind(t, surfaceId) != nullptr)
		return kRgfxShtexTaken;
	if (t.count >= t.capacity || t.count >= kRgfxSharedTextureNamesMax) {
		t.refusedFull++;
		return kRgfxShtexFull;
	}
	t.entries[t.count++] = RgfxShtexEntry{surfaceId, 0, surface, nullptr, false};
	return kRgfxShtexBegun;
}

// Takes entry `i` out of the table, into `*gone`.
inline void rgfxShtexTake(RgfxShtexTable &t, uint32_t i, RgfxShtexEntry *gone)
{
	*gone = t.entries[i];
	t.entries[i] = t.entries[--t.count];
}

// Ends the export begun for `surfaceId`: named `name`, its device cache `cache`, where the device
// took the name and the cache was made; else its entry goes, into `*gone`, whose references the
// caller lets go of. False where it had no entry.
inline bool rgfxShtexEnd(RgfxShtexTable &t, uint32_t surfaceId, uint64_t name, void *cache,
                         RgfxShtexEntry *gone)
{
	*gone = {};
	for (uint32_t i = 0; i < t.count; i++) {
		RgfxShtexEntry &e = t.entries[i];
		if (e.surfaceId != surfaceId || e.name != 0)
			continue;
		if (name != 0 && cache != nullptr) {
			e.name = name;
			e.cache = cache;
		} else {
			rgfxShtexTake(t, i, gone);
		}
		return true;
	}
	return false;
}

// The name an Import opens of the token `surfaceId`: 0 where it has none, or its export waits for
// the device.
inline uint64_t rgfxShtexNameOf(RgfxShtexTable &t, uint32_t surfaceId)
{
	const RgfxShtexEntry *e = rgfxShtexFind(t, surfaceId);
	return e != nullptr ? e->name : 0;
}

// A client of the token whose device cache is `cache` went (op 5), `clients` left: where none is,
// its entry is to be looked at. Whether it is.
inline bool rgfxShtexClientGone(RgfxShtexTable &t, const void *cache, int32_t clients)
{
	RgfxShtexEntry *e = rgfxShtexOfCache(t, cache);
	if (e == nullptr || clients > 0)
		return false;
	e->look = true;
	return true;
}

// The look at entry `i`, its token's counts read: a token with clients again is no longer looked
// at (its next client's going looks again); an unheld one goes, into `*gone`. Whether it went.
inline bool rgfxShtexLook(RgfxShtexTable &t, uint32_t i, int32_t clients, int32_t retains,
                          RgfxShtexEntry *gone)
{
	RgfxShtexEntry &e = t.entries[i];
	if (!e.look || e.name == 0)
		return false;
	if (clients > 0) {
		e.look = false;
		return false;
	}
	if (!rgfxShtexUnheld(clients, retains))
		return false;
	rgfxShtexTake(t, i, gone);
	return true;
}

// The messages the kext builds, each from the token's name and the ids the caller gave; the kext
// stamps their size and seqno as it posts them.
inline RgfxSharedTextureName rgfxSharedTextureNameMessage(uint64_t objId, uint64_t name)
{
	RgfxSharedTextureName m = {};
	m.header.type = RGFX_CMD_SHARED_TEXTURE_NAME;
	m.obj_id = objId;
	m.name = name;
	return m;
}

inline RgfxSharedTextureImport rgfxSharedTextureImportMessage(uint64_t objId, uint64_t name,
                                                              uint64_t resourceId)
{
	RgfxSharedTextureImport m = {};
	m.header.type = RGFX_CMD_SHARED_TEXTURE_IMPORT;
	m.obj_id = objId;
	m.name = name;
	m.resource_id = resourceId;
	return m;
}

// Context 0's, which no process is: the unname waits for no process's messages.
inline RgfxSharedTextureUnname rgfxSharedTextureUnnameMessage(uint64_t name)
{
	RgfxSharedTextureUnname m = {};
	m.header.type = RGFX_CMD_SHARED_TEXTURE_UNNAME;
	m.reserved_10 = 0;
	m.name = name;
	return m;
}

#endif // RGFX_SHARED_TEXTURE_NAMES_HPP_
