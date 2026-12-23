// RgfxSharedEventNames: the messages by which a process's shared event is named device-wide for
// other processes, and the check of the ids a process gives for them (RgfxSharedTextures.cpp;
// design.md, "Shared events across processes"). A name is a token's, an IOSurface
// (RgfxSharedTextureNames.hpp), given once and never again, and holds the host's event until no
// process holds the token.
//
// Header-only and free of the kernel's headers, so its native test
// (tests/shared_event_names_test.cpp) builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_SHARED_EVENT_NAMES_HPP_
#define RGFX_SHARED_EVENT_NAMES_HPP_

#include "reims_graphics_wire.h"

#include <stdint.h>

// Whether an Export's or an Import's ids lie in the caller's context `ctx`: the shared event's
// and the listen queue's, neither the context's base, 0 within it.
inline bool rgfxSharedEventIdsInContext(uint64_t ctx, uint64_t eventId, uint64_t listenQueue)
{
	const uint64_t within = (uint64_t{1} << RGFX_CONTEXT_OBJ_ID_SHIFT) - 1;
	return ctx != 0 && (eventId >> RGFX_CONTEXT_OBJ_ID_SHIFT) == ctx &&
	       (listenQueue >> RGFX_CONTEXT_OBJ_ID_SHIFT) == ctx && (eventId & within) != 0 &&
	       (listenQueue & within) != 0;
}

// The messages the kext builds, each from the token's name and the ids the caller gave; the
// kext stamps their size and seqno as it posts them.
inline RgfxSharedEventName rgfxSharedEventNameMessage(uint64_t eventId, uint64_t name,
                                                      uint64_t listenQueue)
{
	RgfxSharedEventName m = {};
	m.header.type = RGFX_CMD_SHARED_EVENT_NAME;
	m.obj_id = eventId;
	m.name = name;
	m.listen_queue_obj_id = listenQueue;
	return m;
}

inline RgfxSharedEventImport rgfxSharedEventImportMessage(uint64_t eventId, uint64_t name,
                                                          uint64_t listenQueue)
{
	RgfxSharedEventImport m = {};
	m.header.type = RGFX_CMD_SHARED_EVENT_IMPORT;
	m.obj_id = eventId;
	m.name = name;
	m.listen_queue_obj_id = listenQueue;
	return m;
}

// Context 0's, which no process is: the unname waits for no process's messages.
inline RgfxSharedEventUnname rgfxSharedEventUnnameMessage(uint64_t name)
{
	RgfxSharedEventUnname m = {};
	m.header.type = RGFX_CMD_SHARED_EVENT_UNNAME;
	m.reserved_10 = 0;
	m.name = name;
	return m;
}

#endif // RGFX_SHARED_EVENT_NAMES_HPP_
