// The native test of RgfxSharedEventNames.hpp: the ids a process gives lie in its own context, and
// the messages the kext builds are the wire's.
#include "RgfxSharedEventNames.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "shared_event_names_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

uint64_t obj(uint64_t context, uint64_t n)
{
	return context << RGFX_CONTEXT_OBJ_ID_SHIFT | n;
}
} // namespace

int main()
{
	check(rgfxSharedEventIdsInContext(3, obj(3, 20), obj(3, 1)), "both ids in the context");
	check(!rgfxSharedEventIdsInContext(3, obj(4, 20), obj(3, 1)), "the event of another context");
	check(!rgfxSharedEventIdsInContext(3, obj(3, 20), obj(4, 1)), "the listen queue of another context");
	check(!rgfxSharedEventIdsInContext(3, obj(3, 0), obj(3, 1)), "the context's base as the event");
	check(!rgfxSharedEventIdsInContext(3, obj(3, 20), obj(3, 0)), "the context's base as the queue");
	check(!rgfxSharedEventIdsInContext(0, obj(0, 20), obj(0, 1)), "context 0");

	RgfxSharedEventName name = rgfxSharedEventNameMessage(obj(3, 20), 7, obj(3, 1));
	check(name.header.type == RGFX_CMD_SHARED_EVENT_NAME && name.obj_id == obj(3, 20) &&
	          name.name == 7 && name.listen_queue_obj_id == obj(3, 1),
	      "SHARED_EVENT_NAME's fields");
	RgfxSharedEventImport import = rgfxSharedEventImportMessage(obj(5, 9), 7, obj(5, 2));
	check(import.header.type == RGFX_CMD_SHARED_EVENT_IMPORT && import.obj_id == obj(5, 9) &&
	          import.name == 7 && import.listen_queue_obj_id == obj(5, 2),
	      "SHARED_EVENT_IMPORT's fields");
	RgfxSharedEventUnname unname = rgfxSharedEventUnnameMessage(7);
	check(unname.header.type == RGFX_CMD_SHARED_EVENT_UNNAME && unname.reserved_10 == 0 &&
	          unname.name == 7,
	      "SHARED_EVENT_UNNAME's fields: context 0's");
	static_assert(sizeof(RgfxSharedEventName) == 40, "SHARED_EVENT_NAME is 40 bytes");
	static_assert(sizeof(RgfxSharedEventImport) == 40, "SHARED_EVENT_IMPORT is 40 bytes");
	static_assert(sizeof(RgfxSharedEventUnname) == 32, "SHARED_EVENT_UNNAME is 32 bytes");
	static_assert(sizeof(RgfxSharedEventValue) == 32, "SHARED_EVENT_VALUE is 32 bytes");

	std::printf("shared_event_names_test: %d checks passed\n", checks);
	return 0;
}
