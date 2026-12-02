// wire_sizes_test: each record of the wire header, as the guest compiles it, has the size the
// table pinned to the wire's version gives it (reims_graphics_wire_sizes.h; design.md, "The wire's
// version"). The kexts and the bundle lay their messages out and read the host's at these sizes, so
// a size that moved without RGFX_VERSION moving is one a guest of that version misreads, and fails
// the build here. The Makefile compiles it for each guest's target too: x86-64 and arm64e.
#include <cstdio>

#include "reims_graphics_wire.h"

static int checks;

#define RGFX_WIRE_SIZE(T, n)                                                                       \
	static_assert(sizeof(T) == n, #T " changed size without RGFX_VERSION moving");
#include "reims_graphics_wire_sizes.h"
#undef RGFX_WIRE_SIZE

static_assert(RGFX_WIRE_SIZES_VERSION == RGFX_VERSION,
              "reims_graphics_wire_sizes.h pins its sizes to another version than RGFX_VERSION");

int main()
{
#define RGFX_WIRE_SIZE(T, n) checks++;
#include "reims_graphics_wire_sizes.h"
#undef RGFX_WIRE_SIZE
	std::printf("wire_sizes_test: OK (%d checks, the records at wire version %d)\n", checks,
	            RGFX_VERSION);
	return 0;
}
