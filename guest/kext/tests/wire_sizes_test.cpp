// wire_sizes_test: each record of the wire header, as the guest compiles it, has the size the
// table pinned to the wire's version gives it, and each register of BAR 0 its offset
// (reims_graphics_wire_sizes.h; design.md, "The wire's version"). The kexts and the bundle lay
// their messages out and read the host's at these sizes and offsets, so one that moved without
// RGFX_VERSION moving is one a guest of that version misreads, and fails the build here. The
// Makefile compiles it for each guest's target too: x86-64 and arm64e.
#include <cstdio>

#include "reims_graphics_wire.h"

static int checks;

#define RGFX_WIRE_SIZE(T, n)                                                                       \
	static_assert(sizeof(T) == n, #T " changed size without RGFX_VERSION moving");
#define RGFX_WIRE_REGISTER(R, at) static_assert(R == at, #R " moved without RGFX_VERSION moving");
#include "reims_graphics_wire_sizes.h"
#undef RGFX_WIRE_SIZE
#undef RGFX_WIRE_REGISTER

static_assert(RGFX_WIRE_SIZES_VERSION == RGFX_VERSION,
              "reims_graphics_wire_sizes.h pins its sizes to another version than RGFX_VERSION");

int main()
{
	int registers = 0;
#define RGFX_WIRE_SIZE(T, n) checks++;
#define RGFX_WIRE_REGISTER(R, at) registers++;
#include "reims_graphics_wire_sizes.h"
#undef RGFX_WIRE_SIZE
#undef RGFX_WIRE_REGISTER
	std::printf("wire_sizes_test: OK (%d checks, the records at wire version %d; %d registers)\n",
	            checks, RGFX_VERSION, registers);
	return 0;
}
