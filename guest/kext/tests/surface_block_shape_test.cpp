// In-place surfaces map their pages; copy blocks hold the plane's bytes themselves.
#include "RgfxSurfaceBlockShape.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check(bool ok, const char *what)
{
	if (!ok) {
		std::fprintf(stderr, "surface_block_shape_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

int main()
{
	check(!rgfxSurfaceBlockShapeValid(0x1'0000'0000, 4096,
	                                2 * kRgfxSurfaceCopyMaxBytes - 4096, true, 4096, 16384),
	      "a 4 KiB plane's metadata is charged in 16 KiB process pages");
	check(rgfxSurfaceBlockShapeValid(0x1'0000'0000, 4096,
	                               2 * kRgfxSurfaceCopyMaxBytes - 16384, true, 4096, 16384),
	      "metadata fits exactly after 16 KiB span and block alignment");
	check(!rgfxSurfaceBlockShapeValid(0, 4096, 4096, true, 4096, 0), "no zero block page");
	check(!rgfxSurfaceBlockShapeValid(0, 4096, 4096, true, 4096, 3), "no non-power-of-two block page");
	for (uint64_t page : {uint64_t{4096}, uint64_t{16384}}) {
		const uint64_t address = 0x1'0000'0000;
		const uint64_t limit = kRgfxSurfaceCopyMaxBytes;
		const uint64_t runLimit = (16ull << 20) / sizeof(RgfxPageRun) * page;
		check(!rgfxSurfaceBlockShapeValid(address, runLimit + page, page, true, page, page),
		      "run-list construction stays within its kernel allocation budget");
		check(rgfxSurfaceBlockShapeValid(address, runLimit, page, true, page, page),
		      "a mapping at the run-list budget");
		// Past the holder's span: the hold room and the runs, a page at least, in whole pages.
		const uint64_t past = (RGFX_SURFACE_HOLD_ROOM + page + page - 1) / page * page;
		check(!rgfxSurfaceBlockShapeValid(address, page, 2 * limit - past + page, true, page, page),
		      "the metadata budget includes the hold room and the runs beyond the holder's span");
		check(rgfxSurfaceBlockShapeValid(address, page, 2 * limit - past, true, page, page),
		      "metadata at its complete block budget");
		check(rgfxSurfaceBlockShapeValid(address, limit, page, true, page, page),
		      "an in-place surface at the copy limit");
		check(rgfxSurfaceBlockShapeValid(address, limit + page, page, true, page, page),
		      "an in-place surface above 256 MiB needs only its metadata block");
		const uint64_t photoBytes = (uint64_t{6016} * 6016 * 8 + page - 1) / page * page;
		check(rgfxSurfaceBlockShapeValid(address, photoBytes, page, true, page, page),
		      "a 6016-square RGBA16Float surface stays in place");
		check(!rgfxSurfaceBlockShapeValid(address, kRgfxPagesBlockMaxBytes, page, true, page, page),
		      "the pages-block bound alone does not bound run-list allocations");
		check(!rgfxSurfaceBlockShapeValid(address, kRgfxPagesBlockMaxBytes + page, page, true, page, page),
		      "the pages-block bound refuses a longer mapping");
		check(rgfxSurfaceBlockShapeValid(address, limit, limit, false, page, page),
		      "a copy at its limit");
		check(!rgfxSurfaceBlockShapeValid(address, limit + page, limit + page, false, page, page),
		      "a copy above its limit is refused");
		check(!rgfxSurfaceBlockShapeValid(address, page * 2, page, false, page, page),
		      "a copy block must hold its plane");
		check(rgfxSurfaceBlockShapeValid(address + 1, page, page, false, page, page),
		      "a copy's source need not be page aligned");
		check(!rgfxSurfaceBlockShapeValid(address + 1, page, page, true, page, page),
		      "an in-place address must be aligned");
		check(!rgfxSurfaceBlockShapeValid(address, page + 1, page, true, page, page),
		      "an in-place length must be aligned");
		check(!rgfxSurfaceBlockShapeValid(UINT64_MAX - page + 1, page, page, true, page, page),
		      "an in-place address range must not wrap");
		for (bool inPlace : {false, true}) {
			check(!rgfxSurfaceBlockShapeValid(address, 0, page, inPlace, page, page), "no empty plane");
			check(!rgfxSurfaceBlockShapeValid(address, page, 0, inPlace, page, page), "no empty block");
			check(!rgfxSurfaceBlockShapeValid(address, page, page + 1, inPlace, page, page),
			      "the block must be page aligned");
			check(!rgfxSurfaceBlockShapeValid(address, page, 2 * limit + page, inPlace, page, page),
			      "no block over twice the copy limit");
		}
	}
	check(!rgfxSurfaceBlockShapeValid(0, 4096, 4096, true, 0, 4096), "no zero page size");
	std::puts("surface_block_shape_test: OK");
}
