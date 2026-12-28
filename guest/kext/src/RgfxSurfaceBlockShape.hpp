// RgfxSurfaceBlockShape: the shapes of a surface's shared block the kext makes
// (acquireSurfaceBlock), its asker's plane of `length` bytes at `address` in a block of `size`.
//
// A copy block holds the plane's bytes: at most kRgfxSurfaceCopyMaxBytes of them, in a block that
// holds them all. A block in place holds none of the plane, whose whole pages the device maps as
// they are, only the header and writers the holders map (`size`) and, past them, the plane's page
// runs, one a 4 KiB page at most: the plane is whole pages at a page's address, at most
// kRgfxSurfaceRunMaxBytes of runs (4 GiB of plane), and the block's span and runs, each in whole
// block pages (16 KiB on arm64), at most 2 * kRgfxSurfaceCopyMaxBytes together, as is any block's
// `size`. So planes over 256 MiB, up to 4 GiB, take blocks in place, and a copy block's plane
// stays at 256 MiB at most.
//
// Header-only and free of the kernel's headers, so its native test
// (tests/surface_block_shape_test.cpp) builds it as the kext does.
//
// Our own code.
#ifndef RGFX_SURFACE_BLOCK_SHAPE_HPP_
#define RGFX_SURFACE_BLOCK_SHAPE_HPP_

#include <stdint.h>

#include "RgfxPagesBlock.hpp"

// The most bytes of a plane a copy block holds; twice it, the most bytes of any surface block.
constexpr uint64_t kRgfxSurfaceCopyMaxBytes = 256ull << 20;
// The most bytes of a block in place's runs: the kext's walk of the plane holds two lists of
// them at once (walkRuns), at most 32 MiB together.
constexpr uint64_t kRgfxSurfaceRunMaxBytes = 16ull << 20;

// Whether the kext makes a block of `size` for a plane of `length` bytes at `address`, in place
// or a copy, the plane's pages being `page` bytes and the block's `blockPage`, a power of two.
inline bool rgfxSurfaceBlockShapeValid(uint64_t address, uint64_t length, uint64_t size,
                                       bool inPlace, uint64_t page, uint64_t blockPage)
{
	// Not 0: `page` and `blockPage`, refused before they divide.
	if (!page || !blockPage || (blockPage & (blockPage - 1)) || !length || !size || size % page ||
	    size > 2 * kRgfxSurfaceCopyMaxBytes)
		return false;
	if (!inPlace)
		return length <= kRgfxSurfaceCopyMaxBytes && size >= length;
	// The plane's pages are mapped where they are, within a pages block's bound; the block holds
	// its hold room and their runs past its span (rgfxSurfaceRunsFrom).
	RgfxPagesRange range = {};
	if (!rgfxPagesRange(address, length, page, &range) || range.base != address ||
	    range.length != length)
		return false;
	const uint64_t runBytes = length / page * sizeof(RgfxPageRun);
	const uint64_t runRoom = (runBytes + page - 1) / page * page;
	// The holder's span and final block use process pages: 16 KiB on arm64e.
	const uint64_t holderSpan = (size + blockPage - 1) / blockPage * blockPage;
	if (holderSpan > 2 * kRgfxSurfaceCopyMaxBytes)
		return false;
	const uint64_t finalRunRoom =
	    (RGFX_SURFACE_HOLD_ROOM + runRoom + blockPage - 1) / blockPage * blockPage;
	return runBytes <= kRgfxSurfaceRunMaxBytes &&
	       finalRunRoom <= 2 * kRgfxSurfaceCopyMaxBytes - holderSpan;
}

#endif
