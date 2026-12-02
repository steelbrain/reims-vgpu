// Bounds of a surface block's mapping and of the bytes copied into a copy block.
#ifndef RGFX_SURFACE_BLOCK_SHAPE_HPP_
#define RGFX_SURFACE_BLOCK_SHAPE_HPP_

#include <stdint.h>

#include "RgfxPagesBlock.hpp"

constexpr uint64_t kRgfxSurfaceCopyMaxBytes = 256ull << 20;
// walkRuns temporarily holds two lists: at most 32 MiB together.
constexpr uint64_t kRgfxSurfaceRunMaxBytes = 16ull << 20;

inline bool rgfxSurfaceBlockShapeValid(uint64_t address, uint64_t length, uint64_t size,
                                       bool inPlace, uint64_t page, uint64_t blockPage)
{
	if (!page || !blockPage || (blockPage & (blockPage - 1)) || !length || !size || size % page ||
	    size > 2 * kRgfxSurfaceCopyMaxBytes)
		return false;
	if (!inPlace)
		return length <= kRgfxSurfaceCopyMaxBytes && size >= length;
	// Only metadata goes in the block; the surface uses the existing pages-mapping bound.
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
	const uint64_t finalRunRoom = (runRoom + blockPage - 1) / blockPage * blockPage;
	return runBytes <= kRgfxSurfaceRunMaxBytes &&
	       finalRunRoom <= 2 * kRgfxSurfaceCopyMaxBytes - holderSpan;
}

#endif
