// RgfxDisplayBounds: which displays' rectangles the kext tells the host in DISPLAY_BOUNDS
// (design.md, "Multiple displays", "A drag across displays"). On x86-64 each framebuffer holds its
// display's rectangle in WindowServer's global space as WindowServer placed it (IOFBSetBounds,
// which IOFramebuffer::getBoundingRect reads; RgfxPointerOver.hpp), and on arm64 the kext holds
// each one a landing of its own moves of the cursor confirmed (RgfxDisplayPlaces.hpp); the host
// carries its captured pointer past one display's edge onto the display whose rectangle meets it
// there. Each move of the cursor, on any display, tells the host every display's rectangle that
// differs from the one the host was last told, so a rearrangement in System Settings reaches the
// host with the next move. A rectangle is counted told only once its command is on the ring, and
// the kext forgets them all at each reset of the device, which forgets them too.
//
// Header-only and free of the kernel's headers, so its native test (tests/display_bounds_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_DISPLAY_BOUNDS_HPP_
#define RGFX_DISPLAY_BOUNDS_HPP_

#include <stdint.h>

#include "RgfxPointerOver.hpp"
#include "reims_graphics_wire.h"

// The rectangle the host was last told of each display, by id, where it was told one.
struct RgfxBoundsTold {
	RgfxGlobalRect rects[RGFX_DISPLAYS_MAX];
	bool told[RGFX_DISPLAYS_MAX];
};

// Whether display `display`'s rectangle `rect` is to be told: a display the device can have, a
// rectangle with an area, and the host told none of the display's or another.
inline bool rgfxBoundsToTell(const RgfxBoundsTold &told, uint32_t display, const RgfxGlobalRect &rect)
{
	if (display >= RGFX_DISPLAYS_MAX || rect.maxx <= rect.minx || rect.maxy <= rect.miny)
		return false;
	if (!told.told[display])
		return true;
	const RgfxGlobalRect &was = told.rects[display];
	return was.minx != rect.minx || was.miny != rect.miny || was.maxx != rect.maxx ||
	       was.maxy != rect.maxy;
}

// DISPLAY_BOUNDS for display `display` at `rect`; its header is the post's.
inline RgfxDisplayBounds rgfxBoundsCommand(uint32_t display, const RgfxGlobalRect &rect)
{
	RgfxDisplayBounds command = {};
	command.display = display;
	command.min_x = rect.minx;
	command.min_y = rect.miny;
	command.max_x = rect.maxx;
	command.max_y = rect.maxy;
	return command;
}

// Display `display`'s `rect` as told, once its command is on the ring.
inline void rgfxBoundsWereTold(RgfxBoundsTold *told, uint32_t display, const RgfxGlobalRect &rect)
{
	if (display >= RGFX_DISPLAYS_MAX)
		return;
	told->rects[display] = rect;
	told->told[display] = true;
}

// The narrowest mode x86-64 macOS runs HiDPI on (design.md, "The display's density").
constexpr int32_t kRgfxHiDpiLeastWidth = 2048;

// Whether rectangles `a` and `b` share an area.
inline bool rgfxRectsOverlap(const RgfxGlobalRect &a, const RgfxGlobalRect &b)
{
	return a.minx < b.maxx && b.minx < a.maxx && a.miny < b.maxy && b.miny < a.maxy;
}

// The displays' rectangles as WindowServer placed them, brought to points where they are not.
// On x86-64, a display WindowServer runs HiDPI holds a rectangle (getBoundingRect) whose corner
// is in points and whose far corner is that corner plus the mode's pixels, so its rectangle is
// twice its size in points (measured on macOS 26 HiDPI at 1440 x 900 points, two 2880 x 1800
// pixel displays, the second placed at 1440,900: the rectangles came to the host as 0,0 to
// 2880,1800 and 1440,900 to 4320,2700, overlapping). WindowServer never
// overlaps two displays it does not mirror (a mirror's rectangle is the same rectangle), so
// where two placed rectangles overlap and are not one, each rectangle a HiDPI mode can have
// (at least kRgfxHiDpiLeastWidth wide, even on both sides) is halved from its corner. Where no
// two overlap the rectangles are kept: at 1x they are in points already.
inline void rgfxBoundsToPoints(RgfxGlobalRect *rects, const bool *placed, uint32_t count)
{
	bool overlapping = false;
	for (uint32_t i = 0; i < count && !overlapping; i++) {
		for (uint32_t j = i + 1; j < count && !overlapping; j++) {
			if (!placed[i] || !placed[j])
				continue;
			const RgfxGlobalRect &a = rects[i], &b = rects[j];
			const bool same = a.minx == b.minx && a.miny == b.miny && a.maxx == b.maxx &&
			                  a.maxy == b.maxy;
			overlapping = !same && rgfxRectsOverlap(a, b);
		}
	}
	if (!overlapping)
		return;
	for (uint32_t i = 0; i < count; i++) {
		if (!placed[i])
			continue;
		RgfxGlobalRect &rect = rects[i];
		const int64_t width = static_cast<int64_t>(rect.maxx) - rect.minx;
		const int64_t height = static_cast<int64_t>(rect.maxy) - rect.miny;
		if (width < kRgfxHiDpiLeastWidth || width % 2 != 0 || height % 2 != 0)
			continue;
		rect.maxx = static_cast<int32_t>(rect.minx + width / 2);
		rect.maxy = static_cast<int32_t>(rect.miny + height / 2);
	}
}

#endif // RGFX_DISPLAY_BOUNDS_HPP_
