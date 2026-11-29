// The native test of RgfxDisplayBounds.hpp: which displays' rectangles are told the host (each
// display's first, and one that changed, never one without an area or past the device's
// displays), the command that tells one, and that a rectangle counts as told only once marked.
#include "RgfxDisplayBounds.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "display_bounds_test: FAILED: %s\n", what);
		std::exit(1);
	}
}
} // namespace

int main()
{
	// The wire's command: 40 bytes, the display then the rectangle past the 16-byte header.
	check(sizeof(RgfxDisplayBounds) == 40 && RGFX_CMD_DISPLAY_BOUNDS == 9, "the wire's");
	check(offsetof(RgfxDisplayBounds, display) == 16 && offsetof(RgfxDisplayBounds, min_x) == 20 &&
	          offsetof(RgfxDisplayBounds, max_y) == 32,
	      "its fields' offsets");
	check(RGFX_FEATURE_DISPLAY_BOUNDS == (1ull << 50), "DISPLAY_BOUNDS is feature bit 50");

	RgfxBoundsTold told = {};
	const RgfxGlobalRect left = {0, 0, 1920, 1080};
	const RgfxGlobalRect right = {1920, 200, 3840, 1280};
	// Nothing told yet: each display's is to be told.
	check(rgfxBoundsToTell(told, 0, left) && rgfxBoundsToTell(told, 1, right), "first, told");
	{
		const RgfxDisplayBounds command = rgfxBoundsCommand(1, right);
		check(command.display == 1 && command.min_x == 1920 && command.min_y == 200 &&
		          command.max_x == 3840 && command.max_y == 1280,
		      "the command holds the display and its rectangle");
		check(command.header.type == 0 && command.reserved_24 == 0, "the rest is zero");
	}
	// Until marked told, it stays to be told: a post the ring had no room for is tried again.
	check(rgfxBoundsToTell(told, 1, right), "unmarked, still to tell");
	rgfxBoundsWereTold(&told, 0, left);
	rgfxBoundsWereTold(&told, 1, right);
	check(!rgfxBoundsToTell(told, 0, left) && !rgfxBoundsToTell(told, 1, right),
	      "told, not again");
	// Display 1 moved left of display 0, as System Settings arranges it: told again.
	const RgfxGlobalRect moved = {-1920, 0, 0, 1080};
	check(rgfxBoundsToTell(told, 1, moved), "a moved rectangle, told");
	check(rgfxBoundsToTell(told, 1, {1920, 200, 3840, 1281}), "a resized one, told");
	// A rectangle of no area, and a display past the device's, never.
	check(!rgfxBoundsToTell(told, 1, {5, 5, 5, 10}) && !rgfxBoundsToTell(told, 1, {0, 9, 10, 3}),
	      "no area, not told");
	check(!rgfxBoundsToTell(told, RGFX_DISPLAYS_MAX, left), "past the device's displays");
	rgfxBoundsWereTold(&told, RGFX_DISPLAYS_MAX, left);
	// A reset forgets them all.
	told = {};
	check(rgfxBoundsToTell(told, 0, left), "after a reset, told again");

	// rgfxBoundsToPoints: two HiDPI displays as x86-64 WindowServer holds them, corners in
	// points and extents in pixels, overlap: both are halved from their corners.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {1440, 900, 4320, 2700}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, true};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].minx == 0 && rects[0].miny == 0 && rects[0].maxx == 1440 &&
		          rects[0].maxy == 900,
		      "HiDPI: display 0 in points");
		check(rects[1].minx == 1440 && rects[1].miny == 900 && rects[1].maxx == 2880 &&
		          rects[1].maxy == 1800,
		      "HiDPI: display 1 in points");
	}
	// Stacked, the second's corner at the first's bottom edge in points.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {0, 900, 2880, 2700}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, true};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].maxx == 1440 && rects[0].maxy == 900 && rects[1].miny == 900 &&
		          rects[1].maxx == 1440 && rects[1].maxy == 1800,
		      "HiDPI stacked: both in points, touching");
		check(!rgfxRectsOverlap(rects[0], rects[1]), "HiDPI stacked: no overlap left");
	}
	// At 1x the rectangles are points already and touch without overlapping: kept.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {2880, 0, 5760, 1800}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, true};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].maxx == 2880 && rects[1].minx == 2880 && rects[1].maxx == 5760,
		      "1x: kept");
	}
	// A mirror is the same rectangle twice: kept.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {0, 0, 2880, 1800}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, true};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].maxx == 2880 && rects[1].maxx == 2880, "mirrored: kept");
	}
	// A display too narrow for HiDPI is kept while a HiDPI one beside it is halved.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {1440, 0, 2822, 818}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, true};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].maxx == 1440 && rects[0].maxy == 900 && rects[1].maxx == 2822 &&
		          rects[1].maxy == 818,
		      "narrow display kept, HiDPI one halved");
	}
	// An unplaced display neither counts toward an overlap nor is changed.
	{
		RgfxGlobalRect rects[RGFX_DISPLAYS_MAX] = {{0, 0, 2880, 1800}, {100, 100, 3000, 2000}};
		bool placed[RGFX_DISPLAYS_MAX] = {true, false};
		rgfxBoundsToPoints(rects, placed, RGFX_DISPLAYS_MAX);
		check(rects[0].maxx == 2880 && rects[1].maxx == 3000, "unplaced: no overlap, kept");
	}

	std::printf("display_bounds_test: %d checks passed\n", checks);
	return 0;
}
