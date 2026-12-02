// The native test of RgfxHiddenCursor.hpp: each display's hidden cursor's place, reported in
// MOVE_CURSOR's terms (the shared cursor state's place plus the hide's difference from it) each
// time it moves, never while it shows or with no shared state; the looks at it, started only by
// the host's POINTER_LOOK, one call due at a time, and ended kRgfxHiddenWatchNs past the last;
// and the records: the HIDDEN_PLACES the kext sends, and POINTER_LOOK's display.
#include "RgfxHiddenCursor.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "hidden_cursor_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

RgfxSharedCursorAt at(int16_t x, int16_t y)
{
	RgfxSharedCursorAt a = {};
	a.valid = true;
	a.x = x;
	a.y = y;
	return a;
}
} // namespace

int main()
{
	// A hide calibrates; each new place of the shared state is a move, in MOVE_CURSOR's terms.
	{
		RgfxHiddenCursor c = {};
		int32_t x = 0;
		int32_t y = 0;
		check(!rgfxHiddenCursorMoved(&c, at(100, 50), &x, &y), "nothing posted: no move");
		rgfxHiddenCursorPosted(&c, 104, 58, true, at(100, 50));
		check(!rgfxHiddenCursorMoved(&c, at(120, 60), &x, &y), "a shown cursor is not reported");
		rgfxHiddenCursorPosted(&c, 124, 68, false, at(120, 60));
		check(!rgfxHiddenCursorMoved(&c, at(120, 60), &x, &y), "the hide's own place");
		check(rgfxHiddenCursorMoved(&c, at(130, 65), &x, &y) && x == 134 && y == 73,
		      "a move: the shared place plus the hide's difference");
		check(rgfxHiddenCursorMoved(&c, at(130, 65), &x, &y),
		      "a move not reported is reported at the next look");
		rgfxHiddenCursorReported(&c, at(130, 65));
		check(!rgfxHiddenCursorMoved(&c, at(130, 65), &x, &y), "reported: no move");
		check(rgfxHiddenCursorMoved(&c, at(120, 60), &x, &y) && x == 124 && y == 68,
		      "back to the hide's place is a move");
		rgfxHiddenCursorReported(&c, at(120, 60));
		rgfxHiddenCursorPosted(&c, 124, 68, true, at(120, 60));
		check(!rgfxHiddenCursorMoved(&c, at(150, 70), &x, &y), "shown again: none");
	}
	// Each display's own difference.
	{
		RgfxHiddenCursor d0 = {};
		RgfxHiddenCursor d1 = {};
		int32_t x = 0;
		int32_t y = 0;
		rgfxHiddenCursorPosted(&d0, 1900, 500, false, at(1896, 492));
		rgfxHiddenCursorPosted(&d1, 2000, 500, false, at(80, 492));
		check(rgfxHiddenCursorMoved(&d1, at(90, 495), &x, &y) && x == 2010 && y == 503,
		      "display 1's, with display 1's difference");
		check(rgfxHiddenCursorMoved(&d0, at(1890, 492), &x, &y) && x == 1894 && y == 500,
		      "display 0's, with its own");
	}
	// No shared state made yet, at the hide or at a look: nothing is reported.
	{
		RgfxHiddenCursor c = {};
		int32_t x = 0;
		int32_t y = 0;
		rgfxHiddenCursorPosted(&c, 10, 10, false, RgfxSharedCursorAt{});
		check(!rgfxHiddenCursorMoved(&c, at(20, 20), &x, &y), "no shared state at the hide");
		rgfxHiddenCursorPosted(&c, 10, 10, false, at(10, 10));
		check(!rgfxHiddenCursorMoved(&c, RgfxSharedCursorAt{}, &x, &y), "none at the look");
	}
	// The looks: none due before a POINTER_LOOK (a host that sends none, built before
	// HIDDEN_PLACES, never has the kext look); one call due at a time; on while the last
	// POINTER_LOOK is recent.
	{
		RgfxHiddenWatch w = {};
		const uint64_t ms = 1000000;
		check(!w.looking && !rgfxHiddenWatchAgain(&w, 0), "no POINTER_LOOK: no look");
		check(rgfxHiddenWatchLook(&w, 1000 * ms), "the first POINTER_LOOK starts the looks");
		check(!rgfxHiddenWatchLook(&w, 1050 * ms), "one while a look is due starts none");
		check(rgfxHiddenWatchAgain(&w, 1060 * ms), "a look within the watch looks again");
		check(rgfxHiddenWatchAgain(&w, 1199 * ms), "the watch counts from the last POINTER_LOOK");
		check(!rgfxHiddenWatchAgain(&w, 1200 * ms), "the watch ends past it");
		check(!w.looking, "and no look is due");
		check(rgfxHiddenWatchLook(&w, 1300 * ms), "a POINTER_LOOK after the end starts them again");
	}
	// The records.
	{
		const RgfxHiddenPlaces places = rgfxHiddenPlacesReported();
		check(sizeof(places) == 24 && places.reports == 1 && places.reserved_14 == 0,
		      "HIDDEN_PLACES reports them");
		RgfxPointerLook event = {};
		event.header.type = RGFX_EVT_POINTER_LOOK;
		event.display = 3;
		uint8_t bytes[sizeof(event)];
		std::memcpy(bytes, &event, sizeof(event));
		uint32_t display = 0;
		check(rgfxPointerLookRead(bytes + sizeof(RgfxMsgHeader), sizeof(event) - sizeof(RgfxMsgHeader),
		                          &display) &&
		          display == 3,
		      "a whole POINTER_LOOK reads");
		check(!rgfxPointerLookRead(bytes + sizeof(RgfxMsgHeader), 4, &display), "a short one does not");
	}
	std::printf("hidden_cursor_test: %d checks passed\n", checks);
	return 0;
}
