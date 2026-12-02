// RgfxHiddenCursor: where the cursor WindowServer hides goes, which the x86-64 kext reports as
// MOVE_CURSORs that leave it hidden when the host asks (POINTER_LOOK; design.md, "A pointer for
// games", "The hidden cursor's place").
//
// WindowServer hides the hardware cursor for as long as the guest's screen is recorded, and draws
// the cursor into the recording itself; a game hides it too, while it turns its camera by the
// mouse's motion. Neither moves the hidden cursor through the framebuffer's setCursorState. While
// a game hides it, though, WindowServer keeps writing where it is into the framebuffer's shared
// cursor state (StdFBShmem_t's cursorLoc), and the tablet's positions move that place; while the
// screen is recorded, it leaves that place where the recording hid the cursor. Measured on x86-64
// macOS 26.7.2 (lane sharecur, potluck jobs m3-max-78716 and m3-max-78811): a game's hidden
// cursor, disassociated from the mouse, associated, warped and on a captured display, moved under
// the tablet; a system recording's stayed put while the tablet and the guest's mouse moved the
// cursor. The host tells a game's hide by it.
//
// So when the host's POINTER_LOOK says its pointer moved the tablet during a hide, display 0's
// framebuffer looks every kRgfxHiddenPollNs, for kRgfxHiddenWatchNs past the last POINTER_LOOK,
// at the shared state of each display whose cursor the last MOVE_CURSOR of it hid, and reports
// each new place in a MOVE_CURSOR of that cursor still hidden, in MOVE_CURSOR's own terms: the
// shared state's place plus the difference from it that the hide's MOVE_CURSOR had (its hot
// spot, and the display's origin where the two differ in it). It reads nothing while the cursor
// shows, and nothing outside those looks. Each display's state is the kext's, under one lock
// with the posts of MOVE_CURSOR, so a report never reaches the host after a show the kext posted
// after reading it.
//
// Header-only and free of the kernel's headers, so its native test (tests/hidden_cursor_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_HIDDEN_CURSOR_HPP_
#define RGFX_HIDDEN_CURSOR_HPP_

#include <stdint.h>

#include "RgfxDisplayTable.hpp"
#include "reims_graphics_wire.h"

// How often the kext looks at the hidden cursor's place after a POINTER_LOOK.
constexpr uint64_t kRgfxHiddenPollNs = 10000000;

// How long after the last POINTER_LOOK the kext keeps looking: the host sends one at most every
// 50 ms while its pointer moves the tablet, so a tablet that keeps moving keeps it looking.
constexpr uint64_t kRgfxHiddenWatchNs = 150000000;

// A framebuffer's shared cursor state's place: `valid` false where WindowServer has made no
// shared cursor state for it yet.
struct RgfxSharedCursorAt {
	bool valid;
	int16_t x;
	int16_t y;
};

// A display's cursor as the last MOVE_CURSOR of it the kext posted left it, and the place of its
// hidden cursor last reported.
struct RgfxHiddenCursor {
	// That MOVE_CURSOR hid the cursor.
	bool hidden;
	// That MOVE_CURSOR's place less the display's shared cursor state's then, while `known`.
	bool known;
	int32_t offsetX;
	int32_t offsetY;
	// The shared state's place last reported, or the hide's.
	int16_t seenX;
	int16_t seenY;
};

// The kext posted a MOVE_CURSOR of the display to (x, y), shown or not, with its shared cursor
// state at `at`.
inline void rgfxHiddenCursorPosted(RgfxHiddenCursor *c, int32_t x, int32_t y, bool visible,
                                   RgfxSharedCursorAt at)
{
	c->hidden = !visible;
	c->known = at.valid;
	c->offsetX = at.valid ? x - at.x : 0;
	c->offsetY = at.valid ? y - at.y : 0;
	c->seenX = at.x;
	c->seenY = at.y;
}

// Whether the display's hidden cursor, its shared cursor state at `at`, moved since the last
// MOVE_CURSOR of it, and where to in MOVE_CURSOR's terms (*x, *y): false while the cursor shows,
// or with no shared state known.
inline bool rgfxHiddenCursorMoved(const RgfxHiddenCursor *c, RgfxSharedCursorAt at, int32_t *x,
                                  int32_t *y)
{
	if (!c->hidden || !c->known || !at.valid)
		return false;
	if (at.x == c->seenX && at.y == c->seenY)
		return false;
	*x = at.x + c->offsetX;
	*y = at.y + c->offsetY;
	return true;
}

// The kext reported the display's hidden cursor at its shared state's place `at`.
inline void rgfxHiddenCursorReported(RgfxHiddenCursor *c, RgfxSharedCursorAt at)
{
	c->seenX = at.x;
	c->seenY = at.y;
}

// The HIDDEN_PLACES the x86-64 kext sends once its mouse is up after each start: it reports where
// its hidden cursor goes. A host that knows the command sends POINTER_LOOK from then on; one
// built before it answers UNKNOWN_COMMAND, which no thread waits for, and sends none, so the kext
// never looks.
inline RgfxHiddenPlaces rgfxHiddenPlacesReported()
{
	RgfxHiddenPlaces places = {};
	places.reports = 1;
	return places;
}

// The display of a POINTER_LOOK whose payload (past its header) is `size` bytes at `payload`:
// false where it is too short to hold it.
inline bool rgfxPointerLookRead(const volatile uint8_t *payload, uint32_t size, uint32_t *display)
{
	if (size < sizeof(RgfxPointerLook) - sizeof(RgfxMsgHeader))
		return false;
	*display = rgfxPayload32(payload, 0);
	return true;
}

// The kext's looks at the hidden cursor: until when, on the kext's clock in ns, and whether a
// look is due (its thread call entered).
struct RgfxHiddenWatch {
	uint64_t until;
	bool looking;
};

// A POINTER_LOOK at `now`: the looks go on to kRgfxHiddenWatchNs past it. Whether the caller is
// to start them (enter the thread call kRgfxHiddenPollNs on), where none is due: a call entered
// again before it runs would run later, and a POINTER_LOOK every 50 ms would keep it from running
// at all.
inline bool rgfxHiddenWatchLook(RgfxHiddenWatch *w, uint64_t now)
{
	w->until = now + kRgfxHiddenWatchNs;
	if (w->looking)
		return false;
	w->looking = true;
	return true;
}

// A look ran at `now`: whether the caller is to look again kRgfxHiddenPollNs on, while the last
// POINTER_LOOK is recent; none is due once it is not.
inline bool rgfxHiddenWatchAgain(RgfxHiddenWatch *w, uint64_t now)
{
	if (now < w->until)
		return true;
	w->looking = false;
	return false;
}

#endif // RGFX_HIDDEN_CURSOR_HPP_
