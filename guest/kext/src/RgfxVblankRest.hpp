// RgfxVblankRest: when an arm64 guest's display has the device send its VBLANKs
// (ReimsGraphicsMobile.cpp). Header-only and free of the kernel's headers, so its native test
// (tests/vblank_rest_test.cpp) builds it as the kext does.
//
// Each VBLANK is an interrupt and a pass of the kext's work loop, and a display that has them on
// keeps the host's refresh thread on a timer. Nothing in an arm64 guest waits for one while the
// picture stands still. The kext takes a refresh's time from them for the swap it shows
// (RgfxVblankClock.hpp, RgfxLegacySwapInfo.hpp), and gives the framebuffer's class its note
// (note_vbl_ISR), which writes the class's own refresh count, time and period and tells nobody:
// the class sends those three to its vsync clients (IOMobileFramebufferEnableVSyncNotifications) as
// a swap completes, never at a refresh (read on 14.6.1, 15.6.1, 26.6.2, 27.0.1 and 27.3, whose own
// paravirtual display never makes the note at all). WindowServer paces itself, and the display
// links it feeds, by a timer of its own, which it lines up with the swaps' presentation times
// (27.0.1's QuartzCore).
//
// So the VBLANKs are on from a swap's present until kTail refreshes after its answer, and rest
// from there to the next present. The tail is long enough that no animation of 10 frames a second
// or more, at 120 Hz, turns them off between two of its frames.
//
// One lock is held around every call: the present's thread wakes them, the kext's work loop takes
// each VBLANK.
//
// Our own code.
#ifndef RGFX_VBLANK_REST_HPP_
#define RGFX_VBLANK_REST_HPP_

#include <stdint.h>

class RgfxVblankRest {
public:
	// The refreshes after the last swap's answer that the VBLANKs stay on for.
	static constexpr uint32_t kTail = 12;

	// The VBLANKs are wanted for kTail refreshes from here: whether they were off, and go on now.
	bool wake()
	{
		const bool starts = !on_;
		on_ = true;
		quiet_ = 0;
		return starts;
	}

	// A swap's surface is about to be presented: as wake(), and they stay on until its answer,
	// however long the host holds it.
	bool presents()
	{
		shows_ = true;
		return wake();
	}

	// The present was answered, or never sent.
	void answered()
	{
		shows_ = false;
		quiet_ = 0;
	}

	// A VBLANK came: whether they rest from here, as no swap waits and none came for kTail of them.
	bool refreshed()
	{
		if (!on_ || shows_ || ++quiet_ < kTail)
			return false;
		on_ = false;
		return true;
	}

	bool on() const { return on_; }

private:
	bool on_ = false;
	bool shows_ = false;
	uint32_t quiet_ = 0;
};

#endif // RGFX_VBLANK_REST_HPP_
