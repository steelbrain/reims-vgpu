// RgfxModeTiming: the detailed timing of a display's mode, from which macOS takes the display's
// rate. The x86-64 framebuffer gives it to IOFramebuffer (getTimingInfoForDisplayMode), and the
// arm64e front end's timing elements carry it (RgfxMobileModes.hpp). Header-only and free of the
// kernel's headers, for the native test (tests/mode_timing_test.cpp).
//
// Our own code.
#ifndef RGFX_MODE_TIMING_HPP_
#define RGFX_MODE_TIMING_HPP_

#include <stdint.h>

#include "RgfxDisplayModes.hpp"

// The active size with reduced blanking (VESA CVT's second reduced blanking: a fixed 80-pixel
// horizontal blank and at least 460 us of vertical blank), and the pixel clock in hertz.
struct RgfxModeTiming {
	uint64_t pixelClock;
	uint32_t hActive, hBlank, hFront, hSync;
	uint32_t vActive, vBlank, vFront, vSync;
};

inline RgfxModeTiming rgfxModeTiming(const RgfxMode &mode)
{
	RgfxModeTiming t = {};
	// 80 pixels of horizontal blank (8 front porch, 32 sync), and enough lines of vertical blank to
	// last 460 us at the mode's rate, at least the sync's 8 and the back porch's 6 and one front
	// porch line. 460 us is the fraction refreshMhz * 460 / 1e9 of a frame, so the blank is
	// vActive * f / (1 - f) lines.
	t.hActive = mode.width;
	t.hBlank = 80;
	t.hFront = 8;
	t.hSync = 32;
	t.vActive = mode.height;
	t.vSync = 8;
	const uint64_t blankPart = static_cast<uint64_t>(mode.refreshMhz) * 460;
	const uint64_t activePart = 1000000000ull > blankPart ? 1000000000ull - blankPart : 1;
	uint64_t vBlank = (static_cast<uint64_t>(mode.height) * blankPart + activePart - 1) / activePart;
	if (vBlank < 8 + 6 + 1)
		vBlank = 8 + 6 + 1;
	t.vBlank = static_cast<uint32_t>(vBlank);
	t.vFront = t.vBlank - t.vSync - 6;
	const uint64_t total = static_cast<uint64_t>(t.hActive + t.hBlank) * (t.vActive + t.vBlank);
	// macOS takes the display's rate from this timing: CVDisplayLink's nominal period is
	// IOFBCurrentPixelCount / IOFBCurrentPixelClock (measured on an x86 Mac's 60 Hz panel:
	// 6225200 / 373510000 s, a nominal period of 16666755 ns), and WebKit rounds that
	// period's inverse to whole frames a second to pick its pages' rate. Others cut it to whole
	// frames, and read a 60 Hz mode as 59 where the clock falls short of its rate by any amount. So
	// the clock is the mode's to the hertz, a part of one rounded up: at a whole rate it is exact,
	// and never does it give less than the mode's rate, nor more by as much as one pixel a second.
	t.pixelClock = (total * mode.refreshMhz + 999) / 1000;
	return t;
}

// The rate of a timing of `total` pixels a frame, blanking included, in thousandths of a hertz, to
// the nearest: rgfxModeTiming's gives back its mode's. 0 for a timing of no pixels.
inline uint32_t rgfxTimingRefreshMhz(uint64_t pixelClock, uint64_t total)
{
	return total ? static_cast<uint32_t>((pixelClock * 1000 + total / 2) / total) : 0;
}

#endif // RGFX_MODE_TIMING_HPP_
