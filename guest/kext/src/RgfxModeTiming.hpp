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
	// Not 0: `activePart`, 1 at least.
	uint64_t vBlank = (static_cast<uint64_t>(mode.height) * blankPart + activePart - 1) / activePart;
	if (vBlank < 8 + 6 + 1)
		vBlank = 8 + 6 + 1;
	t.vBlank = static_cast<uint32_t>(vBlank);
	t.vFront = t.vBlank - t.vSync - 6;
	const uint64_t total = static_cast<uint64_t>(t.hActive + t.hBlank) * (t.vActive + t.vBlank);
	// macOS takes the display's rate from this timing: CVDisplayLink's nominal period is
	// IOFBCurrentPixelCount / IOFBCurrentPixelClock (measured on an x86 Mac's 60 Hz panel:
	// 6225200 / 373510000 s, a nominal period of 16666755 ns), and WebKit rounds that
	// period's inverse to whole frames a second to pick its pages' rate. Others may cut it to whole
	// frames, which makes 59 of a 60 Hz mode that falls short of its rate by any amount, and of one
	// at its rate exactly too where they keep the period in nanoseconds, rounded (16666667 is
	// 59.9999988 Hz), or in single precision. So the clock is the next step of 10 kHz past the
	// mode's own and a millionth more, room for either rounding at every rate a display has. The
	// rate is over the mode's by a little more than 10 kHz over the frame's pixels at the most,
	// 0.0025 Hz at 2560x1440 and 0.03 Hz at 640x480: far below the half hertz that would change
	// WebKit's whole number. The host paces the refreshes by the mode's own rate.
	const uint64_t clock = total * mode.refreshMhz / 1000;
	t.pixelClock = ((clock + clock / 1000000) / 10000 + 1) * 10000;
	return t;
}

// The rate of a timing of `total` pixels a frame, blanking included, in thousandths of a hertz, to
// the nearest: for rgfxModeTiming's its mode's, or a little over, by which the mode is still found
// (RgfxDisplayModes::deviceMode). 0 for a timing of no pixels.
inline uint32_t rgfxTimingRefreshMhz(uint64_t pixelClock, uint64_t total)
{
	return total ? static_cast<uint32_t>((pixelClock * 1000 + total / 2) / total) : 0;
}

#endif // RGFX_MODE_TIMING_HPP_
