// RgfxResumed: the kext's side of the device's RESUMED (RGFX_FEATURE_EXT_RESUMED, design.md, "The
// resume").
//
// A guest whose VM was suspended to disk, or stopped, goes on where it stopped, its time counter with it, so its
// wall clock is behind by the time in between. macOS does not put that right by itself within
// minutes (docs/lessons.md): its time service counts on by the same counter. So where the host says
// the VM came back (RGFX_EVT_RESUMED), the kext has the kernel do what it does at a wake from
// sleep: set the wall clock from the machine's clock, once and forwards only. The kernel's function
// is no KPI a kext links, so the kext asks RgfxGate, which looks it up through Graft
// (guest/rgfxgate/src/RgfxGate.cpp).
//
// Header-only and free of the kernel's headers, so its native test (tests/resumed_test.cpp) builds
// it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_RESUMED_HPP_
#define RGFX_RESUMED_HPP_

#include "reims_graphics_wire.h"

#include <stdint.h>

// The RESUMED bit the kext takes in DRIVER_FEATURES_EXT where the host offers it, on x86-64 and
// arm64e.
constexpr uint32_t kRgfxResumedTaken = RGFX_FEATURE_EXT_RESUMED;

// The platform function the kext calls on RgfxGate's service (callPlatformFunction) at a RESUMED,
// with no parameters: RgfxGate names it the same.
constexpr const char *kRgfxResumedFunction = "rgfx-resumed";

// What the kext writes into GUEST_CLOCK after it: whether the clock was `set`.
constexpr uint32_t rgfxGuestClockWord(bool set)
{
	return set ? RGFX_GUEST_CLOCK_SET : RGFX_GUEST_CLOCK_NOT_SET;
}

#endif // RGFX_RESUMED_HPP_
