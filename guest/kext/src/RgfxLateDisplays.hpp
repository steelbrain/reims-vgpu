// RgfxLateDisplays: when the arm64e kext ends a WindowServer that gave up on the displays before
// they came (design.md, "Multiple displays", "Displays that come after WindowServer's wait").
//
// WindowServer counts the displays it expects from the device tree and waits up to 30 seconds for
// their services; with none by then it goes on without a display, and takes none that comes later:
// the guest runs with its display black until WindowServer starts again. macOS starts the kexts of
// the auxiliary collection, this one among them, once its kernelmanagerd asks for them, after
// checks of its own, which on a slow guest (emulated, TCG) take longer than that wait (an arm64
// 14.6.1 guest: 49 seconds of checks, the kext's start 5 seconds after WindowServer gave up).
//
// So display 0's start notes the WindowServer that runs before any service registers, and looks
// again once a wait begun before the registrations must be over. The noted process is ended, for
// launchd to start again, only where no process has opened a display and that process has opened
// the accelerator: a WindowServer that has its displays opens them first, and the accelerator after
// (macOS 14.6.1), so one with the accelerator and no display has given up on them. Its accelerator
// client is also what says it is macOS's own (rgfxIsWindowServer). A WindowServer that starts after
// the services registered finds them, and is never ended. At most one is ended a boot.
//
// Header-only and free of the kernel's headers, so its native test (tests/late_displays_test.cpp)
// builds it as the kext does.
#ifndef RGFX_LATE_DISPLAYS_HPP_
#define RGFX_LATE_DISPLAYS_HPP_

#include <stdint.h>

// How long after the registrations the first look comes, in milliseconds: WindowServer's 30
// seconds, which a wait begun before them has spent by then, and a second over.
constexpr uint32_t kRgfxLateDisplaysMs = 31000;
// How far apart the looks after it come while the process has opened neither, and how many looks
// there are: a slow guest's WindowServer opens the accelerator some seconds after it gives up.
constexpr uint32_t kRgfxLateDisplaysAgainMs = 5000;
constexpr uint32_t kRgfxLateDisplaysLooks = 24;

struct RgfxLateDisplays {
	enum class Step {
		Done,  // no more looks
		Again, // look again in kRgfxLateDisplaysAgainMs
		End,   // end the noted process; no more looks
	};

	// The WindowServer that ran before the services registered, 0 for none.
	int noted = 0;
	uint32_t looks = 0;

	// A look, kRgfxLateDisplaysMs or more after the registrations: `running`, whether the noted
	// process still runs under its name; `displayOpen`, whether any process has a display service
	// open; `opened`, the process whose WindowServer client the accelerator made last, 0 for none.
	Step look(bool running, bool displayOpen, int opened)
	{
		if (!noted || !running || displayOpen)
			return Step::Done;
		if (opened == noted)
			return Step::End;
		// Another WindowServer has opened the accelerator: the noted one's session is over.
		if (opened)
			return Step::Done;
		return ++looks < kRgfxLateDisplaysLooks ? Step::Again : Step::Done;
	}
};

#endif // RGFX_LATE_DISPLAYS_HPP_
