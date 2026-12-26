/*
 * When macOS is told that the adapter is there and up. It joins the networks it knows only once it
 * has heard that. Everything here is called under the adapter's gate. Nothing here needs the kernel,
 * so the native tests run it (tests/ready_test.cpp).
 */

#pragma once

#include <stdint.h>

#include "abi/Release.h"

struct RwlnReady {
	bool due; // macOS is still to hear it

	// The device starts, or Wi-Fi came on.
	void again() { due = true; }
	// Whether a pass is to say it, which it does once: with the data path up and Wi-Fi on.
	bool says(bool enabled, bool powered)
	{
		if (!due || !enabled || !powered)
			return false;
		due = false;
		return true;
	}

#if !RWLN_SKYWALK
	// macOS 13 and older set the power of an adapter they have taken in, on or off as it was left, and
	// again where they hear that the adapter is there. Until one has, it is told so once a second, for a
	// minute at most: it starts to listen some time after the adapter is there.
	static constexpr uint32_t kTellings = 60;
	uint32_t tellings; // how often

	// Whether to say it this second too. `listens`: macOS asked the adapter for something already.
	bool saysAgain(bool published, bool powerWasSet, bool listens)
	{
		if (!published || powerWasSet || tellings >= kTellings || !listens)
			return false;
		tellings++;
		return true;
	}
#endif
};

#if !RWLN_SKYWALK
// The power as macOS last set it.
struct RwlnPower {
	uint32_t now;
	bool wasSet; // to on or to off, also where that changed nothing

	// Whether it is another than it was.
	bool set(uint32_t want)
	{
		wasSet = true;
		if (want == now)
			return false;
		now = want;
		return true;
	}
};
#endif
