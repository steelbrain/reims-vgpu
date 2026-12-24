/*
 * What the last scan heard, for macOS 14, whose Wi-Fi family keeps none of it: it asks the driver
 * for one network after another once a scan is done. The device names each as it hears it. Nothing
 * here needs the kernel, so the native tests run it (tests/heard_test.cpp).
 *
 * A scan's networks take the place of the last one's as the scan ends well, so macOS finds a whole
 * list at any time; a scan that failed or was given up leaves the ones it did not hear.
 */

#pragma once

#include <stdint.h>
#include <string.h>

#include "reims_wlan_wire.h"

struct RwlnHeard {
	static constexpr uint32_t kMost = 128;

	struct Network {
		RwlNetwork network;
		bool now; // heard in the scan that runs, or in the last
		uint8_t elements[RWL_ELEMENTS_MAX];
	};

	Network networks[kMost];
	uint32_t count;
	uint32_t at; // the next one macOS is given

	void begins()
	{
		for (uint32_t i = 0; i < count; i++)
			networks[i].now = false;
	}
	void ends(bool well)
	{
		if (well) {
			uint32_t kept = 0;
			for (uint32_t i = 0; i < count; i++) {
				if (!networks[i].now)
					continue;
				if (kept != i)
					memcpy(&networks[kept], &networks[i], sizeof(networks[0]));
				kept++;
			}
			count = kept;
		}
		at = 0;
	}

	// One access point's network (rwlnNetworkGood), in the place of what was known of it. Where
	// there is no room, it takes the place of the weakest, or is left out as the weakest itself.
	void put(const RwlNetwork &network, const void *elements)
	{
		uint32_t slot = 0;
		while (slot < count && memcmp(networks[slot].network.bssid, network.bssid, 6) != 0)
			slot++;
		if (slot == kMost) {
			slot = 0;
			for (uint32_t i = 1; i < kMost; i++)
				if (weaker(networks[i], networks[slot]))
					slot = i;
			if (networks[slot].now && networks[slot].network.signal >= network.signal)
				return;
		} else if (slot == count) {
			count++;
		}
		Network &to = networks[slot];
		to.network = network;
		to.now = true;
		memcpy(to.elements, elements, network.elements_length);
	}

	void clear() { count = at = 0; }

	// The next one, null after the last; the one after that is the first again.
	const Network *next()
	{
		if (at >= count) {
			at = 0;
			return nullptr;
		}
		return &networks[at++];
	}

private:
	// One of an earlier scan goes first.
	static bool weaker(const Network &a, const Network &b)
	{
		return a.now != b.now ? !a.now : a.network.signal < b.network.signal;
	}
};
