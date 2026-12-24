/*
 * What the last scan heard, for macOS 14, whose Wi-Fi family keeps none of it: it asks the driver
 * for one network after another once a scan is done. The device names each as it hears it. Nothing
 * here needs the kernel, so the native tests run it (tests/heard_test.cpp).
 *
 * A scan's networks take the place of the last one's as the scan ends well, so macOS finds a whole
 * list at any time; a scan that failed or was given up leaves the ones it did not hear.
 *
 * These releases cut one scan into parts, each for a few channels or a single one, and ask for the
 * next as one is done: macOS 13.7.8 made 7 of it, macOS 12.7.6 about 39. The device's scan has no
 * channels to name: each is of all that the host's radio can hear, and a host that is connected may
 * take seconds over it. So what follows closely on a scan that ended well is answered from that.
 */

#pragma once

#include <stdint.h>
#include <string.h>

#include "reims_wlan_wire.h"

struct RwlnHeard {
	static constexpr uint32_t kMost = 128;
	// How long after its end a scan answers for the same name, in ms: enough for all the parts of one
	// scan, 39 at kPartMs each, and so short that a person who looks at the Wi-Fi menu sees a network
	// that has just come up with macOS's next scan. It counts from the end of the device's scan, which
	// no answer from it puts off.
	static constexpr uint64_t kFreshMs = 5000;
	// How long such an answer takes: about what a radio listens on a channel or two.
	static constexpr uint32_t kPartMs = 100;

	struct Network {
		RwlNetwork network;
		bool now; // heard in the scan that runs, or in the last
		uint8_t elements[RWL_ELEMENTS_MAX];
	};

	Network networks[kMost];
	uint32_t count;
	uint32_t at; // the next one macOS is given
	uint64_t whole;            // when the last scan ended, in ms; 0 where it did not end well
	uint32_t name_length;      // the one name it looked for, 0 for every network
	uint8_t name[RWL_SSID_MAX];

	void begins(const RwlScan &scan)
	{
		whole = 0;
		name_length = scan.ssid_length;
		memcpy(name, scan.ssid, sizeof(name));
		for (uint32_t i = 0; i < count; i++)
			networks[i].now = false;
	}
	void ends(bool well, uint64_t now)
	{
		whole = well ? now : 0;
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
	// Whether the last scan answers this one too, which looks for the same.
	bool answers(const RwlScan &scan, uint64_t now) const
	{
		return whole != 0 && now - whole < kFreshMs && scan.ssid_length == name_length &&
		       memcmp(scan.ssid, name, name_length) == 0;
	}
	// macOS is given all of it from the start.
	void again() { at = 0; }
	// macOS gave the scan up, which has not heard everything.
	void cut() { whole = 0; }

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

	void clear()
	{
		count = at = 0;
		whole = 0;
	}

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
