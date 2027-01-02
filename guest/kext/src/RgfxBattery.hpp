// RgfxBattery: the kext's side of the device's BATTERY (RGFX_FEATURE_EXT_BATTERY, design.md, "The
// host's battery"): what the host's battery is now, as macOS is told of it.
//
// The host tells the guest's driver once it has started, and at each change after, where the host has
// a battery; from a host without one no event ever comes, and the kext publishes nothing. At the
// first event of a battery the kext publishes a power source of the kernel's own class
// (RgfxBatterySource.hpp), from which macOS's power daemon takes what the menu bar, System Settings
// and its apps show.
//
// Header-only and free of the kernel's headers, so its native test (tests/battery_test.cpp) builds
// it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_BATTERY_HPP_
#define RGFX_BATTERY_HPP_

#include "reims_graphics_wire.h"

#include <stdint.h>

// The battery as the work loop takes it from an event and the thread call that publishes it reads
// it: one word, so neither waits for the other. 0 is a host that said nothing yet.
typedef uint64_t RgfxBatteryWord;

constexpr uint64_t kRgfxBatterySaid = 1ull << 63;
constexpr uint32_t kRgfxBatteryFlags = RGFX_BATTERY_PRESENT | RGFX_BATTERY_ON_POWER |
                                       RGFX_BATTERY_CHARGING | RGFX_BATTERY_FULL;

// What a time the host does not know reads in a power source's TimeRemaining, in minutes.
constexpr int kRgfxBatteryNoTime = 0xffff;

// Reads a BATTERY event's payload, the bytes after its header: false for one too short, which
// changes nothing. A flag of a later host's is dropped.
inline bool rgfxBatteryRead(const volatile uint8_t *payload, uint32_t size, RgfxBatteryWord *word)
{
	if (size < sizeof(RgfxBattery) - sizeof(RgfxMsgHeader))
		return false;
	const volatile uint32_t *words = reinterpret_cast<const volatile uint32_t *>(payload);
	const uint32_t flags = words[0] & kRgfxBatteryFlags;
	const uint32_t percent = words[1] > 100 ? 100 : words[1];
	const uint32_t minutes =
	    words[2] >= static_cast<uint32_t>(kRgfxBatteryNoTime) ? kRgfxBatteryNoTime : words[2];
	*word = kRgfxBatterySaid | static_cast<uint64_t>(flags) << 32 |
	        static_cast<uint64_t>(percent) << 16 | minutes;
	return true;
}

// Whether the host has a battery.
inline bool rgfxBatteryHere(RgfxBatteryWord word)
{
	return (static_cast<uint32_t>(word >> 32) & RGFX_BATTERY_PRESENT) != 0;
}

// What the power source says, in the terms of IOPMPowerSource's settings.
struct RgfxBatterySays {
	// The machine runs on external power, and whether the battery charges from it.
	bool external;
	bool charging;
	bool full;
	// Of 100.
	uint32_t percent;
	// To empty, or while it charges to full; kRgfxBatteryNoTime where it is not known.
	int minutes;
};

inline RgfxBatterySays rgfxBatterySays(RgfxBatteryWord word)
{
	// The battery went, or a suspended VM goes on on a host without one. macOS's power daemon keeps
	// showing the last it read of a power source, as long as the guest runs, and passes over one that
	// says it has no battery (measured on macOS 26.7.2). So it says what asks nothing of anyone.
	if (!rgfxBatteryHere(word))
		return {true, false, true, 100, kRgfxBatteryNoTime};
	const uint32_t flags = static_cast<uint32_t>(word >> 32) & kRgfxBatteryFlags;
	RgfxBatterySays says = {};
	says.external = (flags & RGFX_BATTERY_ON_POWER) != 0;
	says.charging = says.external && (flags & RGFX_BATTERY_CHARGING) != 0;
	says.full = says.external && !says.charging && (flags & RGFX_BATTERY_FULL) != 0;
	says.percent = static_cast<uint32_t>(word >> 16) & 0xffff;
	// Plugged in and not charging, no time runs.
	says.minutes = says.charging || !says.external ? static_cast<int>(word & 0xffff)
	                                               : kRgfxBatteryNoTime;
	return says;
}

// Whether `word` publishes the power source, where none is `published`: a host that has a battery.
// Once published it stays (rgfxBatterySays).
inline bool rgfxBatteryPublishes(RgfxBatteryWord word, bool published)
{
	return !published && rgfxBatteryHere(word);
}

// How often after it was published, and how many seconds apart, the power source says again what it
// said, with no word of the host's. An x86-64 guest's platform driver makes the settings that the
// source changes (RgfxBatterySource.cpp) anew some time in its start, and the power daemon of macOS
// 11 shows a source that came while it ran only from its next message on (measured on 11.7.10).
constexpr uint32_t kRgfxBatteryLooks = 6;
constexpr uint32_t kRgfxBatteryLookSeconds = 20;

// Whether the guest is kept from an idle sleep of its own: while it shows that it runs on a
// battery. macOS lets most of what holds such a sleep off count on external power alone, and the
// host decides when a VM sleeps.
inline bool rgfxBatteryHoldsSleep(RgfxBatteryWord word)
{
	return !rgfxBatterySays(word).external;
}

#endif // RGFX_BATTERY_HPP_
