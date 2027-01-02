// The native test of RgfxBattery.hpp: what a BATTERY event says in the terms of macOS's power
// source, in each of the states a laptop's battery has; that one too short, and one of a host
// without a battery, publish nothing; that an event of a later host's flags is read as far as it is
// known; and that the kext never has macOS put the guest to sleep or shut it down for it.
#include "RgfxBattery.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
std::string source(const char *file)
{
	std::ifstream in(std::string(RGFX_KEXT_SRC) + "/" + file);
	std::stringstream text;
	text << in.rdbuf();
	return text.str();
}

// What the kext reads of an event of `flags`, `percent` and `minutes`.
RgfxBatteryWord told(uint32_t flags, uint32_t percent, uint32_t minutes)
{
	RgfxBattery event = {};
	event.flags = flags;
	event.percent = percent;
	event.minutes = minutes;
	const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&event);
	RgfxBatteryWord word = 0;
	check(rgfxBatteryRead(bytes + sizeof(RgfxMsgHeader), sizeof(event) - sizeof(RgfxMsgHeader),
	                      &word),
	      "an event of its size reads");
	return word;
}

bool says(RgfxBatteryWord word, bool external, bool charging, bool full, uint32_t percent,
          int minutes)
{
	const RgfxBatterySays is = rgfxBatterySays(word);
	return is.external == external && is.charging == charging && is.full == full &&
	       is.percent == percent && is.minutes == minutes;
}
} // namespace

int main()
{
	const uint32_t here = RGFX_BATTERY_PRESENT;
	const uint32_t power = RGFX_BATTERY_PRESENT | RGFX_BATTERY_ON_POWER;
	const uint32_t unknown = RGFX_BATTERY_MINUTES_UNKNOWN;
	const int none = kRgfxBatteryNoTime;

	// Each state, as the power source says it.
	check(says(told(here, 57, 192), false, false, false, 57, 192), "in use");
	check(says(told(here, 57, unknown), false, false, false, 57, none),
	      "in use, the time unknown");
	check(says(told(power | RGFX_BATTERY_CHARGING, 57, 74), true, true, false, 57, 74),
	      "charging, with the time until it is full");
	check(says(told(power | RGFX_BATTERY_FULL, 100, unknown), true, false, true, 100, none),
	      "full");
	check(says(told(power, 80, 300), true, false, false, 80, none),
	      "on power and kept from charging: no time runs");
	check(says(told(here, 0, 0), false, false, false, 0, 0), "empty");

	// What no host says: each as the nearest of the above.
	check(says(told(here | RGFX_BATTERY_CHARGING | RGFX_BATTERY_FULL, 200, 70000), false, false,
	           false, 100, none),
	      "nothing charges or is full without power, above 100 %, or past the longest time");
	check(says(told(here | 0xfffffff0u, 57, 192), false, false, false, 57, 192),
	      "a later host's flags are dropped");

	// A host without a battery, and one that said nothing: nothing published. Once published it
	// stays, and says that the machine is on power with a full battery.
	const RgfxBatteryWord absent = told(0, 57, 192);
	check(says(absent, true, false, true, 100, none), "the battery went: full, on power");
	check(!rgfxBatteryPublishes(0, false), "nothing said: nothing published");
	check(!rgfxBatteryPublishes(absent, false), "no battery: nothing published");
	check(rgfxBatteryPublishes(told(here, 57, 192), false), "the first battery is published");
	check(!rgfxBatteryPublishes(told(here, 56, 190), true), "once");

	// An event too short changes nothing.
	RgfxBatteryWord word = 7;
	const uint8_t bytes[sizeof(RgfxBattery)] = {};
	check(!rgfxBatteryRead(bytes, sizeof(RgfxBattery) - sizeof(RgfxMsgHeader) - 1, &word) &&
	          word == 7,
	      "a short event is refused");

	// The guest is kept from an idle sleep while it shows that it runs on the battery, and then
	// alone.
	check(rgfxBatteryHoldsSleep(told(here, 57, 192)), "in use: held off");
	check(!rgfxBatteryHoldsSleep(told(power | RGFX_BATTERY_CHARGING, 57, 74)), "on power: not");
	check(!rgfxBatteryHoldsSleep(absent), "no battery: not");

	// The host decides when its VM sleeps or shuts down. So no source of the kext sends the kernel
	// the message by which a Mac's battery driver has it sleep at once, or sets the levels macOS
	// warns at; and none sets a design capacity, against which macOS judges the battery's health.
	const std::string cpp = source("RgfxBatterySource.cpp");
	check(cpp.find("updateStatus();") != std::string::npos, "the power source's file reads");
	for (const std::string &text : {cpp, source("ReimsGraphics.cpp")})
		for (const char *never : {"kIOPMPowerEmergency", "setAtWarnLevel", "setAtCriticalLevel",
		                          "kIOPMPSAtCriticalLevelKey", "DesignCapacity", "sleepSystem"})
			check(text.find(never) == std::string::npos, never);
	// The display's settings are made again after a platform driver's, and read again by the daemon
	// only where they were: a feature that came each time would have it read them for nothing.
	check(cpp.find("if (root && keepDisplayOn(root))\n\t\treadSettingsAgain(root);") !=
	          std::string::npos,
	      "the settings are read again where they changed");
	check(kRgfxBatteryLooks * kRgfxBatteryLookSeconds >= 120, "the looks outlast a start");
	// Each look sends the daemon a message, which the kernel's updateStatus does not where nothing
	// changed: macOS 11's shows a new battery only then.
	check(source("ReimsGraphics.cpp")
	              .find("if (me->batteryLooks)\n\t\t\tme->batterySource->tellAgain();") !=
	          std::string::npos,
	      "each look has the daemon read the battery again");
	check(cpp.find("messageClients(kIOPMMessageBatteryStatusHasChanged);") != std::string::npos,
	      "with the message of a battery's change");
	// Display 0 alone is told, and its stop ends the thread call before what it reads goes.
	const std::string kext = source("ReimsGraphics.cpp");
	const size_t stop = kext.find("void ReimsGraphics::stopBattery()");
	check(kext.find("case RGFX_EVT_BATTERY:") != std::string::npos &&
	          stop != std::string::npos &&
	          kext.find("thread_call_cancel_wait(batteryCall)", stop) <
	              kext.find("batterySource->terminate()", stop),
	      "the call ends before the power source");
	std::puts("battery_test: OK");
	return 0;
}
