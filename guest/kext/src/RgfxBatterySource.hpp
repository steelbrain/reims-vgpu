// RgfxBatterySource: the power source by which macOS shows the host's battery (RgfxBattery.hpp,
// design.md "The host's battery"): a subclass of the kernel's IOPMPowerSource, a child of display
// 0's framebuffer, with no hardware under it. macOS's power daemon matches every IOPMPowerSource,
// reads its settings at each updateStatus, and gives them to the menu bar, System Settings, `pmset`
// and IOPSCopyPowerSourcesInfo.
//
// It imports only what every release of the set defines, all of it of the kernel's public
// interfaces.
//
// Our own code.
#ifndef RGFX_BATTERY_SOURCE_HPP_
#define RGFX_BATTERY_SOURCE_HPP_

#include <IOKit/pwr_mgt/IOPMPowerSource.h>
#include <IOKit/pwr_mgt/RootDomain.h>

#include "RgfxBattery.hpp"

class RgfxBatterySource final : public IOPMPowerSource {
	OSDeclareFinalStructors(RgfxBatterySource);

public:
	// The power source under `provider`, saying what `word` does, and registered: nullptr where it
	// does not start.
	static RgfxBatterySource *withProvider(IOService *provider, RgfxBatteryWord word);

	// Says what `word` does, and tells macOS where that is anything new. On one thread at a time,
	// which may wait.
	void say(RgfxBatteryWord word);
	// Has macOS's power daemon read it once more, with nothing new to say.
	void tellAgain();
	// Lets go of what it holds of the kernel's. Before it goes, once nothing is said any more.
	void end();

private:
	void setFlag(const char *key, bool is);

	// The kernel's assertion that holds off an idle sleep (rgfxBatteryHoldsSleep).
	IOPMDriverAssertionID awake;
};

#endif // RGFX_BATTERY_SOURCE_HPP_
