// The uptime in nanoseconds. Through mach_absolute_time, which every build of the kext may import.
//
// Our own code.
#pragma once

#include <IOKit/IOLib.h>

inline uint64_t rgfxUptimeNs()
{
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
	return ns;
}
