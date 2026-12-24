// The SDK's network controller as macOS 12 and 11 have it. Two of its methods, allocatePacketNoWait() and
// setHardwareAssists(), came with macOS 13, in slots that were reserved until then. Graft refuses a
// kext built to find them there, so for those two they have the reserved slots' names, which it
// passes over; the kext calls neither.

#pragma once

#include "../Release.h"

#if RWLN_MACOS < 13
#ifdef _IONETWORKCONTROLLER_H
#error "IONetworkController.h came before this file, with macOS 13's methods in it"
#endif
#define allocatePacketNoWait _RESERVEDIONetworkController6
#define setHardwareAssists _RESERVEDIONetworkController7
#endif
#include <IOKit/network/IONetworkController.h>
#if RWLN_MACOS < 13
#undef allocatePacketNoWait
#undef setHardwareAssists
#endif
