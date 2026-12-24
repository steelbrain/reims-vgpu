// The SDK's IOEthernetController, with four slots of its parent's named as macOS's kernels have them,
// for the declarations of Apple's IO80211Controller, which derives from it.

#pragma once

#if defined(__arm64e__)
// The SDK's IONetworkController leaves its reserved slots 2 to 5 (331 to 334) unnamed, and the
// kernel's has methods there. An arm64e slot is signed with a number made of its method's name, so
// the kernel's call of one signed by the reserved name would panic: they get the kernel's names
// here. An x86-64 slot has no signature.
#ifdef _IONETWORKCONTROLLER_H
#error "include this before IOKit/network/IONetworkController.h, whose slots it names"
#endif
class IOMbufQueue;
#define _RESERVEDIONetworkController2() outputStart(IONetworkInterface *, unsigned int)
#define _RESERVEDIONetworkController3() setInputPacketPollingEnable(IONetworkInterface *, bool)
#define _RESERVEDIONetworkController4() \
	pollInputPackets(IONetworkInterface *, unsigned int, IOMbufQueue *, void *)
#define _RESERVEDIONetworkController5() \
	networkInterfaceNotification(IONetworkInterface *, unsigned int, void *)
#endif
#include <IOKit/network/IOEthernetController.h>
#if defined(__arm64e__)
#undef _RESERVEDIONetworkController2
#undef _RESERVEDIONetworkController3
#undef _RESERVEDIONetworkController4
#undef _RESERVEDIONetworkController5
#endif
