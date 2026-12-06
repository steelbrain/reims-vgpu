// RgfxStopRequest: the kext's side of the device's STOP_REQUEST (RGFX_FEATURE_EXT_STOP_REQUEST,
// design.md, "The stop request").
//
// A guest in Setup Assistant shuts down at neither the keys nor the power button reims-ctl's stop
// sends, and no documented kernel interface lets a kext shut macOS down cleanly. So where the host
// asks the guest to shut down (RGFX_EVT_STOP_REQUEST), the kext publishes a service of its own
// class, RGFX_STOP_REQUEST_CLASS, and a launchd job RgfxGate writes (guest/rgfxgate/src/
// rgfx_stop_daemon.h) matches it and runs macOS's own /sbin/shutdown -h now. The kernel shuts
// nothing down itself.
//
// The service is published at the first request of a boot and never at the kext's start, so a
// boot never starts with one, and the job never runs at a boot no stop asked of.
//
// Header-only and free of the kernel's headers, so its native test (tests/stop_request_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_STOP_REQUEST_HPP_
#define RGFX_STOP_REQUEST_HPP_

#include "reims_graphics_wire.h"

#include <stdint.h>

#ifndef RGFX_GUEST_ARM64
#define RGFX_GUEST_ARM64 0
#endif

// The class of the service the kext publishes at the host's request, which RgfxGate's launchd job
// matches by its IOProviderClass (rgfx_stop_daemon.h; its test holds the two to one name). Not
// RgfxStopRequest, the wire header's struct of the event, which the kext includes.
#define RGFX_STOP_REQUEST_CLASS "RgfxStopRequestService"

// The STOP_REQUEST bit the kext takes in DRIVER_FEATURES_EXT where the host offers it: the x86-64
// kext's. The arm64e kext takes none, so the host never asks an arm64 guest: an arm64 VM meets
// Setup Assistant at the first full boot after its restore, the boot whose RgfxGate pass would
// write the job, which launchd reads only at its next start.
constexpr uint32_t kRgfxStopRequestTaken = RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_STOP_REQUEST;

// Whether a STOP_REQUEST event publishes the service: where the kext took the bit (`takenExt`,
// DRIVER_FEATURES_EXT as the kext read it back) and has published none this boot (`published`).
// A host that offers no bit, or one the kext did not take, posts no request; one that posts it
// anyway publishes nothing.
inline bool rgfxStopRequestPublishes(uint32_t takenExt, bool published)
{
	return (takenExt & RGFX_FEATURE_EXT_STOP_REQUEST) != 0 && !published;
}

#endif // RGFX_STOP_REQUEST_HPP_
