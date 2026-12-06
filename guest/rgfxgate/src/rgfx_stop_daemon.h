// The launchd job of the device's stop request, which RgfxGate keeps on the
// Data volume (RgfxGateStop.cpp), shared with the native tests. No kernel or
// Graft dependency.
//
// A guest in Setup Assistant shuts down at neither the keys nor the power
// button reims-ctl's stop sends. Where the host asks the guest to shut down,
// the x86-64 kext publishes a service of its class RGFX_STOP_DAEMON_CLASS
// (guest/kext/src/RgfxStopRequest.hpp's RGFX_STOP_REQUEST_CLASS; the test holds
// the two to one name), and launchd, matching it through the job's
// LaunchEvents (com.apple.iokit.matching, IOMatchLaunchStream), runs the job's
// one program: macOS's own /sbin/shutdown -h now. Nothing else: no script, no
// shell, no program of ours. The kext publishes the service only at a request
// made in the boot, never at its start, so the job never runs at a boot no stop
// asked of (docs/graphics-kext/design.md, "The stop request").
//
// launchd reads /Library/LaunchDaemons at its start, so the job runs from the
// boot after the one that wrote it.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef KERNEL
#include <libkern/libkern.h> // memcmp in the kext
#else
#include <string.h>
#endif

// The job's label, under the kexts' own bundle identifiers' prefix, and its
// file, which launchd reads as a system-wide daemon's.
#define RGFX_STOP_DAEMON_LABEL "ai.aneesiqbal.ReimsGraphics.stop"
#define RGFX_STOP_DAEMON_PATH "/Library/LaunchDaemons/" RGFX_STOP_DAEMON_LABEL ".plist"

// The class of the service the job matches.
#define RGFX_STOP_DAEMON_CLASS "RgfxStopRequestService"

// The job's whole file, byte for byte: the file is kept equal to it.
static const char kRgfxStopDaemon[] =
	"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
	"<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
	"\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
	"<plist version=\"1.0\">\n"
	"<dict>\n"
	"\t<key>Label</key>\n"
	"\t<string>" RGFX_STOP_DAEMON_LABEL "</string>\n"
	"\t<key>ProgramArguments</key>\n"
	"\t<array>\n"
	"\t\t<string>/sbin/shutdown</string>\n"
	"\t\t<string>-h</string>\n"
	"\t\t<string>now</string>\n"
	"\t</array>\n"
	"\t<key>LaunchEvents</key>\n"
	"\t<dict>\n"
	"\t\t<key>com.apple.iokit.matching</key>\n"
	"\t\t<dict>\n"
	"\t\t\t<key>" RGFX_STOP_DAEMON_LABEL "</key>\n"
	"\t\t\t<dict>\n"
	"\t\t\t\t<key>IOProviderClass</key>\n"
	"\t\t\t\t<string>" RGFX_STOP_DAEMON_CLASS "</string>\n"
	"\t\t\t\t<key>IOMatchLaunchStream</key>\n"
	"\t\t\t\t<true/>\n"
	"\t\t\t</dict>\n"
	"\t\t</dict>\n"
	"\t</dict>\n"
	"</dict>\n"
	"</plist>\n";

// The job's bytes, without the string's terminator.
static const size_t kRgfxStopDaemonSize = sizeof(kRgfxStopDaemon) - 1;

// What the pass does with the job's file.
enum RgfxStopDaemon {
	kRgfxStopDaemonKeep,  // the file holds the job byte for byte: nothing written
	kRgfxStopDaemonWrite, // missing (`existing` NULL) or other bytes: the job written
};

// The pass's verdict on the file's `existing` bytes (NULL where it is missing).
static inline RgfxStopDaemon rgfx_stop_daemon_verdict(const uint8_t *existing, size_t size) {
	if (existing != NULL && size == kRgfxStopDaemonSize &&
	    memcmp(existing, kRgfxStopDaemon, kRgfxStopDaemonSize) == 0)
		return kRgfxStopDaemonKeep;
	return kRgfxStopDaemonWrite;
}
