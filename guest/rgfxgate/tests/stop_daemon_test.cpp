// Native tests of the stop request's launchd job (src/rgfx_stop_daemon.h): the
// file is a property list launchd reads as a system daemon's, whose one program
// is macOS's own /sbin/shutdown -h now, with no other key that runs anything,
// started by a service of the class the kext publishes at the host's
// request (guest/kext/src/RgfxStopRequest.hpp); and the pass writes it only
// where the file is missing or holds other bytes, in both architectures' builds. Build and run with
// `make test`.
#include "rgfx_stop_daemon.h"
#include "RgfxStopRequest.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace {
void check(bool ok, const char *what) {
	if (!ok) {
		std::fprintf(stderr, "stop_daemon_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

CFStringRef str(const char *s) {
	return CFStringCreateWithCString(kCFAllocatorDefault, s, kCFStringEncodingUTF8);
}

bool isString(CFTypeRef v, const char *want) {
	if (v == nullptr || CFGetTypeID(v) != CFStringGetTypeID())
		return false;
	CFStringRef w = str(want);
	bool same = CFStringCompare(static_cast<CFStringRef>(v), w, 0) == kCFCompareEqualTo;
	CFRelease(w);
	return same;
}

CFTypeRef get(CFDictionaryRef d, const char *key) {
	CFStringRef k = str(key);
	CFTypeRef v = CFDictionaryGetValue(d, k);
	CFRelease(k);
	return v;
}

CFDictionaryRef dict(CFTypeRef v) {
	return v != nullptr && CFGetTypeID(v) == CFDictionaryGetTypeID() ? static_cast<CFDictionaryRef>(v)
	                                                                  : nullptr;
}
} // namespace

int main() {
	// --- the file -------------------------------------------------------------
	CFDataRef data = CFDataCreate(kCFAllocatorDefault,
	                              reinterpret_cast<const UInt8 *>(kRgfxStopDaemon),
	                              static_cast<CFIndex>(kRgfxStopDaemonSize));
	CFPropertyListFormat format = kCFPropertyListBinaryFormat_v1_0;
	CFErrorRef error = nullptr;
	CFPropertyListRef plist = CFPropertyListCreateWithData(kCFAllocatorDefault, data,
	                                                       kCFPropertyListImmutable, &format, &error);
	check(plist != nullptr && error == nullptr, "the job is a property list");
	check(format == kCFPropertyListXMLFormat_v1_0, "an XML one");
	CFDictionaryRef job = dict(plist);
	check(job != nullptr, "its top is a dict");
	// Its label, which names its file in /Library/LaunchDaemons, the system's daemons.
	check(isString(get(job, "Label"), RGFX_STOP_DAEMON_LABEL), "its label");
	check(std::string(RGFX_STOP_DAEMON_PATH) ==
	          std::string("/Library/LaunchDaemons/") + RGFX_STOP_DAEMON_LABEL + ".plist",
	      "its file is its label's in /Library/LaunchDaemons");
	// Three keys and no other: no Program, RunAtLoad, KeepAlive, StartInterval or anything else
	// that would run a program or run it at another time.
	check(CFDictionaryGetCount(job) == 3, "three keys: Label, ProgramArguments, LaunchEvents");
	// macOS's own shutdown, halting now, and nothing else.
	CFTypeRef args = get(job, "ProgramArguments");
	check(args != nullptr && CFGetTypeID(args) == CFArrayGetTypeID(), "ProgramArguments");
	CFArrayRef a = static_cast<CFArrayRef>(args);
	check(CFArrayGetCount(a) == 3 && isString(CFArrayGetValueAtIndex(a, 0), "/sbin/shutdown") &&
	          isString(CFArrayGetValueAtIndex(a, 1), "-h") &&
	          isString(CFArrayGetValueAtIndex(a, 2), "now"),
	      "the one program is /sbin/shutdown -h now");
	// Started by the kext's service alone: one IOKit matching dict, by the kext's class.
	CFDictionaryRef events = dict(get(job, "LaunchEvents"));
	check(events != nullptr && CFDictionaryGetCount(events) == 1, "one launch event stream");
	CFDictionaryRef iokit = dict(get(events, "com.apple.iokit.matching"));
	check(iokit != nullptr && CFDictionaryGetCount(iokit) == 1, "IOKit matching, one event");
	CFDictionaryRef match = dict(get(iokit, RGFX_STOP_DAEMON_LABEL));
	check(match != nullptr && CFDictionaryGetCount(match) == 2, "the event's matching dict");
	check(std::strcmp(RGFX_STOP_DAEMON_CLASS, RGFX_STOP_REQUEST_CLASS) == 0,
	      "the job matches the class the kext publishes");
	check(isString(get(match, "IOProviderClass"), RGFX_STOP_REQUEST_CLASS),
	      "matched by the kext's class");
	check(get(match, "IOMatchLaunchStream") == kCFBooleanTrue, "launched by the match");
	CFRelease(plist);
	CFRelease(data);

	// --- the pass's verdict -----------------------------------------------------
	const uint8_t *same = reinterpret_cast<const uint8_t *>(kRgfxStopDaemon);
	check(rgfx_stop_daemon_verdict(nullptr, 0) == kRgfxStopDaemonWrite, "missing: written");
	check(rgfx_stop_daemon_verdict(same, kRgfxStopDaemonSize) == kRgfxStopDaemonKeep,
	      "the same bytes: kept");
	check(rgfx_stop_daemon_verdict(same, kRgfxStopDaemonSize - 1) == kRgfxStopDaemonWrite,
	      "a prefix: written");
	std::string other(kRgfxStopDaemon, kRgfxStopDaemonSize);
	other[other.find("now")] = 'N';
	check(rgfx_stop_daemon_verdict(reinterpret_cast<const uint8_t *>(other.data()), other.size()) ==
	          kRgfxStopDaemonWrite,
	      "other bytes of the same size: written");
	std::string longer = std::string(kRgfxStopDaemon, kRgfxStopDaemonSize) + "\n";
	check(rgfx_stop_daemon_verdict(reinterpret_cast<const uint8_t *>(longer.data()),
	                               longer.size()) == kRgfxStopDaemonWrite,
	      "more bytes: written");

	// --- the writer -------------------------------------------------------------
	// Both kexts take the request, so both builds of RgfxGate keep the job.
	std::ifstream in(RGFX_GATE_SRC "/RgfxGateStop.cpp");
	const std::string writer((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	check(writer.find("void keepStopDaemon() {") != std::string::npos, "the writer reads");
	check(writer.find("#if") == std::string::npos, "the job is kept on every architecture");
	std::puts("stop_daemon_test: OK");
	return 0;
}
