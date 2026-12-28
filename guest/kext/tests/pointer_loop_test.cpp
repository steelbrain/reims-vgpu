// pointer_loop_test: no report of the guest's own mouse, scroller or trackpad waits for a display's
// gate.
//
// IOHIDDevice::handleReport holds the gate of the device's getWorkLoop(), which is the provider's
// where the class defines none, so the framebuffer's: the gate the display's class holds while it
// waits for a command's answer (setMobileCursorImage's and setCursorImage's SET_CURSOR). The reports
// are handed over on the thread that takes the answers. So a POINTER_MOTION taken before the answer
// slept until the command timed out, 5 s in which no swap ended and no input arrived (measured,
// arm64 macOS 27.3). Each HID device of the kext's therefore has a work loop of its own, from before
// it is attached to its provider until after it is freed, and gets no report once it stops.
//
// The rules are read from the kext's sources (RGFX_KEXT_SRC, the Makefile's).
#include "check.hpp"
#include "kext_source.hpp"

#include <cstdio>
#include <filesystem>
#include <regex>
#include <string>

namespace {
bool has(const std::string &text, const char *pattern)
{
	return std::regex_search(text, std::regex(pattern));
}

size_t place(const std::string &text, const std::string &word, const std::string &where)
{
	const size_t at = text.find(word);
	check(at != std::string::npos, where + " has " + word);
	return at;
}

// Every class of the kext's that is an IOHIDDevice, by its header.
void everyHidDeviceHasALoop()
{
	static const std::regex derives(R"(class\s+(\w+)\s+(?:final\s+)?:\s*public\s+IOHIDDevice\b)");
	unsigned devices = 0;
	for (const auto &entry : std::filesystem::directory_iterator(RGFX_KEXT_SRC)) {
		const std::string file = entry.path().filename().string();
		if (entry.path().extension() != ".hpp" || file[0] == '.')
			continue;
		const std::string text = source(file.c_str());
		std::smatch made;
		if (!std::regex_search(text, made, derives))
			continue;
		devices++;
		const std::string name = made[1].str();
		check(has(body(text, made[0].str()), R"(IOWorkLoop\s*\*\s*getWorkLoop\(\)\s*const\s+override\s*;)"),
		      name + " has a getWorkLoop of its own, not its provider's");
	}
	check(devices == 2, "the kext has two classes of HID devices, each looked at below");
}

// The loop of the class `name` is made before the device is attached and started, answered by its
// getWorkLoop, and let go after the class's own free.
void theLoopOutlivesTheDevice(const std::string &name)
{
	const std::string text = source((name + ".cpp").c_str());
	const std::string answers = body(text, "IOWorkLoop *" + name + "::getWorkLoop() const");
	check(has(answers, R"(^\{\s*return\s+reportLoop;\s*\}$)"),
	      name + "'s getWorkLoop answers the device's own loop");

	const std::string makes = body(text, name + " *" + name + "::withProvider(IOService *provider)");
	const size_t made = place(makes, "reportLoop = IOWorkLoop::workLoop()", "withProvider");
	check(made < place(makes, "attach(provider)", "withProvider"),
	      name + "'s loop is made before the device is attached");
	check(made < place(makes, "start(provider)", "withProvider"),
	      name + "'s loop is made before the class's start takes it");

	const std::string frees = body(text, "void " + name + "::free()");
	check(place(frees, "IOHIDDevice::free()", "free") < place(frees, "loop->release()", "free"),
	      name + "'s loop outlives the class's own free");
}
} // namespace

int main()
{
	everyHidDeviceHasALoop();
	theLoopOutlivesTheDevice("RgfxPointerDevice");
	theLoopOutlivesTheDevice("RgfxTrackpadDevice");
	const std::string text = source("RgfxPointerDevice.cpp");
	const size_t told = text.find("addMatchingNotification(");
	check(told != std::string::npos && text.find("reportLoop = IOWorkLoop::workLoop()") < told,
	      "the loop is made before anything is told of the device");

	// The rings are taken no more once the devices stop, so no report comes behind that.
	const std::string stops = body(source("ReimsGraphics.cpp"), "void ReimsGraphics::stop(IOService *provider)");
	check(place(stops, "quiesce()", "stop") < place(stops, "stopPointerDevice()", "stop"),
	      "the rings' work ends before the devices stop");
	std::printf("pointer_loop_test: OK (%d checks)\n", checks);
	return 0;
}
