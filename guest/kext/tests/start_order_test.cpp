// start_order_test: the order of the register accesses that start ReimsGraphics::start and
// RgfxAccelerator::start, which the host reads to tell a kext of another build from one of its
// own (design.md, "The guest's bundle, told to the host"; crates/reims-vgpu-graphics's
// device/guest_drivers.rs).
//
// The host counts a read of VERSION, on a started device, that no other register access follows
// within its LEFT_AFTER (60 s) as a driver that left at its version check. So each start must
// read MAGIC, then VERSION, and touch no other register before REGION_SIZE_HI, with nothing that
// waits between the version check and that read. A kext that reordered its start, or waited there,
// would make the host tell a healthy guest that its drivers are old: this test fails first.
//
// The starts are read from the kext's sources (RGFX_KEXT_SRC, the Makefile's), with the two steps
// they share (RgfxDeviceBars.hpp) in the place of their calls.
#include "check.hpp"

#include <cstdio>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
std::string source(const char *file)
{
	std::ifstream in(std::string(RGFX_KEXT_SRC) + "/" + file);
	check(in.good(), std::string("read ") + file);
	std::stringstream text;
	text << in.rdbuf();
	return text.str();
}

// The body of the function whose definition starts with `head`, braces balanced; comments and
// string literals are dropped, so a word in either is not taken for a call.
std::string body(const std::string &text, const std::string &head)
{
	const size_t at = text.find(head);
	check(at != std::string::npos, head + " is defined");
	size_t open = text.find('{', at);
	check(open != std::string::npos, head + " has a body");
	std::string out;
	int depth = 0;
	for (size_t i = open; i < text.size(); i++) {
		if (text.compare(i, 2, "//") == 0) {
			i = text.find('\n', i);
			if (i == std::string::npos)
				break;
			out += '\n';
			continue;
		}
		if (text.compare(i, 2, "/*") == 0) {
			i = text.find("*/", i + 2) + 1;
			continue;
		}
		if (text[i] == '"') {
			for (i++; i < text.size() && text[i] != '"'; i++)
				if (text[i] == '\\')
					i++;
			out += "\"\"";
			continue;
		}
		out += text[i];
		if (text[i] == '{')
			depth++;
		else if (text[i] == '}' && --depth == 0)
			break;
	}
	return out;
}

struct Access {
	size_t at;
	std::string call;
	std::string reg;
};

// `text` with the body of `step`, one of RgfxDeviceBars.hpp's, in the place of its call's name.
std::string spliced(const std::string &text, const std::string &step, const std::string &caller)
{
	const size_t at = text.find(step + "(");
	check(at != std::string::npos, caller + " calls " + step);
	return text.substr(0, at) + body(source("RgfxDeviceBars.hpp"), "bool " + step + "(") +
	       text.substr(at + step.size());
}

// The register accesses in `text`, in order: the call, and the register, an offset from the
// mapping's address where the call takes an address.
std::vector<Access> accesses(const std::string &text)
{
	static const std::regex call(
	    R"(\b(readRegister|writeRegister|rgfxRegisterRead32|rgfxRegisterWrite32)\s*\(\s*)"
	    R"((?:\w+\s*\+\s*)?(\w*))");
	std::vector<Access> out;
	for (auto it = std::sregex_iterator(text.begin(), text.end(), call); it != std::sregex_iterator();
	     ++it)
		out.push_back({static_cast<size_t>(it->position(0)), (*it)[1].str(), (*it)[2].str()});
	return out;
}

// The calls that wait: a sleep, a delay, a wait for a service or an event.
const std::regex kWaits(R"(\b(IOSleep\w*|IODelay|IOPause|IOLockSleep\w*|commandSleep|assert_wait\w*|)"
                        R"(thread_block\w*|msleep|tsleep|delay_for_interval|delay|waitQuiet|)"
                        R"(waitForService|waitForMatchingService\w*|waitForIdle|semaphore_wait\w*|)"
                        R"(lck_mtx_sleep\w*|IOLockWait\w*)\s*\()");

bool reads(const Access &a)
{
	return a.call == "readRegister" || a.call == "rgfxRegisterRead32";
}

void checkStart(const char *file, const char *head)
{
	const std::string name = head;
	const std::string start =
	    spliced(spliced(body(source(file), head), "rgfxMapRegisters", name), "rgfxFindRegion", name);
	const std::vector<Access> all = accesses(start);
	check(!all.empty(), name + " reads the device's registers");
	check(reads(all[0]) && all[0].reg == "RGFX_REG_MAGIC",
	      name + " reads MAGIC first (it reads " + all[0].reg + ")");
	// MAGIC and VERSION, then REGION_SIZE_HI.
	size_t version = 0, region = 0;
	for (size_t i = 0; i < all.size(); i++) {
		const Access &a = all[i];
		if (a.reg == "RGFX_REG_REGION_SIZE_HI") {
			region = i;
			break;
		}
		check(reads(a) && (a.reg == "RGFX_REG_MAGIC" || a.reg == "RGFX_REG_VERSION"),
		      name + " touches only MAGIC and VERSION before REGION_SIZE_HI (it " + a.call + "s " +
		          a.reg + ")");
		if (a.reg == "RGFX_REG_VERSION" && version == 0)
			version = i;
	}
	check(version > 0, name + " reads VERSION after MAGIC");
	check(region > version && reads(all[region]),
	      name + " reads REGION_SIZE_HI after VERSION");
	// The version check's block: from the first read of VERSION to the end of its if, which
	// leaves; then nothing that waits before REGION_SIZE_HI.
	const size_t check_end = start.find('}', all[version].at);
	check(check_end != std::string::npos && check_end < all[region].at,
	      name + "'s version check ends before REGION_SIZE_HI");
	const std::string between = start.substr(check_end, all[region].at - check_end);
	std::smatch wait;
	check(!std::regex_search(between, wait, kWaits),
	      name + " waits between its version check and REGION_SIZE_HI (" +
	          (wait.empty() ? std::string() : wait[1].str()) + ")");
}
} // namespace

int main()
{
	checkStart("ReimsGraphics.cpp", "bool ReimsGraphics::start(IOService *provider)");
	checkStart("RgfxAccelerator.cpp", "bool RgfxAccelerator::start(IOService *provider)");
	// The one call between the framebuffer's check and REGION_SIZE_HI that is the kext's own, the
	// PAT's write on each CPU, waits for nothing either.
	const std::string pat = source("RgfxPat.cpp");
	std::smatch wait;
	check(!std::regex_search(pat, wait, kWaits),
	      "RgfxPat.cpp waits (" + (wait.empty() ? std::string() : wait[1].str()) + ")");
	// The waits are found: the pattern holds for what the kext calls elsewhere.
	check(std::regex_search(std::string("IOSleep(kGatePassLookMs);"), kWaits), "IOSleep is a wait");
	check(std::regex_search(std::string("IOService::waitForMatchingService(m, t)"), kWaits),
	      "waitForMatchingService is a wait");
	check(!std::regex_search(std::string("rgfxPatWriteBackEverywhere(\"start\");"), kWaits),
	      "the PAT's rendezvous is not a wait");
	std::printf("start_order_test: OK (%d checks)\n", checks);
	return 0;
}
