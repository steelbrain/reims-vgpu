// The native test of RgfxResumed.hpp: the x86-64 kext takes the bit, a RESUMED event has RgfxGate
// set the clock each time one comes, and the two kexts name the platform function the same.
#include "RgfxResumed.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
void check(bool ok, const char *what)
{
	if (!ok) {
		std::fprintf(stderr, "resumed_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

std::string source(const char *file)
{
	std::ifstream in(std::string(RGFX_KEXT_SRC) + "/" + file);
	std::stringstream text;
	text << in.rdbuf();
	return text.str();
}

bool holds(const std::string &text, const std::string &what)
{
	return text.find(what) != std::string::npos;
}

/// `text` from `from` to the `end` after it, or all of it from there where there is none.
std::string upTo(const std::string &text, size_t from, const char *end)
{
	const size_t at = text.find(end, from);
	return text.substr(from, at == std::string::npos ? at : at - from);
}
} // namespace

int main()
{
	check(kRgfxResumedTaken == RGFX_FEATURE_EXT_RESUMED, "the x86-64 kext takes bit 8");
	check(RGFX_EVT_RESUMED == 265, "the event is 0x109");

	const std::string kext = source("ReimsGraphics.cpp");
	const size_t event = kext.find("case RGFX_EVT_RESUMED:");
	check(event != std::string::npos && holds(upTo(kext, event, "return;"), "resumed();"),
	      "the event's handler is called for RESUMED");
	// The clock is set on a thread call, not in the work loop's gate, which a thread that holds
	// other locks may be in as it takes the event.
	const size_t handler = kext.find("void ReimsGraphics::resumed()");
	const size_t ask = kext.find("callPlatformFunction(kRgfxResumedFunction,");
	const size_t call = kext.find("void setClockResumed(");
	check(handler != std::string::npos && holds(upTo(kext, handler, "\n}\n"), "thread_call_enter("),
	      "the handler enters a thread call");
	check(call != std::string::npos && ask > call && ask < handler &&
	          kext.find("callPlatformFunction(kRgfxResumedFunction,", ask + 1) ==
	              std::string::npos,
	      "the thread call alone asks RgfxGate");

	const std::string gate = source("../../rgfxgate/src/RgfxGate.cpp");
	check(holds(gate, std::string("kResumedFunction = \"") + kRgfxResumedFunction + "\";"),
	      "RgfxGate names the function the same");

	std::printf("resumed_test: ok\n");
	return 0;
}
