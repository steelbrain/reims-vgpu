// The native test of RgfxResumed.hpp: the kexts take the bit, a RESUMED event has RgfxGate
// set the clock each time one comes, and the two kexts name the platform function the same.
#include "RgfxResumed.hpp"
#include "check.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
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
	check(kRgfxResumedTaken == RGFX_FEATURE_EXT_RESUMED, "both kexts take bit 8");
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
	const std::string enters = upTo(kext, handler, "\n}\n");
	check(enters.find("&gResumedDisplay, this") < enters.find("thread_call_enter("),
	      "the call finds its display");
	check(call != std::string::npos && ask > call && ask < handler &&
	          kext.find("callPlatformFunction(kRgfxResumedFunction,", ask + 1) ==
	              std::string::npos,
	      "the thread call alone asks RgfxGate");
	// The host is told how it went, whichever way it went.
	const std::string asked = upTo(kext, call, "\n}\n");
	check(asked.find("&gResumedDisplay, nullptr") < asked.find("serviceMatching("),
	      "the display is taken before the clock is set");
	check(asked.rfind("tellClock(set == kIOReturnSuccess);") > asked.rfind("IOLog("),
	      "the thread call tells the host after its last branch");
	check(rgfxGuestClockWord(true) == RGFX_GUEST_CLOCK_SET &&
	          rgfxGuestClockWord(false) == RGFX_GUEST_CLOCK_NOT_SET && RGFX_REG_GUEST_CLOCK == 0x60,
	      "the word and its register");

	const std::string gate = source("../../rgfxgate/src/RgfxGate.cpp");
	check(holds(gate, std::string("kResumedFunction = \"") + kRgfxResumedFunction + "\";"),
	      "RgfxGate names the function the same");

	// The host is told that the guest sets its clock where it can and hears of each stop, after
	// the start's own reset, and by a notification that is gone before the stop's.
	check(holds(gate, std::string("kSetsClockFunction = \"") + kRgfxSetsClockFunction + "\";"),
	      "RgfxGate names the question the same");
	check(rgfxSaysItSetsClock(true, RGFX_FEATURE_EXT_RESUMED) &&
	          !rgfxSaysItSetsClock(false, RGFX_FEATURE_EXT_RESUMED) &&
	          !rgfxSaysItSetsClock(true, ~RGFX_FEATURE_EXT_RESUMED),
	      "no word from a guest that can't, or isn't told");
	const size_t published = kext.find("bool ReimsGraphics::gatePublished(");
	const std::string word = upTo(kext, published, "\n}\n");
	check(published != std::string::npos &&
	          holds(word, "callPlatformFunction(kRgfxSetsClockFunction,") &&
	          word.find("if (says)") < word.find("RGFX_GUEST_CLOCK_SETS"),
	      "the word follows RgfxGate's answer");
	const size_t starts = kext.find("\tstartClock();");
	check(starts != std::string::npos &&
	          starts > kext.find("RGFX_REG_STATUS, RGFX_STATUS_DRIVER_READY"),
	      "the word comes after the driver is ready");

	std::printf("resumed_test: ok\n");
	return 0;
}
