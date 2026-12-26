// AWDL plans beside the Wi-Fi network only where it knows that network's channel. macOS gives it that
// by one of two ways, which part at macOS 15 (RwlnPayloads.hpp, abi/Release.h).
#include "RwlnPayloads.hpp"
#include "abi/Release.h"
#include "source.hpp"

// What a kext is compiled with goes by its own architecture, so tests.mk compiles this for that too.
#if RWLN_TEST_AS_KEXT
static_assert(!RWLN_AWDL || RWLN_TELLS_ACCESS_POINT || RWLN_SAYS_CHANNEL,
              "every kext with AWDL has a way to tell it the network's channel");
static_assert(!(RWLN_TELLS_ACCESS_POINT && RWLN_SAYS_CHANNEL), "and one alone");
static_assert(RWLN_MACOS >= 15 || (!RWLN_TELLS_MOVES && !RWLN_TELLS_ACCESS_POINT),
              "the interface of macOS 14 and older has no case for a channel that moved");
#if defined(__x86_64__)
static_assert(RWLN_MACOS < 15 || (RWLN_TELLS_MOVES && RWLN_TELLS_ACCESS_POINT),
              "macOS 15 and 26 hear of it with AWDL and without");
#endif
#endif

namespace {

// macOS 15 and 26: the access point, by which the family counts the interface as joined.
void byTheAccessPoint(const std::string &text)
{
	const std::string up = functionOf(text, "void ReimsWlanInterface::announce()");
	check(before(up, "setCurrentApAddress(", "setLinkStatus("),
	      "macOS has the access point before it hears that the link is up");
	const std::string down = functionOf(text, "void ReimsWlanInterface::withdraw()");
	check(has(down, "setCurrentApAddress(nullptr)"), "and none once the link is down");
	const std::string link = functionOf(text, "void ReimsWlanInterface::onLink(");
	check(before(link, "#if RWLN_TELLS_MOVES\n", "tell(kRwlnChannelMoved") &&
	          before(link, "tell(kRwlnChannelMoved", "#elif RWLN_SAYS_CHANNEL"),
	      "a channel that moved is told where macOS takes it");
}

// macOS 14 and older: the channel itself, at each link and each move (link_test.cpp has when).
void byTheChannel(const std::string &text)
{
	const std::string pass = functionOf(text, "void ReimsWlanInterface::service()");
	check(has(pass, "if (hostLink.saysNoChannel())\n\t\tsayChannel(false);") &&
	          has(pass, "if (hostLink.saysChannel())\n\t\tsayChannel(true);"),
	      "a pass says each channel that is due");
	const std::string says = functionOf(text, "void ReimsWlanInterface::sayChannel(");
	check(has(says, "setInfraChannel("), "to the family");
	check(before(says, "setInfraChannel(", "#if RWLN_MACOS == 14") &&
	          before(says, "#if RWLN_MACOS == 14", "tellAwdlChannel(is)"),
	      "and on macOS 14, whose controller passes it on to nobody, then to awdl0 itself");
	check(has(functionOf(sourceOf("ReimsWlan.cpp"), "void ReimsWlan::tellAwdlChannel("),
	          "reportDataPathEvents(kRwlnChannelMoved"),
	      "as the message AWDL has a case for");
}

} // namespace

int main()
{
	const std::string text = sourceOf("ReimsWlanInterface.cpp");
	byTheAccessPoint(text);
	byTheChannel(text);
	std::printf("channel_test: OK (%d checks)\n", checks);
	return 0;
}
