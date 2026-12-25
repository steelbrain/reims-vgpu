// The station's timers are there for as long as the interface is, and what macOS asks before it is
// published or while it ends touches none of them. The order of a request and an end is the kernel's
// and is not run here: these are the rules the source keeps for any order.
#include "source.hpp"

namespace {

// Each request that uses a timer or makes a pass does so inside asked(), which refuses it where the
// interface is not published.
void requestsAsk()
{
	const std::string text = sourceOf("ReimsWlanRequests.cpp");
	unsigned found = 0;
	for (const char *use : {"Timer->", "serviceSoon()", "postJoin("}) {
		for (size_t at = text.find(use); at != std::string::npos; at = text.find(use, at + 1)) {
			const size_t asked = text.rfind("asked([", at), gated = text.rfind(" gated([", at);
			const size_t request = text.rfind("\nIOReturn ReimsWlanInterface::", at);
			check(asked != std::string::npos && asked > request &&
			          (gated == std::string::npos || gated < asked),
			      "a request that uses a timer needs the interface published");
			found++;
		}
	}
	check(found >= 9, "the requests that use a timer are found");
}

void endKeepsTimers()
{
	const std::string text = sourceOf("ReimsWlanInterface.cpp");
	const std::string end = functionOf(text, "void ReimsWlanInterface::unpublish()");
	const std::string freed = functionOf(text, "void ReimsWlanInterface::free()");
	const size_t ended = freed.find("unpublish()");
	for (const char *kept : {"passTimer", "scanTimer", "joinTimer", "retryTimer", "reportTimer", "queue"}) {
		const std::string drop = std::string("drop(") + kept + ")";
		check(!has(end, drop), "the end of the interface leaves its timers and queue there");
		check(freed.find(drop) != std::string::npos && freed.find(drop) > ended,
		      "they go as it is freed, once it has ended");
	}
	check(has(end, "ended = true"), "it ends once");
	for (const char *soon : {"void ReimsWlanInterface::serviceSoon()", "void ReimsWlanInterface::reportSoon()"})
		check(has(functionOf(text, soon), "if (published"), "nothing is due once it has ended");
	// The call of its own thread may wait for the gate as the interface ends, and would be made again.
	for (size_t at = text.find("void ReimsWlanInterface::takeLink()"); at != std::string::npos;
	     at = text.find("void ReimsWlanInterface::takeLink()", at + 1))
		check(has(text.substr(at, 60), "asked(["), "a link is taken only while it is published");
}

} // namespace

int main()
{
	requestsAsk();
	endKeepsTimers();
	std::printf("lifetime_test: OK (%d checks)\n", checks);
	return 0;
}
