// awdl0's rules that no native test can run, as the kernel's classes are not there: what it says to
// macOS's family, whose memory it uses, and how it goes on where the host or a queue has no room. Who
// makes and ends it is one_test.cpp's.
#include "source.hpp"

namespace {

const std::string text = sourceOf("ReimsWlanAwdl.cpp");

void asMacosHasIt()
{
	check(has(sourceOf("ReimsWlanAwdl.hpp"), "kInterfaceRole = RWLN_MACOS >= 13 ? 6 : 4;"),
	      "AWDL's role by macOS's own numbers");
	check(has(functionOf(text, "ReimsWlanAwdl *ReimsWlanAwdl::withController("),
	          "made->init(controller, &own, kInterfaceRole, \"awdl\")"),
	      "is what the interface is made with");
}

// An AWDL interface has no manager in getP2PSkywalkPeerMgr(). macOS knew no other device by it, and
// switched AWDL off for want of traffic.
void byTheFamilysOwnPeers()
{
	check(!has(text, "getP2PSkywalkPeerMgr()"), "nothing goes by a keeper of peers that is never there");
	for (const char *of : {"setLastUnicastTxLinkActivity(", "setLastUnicastRxLinkActivity("}) {
		const size_t at = text.find(of);
		check(at != std::string::npos && at - text.rfind("getPeerManager()", at) < 120,
		      "the times of the frames to and from one peer reach the family's");
	}
}

// The family gives a heard frame's buffer back late, so a pool is never freed.
void oneHeardPool()
{
	check(has(functionOf(text, "void ReimsWlanAwdl::onFrame("), "controller->awdlHeard()"),
	      "the frames heard are in the adapter's pool");
	check(!has(text, "IO80211DynamicBufferPool::withOptions(") &&
	          !has(sourceOf("ReimsWlanAwdl.hpp"), "IO80211DynamicBufferPool"),
	      "and the interface has none of its own");
	check(has(functionOf(sourceOf("ReimsWlan.cpp"), "IO80211DynamicBufferPool *ReimsWlan::awdlHeard()"),
	          "if (!heardPool)"),
	      "which is made once");
}

// The network stack holds the interface from the moment it is registered.
void staysWhereTheHostRefuses()
{
	const std::string publish = functionOf(text, "bool ReimsWlanAwdl::publish()");
	const std::string stack = "registerEthernetInterface(";
	check(before(publish, "makeTimers()", stack) && before(publish, "addEventSource(each)", stack),
	      "all that can fail of the kext's own comes before that");
	const size_t registered = publish.find("registerService("), older = publish.find("#else");
	check(before(publish, stack, "registerService(") && before(publish, "registerService(", "#else") &&
	          !has(publish.substr(registered, older - registered), "unpublish()"),
	      "and nothing takes it back after it");
	const std::string side = publish.substr(publish.rfind("gated(["));
	check(before(side, "published = true", "!ready()") && has(side, "retryTimer->setTimeoutMS(") &&
	          !has(side, "return false"),
	      "a side that the device refuses is tried again, with the interface there");
	const std::string made = functionOf(text, "IOReturn ReimsWlan::newAwdl(");
	check(!has(made, "release()") && !has(made, "detach("), "who makes it lets go of none that has started");
	const std::string end = functionOf(text, "void ReimsWlanAwdl::unpublish()");
	check(before(end, "gated([this]", "if (ended)") && before(end, "if (ended)", "ended = true;") &&
	          before(end, "ended = true;", "side->stop()"),
	      "which of two ends comes first is settled under the gate");
	const std::string freed = functionOf(text, "void ReimsWlanAwdl::free()");
	for (const char *kept : {"drop(passTimer)", "drop(windowTimer)", "drop(retryTimer)", "drop(reportTimer)",
	                         "drop(queue)"})
		check(!has(end, kept) && has(freed, kept), "its timers and queue stay until it is freed");
}

// macOS waits with its next packets until the sent ones are back.
void givesPacketsBackFirst()
{
	const std::string pass = functionOf(text, "void ReimsWlanAwdl::service()");
	check(before(pass, "completeSent()", "restartTransmit()"),
	      "a pass gives them back before it looks whether macOS may go on");
	check(pass.find("completeSent()") == pass.rfind("completeSent()"), "and nowhere after that");
	check(has(pass, "else if (sentCount)\n\t\tpassTimer->setTimeoutMS("),
	      "and comes again for those macOS had no room for");
}

void theWholeState()
{
	const std::string state = functionOf(text, "IOReturn ReimsWlanAwdl::getAWDL_SYNC_STATE(");
	check(has(state, "memcpy(static_cast<void *>(data), keptState, sizeof(keptState))"),
	      "macOS has the whole of the state it asks for, the master's address too");
	check(has(sourceOf("ReimsWlanAwdl.hpp"), "keptState[kRwlnAwdlSyncStateSize]"), "in its block's size");
}

} // namespace

int main()
{
	asMacosHasIt();
	byTheFamilysOwnPeers();
	oneHeardPool();
	staysWhereTheHostRefuses();
	givesPacketsBackFirst();
	theWholeState();
	std::printf("direct_test: OK (%d checks)\n", checks);
	return 0;
}
