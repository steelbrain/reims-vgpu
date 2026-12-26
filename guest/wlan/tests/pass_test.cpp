// One pass at a time works off the device's side, on a thread of its own, and what the family reads
// meanwhile needs no gate. The threads are the kernel's and are not run here: these are the rules the
// source keeps for any order of them.
#include "source.hpp"

namespace {

// The family's setLinkState() panics on the work queue's own thread, which is the interrupt's, and may
// let go of the gate while it waits: so service() runs from the pass timer's action, and all else asks
// for a pass.
void onePass()
{
	unsigned passes = 0;
	for (const char *file : {"ReimsWlanInterface.cpp", "ReimsWlanRequests.cpp", "ReimsWlanEthernet.cpp",
	                         "ReimsWlanInterface.hpp"}) {
		const std::string text = sourceOf(file);
		for (size_t at = text.find("service();"); at != std::string::npos; at = text.find("service();", at + 1)) {
			if (text.compare(at - 5, 5, "void ") == 0)
				continue; // its declaration
			const size_t timer = text.rfind("EventSource::", at);
			check(timer != std::string::npos && text.rfind("passTimer = ", at) != std::string::npos &&
			          text.rfind("passTimer = ", at) < timer && text.find("})", timer) > at,
			      "nothing but the pass timer's action works off the device");
			passes++;
		}
	}
	check(passes == 1, "which is one");
	const std::string text = sourceOf("ReimsWlanInterface.cpp");
	const std::string sources = functionOf(text, "bool ReimsWlanInterface::makeSources()");
	for (const char *source : {"interrupt = ", "retryTimer = "}) {
		const size_t from = sources.find(source), asks = sources.find("serviceSoon();", from);
		check(from != std::string::npos && asks != std::string::npos &&
		          asks < sources.find(" = IOTimerEventSource::", from + std::string(source).size()),
		      "the interrupt and the retry ask for a pass");
	}
	check(has(functionOf(text, "void ReimsWlanInterface::serviceSoon()"), "passTimer->setTimeoutUS(0)"),
	      "which is due at once");
}

// The family may keep the gate while a pass tells it of the link, and have another thread read the
// channel or the network: a read that waited for the gate would never return.
void readsNeedNoGate()
{
	const std::string text = sourceOf("ReimsWlanRequests.cpp");
	for (const char *read : {"getCHANNEL", "getWCL_BSS_INFO", "getBEACON_INFO"}) {
		const std::string body = functionOf(text, std::string("IOReturn ReimsWlanInterface::") + read + "(");
		check(before(body, "IOLockLock(linkLock)", "network") && before(body, "network", "IOLockUnlock(linkLock)"),
		      "a read of the network is under the lock of its own");
		check(!has(body, "gated(") && !has(body, "asked("), "and does not wait for the gate");
	}
	const std::string link = functionOf(sourceOf("ReimsWlanInterface.cpp"), "void ReimsWlanInterface::onLink(");
	for (const char *write : {"\tnetwork = now", "memcpy(elements, "})
		check(before(link, "IOLockLock(linkLock)", write) && before(link, write, "IOLockUnlock(linkLock)"),
		      "a new network is written under it");
}

} // namespace

int main()
{
	onePass();
	readsNeedNoGate();
	std::printf("pass_test: OK (%d checks)\n", checks);
	return 0;
}
