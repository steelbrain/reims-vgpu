// pulled_out_test: what the kext does where its PCI function is pulled out from under it, read from
// its sources (design.md, "A device pulled out"). No guest of QEMU's meets these paths, so nothing
// but this and a termination by hand sees them break:
//
// - What waits for the device ends as the termination begins (willTerminate). IOKit stops a user
//   client only once its calls have returned, and the framebuffer only once its clients have gone,
//   so a wait that ends at stop never ends.
// - No kick signals the work loop's source once it is off the work loop (RgfxKickGate.hpp).
// - A process that runs on keeps what it maps of the device, and only there: every other release
//   takes it out of the process.
// - The client gives its reference on its task back once, and the accelerator is held as long as
//   the state that points at it.
#include "check.hpp"
#include "kext_source.hpp"

#include <cstdio>
#include <string>

namespace {
size_t count(const std::string &text, const std::string &word)
{
	size_t n = 0;
	for (size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
		n++;
	return n;
}

// Each of `steps` is in `text`, one after the other.
void inOrder(const std::string &text, const std::string &where,
             std::initializer_list<const char *> steps)
{
	size_t from = 0;
	std::string last;
	for (const char *step : steps) {
		const size_t at = text.find(step, from);
		check(at != std::string::npos,
		      where + ": " + step + (last.empty() ? std::string(" is there") : " comes after " + last));
		from = at + 1;
		last = step;
	}
}
} // namespace

int main()
{
	const std::string framebuffer = source("ReimsGraphics.cpp");
	const std::string client = source("RgfxAcceleratorUserClient.cpp");
	const std::string contexts = source("RgfxAcceleratorUserClientContexts.cpp");
	const std::string window = source("RgfxAcceleratorUserClientWindow.cpp");

	// The waits end as the termination begins.
	inOrder(body(framebuffer, "bool ReimsGraphics::willTerminate("), "the framebuffer's willTerminate",
	        {"if (!isHead())", "endAnswers();", "super::willTerminate("});
	inOrder(body(framebuffer, "void ReimsGraphics::endAnswers()"), "endAnswers",
	        {"IOLockLock(stateLock)", "__atomic_store_n(&ready, false", "IOLockWakeup(stateLock, &w.done",
	         "IOLockWakeup(stateLock, &room", "IOLockUnlock(stateLock)", "rgfxSurfaceLocksStopped();"});
	inOrder(body(client, "bool RgfxAcceleratorUserClient::willTerminate("), "the client's willTerminate",
	        {"closeCompletions();", "super::willTerminate("});
	inOrder(body(contexts, "void RgfxAcceleratorUserClient::closeCompletions()"), "closeCompletions",
	        {"IOSimpleLockLockDisableInterrupt(completionSpin)", "completionsClosed = true;",
	         "thread_wakeup(&completionCount);"});

	// The kick's source goes off the work loop behind the gate, and is signalled through it alone.
	inOrder(body(framebuffer, "void ReimsGraphics::quiesce()"), "quiesce",
	        {"endAnswers();", "rgfxKickClose(kickGate", "workLoop->removeEventSource(kick)"});
	inOrder(body(framebuffer, "void ReimsGraphics::kickWorkLoop()"), "kickWorkLoop",
	        {"if (rgfxKickBegin(kickGate))", "kick->interruptOccurred(", "rgfxKickEnd(kickGate);"});
	check(count(framebuffer, "kick->interruptOccurred(") == 1, "one place signals the kick");
	inOrder(body(framebuffer, "bool ReimsGraphics::start("), "the framebuffer's start",
	        {"workLoop->addEventSource(kick)", "rgfxKickOpen(kickGate);"});

	// The mappings stay where the accelerator was terminated under the client, and go where the
	// process closed its connection or died.
	inOrder(body(client, "void RgfxAcceleratorUserClient::stop("), "the client's stop",
	        {"releaseContext(provider != nullptr && provider->isInactive());", "owner = nullptr;"});
	for (const char *end : {"clientClose()", "clientDied()"})
		inOrder(body(client, std::string("IOReturn RgfxAcceleratorUserClient::") + end), end,
		        {"releaseContext();"});
	const std::string release = body(contexts, "void RgfxAcceleratorUserClient::releaseContext(bool");
	inOrder(release, "releaseContext",
	        {"dropQueueHeaders(", "if (deviceGone)", "leaveMappings();", "} else {", "closeWindow();",
	         "closeDoorbellPage();", "closePoolBlocks();", "}", "closeContext("});
	check(count(release, "leaveMappings();") == 1 && count(release, "closeWindow();") == 1,
	      "releaseContext does one or the other");
	// Each mapping handed to the task leaves the client first, and is not let go of besides: the
	// export takes the client's reference.
	const std::string leave = body(window, "void RgfxAcceleratorUserClient::leaveMappings()");
	inOrder(leave, "leaveMappings",
	        {"IOMemoryMap *window = windowMap;", "windowMap = nullptr;",
	         "IOMemoryMap *doorbell = doorbellMap;", "doorbellMap = nullptr;",
	         "exportObjectToClient(task, window", "exportObjectToClient(task, doorbell",
	         "rgfxPoolBlocksTakeAny(", "exportObjectToClient(task, static_cast<IOMemoryMap *>(block.map)"});
	check(count(leave, "exportObjectToClient(") == 3, "leaveMappings hands over three kinds");
	check(count(leave, "elease") == 1 && leave.find("OSSafeReleaseNULL(memory);") != std::string::npos,
	      "and lets go of the window's memory alone, which its mapping holds");

	// One reference on the task, taken once nothing before it can fail and given back at the free.
	inOrder(body(client, "bool RgfxAcceleratorUserClient::initWithTask("), "initWithTask",
	        {"super::initWithTask(", "return false;", "task_reference(owningTask);",
	         "task = owningTask;"});
	inOrder(body(client, "void RgfxAcceleratorUserClient::free()"), "the client's free",
	        {"if (task)", "task_deallocate(task);", "task = nullptr;", "super::free();"});
	check(count(client, "task_reference(") == 1 && count(client, "task_deallocate(") == 1,
	      "the task's reference is taken once and given back once");

	// The accelerator is held once the state points at it, before anyone finds the state.
	inOrder(body(source("RgfxAcceleratorContexts.cpp"), "bool RgfxAccelerator::startContexts()"),
	        "startContexts",
	        {"__atomic_compare_exchange_n(&blocks", "\tretain();", "__atomic_store_n(&contextLock, lock"});

	std::printf("pulled_out_test: %d checks\n", checks);
	return 0;
}
