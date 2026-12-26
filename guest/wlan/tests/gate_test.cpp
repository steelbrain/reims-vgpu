// The network controller's gate goes to the Wi-Fi queue and back (RwlnGate.hpp).
#include "RwlnGate.hpp"
#include "source.hpp"

#include <algorithm>
#include <vector>

namespace {

struct Loop;

struct Gate {
	Loop *loop = nullptr;
	bool enabled = true;
	Loop *getWorkLoop() const { return loop; }
	// As IOCommandGate has it: a gate on no loop stays disabled.
	void enable() { enabled = enabled || loop; }
};

// As IOWorkLoop has it: it takes a gate that has no loop alone, and gives up its own alone, which
// is disabled by that.
struct Loop {
	std::vector<Gate *> gates;
	bool refuses = false;

	int addEventSource(Gate *gate)
	{
		if (refuses || gate->loop)
			return -1;
		gates.push_back(gate);
		gate->loop = this;
		return 0;
	}
	int removeEventSource(Gate *gate)
	{
		const auto at = std::find(gates.begin(), gates.end(), gate);
		if (at == gates.end())
			return -1;
		gates.erase(at);
		gate->loop = nullptr;
		gate->enabled = false;
		return 0;
	}
};

// The adapter is freed as the network controller, which takes the gate off the loop it started with,
// still has it: the gate has to be back there before the queue goes.
void freedInOrder(const std::string &text)
{
	const size_t from = text.find("void ReimsWlan::free()");
	const size_t back = text.find("rwlnMoveGate(getCommandGate(), startLoop)", from);
	const size_t queue = text.find("OSSafeReleaseNULL(workQueue)", from);
	const size_t loop = text.find("OSSafeReleaseNULL(startLoop)", from);
	check(from != std::string::npos && back < queue && queue < loop && loop != std::string::npos,
	      "the adapter gives the gate back before it lets go of either loop");
}

// The network controller asks its loop for a thread as it starts, and panics on the queue, which has
// none. Once an interface is there the gate has to be the queue's: with one of its own, a request that
// slept with the gate closed and one that waited for it kept each other until the next boot.
void sharedOnceStarted(const std::string &text)
{
	check(has(text, "IOWorkLoop *ReimsWlan::getWorkLoop() const { return gateShared ? workQueue : startLoop; }"),
	      "the adapter's loop is the one it started with, and the queue once the gate is shared");
	const std::string start = functionOf(text, "bool ReimsWlan::start(");
	check(before(start, "startLoop = provider->getWorkLoop()", "super::start(provider)") &&
	          before(start, "super::start(provider)", "shareGate()"),
	      "which is after the network controller started");
	check(before(start, "shareGate()", "makeInterface()"),
	      "and before macOS has an interface to ask anything of");
	const std::string share = functionOf(text, "void ReimsWlan::shareGate()");
	check(before(share, "gateShared = true",
	             "rwlnMoveGate(getCommandGate(), static_cast<IOWorkLoop *>(workQueue))"),
	      "and moves the gate to the queue");
}

} // namespace

int main()
{
	Loop start, queue;
	Gate gate;
	start.addEventSource(&gate);

	check(rwlnMoveGate(&gate, &queue), "the gate is on the queue");
	check(start.gates.empty() && queue.gates.size() == 1, "and on no other loop");
	check(gate.enabled, "and lets its callers through");
	check(rwlnMoveGate(&gate, &queue) && queue.gates.size() == 1, "once, asked twice");

	check(rwlnMoveGate(&gate, &start), "the gate is back on the loop it was made on");
	check(queue.gates.empty() && start.gates.size() == 1, "and off the queue");
	check(gate.enabled, "and lets its callers through there");
	check(start.removeEventSource(&gate) == 0, "where the network controller takes it off");

	start.addEventSource(&gate);
	queue.refuses = true;
	check(!rwlnMoveGate(&gate, &queue), "a queue that refuses the gate does not have it");
	check(gate.loop == &start && start.gates.size() == 1, "and the gate is back where it was");
	check(gate.enabled, "and works there");

	Gate none;
	check(!rwlnMoveGate(&none, &start), "a gate on no loop is not put on one");
	check(!rwlnMoveGate(static_cast<Gate *>(nullptr), &start), "nor is one that is not there");

	const std::string text = sourceOf("ReimsWlan.cpp");
	sharedOnceStarted(text);
	freedInOrder(text);
	std::printf("gate_test: OK (%d checks)\n", checks);
	return 0;
}
