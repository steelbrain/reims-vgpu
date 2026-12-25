/*
 * The network controller's command gate, moved between two work loops. Nothing here needs the
 * kernel, so the native tests run it (tests/gate_test.cpp).
 */

#pragma once

// Moves the gate from the loop it is on to another. A loop that refuses it leaves it where it was.
// Whether it is on the other loop then. A source taken off its loop is disabled, and whoever goes
// through a disabled gate sleeps until it is enabled again, so it is, on either loop.
template <typename Gate, typename Loop> bool rwlnMoveGate(Gate *gate, Loop *to)
{
	Loop *from = gate ? gate->getWorkLoop() : nullptr;
	if (from && from != to) {
		from->removeEventSource(gate);
		if (to->addEventSource(gate) != 0)
			from->addEventSource(gate);
		gate->enable();
	}
	return gate && gate->getWorkLoop() == to;
}
