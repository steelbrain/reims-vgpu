// RgfxKickGate: whether the framebuffer's kick (an IOInterruptEventSource, which runs the work
// loop's service action) may be signalled. A signal reaches the work loop through the source, so
// none may be under way, and none may begin, once the source is off the work loop.
//
// ReimsGraphics::quiesce takes it off as the device stops, and kicks still come after that:
// IOFramebuffer::stop, which runs later, unregisters its interrupts, and each unregistration
// kicks. Any thread kicks, some with other locks held, so the gate is two words and no lock: a kick
// counts itself in flight, then looks whether the gate is open; the close shuts it, then waits
// until no kick is in flight.
//
// Each side writes one word and then reads the other's, so both orders are sequentially
// consistent, the close's read of the count too: with an acquire there, an arm64 CPU may read the
// count before its own store is seen (LDAPR), find none in flight, and take the source off under a
// kick that found the gate open.
//
// Header-only and free of the kernel's headers, so its native test (tests/kick_gate_test.cpp)
// builds it as the kext does.
//
// Our own code.
#ifndef RGFX_KICK_GATE_HPP_
#define RGFX_KICK_GATE_HPP_

#include <stdint.h>

// Zeros: shut, none in flight.
struct RgfxKickGate {
	bool open;
	uint32_t inFlight;
};

// The source is on the work loop: kicks may signal it.
inline void rgfxKickOpen(RgfxKickGate &g)
{
	__atomic_store_n(&g.open, true, __ATOMIC_SEQ_CST);
}

// A kick begins: true where it may signal the source. rgfxKickEnd follows either answer.
inline bool rgfxKickBegin(RgfxKickGate &g)
{
	__atomic_fetch_add(&g.inFlight, 1, __ATOMIC_SEQ_CST);
	return __atomic_load_n(&g.open, __ATOMIC_SEQ_CST);
}

inline void rgfxKickEnd(RgfxKickGate &g)
{
	__atomic_fetch_sub(&g.inFlight, 1, __ATOMIC_SEQ_CST);
}

// Shuts the gate and waits out the kicks in flight, calling `pause` between looks: from its return
// no kick signals the source.
template <typename Pause>
inline void rgfxKickClose(RgfxKickGate &g, Pause pause)
{
	__atomic_store_n(&g.open, false, __ATOMIC_SEQ_CST);
	while (__atomic_load_n(&g.inFlight, __ATOMIC_SEQ_CST) != 0)
		pause();
}

#endif // RGFX_KICK_GATE_HPP_
