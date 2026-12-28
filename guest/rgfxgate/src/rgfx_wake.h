// Where an arm64 kernel keeps clock_wakeup_calendar, the step at a wake from
// sleep that sets the wall clock from the machine's (RgfxGate.cpp,
// wakeCalendar). An x86-64 kernel names it; an arm64 one has no name for it,
// but it names the one function that calls it,
// IOPMrootDomain::powerChangeDone, and there the step is the call right before
// the call of clock_get_calendar_microtime, which is named too: the kernel sets
// the clock and then notes the time of the wake.
//
// A wrong address called is a kernel panic, so the place is taken only where
// everything agrees, and any doubt finds nothing: one such place in
// powerChangeDone; the two calls next to each other, with no branch between
// them; and the function there near the clock's reader, as both come from one
// source file, with the start of a function, and with calls of its own of the
// functions the step needs (the reader of kern.monotonicclock_usecs, and a
// lock's taking and leaving).
//
// It reads code only: powerChangeDone's own, and the found function's once that
// is known to lie near the reader. No kernel dependency, so the native test
// runs the code the kext runs (tests/wake_test.cpp), and tools/wake-find.cpp
// runs it over a kernel's file.
#pragma once
#include <stdint.h>

// The kernel's names, each a function's address, 0 where a kernel lacks it.
struct rgfx_wake_names {
	uint64_t done;   // IOPMrootDomain::powerChangeDone(unsigned long)
	uint64_t reader; // clock_get_calendar_microtime
	uint64_t sysctl; // kernel_sysctlbyname
	uint64_t lock;   // lck_ticket_lock
	uint64_t unlock; // lck_ticket_unlock
};

constexpr const char *kRgfxWakeDone = "__ZN14IOPMrootDomain15powerChangeDoneEm";
constexpr const char *kRgfxWakeReader = "_clock_get_calendar_microtime";
constexpr const char *kRgfxWakeSysctl = "_kernel_sysctlbyname";
constexpr const char *kRgfxWakeLock = "_lck_ticket_lock";
constexpr const char *kRgfxWakeUnlock = "_lck_ticket_unlock";

// Every arm64e function that calls another starts with pacibsp, so the next one
// ends the function before it.
constexpr uint32_t kRgfxPacibsp = 0xd503237fu;
constexpr uint64_t kRgfxWakeDoneMost = 0x4000;  // powerChangeDone's code read at most
constexpr uint64_t kRgfxWakeStepMost = 0x800;   // the step's
constexpr uint64_t kRgfxWakeApart = 0x20;       // between the two calls
constexpr uint64_t kRgfxWakeNear = 0x10000;     // between the step and the reader

// The target of `code`, the instruction at `at`, where it is a BL; else 0.
static inline uint64_t rgfx_wake_bl(uint32_t code, uint64_t at) {
	if ((code >> 26) != 0x25)
		return 0;
	const int64_t words = static_cast<int64_t>((code & 0x3ffffffu) ^ 0x2000000u) - 0x2000000;
	return at + static_cast<uint64_t>(words * 4);
}

// Whether `code` leaves the straight line some other way: B, B.cond, CBZ, CBNZ,
// TBZ, TBNZ, or a branch to a register, returns and calls among them.
static inline bool rgfx_wake_leaves(uint32_t code) {
	return (code >> 26) == 0x05 || (code >> 24) == 0x54 || (code & 0x7c000000u) == 0x34000000u ||
	       (code & 0xfe000000u) == 0xd6000000u;
}

// The step's address in the kernel whose code `read` gives (uint32_t(uint64_t
// address)), or 0 with `*why` saying what did not agree.
template <typename Read>
static inline uint64_t rgfx_wake_find(const struct rgfx_wake_names &n, Read &&read,
                                      const char **why) {
	*why = "a name is missing";
	if (!n.done || !n.reader || !n.sysctl || !n.lock || !n.unlock)
		return 0;
	*why = "powerChangeDone has no function's start";
	if ((n.done & 3) || (n.reader & 3) || read(n.done) != kRgfxPacibsp)
		return 0;
	uint64_t before = 0, before_at = 0, step = 0;
	unsigned places = 0;
	uint64_t at = n.done + 4;
	for (;; at += 4) {
		*why = "powerChangeDone has no end";
		if (at - n.done >= kRgfxWakeDoneMost)
			return 0;
		const uint32_t code = read(at);
		if (code == kRgfxPacibsp)
			break;
		const uint64_t target = rgfx_wake_bl(code, at);
		if (target == n.reader) {
			// Each call of the reader counts, so that a second one is a doubt.
			places++;
			step = before && at - before_at <= kRgfxWakeApart ? before : 0;
		}
		if (target) {
			before = target;
			before_at = at;
		} else if (rgfx_wake_leaves(code)) {
			before = 0;
		}
	}
	*why = "powerChangeDone does not read the clock at one place";
	if (places != 1)
		return 0;
	*why = "no call stands right before the clock's reading";
	if (!step)
		return 0;
	*why = "the call before the clock's reading is of no function near the reader";
	const uint64_t apart = step > n.reader ? step - n.reader : n.reader - step;
	if (step == n.reader || apart > kRgfxWakeNear || read(step) != kRgfxPacibsp)
		return 0;
	bool sysctl = false, lock = false, unlock = false;
	for (at = step + 4;; at += 4) {
		*why = "the function before the clock's reading has no end";
		if (at - step >= kRgfxWakeStepMost)
			return 0;
		const uint32_t code = read(at);
		if (code == kRgfxPacibsp)
			break;
		const uint64_t target = rgfx_wake_bl(code, at);
		sysctl |= target == n.sysctl;
		lock |= target == n.lock;
		unlock |= target == n.unlock;
	}
	*why = "the function before the clock's reading does not do the step's work";
	if (!sysctl || !lock || !unlock)
		return 0;
	*why = "";
	return step;
}
