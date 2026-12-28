// RgfxGate's look-up of a kernel function no KPI exports, ml_gpu_stat_update,
// which charges a thread GPU time, and clock_wakeup_calendar, which sets the
// wall clock after a suspend, or on arm64 the names that lead to it (rgfx_wake.h,
// RgfxGate.cpp): each is looked up by name through
// Graft's graft_kernel_symbol, whose miss sets the client's published state
// (GraftClient.<id> on the registry root, "<state>: <reason>") to "refused",
// naming the symbol. Neither is needed for the client's hooks, which are
// installed before it, so a miss must leave the client as it was: the look-up
// runs only where the state Graft published before it can be read and put back,
// and a miss puts it back. No kernel or Graft dependency, so the native tests
// run the exact code the kext runs (tests/gpu_stat_test.cpp).
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef KERNEL
#include <libkern/libkern.h> // memcpy, strlen in the kext
#else
#include <string.h>
#endif

// A client's state as Graft publishes it, split at its first ": ".
struct rgfx_client_state {
	char state[64];
	char reason[384]; // Graft writes at most 383 characters of "<state>: <reason>"
};

// Splits `published` ("<state>: <reason>") into `out`: false where it is null,
// holds no ": " after a state, or a part does not fit.
static inline bool rgfx_split_client_state(const char *published, struct rgfx_client_state *out) {
	if (!published || !out)
		return false;
	size_t at = 0;
	while (published[at] && !(published[at] == ':' && published[at + 1] == ' '))
		at++;
	if (!published[at] || at == 0 || at >= sizeof(out->state))
		return false;
	const char *reason = published + at + 2;
	const size_t reason_len = strlen(reason);
	if (reason_len >= sizeof(out->reason))
		return false;
	memcpy(out->state, published, at);
	out->state[at] = '\0';
	memcpy(out->reason, reason, reason_len + 1);
	return true;
}

// Looks `symbol` up with `look_up` (graft_kernel_symbol's shape, bound to the
// client: bool(const char *symbol, uint64_t *address)) where `published`, the
// client's state as Graft published it before, splits, and on a miss (false, or
// an address of 0) puts that state back with `set_state` (graft_client_state's
// shape: void(const char *state, const char *reason)). The address, or 0; 0
// with no look-up made where there is no state to put back.
template <typename LookUp, typename SetState>
static inline uint64_t rgfx_look_up_keeping_state(const char *published, const char *symbol,
                                                  LookUp &&look_up, SetState &&set_state) {
	struct rgfx_client_state before;
	if (!rgfx_split_client_state(published, &before))
		return 0;
	uint64_t address = 0;
	if (look_up(symbol, &address) && address != 0)
		return address;
	set_state(before.state, before.reason);
	return 0;
}
