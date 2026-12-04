// Native tests of RgfxGate's look-up of ml_gpu_stat_update (src/rgfx_gpu_stat.h):
// a miss puts the client's published state back as it was, a hit leaves it
// alone, and with no state to put back nothing is looked up. Graft's own
// graft_kernel_symbol and graft_client_state are stood in for as Graft's Start.cpp
// has them: a miss stores 0 and sets the client "refused", naming the symbol.
// Build and run with `make test`.
#include "rgfx_gpu_stat.h"
#include <cassert>
#include <cstdio>
#include <string>

namespace {
// The client's published state, as GraftClient.<id> holds it, and the kernel's
// one symbol the stand-in resolves.
struct Graft {
	std::string published;
	const char *defined;
	int look_ups = 0;
	int sets = 0;

	bool look_up(const char *symbol, uint64_t *address) {
		look_ups++;
		*address = defined && std::string(symbol) == defined ? 0xffffff8000123450ull : 0;
		if (!*address)
			set("refused", symbol);
		return *address != 0;
	}
	void set(const char *state, const char *reason) {
		sets++;
		published = std::string(state) + ": " + reason;
	}
	uint64_t run() {
		const std::string before = published;
		return rgfx_look_up_keeping_state(
		    before.empty() ? nullptr : before.c_str(), "_ml_gpu_stat_update",
		    [this](const char *s, uint64_t *a) { return look_up(s, a); },
		    [this](const char *state, const char *reason) { set(state, reason); });
	}
};
} // namespace

int main() {
	const std::string routed = "routed: 3 routes installed: _vnode_check_signature, _mac_file_check";

	// A kernel without the symbol: no charge, and the client reads as it did.
	{
		Graft g{routed, nullptr};
		assert(g.run() == 0);
		assert(g.look_ups == 1);
		assert(g.published == routed);
	}
	// A kernel with it: its address, and the state Graft had is untouched.
	{
		Graft g{routed, "_ml_gpu_stat_update"};
		assert(g.run() == 0xffffff8000123450ull);
		assert(g.sets == 0);
		assert(g.published == routed);
	}
	// No state published, or one that does not split: nothing to put back, so no
	// look-up is made and nothing is charged.
	for (const char *none : {"", "routed", ": no state", "routed:no space"}) {
		Graft g{none, "_ml_gpu_stat_update"};
		assert(g.run() == 0);
		assert(g.look_ups == 0 && g.sets == 0);
		assert(g.published == none);
	}
	// A reason holding ": " is split at the first, and put back whole.
	{
		const std::string colons = "routed: hooks: 3 AMFI ops: Sandbox's file_check_mmap";
		Graft g{colons, nullptr};
		assert(g.run() == 0);
		assert(g.published == colons);
	}
	// A state or reason too long to keep whole is not looked up, so never cut.
	{
		const std::string state(64, 's');
		Graft g{state + ": reason", nullptr};
		assert(g.run() == 0 && g.look_ups == 0);
		const std::string reason(384, 'r');
		Graft h{"routed: " + reason, nullptr};
		assert(h.run() == 0 && h.look_ups == 0);
		const std::string fits(383, 'r');
		Graft k{"routed: " + fits, nullptr};
		assert(k.run() == 0 && k.look_ups == 1 && k.published == "routed: " + fits);
	}
	// A look-up that answers true with an address of 0 is a miss too.
	{
		struct rgfx_client_state split;
		assert(rgfx_split_client_state(routed.c_str(), &split));
		assert(std::string(split.state) == "routed");
		int sets = 0;
		const uint64_t a = rgfx_look_up_keeping_state(
		    routed.c_str(), "_ml_gpu_stat_update",
		    [](const char *, uint64_t *address) { *address = 0; return true; },
		    [&sets](const char *, const char *) { sets++; });
		assert(a == 0 && sets == 1);
	}
	std::printf("gpu_stat_test: ok\n");
	return 0;
}
