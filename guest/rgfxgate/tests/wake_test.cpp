// Native tests of the search for an arm64 kernel's step at a wake
// (src/rgfx_wake.h), over code made up here: it is found where everything
// agrees, and any doubt finds nothing, with no read outside the two functions.
// Build and run with `make test`.
#include "rgfx_wake.h"
#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kNop = 0xd503201fu, kRet = 0xd65f03c0u, kB = 0x14000002u;
constexpr uint64_t kDone = 0xfffffe0007100000ull, kClock = 0xfffffe0007400000ull;
constexpr uint64_t kReader = kClock, kStep = kClock + 0x11e0, kOther = kClock + 0x3000;
constexpr uint64_t kSysctl = 0xfffffe0007600000ull, kLock = 0xfffffe0007000040ull,
                   kUnlock = 0xfffffe0007000140ull, kLog = 0xfffffe0007000240ull;

// A made-up kernel: functions laid out at their addresses. A word is a plain
// instruction, or a call written as its target's address.
struct Kernel {
	std::map<uint64_t, uint32_t> code;
	rgfx_wake_names names = {kDone, kReader, kSysctl, kLock, kUnlock};
	std::string why;

	void put(uint64_t at, const std::vector<uint64_t> &words) {
		for (const uint64_t w : words) {
			code[at] = w >> 32 ? 0x94000000u | (static_cast<uint32_t>((w - at) >> 2) & 0x3ffffffu)
			                   : static_cast<uint32_t>(w);
			at += 4;
		}
	}
	uint64_t find() {
		const char *said = nullptr;
		const uint64_t found = rgfx_wake_find(
		    names,
		    [this](uint64_t at) {
			    const auto c = code.find(at);
			    assert(c != code.end()); // a read outside the functions
			    return c->second;
		    },
		    &said);
		assert(said && (found != 0) == (said[0] == '\0'));
		why = said;
		return found;
	}
};

// powerChangeDone's end and the step's: the start of the function after it.
constexpr uint64_t kEnd = kRgfxPacibsp;
const std::vector<uint64_t> kStepCode = {kRgfxPacibsp, kNop, kSysctl, kLock, kLog,
                                         kNop,         kUnlock, kRet, kEnd};

Kernel right() {
	Kernel k;
	k.put(kDone, {kRgfxPacibsp, kLog, kNop, kB, kStep, kNop, kNop, kReader, kNop, kLog, kRet, kEnd});
	k.put(kStep, kStepCode);
	k.put(kOther, kStepCode);
	return k;
}
void refused(Kernel k, const char *why) {
	assert(k.find() == 0);
	if (k.why.find(why) == std::string::npos) {
		std::fprintf(stderr, "\"%s\" does not say \"%s\"\n", k.why.c_str(), why);
		assert(false);
	}
}
} // namespace

int main() {
	// The right place, with the step after the reader and before it.
	{
		Kernel k = right();
		assert(k.find() == kStep);
		k.put(kDone + 4 * 4, {kReader - 0x800});
		k.put(kReader - 0x800, kStepCode);
		assert(k.find() == kReader - 0x800);
	}
	// A name the kernel lacks: no code is read at all.
	for (uint64_t rgfx_wake_names::*name :
	     {&rgfx_wake_names::done, &rgfx_wake_names::reader, &rgfx_wake_names::sysctl,
	      &rgfx_wake_names::lock, &rgfx_wake_names::unlock}) {
		Kernel k = right();
		k.code.clear();
		k.names.*name = 0;
		refused(k, "a name is missing");
	}
	// Two places, each good by itself, and the same step at both.
	for (const uint64_t second : {kOther, kStep}) {
		Kernel k = right();
		k.put(kDone + 4 * 11, {second, kNop, kReader, kRet, kEnd});
		refused(k, "not read the clock at one place");
	}
	// None: the clock is not read, or read with no call right before it.
	{
		Kernel k = right();
		k.put(kDone + 4 * 7, {kNop});
		refused(k, "not read the clock at one place");
	}
	{
		Kernel k = right();
		k.put(kDone + 4, {kNop, kNop, kNop, kNop, kNop, kNop, kReader});
		refused(k, "no call stands right before");
	}
	// A branch between the two calls, of each kind, or too much code.
	for (const uint32_t leaves : {kB, 0x54000040u /* b.eq */, 0x34000040u /* cbz w0 */,
	                              0xb5000040u /* cbnz x0 */, 0x36000040u /* tbz */,
	                              0xb7000040u /* tbnz */, 0xd63f0100u /* blr x8 */, kRet}) {
		Kernel k = right();
		k.put(kDone + 4 * 5, {leaves});
		refused(k, "no call stands right before");
	}
	{
		Kernel k = right();
		k.put(kDone, {kRgfxPacibsp, kStep, kNop, kNop, kNop, kNop, kNop, kNop, kNop, kNop, kReader, kEnd});
		refused(k, "no call stands right before");
	}
	// Another call between them: it is that one's function that is looked at, a
	// far one, whose code is not read.
	{
		Kernel k = right();
		k.put(kDone + 4 * 5, {kLog});
		refused(k, "of no function near the reader");
	}
	// The reader called twice in a row is two places.
	{
		Kernel k = right();
		k.put(kDone + 4 * 6, {kReader});
		refused(k, "not read the clock at one place");
	}
	// powerChangeDone, or the function found, does not start as one, or has no end.
	{
		Kernel k = right();
		k.put(kDone, {kNop});
		refused(k, "no function's start");
		k = right();
		k.names.done += 2;
		refused(k, "no function's start");
		k = right();
		k.put(kStep, {kNop});
		refused(k, "of no function near the reader");
		k = right();
		k.put(kDone + 4 * 11, std::vector<uint64_t>(kRgfxWakeDoneMost / 4, kNop));
		refused(k, "powerChangeDone has no end");
		k = right();
		k.put(kStep + 4 * 8, std::vector<uint64_t>(kRgfxWakeStepMost / 4, kNop));
		refused(k, "has no end");
	}
	// A changed shape: the function found lacks one of the step's own calls, as
	// the kernels of Macs do, which set the clock another way.
	for (const size_t call : {2, 3, 6}) {
		Kernel k = right();
		k.put(kStep + 4 * call, {kNop});
		refused(k, "not do the step's work");
	}
	// A call's target, backwards and forwards, and what is no call.
	assert(rgfx_wake_bl(0x94000001u, 0x1000) == 0x1004);
	assert(rgfx_wake_bl(0x97ffffffu, 0x1000) == 0xffc);
	assert(rgfx_wake_bl(0x95ffffffu, 0x1000) == 0x1000 + 0x7fffffcull);
	assert(rgfx_wake_bl(0x96000000u, 0x10000000) == 0x10000000 - 0x8000000ull);
	assert(rgfx_wake_bl(0x14000001u, 0x1000) == 0 && rgfx_wake_bl(kNop, 0x1000) == 0);
	std::printf("wake_test: ok\n");
	return 0;
}
