// Native tests of the one time for all CPUs (src/rgfx_clock.h): threads whose clocks are microseconds
// apart are never given a time before one another thread was given; the nanoseconds are XNU's
// formula's; a time read while a writer changes the numbers is read again; KVM's page says stable,
// unstable or nothing yet; and the jumps that replace a function are planned only where a CPU stopped
// in the function goes on in its own bytes. Build and run with `make test`.
#include "rgfx_clock.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

uint64_t hostNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
}

// Threads pass a token round, each with a clock of its own that is up to 9 us behind another's, as
// one CPU makes a thread runnable and another runs it. How often a time was before the last one.
int stepsBack(bool raised) {
	constexpr int kThreads = 4, kTurns = 2000;
	uint64_t last = 0;
	uint64_t seen = 0;
	int back = 0;
	std::atomic<int> turn{0};
	std::vector<std::thread> threads;
	for (int id = 0; id < kThreads; id++) {
		threads.emplace_back([&, id] {
			for (int n = id; n < kTurns; n += kThreads) {
				while (turn.load(std::memory_order_acquire) != n)
					std::this_thread::yield();
				uint64_t now = hostNs() - static_cast<uint64_t>(id) * 3000;
				if (raised)
					now = rgfx_clock_raise(&last, now);
				back += now < seen;
				seen = now;
				turn.store(n + 1, std::memory_order_release);
			}
		});
	}
	for (std::thread &t : threads)
		t.join();
	return back;
}

// A function as an assembler lays it out: MOV 0x18(%rdi), %esi first, a RET at `ret`, NOPs to the
// next 16-byte boundary, of one byte each or one of them all, then another function.
std::vector<uint8_t> function(size_t ret, bool one = false) {
	std::vector<uint8_t> code(192, 0x55);
	code[0] = 0x8b;
	code[1] = 0x77;
	code[2] = 0x18;
	for (size_t i = 3; i < ret; i++)
		code[i] = 0x48;
	code[ret] = 0xc3;
	for (size_t i = ret + 1; i % 16 != 0; i++)
		code[i] = 0x90;
	if (one) {
		// NOPL 0(%rax), 7 bytes, which fills 9 to 15.
		const uint8_t nop[] = {0x0f, 0x1f, 0x80, 0, 0, 0, 0};
		assert((ret + 1) % 16 == 9);
		memcpy(&code[ret + 1], nop, sizeof(nop));
	}
	return code;
}

} // namespace

int main() {
	assert(stepsBack(false) > 0);
	assert(stepsBack(true) == 0);

	uint64_t last = 100;
	assert(rgfx_clock_raise(&last, 90) == 100 && last == 100);
	assert(rgfx_clock_raise(&last, 100) == 100 && last == 100);
	assert(rgfx_clock_raise(&last, 101) == 101 && last == 101);

	// 2 GHz: half a nanosecond a tick.
	rgfx_rtc_info info = {1000, 5000, 1u << 31, 0, 7, 0};
	assert(rgfx_rtc_ns(&info, 1000) == 5000);
	assert(rgfx_rtc_ns(&info, 3000) == 6000);
	info.shift = 1;
	assert(rgfx_rtc_ns(&info, 3000) == 7000);
	info.shift = 0;
	// Days on, the product is past 64 bits.
	assert(rgfx_rtc_ns(&info, 1000 + (1ull << 50)) == 5000 + (1ull << 49));

	// A writer in between: the first TSC's time is not given.
	int reads = 0;
	const uint64_t ns = rgfx_rtc_read(&info, [&]() -> uint64_t {
		if (reads++ == 0) {
			info.generation = 8;
			info.ns_base = 9000;
			return 1;
		}
		return 3000;
	});
	assert(reads == 2 && ns == 10000);

	rgfx_pvclock page = {};
	assert(rgfx_tsc_state(&page) == RGFX_TSC_UNKNOWN);
	page.version = 2;
	assert(rgfx_tsc_state(&page) == RGFX_TSC_UNSTABLE);
	page.flags = RGFX_PVCLOCK_TSC_STABLE;
	assert(rgfx_tsc_state(&page) == RGFX_TSC_STABLE);

	const struct {
		uint8_t bytes[10];
		size_t length;
	} nops[] = {
	    {{0x90}, 1},
	    {{0x66, 0x90}, 2},
	    {{0x0f, 0x1f, 0x00}, 3},
	    {{0x0f, 0x1f, 0x40, 0}, 4},
	    {{0x0f, 0x1f, 0x44, 0, 0}, 5},
	    {{0x66, 0x0f, 0x1f, 0x44, 0, 0}, 6},
	    {{0x0f, 0x1f, 0x80, 0, 0, 0, 0}, 7},
	    {{0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0}, 8},
	    {{0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0}, 10},
	    {{0x55}, 0},
	    {{0x0f, 0x0b}, 0},
	};
	for (const auto &nop : nops)
		assert(rgfx_nop_length(nop.bytes, sizeof(nop.bytes)) == nop.length);
	assert(rgfx_nop_length(nops[6].bytes, 6) == 0);

	const uint64_t at = 0xffffff8000200110ull, target = 0xffffff8003000000ull;
	std::vector<uint8_t> code = function(0x30);
	rgfx_clock_jumps jumps = {};
	assert(rgfx_clock_plan(code.data(), 160, at, target, &jumps));
	assert(jumps.pad == 0x31 && jumps.jump[0] == 0xe9 && jumps.entry[0] == 0xeb);
	int32_t rel;
	memcpy(&rel, jumps.jump + 1, sizeof(rel));
	assert(at + jumps.pad + 5 + static_cast<int64_t>(rel) == target);
	assert(2 + jumps.entry[1] == jumps.pad);
	// Padding of one long NOP, as macOS 11 to 13 have it.
	assert(rgfx_clock_plan(function(0x38, true).data(), 160, at, target, &jumps));
	assert(jumps.pad == 0x39);
	code = function(0x38, true);
	code[0x39] = 0x0e; // no NOP
	assert(!rgfx_clock_plan(code.data(), 160, at, target, &jumps));
	code = function(0x30);
	// A target below the function.
	assert(rgfx_clock_plan(code.data(), 160, at, at - 0x100000, &jumps));
	memcpy(&rel, jumps.jump + 1, sizeof(rel));
	assert(rel < 0 && at + jumps.pad + 5 + static_cast<int64_t>(rel) == at - 0x100000);
	// Not aligned, no room after the RET, too long for a 2-byte jump, a PUSH first, a target out of
	// reach.
	assert(!rgfx_clock_plan(code.data(), 160, at + 8, target, &jumps));
	assert(!rgfx_clock_plan(function(0x3c).data(), 160, at, target, &jumps));
	assert(!rgfx_clock_plan(function(0x84).data(), 160, at, target, &jumps));
	code[0] = 0x55;
	assert(!rgfx_clock_plan(code.data(), 160, at, target, &jumps));
	assert(!rgfx_clock_plan(function(0x30).data(), 160, at, at + (1ull << 32), &jumps));

	puts("clock_test: ok");
	return 0;
}
