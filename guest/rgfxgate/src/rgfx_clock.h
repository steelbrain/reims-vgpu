// One time for all CPUs (x86-64; RgfxGateClock.cpp), the parts free of the kernel's headers, so the
// native tests run the exact code the kext runs (tests/clock_test.cpp).
//
// XNU reads its time from the TSC of the CPU it runs on, and takes it for granted that no CPU's TSC
// is behind another's: its scheduler panics ("Non-monotonic time") where a thread starts to run
// before the time another CPU made it runnable. KVM keeps a guest's TSCs together only while the
// host's Linux trusts its own. Once Linux marks the TSC unstable, KVM sets a vCPU's TSC anew each
// time the vCPU's thread is scheduled in, from the host's other clock, each vCPU by itself, so they
// part by microseconds (**measured** in a nested guest whose host was started with tsc=unstable:
// 0.8 and 9 us at two panics; read in Linux's kvm_arch_vcpu_load and kvm_guest_time_update).
// Nothing QEMU can set stops that.
//
// KVM says so to a guest that asks: its clock page's flags have PVCLOCK_TSC_STABLE_BIT only while
// the vCPUs' TSCs run as one. While the bit is off, the time read on any CPU is raised to the last
// one any CPU was given, as Linux's own guests do with that page (pvclock_clocksource_read).
#pragma once
#include <stddef.h>
#include <stdint.h>

// XNU's pal_rtc_nanotime_t (osfmk/i386/pal_native.h's layout): what turns a TSC into nanoseconds.
// A writer sets the generation to 0 first and to a new value last.
struct rgfx_rtc_info {
	volatile uint64_t tsc_base;
	volatile uint64_t ns_base;
	volatile uint32_t scale; // 32.32 fixed point's fraction
	volatile uint32_t shift;
	volatile uint32_t generation;
	uint32_t spare;
};
static_assert(sizeof(struct rgfx_rtc_info) == 32, "XNU's layout");

// KVM's struct pvclock_vcpu_time_info. The version is odd while KVM writes the page, and 0 on a
// page it never wrote.
struct rgfx_pvclock {
	volatile uint32_t version;
	uint32_t pad0;
	volatile uint64_t tsc_timestamp;
	volatile uint64_t system_time;
	volatile uint32_t tsc_to_system_mul;
	volatile int8_t tsc_shift;
	volatile uint8_t flags;
	uint8_t pad[2];
};
static_assert(sizeof(struct rgfx_pvclock) == 32, "KVM's layout");

constexpr uint8_t RGFX_PVCLOCK_TSC_STABLE = 1u << 0;

enum : uint32_t {
	RGFX_TSC_UNKNOWN = 0, // KVM has not written the page
	RGFX_TSC_STABLE = 1,
	RGFX_TSC_UNSTABLE = 2,
};

// What KVM's clock page says of the vCPUs' TSCs.
static inline uint32_t rgfx_tsc_state(const struct rgfx_pvclock *page) {
	if (page->version == 0)
		return RGFX_TSC_UNKNOWN;
	return (page->flags & RGFX_PVCLOCK_TSC_STABLE) ? RGFX_TSC_STABLE : RGFX_TSC_UNSTABLE;
}

// The nanoseconds `tsc` stands for by `info`.
static inline uint64_t rgfx_rtc_ns(const struct rgfx_rtc_info *info, uint64_t tsc) {
	const uint64_t delta = (tsc - info->tsc_base) << info->shift;
	return static_cast<uint64_t>((static_cast<unsigned __int128>(delta) * info->scale) >> 32) +
	       info->ns_base;
}

// The time now, by `info` and the TSC `read_tsc` reads: again where a writer came in between.
template <typename ReadTsc>
static inline uint64_t rgfx_rtc_read(const struct rgfx_rtc_info *info, ReadTsc &&read_tsc) {
	for (;;) {
		const uint32_t generation = info->generation;
		if (generation == 0)
			continue;
		const uint64_t ns = rgfx_rtc_ns(info, read_tsc());
		if (generation == info->generation)
			return ns;
	}
}

// `now`, or `*last` where that is later, and `*last` is raised to it: every time this gives is at
// least each one it gave before, on any CPU. Lock-free, so an interrupt may come in anywhere.
static inline uint64_t rgfx_clock_raise(uint64_t *last, uint64_t now) {
	uint64_t was = __atomic_load_n(last, __ATOMIC_RELAXED);
	while (now > was) {
		if (__atomic_compare_exchange_n(last, &was, now, true, __ATOMIC_SEQ_CST,
		                                __ATOMIC_RELAXED))
			return now;
	}
	return was;
}

// The length of the NOP at `code`, as assemblers fill a gap with: 90, or 0F 1F with its operand,
// each after any number of the prefixes 66 and 2E; 0 where there is none in its first `size` bytes.
static inline size_t rgfx_nop_length(const uint8_t *code, size_t size) {
	size_t at = 0;
	while (at < size && (code[at] == 0x66 || code[at] == 0x2e))
		at++;
	if (at < size && code[at] == 0x90)
		return at + 1;
	if (at + 3 > size || code[at] != 0x0f || code[at + 1] != 0x1f)
		return 0;
	const uint8_t operand = code[at + 2];
	const uint8_t mode = operand >> 6;
	if ((operand & 0x38) != 0 || mode == 3 || (mode == 0 && (operand & 7) == 5))
		return 0;
	at += 3 + ((operand & 7) == 4) + (mode == 1 ? 1 : mode == 2 ? 4 : 0);
	return at <= size ? at : 0;
}

// How a function is replaced for good while other CPUs run it. A jump of 5 bytes goes in the
// padding after its end, which nothing executes. Then a jump of 2 bytes to that one takes the place
// of the first two bytes, in one aligned 2-byte store. The first instruction is 3 bytes long
// (rgfx_clock_plan refuses any other), so a CPU stopped in the function is at its first byte, and
// goes on with the jump, or past the third, and goes on in bytes that did not change.
struct rgfx_clock_jumps {
	size_t pad;        // where the 5-byte jump goes, from the function's start
	uint8_t jump[5];   // jmp rel32 to the replacement
	uint8_t entry[2];  // jmp rel8 to the pad
};

// Plans the jumps for the function at `address`, whose first `size` bytes are `code`, to `target`.
// The padding is the first run of 5 bytes or more of NOPs after a RET, up to a 16-byte boundary.
// False, and nothing planned, where the function is not aligned to 16, starts with any instruction
// but the one it is known to, has no such padding within a 2-byte jump's reach, or `target` is too
// far.
static inline bool rgfx_clock_plan(const uint8_t *code, size_t size, uint64_t address,
                                   uint64_t target, struct rgfx_clock_jumps *out) {
	// XNU's function starts by loading the generation: MOV disp8(%rdi), r32, 3 bytes.
	if (address % 16 != 0 || size < 16 || code[0] != 0x8b || (code[1] & 0xc7) != 0x47)
		return false;
	for (size_t at = 3; at + 6 <= size && at + 1 < 2 + 128; at++) {
		if (code[at] != 0xc3)
			continue;
		size_t end = at + 1;
		while (end < size && end % 16 != 0) {
			const size_t nop = rgfx_nop_length(code + end, size - end);
			if (nop == 0)
				break;
			end += nop;
		}
		if (end - (at + 1) < sizeof(out->jump) || end % 16 != 0)
			continue;
		const int64_t far = static_cast<int64_t>(target - (address + at + 1 + sizeof(out->jump)));
		if (far != static_cast<int32_t>(far))
			return false;
		out->pad = at + 1;
		out->jump[0] = 0xe9;
		for (int i = 0; i < 4; i++)
			out->jump[1 + i] = static_cast<uint8_t>(static_cast<uint64_t>(far) >> (8 * i));
		out->entry[0] = 0xeb;
		out->entry[1] = static_cast<uint8_t>(at + 1 - 2);
		return true;
	}
	return false;
}
