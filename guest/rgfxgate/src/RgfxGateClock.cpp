// One time for all CPUs where KVM no longer keeps the vCPUs' TSCs together (x86-64; rgfx_clock.h
// says when that is, and what macOS does then).
//
// At the client's initialization the kext gives KVM a page for its clock and reads there whether the
// TSCs run as one. While they do, the kernel stays as it is, and the kext looks at the page once a
// second, as a host can stop trusting its TSC at any time (after its own sleep, or where a suspended
// VM comes back on another day). Where they don't, XNU's one function that reads the time,
// _rtc_nanotime_read, which every use in the kernel calls (**read** in macOS 26.6.2's: 1124 calls),
// is replaced by one that never gives a time before one it gave.
//
// The replacement is not one of Graft's routes: Graft moves a function's first instructions, which
// it refuses for an LFENCE, and only before BSD starts. This one needs nothing moved, as it computes
// the time itself, from the kernel's own numbers. Before the kernel is changed, it is checked against
// the kernel's function on this CPU, and a kernel it disagrees with, or whose function it can't
// replace (rgfx_clock_plan), stays as it is.
//
// The writes are made by one CPU while the others wait in mp_rendezvous_no_intrs, every CPU with its
// interrupts off, so CR0.WP is off for nothing but the two writes. They are right at any time, not
// only before other CPUs run (rgfx_clock_jumps). Where nothing is a KVM guest, nothing is done.
// Graft's log gets a line for each thing said here ("clock: "): a kernel that can't be helped on
// such a host is named there, as it may panic.
//
// A VM that is suspended, or goes back to a snapshot, takes the last time given with it in its
// memory, beside the TSCs QEMU puts back, so it is never ahead of the clock it is raised to.
//
// Programs read the TSC themselves (mach_absolute_time in libsystem), so theirs still parts by what
// KVM leaves.

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <kern/thread_call.h>

#include "RgfxGate.hpp"
#include "rgfx_clock.h"
#include "rgfx_gpu_stat.h"

#if !defined(__arm64e__)

namespace rgfxgate {
namespace {

using t_read = uint64_t (*)(struct rgfx_rtc_info *);
using t_rendezvous = void (*)(void (*)(void *), void *);

// CPUID's leaves of a hypervisor, and KVM's clock (Linux's asm/kvm_para.h).
constexpr uint32_t kHypervisorLeaf = 0x40000000;
constexpr uint32_t kKvmClock2 = 1u << 3; // KVM_FEATURE_CLOCKSOURCE2, leaf + 1's EAX
constexpr uint32_t kKvmSystemTime = 0x4b564d01; // MSR_KVM_SYSTEM_TIME_NEW

constexpr uint32_t kLookEveryMs = 1000;
// How often the replacement is checked against the kernel's function before it takes its place.
constexpr int kChecks = 1000;
// How much of the kernel's text is looked at for the function's end and its padding.
constexpr size_t kFunctionBytes = 160;

IOBufferMemoryDescriptor *gPageMemory;
struct rgfx_pvclock *gPage;
thread_call_t gLook;
t_read gRead;
t_rendezvous gRendezvous;
struct rgfx_rtc_info *gInfo;
struct rgfx_clock_jumps gJumps;
// What this kernel lacks for the replacement, or null.
const char *gUnknown;
// What the page said at the last look (rgfx_tsc_state), or what it never says.
uint32_t gSaid = ~0u;
uint32_t gWriter;
uint32_t gWritten;
// The last time any CPU was given, on a cache line of its own.
struct alignas(128) {
	uint64_t ns;
	uint64_t pad[15];
} gLast;

inline uint64_t readTsc() {
	uint32_t lo, hi;
	__asm__ volatile("lfence; rdtsc" : "=a"(lo), "=d"(hi)::"memory");
	return (static_cast<uint64_t>(hi) << 32) | lo;
}

// Takes _rtc_nanotime_read's place: in any context, at any interrupt level.
uint64_t readOneTime(struct rgfx_rtc_info *info) {
	return rgfx_clock_raise(&gLast.ns, rgfx_rtc_read(info, readTsc));
}

bool isKvmWithClock() {
	uint32_t a = kHypervisorLeaf, b = 0, c = 0, d = 0;
	__asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
	if (b != 0x4b4d564b || c != 0x564b4d56 || d != 0x4d) // "KVMKVMKVM"
		return false;
	a = kHypervisorLeaf + 1;
	c = 0;
	__asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
	return (a & kKvmClock2) != 0;
}

// Gives KVM the page, through the vCPU this runs on: KVM writes it before the vCPU goes on, and at
// each change of what it says after. No mapper: memory that may take the system's mapper waits until
// IOKit knows whether there is one, which can come after this client's initialization and wait for
// it: macOS 26.7.5 then stood still at the Apple logo, its other CPUs not started.
bool askForPage() {
	gPageMemory = IOBufferMemoryDescriptor::inTaskWithOptions(
	    kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous | kIOMemoryMapperNone,
	    PAGE_SIZE, PAGE_SIZE);
	if (!gPageMemory || gPageMemory->prepare() != kIOReturnSuccess)
		return false;
	gPage = static_cast<struct rgfx_pvclock *>(gPageMemory->getBytesNoCopy());
	const uint64_t at = gPageMemory->getPhysicalAddress();
	if (!gPage || !at)
		return false;
	bzero(gPage, PAGE_SIZE);
	const uint64_t value = at | 1;
	__asm__ volatile("wrmsr"
	                 :
	                 : "a"(static_cast<uint32_t>(value)), "d"(static_cast<uint32_t>(value >> 32)),
	                   "c"(kKvmSystemTime)
	                 : "memory");
	return true;
}

uint64_t lookUp(const char *published, const char *symbol) {
	return rgfx_look_up_keeping_state(
	    published, symbol,
	    [](const char *s, uint64_t *found) { return graft_kernel_symbol(kClientID, s, found); },
	    [](const char *state, const char *reason) {
		    graft_client_state(kClientID, state, reason);
	    });
}

// Whether the replacement gives the time the kernel's function does: each between two of its own,
// on a CPU this thread may leave between them, so some of the checks may miss, but not all.
bool agrees() {
	int right = 0;
	for (int i = 0; i < kChecks; i++) {
		const uint64_t before = gRead(gInfo);
		const uint64_t ours = rgfx_rtc_read(gInfo, readTsc);
		const uint64_t after = gRead(gInfo);
		right += before <= ours && ours <= after;
	}
	return right > kChecks / 2;
}

// Run by every CPU with interrupts off: one writes, all wait for it and then fetch anew.
void writeJumps(void *) {
	uint32_t none = 0;
	if (__atomic_compare_exchange_n(&gWriter, &none, 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
		uint8_t *const start = reinterpret_cast<uint8_t *>(gRead);
		uint64_t cr0;
		__asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
		__asm__ volatile("mov %0, %%cr0"::"r"(cr0 & ~(1ull << 16)) : "memory");
		memcpy(start + gJumps.pad, gJumps.jump, sizeof(gJumps.jump));
		__asm__ volatile("mfence":::"memory");
		uint16_t entry;
		memcpy(&entry, gJumps.entry, sizeof(entry));
		__atomic_store_n(reinterpret_cast<uint16_t *>(start), entry, __ATOMIC_SEQ_CST);
		__asm__ volatile("mov %0, %%cr0"::"r"(cr0) : "memory");
		__atomic_store_n(&gWritten, 1, __ATOMIC_RELEASE);
	} else {
		while (!__atomic_load_n(&gWritten, __ATOMIC_ACQUIRE))
			__asm__ volatile("pause");
	}
	uint32_t a = 0, b, c = 0, d;
	__asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d)::"memory");
}

// Finds the kernel's function and plans its replacement: null, or what is not as it is known.
const char *prepare() {
	char published[sizeof(rgfx_client_state::reason) + sizeof(rgfx_client_state::state)] = {};
	publishedClientState(published, sizeof(published));
	gRead = reinterpret_cast<t_read>(lookUp(published, "__rtc_nanotime_read"));
	gInfo = reinterpret_cast<struct rgfx_rtc_info *>(lookUp(published, "_pal_rtc_nanotime_info"));
	gRendezvous = reinterpret_cast<t_rendezvous>(lookUp(published, "_mp_rendezvous_no_intrs"));
	if (!gRead)
		return "no _rtc_nanotime_read";
	if (!gInfo)
		return "no pal_rtc_nanotime_info";
	if (!gRendezvous)
		return "no mp_rendezvous_no_intrs";
	if (!rgfx_clock_plan(reinterpret_cast<const uint8_t *>(gRead), kFunctionBytes,
	                     reinterpret_cast<uint64_t>(gRead), reinterpret_cast<uint64_t>(readOneTime),
	                     &gJumps))
		return "another _rtc_nanotime_read";
	return agrees() ? nullptr : "another time than its numbers give";
}

// Looks at the page, replaces the function where the TSCs have parted, and looks again later where
// they have not.
void look(thread_call_param_t, thread_call_param_t) {
	const uint32_t state = rgfx_tsc_state(gPage);
	if (state != gSaid && state != RGFX_TSC_UNSTABLE)
		graft_client_log(kClientID, "clock: %s",
		                 state == RGFX_TSC_STABLE
		                     ? "the host keeps the CPUs' TSCs together"
		                     : "KVM has not said whether the CPUs' TSCs run as one");
	gSaid = state;
	if (state != RGFX_TSC_UNSTABLE) {
		uint64_t at;
		clock_interval_to_deadline(kLookEveryMs, kMillisecondScale, &at);
		thread_call_enter_delayed(gLook, at);
		return;
	}
	if (gUnknown) {
		graft_client_log(kClientID,
		                 "clock: this host's TSC is not stable and this kernel is not known: macOS "
		                 "may panic (Non-monotonic time)");
		return;
	}
	gRendezvous(writeJumps, nullptr);
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
	graft_client_log(kClientID,
	                 "clock: this host's TSC is not stable: the kernel's time is one for all CPUs "
	                 "from %llu ms on",
	                 ns / 1000000);
}

} // namespace

// Both lines are in the log of every start, so that one that stands in between names itself.
void installClock() {
	graft_client_log(kClientID, "clock: begins");
	if (!isKvmWithClock()) {
		graft_client_log(kClientID, "clock: done, no KVM clock here");
		return;
	}
	gUnknown = prepare();
	if (gUnknown)
		graft_client_log(kClientID, "clock: this kernel is not known, it has %s", gUnknown);
	gLook = thread_call_allocate(look, nullptr);
	if (gLook && askForPage())
		look(nullptr, nullptr);
	else
		graft_client_log(kClientID, "clock: no memory; the kernel's time stays as it is");
	graft_client_log(kClientID, "clock: done");
}

} // namespace rgfxgate

#endif
