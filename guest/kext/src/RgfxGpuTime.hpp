/*
 * RgfxGpuTime: the GPU time the kext charges each process and the utilization it publishes for
 * the accelerator, on macOS 26 (Tahoe, Darwin 25) and later alone.
 *
 * The bundle sums its command buffers' GPU time, which each completion carries from the host
 * (RgfxCbComplete's gpu_start_ns and gpu_end_ns), and hands it to the kext with its completion
 * thread's wait (kRgfxAccelMethodWaitCompletions, a second scalar, where the kext offers
 * kRgfxKextFeatureGpuTime). The kext publishes the process's total on its user client
 * (AppUsage) and the accelerator's busy share each second (PerformanceStatistics). It imports no
 * ml_gpu_stat_update, the kernel's charge of a thread's GPU counter (no KPI, and a weak kernel
 * import is none OpenCore can bind absent: docs/lessons.md); it asks RgfxGate to charge the
 * calling thread (kRgfxGpuStatFunction), which RgfxGate does on x86-64 where its look-up through
 * Graft found the function, and answers kIOReturnUnsupported elsewhere.
 *
 * Our own C++, with no kernel header, so a host test compiles it (tests/gpu_time_test.cpp).
 */
#ifndef RGFX_GPU_TIME_HPP_
#define RGFX_GPU_TIME_HPP_

#include <stdint.h>

/// The first Darwin major release the kext charges GPU time on: 25, macOS 26 (Tahoe). Every
/// earlier one keeps the kext as it was: no feature bit, no charge, no statistics.
constexpr int kRgfxGpuTimeFirstDarwin = 25;

/// Whether Darwin major release `darwinMajor` (the kernel's version_major) charges GPU time.
constexpr bool rgfxGpuTimeRelease(int darwinMajor)
{
	return darwinMajor >= kRgfxGpuTimeFirstDarwin;
}

/// The platform function the kext calls on RgfxGate's service (callPlatformFunction, on the
/// charging process's thread) to charge GPU time to that thread through ml_gpu_stat_update,
/// which RgfxGate looks up through Graft on macOS 26 and later (guest/rgfxgate/src/RgfxGate.cpp,
/// which names it the same): param1 is the nanoseconds.
constexpr const char *kRgfxGpuStatFunction = "rgfx-gpu-stat-update";

/// Whether the running kernel charges GPU time: rgfxGpuTimeRelease of its version_major. Defined
/// in the kext (RgfxAcceleratorUserClientContexts.cpp), whose one file includes
/// <libkern/version.h>: its global `version` would shadow the `version` names elsewhere.
bool rgfxGpuTimeKernel();

/// How far past now a process's charges may reach: 5 ms, as a completion pass can carry a buffer
/// that ran just before the time already charged ends.
constexpr uint64_t kRgfxGpuChargeSlackNs = 5000000;

/// How far back an idle process's charges may start: 1 s, the statistics' period.
constexpr uint64_t kRgfxGpuChargeWindowNs = 1000000000;

/// The part of `ns`, the GPU time a process hands over at uptime `nowNs`, that it is charged, and
/// `*untilNs`, the uptime its charges have reached (0 before the first), moved past it. Charges
/// follow one another on a line that starts no earlier than kRgfxGpuChargeWindowNs before now and
/// ends no later than kRgfxGpuChargeSlackNs after it: a process charged more than its wall time
/// (several queues' work overlapping on the host, or a process that lies, however often it calls)
/// is charged no more than the wall time and the one slack, in all.
inline uint64_t rgfxGpuCharge(uint64_t ns, uint64_t nowNs, uint64_t *untilNs)
{
	const uint64_t from = nowNs > kRgfxGpuChargeWindowNs ? nowNs - kRgfxGpuChargeWindowNs : 0;
	if (*untilNs < from)
		*untilNs = from;
	const uint64_t end =
	    nowNs > UINT64_MAX - kRgfxGpuChargeSlackNs ? UINT64_MAX : nowNs + kRgfxGpuChargeSlackNs;
	const uint64_t room = end > *untilNs ? end - *untilNs : 0;
	const uint64_t charged = ns < room ? ns : room;
	*untilNs += charged;
	return charged;
}

/// The percentage of `wallNs` that `busyNs` of GPU time is, 0 to 100: 0 for no wall time, and
/// 100 where the processes' times, which may overlap on the host, sum past the wall time.
constexpr uint32_t rgfxGpuUtilization(uint64_t busyNs, uint64_t wallNs)
{
	if (wallNs == 0)
		return 0;
	if (busyNs >= wallNs)
		return 100;
	// busyNs < wallNs here: the product overflows only past UINT64_MAX / 100 ns (about 5.8 years),
	// where the share is taken from the wall time's hundredths instead.
	if (busyNs <= UINT64_MAX / 100)
		return static_cast<uint32_t>(busyNs * 100 / wallNs);
	return static_cast<uint32_t>(busyNs / (wallNs / 100));
}

#endif // RGFX_GPU_TIME_HPP_
