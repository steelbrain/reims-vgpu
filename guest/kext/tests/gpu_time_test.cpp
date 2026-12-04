// RgfxGpuTime.hpp: which releases charge GPU time, the charge's clamp and the utilization.
#include "RgfxGpuTime.hpp"

#include <cstdio>
#include <cstdlib>

static int failures = 0;

static void check(bool ok, const char *what)
{
	if (!ok) {
		std::fprintf(stderr, "FAIL: %s\n", what);
		failures++;
	}
}

int main()
{
	check(!rgfxGpuTimeRelease(24), "macOS 15 (Darwin 24) charges nothing");
	check(!rgfxGpuTimeRelease(20), "macOS 11 (Darwin 20) charges nothing");
	check(rgfxGpuTimeRelease(25), "macOS 26 (Darwin 25) charges");
	check(rgfxGpuTimeRelease(26), "a later release charges");

	{
		// An idle process's first charge may start a window back; a modest one is charged whole.
		uint64_t until = 0;
		const uint64_t now = 10000000000; // 10 s
		check(rgfxGpuCharge(3000000, now, &until) == 3000000, "a charge within its wall time");
		check(until == now - kRgfxGpuChargeWindowNs + 3000000, "the line starts a window back");
	}
	{
		// However often a process calls, it is charged no more than its wall time and one slack.
		uint64_t until = 0, charged = 0;
		const uint64_t now = 10000000000;
		for (int i = 0; i < 1000; i++)
			charged += rgfxGpuCharge(50000000, now, &until);
		check(charged == kRgfxGpuChargeWindowNs + kRgfxGpuChargeSlackNs,
		      "a flood of charges is the window and the slack in all");
		check(rgfxGpuCharge(1, now, &until) == 0, "nothing left at the same instant");
		check(rgfxGpuCharge(2000000, now + 1000000, &until) == 1000000,
		      "a millisecond later, a millisecond more");
	}
	{
		uint64_t until = 0;
		check(rgfxGpuCharge(0, 5, &until) == 0, "no charge");
		check(rgfxGpuCharge(7, 5, &until) == 7, "an uptime under the window");
		uint64_t far = UINT64_MAX - 1;
		check(rgfxGpuCharge(UINT64_MAX, UINT64_MAX, &far) == 1, "no overflow");
	}

	check(rgfxGpuUtilization(0, 0) == 0, "no wall time");
	check(rgfxGpuUtilization(0, 1000000000) == 0, "idle");
	check(rgfxGpuUtilization(250000000, 1000000000) == 25, "a quarter");
	check(rgfxGpuUtilization(1000000000, 1000000000) == 100, "busy throughout");
	check(rgfxGpuUtilization(3000000000, 1000000000) == 100, "overlapping work is 100 at most");
	check(rgfxGpuUtilization(5, 50) == 10, "a wall time under 100 ns");

	if (failures == 0)
		std::printf("gpu_time_test: ok\n");
	return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
