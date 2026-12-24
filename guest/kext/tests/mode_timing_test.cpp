// The native test of a mode's detailed timing (RgfxModeTiming.hpp): at every size and rate the
// clock gives the mode's rate and never less, so a reader that cuts it to whole frames a second
// reads a 60 Hz mode as 60, and the timing read back is its mode's.
#include "RgfxModeTiming.hpp"
#include "check.hpp"

#include <cstdio>
#include <string>

namespace {

// The rates of screens and of a VM's setting, whole and not, in thousandths of a hertz.
constexpr uint32_t kRates[] = {1000,  23976,  24000,  30000,  47952,  48000,  50000,  59940,
                               59951, 60000,  60002,  65000,  72000,  75000,  90000,  99946,
                               100000, 119880, 120000, 143856, 143900, 143998, 144000, 164958,
                               165000, 174962, 180000, 240000, 300000, 360000, 480000, 500000,
                               1000000};

constexpr uint32_t kSizes[][2] = {
	{640, 480},   {800, 600},   {1024, 768},  {1280, 720},  {1280, 800},  {1440, 810},
	{1440, 900},  {1680, 1050}, {1920, 1080}, {1920, 1200}, {2256, 1504}, {2304, 1410},
	{2560, 1080}, {2560, 1440}, {2560, 1600}, {2880, 1620}, {2880, 1800}, {3008, 1692},
	{3072, 1920}, {3360, 1890}, {3440, 1440}, {3840, 1600}, {3840, 2160}, {3840, 2400},
	{5120, 1440}, {5120, 2160}, {5120, 2880}, {6016, 3384}, {7680, 4320}, {16384, 16384}};

uint64_t pixelsOf(const RgfxModeTiming &t)
{
	return static_cast<uint64_t>(t.hActive + t.hBlank) * (t.vActive + t.vBlank);
}

void rateOf(uint32_t width, uint32_t height, uint32_t refreshMhz)
{
	const std::string name = std::to_string(width) + "x" + std::to_string(height) + " at " +
	                         std::to_string(refreshMhz) + " mHz";
	const RgfxModeTiming t = rgfxModeTiming(RgfxMode{1, width, height, refreshMhz});
	const uint64_t total = pixelsOf(t);
	// In thousandths of a pixel a second, so nothing here is rounded.
	const uint64_t gives = t.pixelClock * 1000, wants = total * refreshMhz;
	check(gives >= wants, "the clock never falls short of the mode's rate", name.c_str());
	check(gives - wants < 1000, "nor is it a pixel a second over it", name.c_str());
	check(refreshMhz % 1000 != 0 || gives == wants, "a whole rate is exact", name.c_str());
	check(t.pixelClock / total == refreshMhz / 1000, "cut to whole frames, the rate is the mode's",
	      name.c_str());
	check(rgfxTimingRefreshMhz(t.pixelClock, total) == refreshMhz,
	      "the timing read back is the mode's rate", name.c_str());
	check(t.hActive == width && t.vActive == height, "the mode's size", name.c_str());
	check(t.vFront + t.vSync + 6 == t.vBlank && t.vFront >= 1, "the vertical blank's parts",
	      name.c_str());
}

} // namespace

int main()
{
	for (const auto &size : kSizes)
		for (uint32_t rate : kRates)
			rateOf(size[0], size[1], rate);
	// Every width a window's first mode has, a multiple of 16, at 60 Hz.
	for (uint32_t width = 640; width <= 7680; width += 16)
		rateOf(width, width * 9 / 16 / 2 * 2, 60000);

	// 2560x1440 at 60 Hz: 2640 x 1481 pixels a frame.
	const RgfxModeTiming t = rgfxModeTiming(RgfxMode{1, 2560, 1440, 60000});
	check(pixelsOf(t) == 3909840 && t.pixelClock == 234590400, "2560x1440 at 60 Hz");
	check(rgfxTimingRefreshMhz(t.pixelClock, 0) == 0, "no pixels, no rate");
	std::printf("mode_timing_test: %d checks passed\n", checks);
	return 0;
}
