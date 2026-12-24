// The native test of a mode's detailed timing (RgfxModeTiming.hpp): at every size and rate the
// clock gives the mode's rate and a little more, so a reader that cuts it to whole frames a second
// reads a 60 Hz mode as 60, however it rounds on the way, and the timing read back finds its mode.
#include "RgfxModeTiming.hpp"
#include "check.hpp"

#include <cmath>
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

// Whole frames a second as readers get them: the clock over the pixels, and the inverse of the
// period, kept exactly, in nanoseconds cut or rounded, or in single precision.
void readsAs(const RgfxModeTiming &t, uint64_t least, const char *name)
{
	const uint64_t total = pixelsOf(t);
	const double clock = static_cast<double>(t.pixelClock), pixels = static_cast<double>(total);
	const auto whole = [&](double rate) { return static_cast<uint64_t>(rate) >= least; };
	check(t.pixelClock / total >= least, "cut to whole frames", name);
	check(whole(clock / pixels) && whole(1 / (pixels / clock)), "in double precision", name);
	check(whole(1e9 / std::floor(pixels * 1e9 / clock)), "a period in nanoseconds, cut", name);
	check(whole(1e9 / std::round(pixels * 1e9 / clock)), "a period in nanoseconds, rounded", name);
	const float period = static_cast<float>(pixels / clock);
	check(whole(1 / static_cast<double>(period)) && whole(static_cast<double>(1 / period)),
	      "a period in single precision", name);
	check(whole(static_cast<double>(static_cast<float>(clock) / static_cast<float>(pixels))),
	      "a rate in single precision", name);
}

void rateOf(uint32_t width, uint32_t height, uint32_t refreshMhz)
{
	const std::string name = std::to_string(width) + "x" + std::to_string(height) + " at " +
	                         std::to_string(refreshMhz) + " mHz";
	const RgfxModeTiming t = rgfxModeTiming(RgfxMode{1, width, height, refreshMhz});
	const uint64_t total = pixelsOf(t);
	readsAs(t, refreshMhz / 1000, name.c_str());
	// In thousandths of a pixel a second, so nothing here is rounded.
	const uint64_t gives = t.pixelClock * 1000, wants = total * refreshMhz;
	check(gives > wants, "the clock is over the mode's rate", name.c_str());
	check(gives - wants <= 10000000 + wants / 1000000, "by a step and a millionth at the most",
	      name.c_str());
	check(t.pixelClock % 10000 == 0, "in steps of 10 kHz", name.c_str());
	const uint32_t back = rgfxTimingRefreshMhz(t.pixelClock, total);
	check(back >= refreshMhz && back - refreshMhz <= 30, "read back, the mode's rate to 0.03 Hz",
	      name.c_str());
	check(t.hActive == width && t.vActive == height, "the mode's size", name.c_str());
	check(t.vFront + t.vSync + 6 == t.vBlank && t.vFront >= 1, "the vertical blank's parts",
	      name.c_str());
}

// The timing of each of a display's modes finds that mode again, where a small size's clock is the
// furthest over its rate. Two rates 500 to 528 mHz apart at such a size could be taken for each
// other, as a rate within 500 mHz is the same mode's; only a timing the OS programs itself is looked
// up so, and the display's EDID lists none for it to program.
void found()
{
	const RgfxMode modes[] = {{0, 640, 480, 120000}, {0, 640, 480, 100000}, {0, 640, 480, 60000},
	                          {0, 640, 480, 59400},  {0, 640, 480, 50000},  {0, 640, 480, 47952}};
	struct Unused {};
	RgfxDisplayModes<Unused, 8> list;
	list.reset();
	list.take(modes, 6, 0);
	for (const RgfxMode &m : modes) {
		const RgfxModeTiming t = rgfxModeTiming(m);
		RgfxMode is = {};
		check(list.deviceMode(t.hActive, t.vActive, rgfxTimingRefreshMhz(t.pixelClock, pixelsOf(t)),
		                      &is) && is.refreshMhz == m.refreshMhz,
		      "a mode's timing finds the mode", std::to_string(m.refreshMhz).c_str());
	}
}

} // namespace

int main()
{
	for (const auto &size : kSizes)
		for (uint32_t rate : kRates)
			rateOf(size[0], size[1], rate);
	// Every width a window's first mode has, a multiple of 16.
	for (uint32_t width = 800; width <= 7680; width += 16)
		for (uint32_t rate : {60000u, 120000u, 144000u, 240000u, 360000u})
			rateOf(width, width * 9 / 16 / 2 * 2, rate);
	// Sizes whose own clock lies so close under a step that the step alone is too little.
	rateOf(1568, 1200, 360000);
	rateOf(2896, 1410, 144000);
	found();

	// 2560x1440 at 60 Hz: 2640 x 1481 pixels a frame, 234590400 a second. 1920x1080's own clock is
	// a step already, and gets the next.
	const RgfxModeTiming t = rgfxModeTiming(RgfxMode{1, 2560, 1440, 60000});
	check(pixelsOf(t) == 3909840 && t.pixelClock == 234600000, "2560x1440 at 60 Hz");
	check(rgfxModeTiming(RgfxMode{1, 1920, 1080, 60000}).pixelClock == 133330000,
	      "1920x1080 at 60 Hz");
	check(rgfxTimingRefreshMhz(t.pixelClock, 0) == 0, "no pixels, no rate");
	std::printf("mode_timing_test: %d checks passed\n", checks);
	return 0;
}
