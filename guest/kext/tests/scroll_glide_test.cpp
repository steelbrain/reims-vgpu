// A wheel's notches as glides (RgfxScrollGlide.hpp): how far a notch goes, and the steps, totals
// and ends of a glide.
#include "RgfxScrollGlide.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static int checks;

#define CHECK(x)                                                                                   \
	do {                                                                                           \
		checks++;                                                                                  \
		if (!(x)) {                                                                                \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                           \
			std::exit(1);                                                                          \
		}                                                                                          \
	} while (0)

static constexpr uint64_t kFrame = 16666667;
static constexpr uint64_t kStart = 1000000000;
static constexpr int32_t kTenth = kRgfxGlideUnit;

// The steps from `*now` until the glide is over, a refresh apart, their sum returned.
static int64_t run(RgfxGlideAxis &axis, uint64_t *now, int32_t *most, int *events)
{
	int64_t sum = 0;
	while (axis.active()) {
		*now += kFrame;
		const int32_t tenths = axis.step(*now);
		if (std::abs(tenths) > *most)
			*most = std::abs(tenths);
		if (tenths)
			(*events)++;
		sum += tenths;
	}
	return sum;
}

// Runs of notches as macOS 11.7.11 scrolled them, in lines (potluck job m3-max-108729): `count`
// events of `notches`, `ms` apart, at the scrolling speed `speed`, `lines` in all.
struct Measured {
	int32_t speed, notches;
	int ms, count;
	double lines;
};
static constexpr Measured kMeasured[] = {
    {20480, 1, 8, 16, 118.79},   {20480, 1, 16, 16, 113.22},  {20480, 1, 33, 16, 100.49},
    {20480, 1, 50, 16, 85.22},   {20480, 1, 75, 16, 59.68},   {20480, 1, 100, 16, 26.08},
    {20480, 1, 100, 10, 14.07},  {20480, 1, 50, 10, 43.00},   {20480, 1, 16, 10, 58.50},
    {20480, 1, 150, 8, 0.80},    {20480, 1, 300, 8, 0.80},    {8192, 1, 16, 16, 72.50},
    {8192, 1, 50, 16, 52.19},    {8192, 1, 100, 16, 16.74},   {32768, 1, 16, 16, 153.84},
    {32768, 1, 50, 16, 117.91},  {49152, 1, 50, 16, 162.16},  {65536, 1, 16, 16, 262.28},
    {65536, 1, 50, 16, 205.64},  {65536, 1, 100, 16, 62.46},  {111411, 1, 50, 16, 278.21},
    {196608, 1, 16, 16, 524.73}, {196608, 1, 50, 16, 412.60}, {196608, 1, 100, 16, 122.01},
};
// The slider's slowest, and events of several notches.
static constexpr Measured kRougher[] = {
    {0, 1, 16, 16, 45.41},     {0, 1, 50, 16, 30.32},     {0, 1, 100, 16, 11.39},
    {20480, 2, 50, 10, 69.82}, {20480, 2, 16, 10, 84.97}, {20480, 3, 50, 10, 85.23},
    {20480, 5, 50, 10, 109.47}, {20480, 5, 16, 10, 135.59},
};

static double lines(const Measured &m, int32_t way)
{
	RgfxNotchPace pace = {};
	int64_t sum = 0;
	for (int i = 0; i < m.count; i++)
		sum += pace.distance(way * m.notches, kStart + uint64_t(i) * m.ms * 1000000, m.speed);
	return way * static_cast<double>(sum) / (10 * kTenth);
}

int main()
{
	// Each measured run is met within 5%, the rougher ones within 10%, both ways alike.
	for (const Measured &m : kMeasured) {
		CHECK(lines(m, 1) > m.lines * 0.95 && lines(m, 1) < m.lines * 1.05);
		CHECK(lines(m, 1) == lines(m, -1));
	}
	for (const Measured &m : kRougher)
		CHECK(lines(m, 1) > m.lines * 0.90 && lines(m, 1) < m.lines * 1.10);
	// A notch by itself, one after a rest and one that turns back are a tenth of a line, and a
	// speed between two of the slider's scrolls between them.
	{
		RgfxNotchPace pace = {};
		CHECK(pace.distance(1, kStart, 196608) == kTenth);
		CHECK(pace.distance(1, kStart + 20000000, 196608) > kTenth);
		CHECK(pace.distance(-1, kStart + 40000000, 196608) == -kTenth);
		CHECK(pace.distance(-1, kStart + 540000000, 196608) == -kTenth);
		CHECK(pace.distance(0, kStart + 541000000, 196608) == 0);
		const Measured slow = {20480, 1, 25, 16, 0}, between = {26000, 1, 25, 16, 0},
		               fast = {32768, 1, 25, 16, 0};
		CHECK(lines(slow, 1) < lines(between, 1) && lines(between, 1) < lines(fast, 1));
	}
	// The acceleration off (below 0): a line a notch, however fast. Past the slider: as at its
	// fastest.
	for (int32_t speed : {-1, -65536, INT32_MIN})
		CHECK(lines({speed, 1, 8, 16, 0}, 1) == 16 && lines({speed, 3, 200, 10, 0}, 1) == 30);
	CHECK(lines({INT32_MAX, 1, 8, 16, 0}, 1) == lines({196608, 1, 8, 16, 0}, 1));
	// Any number of notches at once stays in range.
	{
		RgfxNotchPace pace = {};
		for (int i = 0; i < 20; i++)
			CHECK(pace.distance(INT32_MIN, kStart + uint64_t(i) * 8000000, INT32_MAX) < 0);
		CHECK(pace.distance(INT32_MAX, kStart, INT32_MAX) > 0);
	}

	CHECK(rgfxGlideEase(0) == 0);
	CHECK(rgfxGlideEase(kRgfxGlideNs) == 65536);
	for (uint64_t ns = 100000; ns <= kRgfxGlideNs; ns += 100000)
		CHECK(rgfxGlideEase(ns) >= rgfxGlideEase(ns - 100000));

	// One notch of 4 lines: a step at the notch, 40 tenths in all in small steps, either way, over
	// within the glide's time.
	for (int way = -1; way <= 1; way += 2) {
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		axis.add(way * 40 * kTenth, now);
		const int32_t first = axis.step(now);
		CHECK(first * way > 0);
		int32_t most = 0;
		int events = 0;
		CHECK(first + run(axis, &now, &most, &events) == way * 40);
		CHECK(most <= 10);
		CHECK(events >= 3);
		CHECK(now - kStart <= kRgfxGlideNs);
	}

	// A notch of a line or less goes at once, and one of a little more in a line and what is left.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		int32_t most = 0;
		int events = 0;
		axis.add(kTenth, now);
		CHECK(axis.step(now) == 1);
		CHECK(run(axis, &now, &most, &events) == 0 && events == 0);
		axis.add(7 * kTenth, now);
		const int32_t first = axis.step(now);
		CHECK(first == 7);
		CHECK(run(axis, &now, &most, &events) == 0 && events == 0);
		axis.add(13 * kTenth, now);
		CHECK(axis.step(now) == 10);
		CHECK(run(axis, &now, &most, &events) == 3 && events == 1);
	}

	// An app that takes a part of a line in an event for a whole one counts at most a tenth more
	// than of whole notches, at any pace.
	for (int ms = 8; ms <= 200; ms++) {
		RgfxNotchPace pace = {};
		RgfxGlideAxis axis = {};
		int64_t notches = 0, steps = 0;
		uint64_t frame = kStart;
		const auto count = [](int64_t tenths) { return (tenths + 9) / 10; };
		for (int i = 0; i < 10; i++) {
			const uint64_t at = kStart + uint64_t(i) * ms * 1000000;
			for (; frame + kFrame < at; frame += kFrame)
				steps += count(axis.step(frame + kFrame));
			const int32_t distance = pace.distance(1, at, kRgfxScrollSpeedDefault);
			notches += count((distance + kTenth - 1) / kTenth);
			axis.add(distance, at);
			steps += count(axis.step(at));
		}
		while (axis.active()) {
			frame += kFrame;
			steps += count(axis.step(frame));
		}
		CHECK(steps * 100 <= notches * 110);
	}

	// Parts of a tenth carry over from notch to notch: ten of 0.3 make 3, less than one ahead.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		int64_t sum = 0;
		for (int i = 0; i < 10; i++) {
			axis.add(-77, now);
			int32_t most = 0;
			int events = 0;
			sum += axis.step(now);
			CHECK(i != 0 || sum == -1);
			sum += run(axis, &now, &most, &events);
		}
		CHECK(sum == -4);
	}

	// Notches that overlap add up, to the tenth, and keep an even rate in the middle.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		int64_t sum = 0;
		int32_t least = 1000, greatest = 0;
		for (int i = 0; i < 60; i++, now += kFrame) {
			if (i % 3 == 0)
				axis.add(30 * kTenth + 77, now);
			const int32_t tenths = axis.step(now);
			sum += tenths;
			if (i >= 12) {
				least = tenths < least ? tenths : least;
				greatest = tenths > greatest ? tenths : greatest;
			}
		}
		int32_t most = 0;
		int events = 0;
		sum += run(axis, &now, &most, &events);
		CHECK(sum == (20 * (30 * kTenth + 77) + kTenth - 1) / kTenth);
		CHECK(least == 10 && greatest <= 15);
	}

	// A turn back drops the rest at once; an end stops it; both leave no part behind.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		axis.add(100 * kTenth, now);
		axis.step(now);
		now += kFrame;
		axis.add(-10 * kTenth, now);
		int32_t most = 0;
		int events = 0;
		const int32_t first = axis.step(now);
		CHECK(first < 0);
		CHECK(first + run(axis, &now, &most, &events) == -10);
		axis.add(100 * kTenth, now);
		axis.step(now);
		axis.end();
		CHECK(!axis.active());
		CHECK(axis.step(now + kFrame) == 0);
	}

	// Refreshes that stop, the display off or the VM suspended, end it: nothing moves when they
	// come back, and the next notch moves as any does.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		axis.add(100 * kTenth, now);
		CHECK(axis.step(now) > 0);
		now += kRgfxGlideGapNs + 1;
		CHECK(axis.step(now) == 0);
		CHECK(!axis.active());
		now += 60000000000ull;
		axis.add(40 * kTenth, now);
		int32_t most = 0;
		int events = 0;
		const int32_t first = axis.step(now);
		CHECK(first > 0);
		CHECK(first + run(axis, &now, &most, &events) == 40);
	}

	// More notches at once than there are parts for lose nothing.
	{
		RgfxGlideAxis axis = {};
		uint64_t now = kStart;
		for (int i = 0; i < 100; i++)
			axis.add(kTenth, now);
		int32_t most = 0;
		int events = 0;
		const int32_t first = axis.step(now);
		CHECK(first + run(axis, &now, &most, &events) == 100);
	}
	// A coast goes the way it would at its first speed for kRgfxCoastNs, less what is left at its
	// last, slower at each step, over within two seconds; at any rate of refreshes alike.
	for (uint64_t frame : {kFrame, kFrame / 2, kFrame * 3}) {
		RgfxCoast coast = {};
		CHECK(!coast.active());
		uint64_t now = kStart;
		coast.start(-1000 * 256, 100 * 256, now);
		int64_t up = 0, right = 0;
		int32_t last = INT32_MIN;
		while (coast.active()) {
			int32_t out[2];
			now += frame;
			coast.step(now, out);
			CHECK(out[0] >= last && out[0] <= 0 && out[1] >= 0);
			last = out[0];
			up += out[0];
			right += out[1];
		}
		const double points = static_cast<double>(up) / 256, side = static_cast<double>(right) / 256;
		CHECK(points < -304 && points > -310);
		CHECK(side > 30 && side < 32);
		CHECK(now - kStart < 2000000000);
	}
	// Fingers that lift at rest, or next to it, leave nothing to coast; one axis at speed takes the
	// other along.
	{
		RgfxCoast coast = {};
		coast.start(kRgfxCoastLeast, -kRgfxCoastLeast, kStart);
		CHECK(!coast.active());
		coast.start(kRgfxCoastLeast, -2 * kRgfxCoastLeast, kStart);
		int32_t out[2];
		coast.step(kStart + kRgfxCoastLeadNs, out);
		CHECK(coast.active() && out[0] > 0 && out[1] < 0);
	}
	// Refreshes that stop end it where it is.
	{
		RgfxCoast coast = {};
		int32_t out[2];
		coast.start(1000 * 256, 0, kStart);
		coast.step(kStart + kRgfxGlideGapNs + 1, out);
		CHECK(out[0] == 0 && out[1] == 0 && !coast.active());
		coast.start(INT32_MIN, INT32_MAX, kStart);
		coast.step(kStart + kRgfxGlideGapNs, out);
		CHECK(out[0] < 0 && out[1] > 0);
	}
	std::printf("scroll_glide_test: %d checks passed\n", checks);
	return 0;
}
