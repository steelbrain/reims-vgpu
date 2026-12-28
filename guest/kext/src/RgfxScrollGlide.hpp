// RgfxScrollGlide: a wheel's notches as short glides, and a touchpad's gesture coasting on after
// the fingers lift, where the host leaves that to the guest (RgfxCoast below); design.md,
// "Scrolling".
//
// A notch goes out over kRgfxGlideNs along an ease that starts and ends at rest, as wheel events of
// parts of a line: a step at the notch itself and one at each refresh of the display after it.
// Notches that overlap add up, so a wheel that keeps turning scrolls at an even rate, and a notch
// the other way drops what is left of the earlier ones on its axis.
//
// The steps are lines, in tenths, and not points: a line is 10 points in a scroll view, 24 in a
// table of that row height and 40 pixels in Safari, and each keeps its own distance a notch. A
// tenth is the least macOS hands an app: it rounds a smaller step up to one.
//
// An app that counts lines (Terminal, for less and vim with its mouse) takes a part of a line for a
// whole one in each event (measured on macOS 26.7.2: an event of 0.1 to 1 line counts one, of 1.2
// to 2 two), so many small steps would scroll it further than the notches they are made of: ten
// notches 100 ms apart counted 46 lines in steps of a tenth or two, and 18 whole. So a step is a
// line at least, but for the part left at a notch's end, and a longer one goes by halves, which
// keeps a fast turn even: such an app counts at most a tenth more than of whole notches.
//
// macOS accelerates a wheel by how fast its events come, and each event by itself, so the same
// turning in more and smaller events goes much further: at 125 notches a second an event of one
// notch scrolled 9.5 lines, one of two notches 12 (measured on macOS 11.7.11). So the steps go out
// with the acceleration off, and RgfxNotchPace gives a notch the lines macOS gives it.
//
// Integers alone, as the kernel saves no floating-point state. Header-only and free of the
// kernel's headers, so its native test (tests/scroll_glide_test.cpp) builds it as the kext does.
//
// Our own code, and our own measurements.
#ifndef RGFX_SCROLL_GLIDE_HPP_
#define RGFX_SCROLL_GLIDE_HPP_

#include <stddef.h>
#include <stdint.h>

// A step's unit, a tenth of a line, in the fractions the glide counts in.
constexpr int32_t kRgfxGlideUnit = 256;

namespace rgfx_scroll_glide_detail {
// `x`'s value on the line through the points (xs, ys), xs rising: the first's before them and the
// last's past them.
template <size_t N>
constexpr int32_t between(int32_t x, const int32_t (&xs)[N], const int32_t (&ys)[N])
{
	if (x <= xs[0])
		return ys[0];
	// Not 0: `xs[i] - xs[i - 1]`, as `xs` rises.
	for (size_t i = 1; i < N; i++)
		if (x <= xs[i])
			return ys[i - 1] + static_cast<int32_t>(int64_t(ys[i] - ys[i - 1]) * (x - xs[i - 1]) /
			                                        (xs[i] - xs[i - 1]));
	return ys[N - 1];
}

// The square root of `n`, down to a whole number.
constexpr uint32_t root(uint32_t n)
{
	uint32_t r = 0;
	for (uint32_t bit = 1u << 15; bit; bit >>= 1)
		if (uint64_t(r | bit) * (r | bit) <= n)
			r |= bit;
	return r;
}

// The lines, in hundredths, of a notch of a wheel that has turned steadily for nine notches or
// more, by the milliseconds between them (kSteadyMs) and the guest's scrolling speed (kSpeeds, the
// System Settings slider's eight, HIDMouseScrollAcceleration in 16.16). As macOS 11.7.11 gave them;
// the sixth speed's at 100 ms, 512, lies between 11.7.11's, about 520, and 26.7.2's, about 500.
constexpr int32_t kSteadyMs[] = {8, 12, 16, 25, 33, 50, 75, 100, 150};
constexpr int32_t kSpeeds[] = {0, 8192, 20480, 32768, 49152, 65536, 111411, 196608};
constexpr int32_t kSteady[][9] = {
    {418, 402, 385, 349, 318, 256, 163, 87, 10},
    {632, 614, 596, 558, 521, 435, 304, 129, 10},
    {952, 933, 914, 872, 826, 706, 512, 206, 10},
    {1272, 1252, 1231, 1184, 1132, 977, 727, 285, 10},
    {1700, 1676, 1654, 1603, 1539, 1339, 999, 379, 10},
    {2127, 2102, 2076, 2023, 1949, 1695, 1277, 512, 10},
    {2871, 2838, 2803, 2730, 2632, 2292, 1717, 657, 10},
    {4254, 4203, 4154, 4045, 3892, 3398, 2556, 1007, 10},
};
// The part of it, of 256, the first to the ninth notch after a rest gets, by the milliseconds
// between them (kRampMs).
constexpr int32_t kRampMs[] = {16, 33, 50, 75, 100};
constexpr int32_t kRamp[][5] = {
    {0, 0, 0, 0, 0},           {26, 25, 22, 21, 31},      {115, 95, 84, 57, 90},
    {159, 147, 130, 101, 123}, {182, 181, 168, 136, 153}, {202, 199, 200, 166, 243},
    {218, 213, 214, 194, 260}, {232, 226, 228, 250, 260}, {256, 256, 256, 254, 256},
};
} // namespace rgfx_scroll_glide_detail

// The guest's scrolling speed where it says none: the slider's third stop, macOS's default.
constexpr int32_t kRgfxScrollSpeedDefault = 20480;

// How fast a wheel turns on one axis, and how far its notches scroll for it: as far as macOS
// scrolls them, measured on macOS 11.7.11 at each of the slider's eight speeds and at 8 to 300 ms
// between notches (potluck job 108729). Each measured run of notches is met within 6%, and
// one of events of several notches each within 10%.
class RgfxNotchPace
{
public:
	// The distance of `notches` more at `nowNs`, in kRgfxGlideUnit a tenth of a line, at the
	// guest's scrolling speed `speed`: a notch by itself is a tenth of a line. With a speed below
	// 0, the acceleration off, each notch is a line; past the slider's fastest, as at it.
	int32_t distance(int32_t notches, uint64_t nowNs, int32_t speed)
	{
		using namespace rgfx_scroll_glide_detail;
		if (!notches)
			return 0;
		const bool up = notches > 0;
		const uint32_t n = up ? static_cast<uint32_t>(notches) : 0u - static_cast<uint32_t>(notches);
		const uint32_t most = n < kMost ? n : kMost;
		const uint64_t gap = nowNs > last ? (nowNs - last) / 1000000 : 0;
		if (up != wasUp || gap >= kRestMs)
			count = 0;
		const int32_t ms = static_cast<int32_t>(gap < kSlowMs ? gap : kSlowMs);
		if (count)
			mean = count == 1 ? ms : mean + (ms - mean) / 4;
		else
			mean = kSlowMs;
		last = nowNs;
		wasUp = up;
		count = count < kRampNotches ? count + 1 : count;
		if (speed < 0)
			return (up ? 1 : -1) * static_cast<int32_t>(most) * 10 * kRgfxGlideUnit;
		if (mean >= kSlowMs)
			return (up ? 1 : -1) * kRgfxGlideUnit;
		// Not 0: `most`, as there is a notch, and `least`.
		int32_t steady[sizeof(kSpeeds) / sizeof(kSpeeds[0])];
		for (size_t i = 0; i < sizeof(steady) / sizeof(steady[0]); i++)
			steady[i] = between(mean, kSteadyMs, kSteady[i]);
		const int32_t ramp =
		    between(mean / static_cast<int32_t>(most), kRampMs, kRamp[count - 1]);
		// Hundredths of a line, of 256 each, at least a tenth of a line.
		const int64_t lines = int64_t(between(speed, kSpeeds, steady)) * ramp *
		                      root(most * 65536) / 256;
		const int64_t least = 10 * 256;
		const int64_t units = (lines > least ? lines : least) * kRgfxGlideUnit / least;
		return static_cast<int32_t>(up ? units : -units);
	}

private:
	static constexpr int32_t kSlowMs = 150;
	static constexpr uint64_t kRestMs = 500;
	static constexpr uint32_t kRampNotches = 9;
	static constexpr uint32_t kMost = 100;
	uint64_t last;
	int32_t mean;
	uint32_t count;
	bool wasUp;
};

// How long a notch takes to go out.
constexpr uint64_t kRgfxGlideNs = 150000000ull;

// How far ahead of its time a step looks: a refresh at 60 Hz, so the step at the notch itself moves
// already.
constexpr uint64_t kRgfxGlideAheadNs = 16666667ull;

// The longest a glide waits for its next step. Past it the refreshes stopped, the display's or the
// whole VM's, and the rest is dropped: a page does not move on by itself when they come back.
constexpr uint64_t kRgfxGlideGapNs = 250000000ull;

// The part of a notch gone `ns` after it, of 65536: 1 - v^3(4 - 3v), v the part of the time left,
// whose rate is 12v^2(1 - v), most at a third of the way. One shift at the end keeps it from ever
// going back by a rounding.
inline int64_t rgfxGlideEase(uint64_t ns)
{
	if (ns >= kRgfxGlideNs)
		return 65536;
	const int64_t v = static_cast<int64_t>(((kRgfxGlideNs - ns) << 15) / kRgfxGlideNs);
	return 65536 - ((v * v * v * (4 * 32768 - 3 * v)) >> 44);
}

// The least step but a notch's last, a line, and what a longer one goes by, half a line, in tenths.
constexpr int32_t kRgfxGlideLine = 10;
constexpr int32_t kRgfxGlideHalf = 5;

// One axis's glide. Distances are in kRgfxGlideUnit a tenth of a line, above 0 up or right.
class RgfxGlideAxis
{
public:
	// `distance` more to scroll from `nowNs` on.
	void add(int32_t distance, uint64_t nowNs)
	{
		if (!distance)
			return;
		turned(distance);
		sign = distance > 0 ? 1 : -1;
		if (!count)
			stepped = nowNs;
		if (count == kParts) {
			// More notches at once than a hand turns: the newest takes the distance.
			parts[count - 1].distance += distance;
			return;
		}
		parts[count++] = {nowNs, distance};
	}

	// The whole tenths of a line due by `nowNs`. They go early, a line where there is one left to go
	// and up to the next half beyond, so the first step always moves. What went ahead comes off the
	// next, so the steps add up to the notches, less than a tenth ahead of them.
	int32_t step(uint64_t nowNs)
	{
		if (count && nowNs > stepped && nowNs - stepped > kRgfxGlideGapNs)
			end();
		stepped = nowNs;
		int64_t gone = 0, left = done;
		size_t kept = 0;
		for (size_t i = 0; i < count; i++) {
			const uint64_t age = (nowNs > parts[i].at ? nowNs - parts[i].at : 0) + kRgfxGlideAheadNs;
			left += parts[i].distance;
			if (age >= kRgfxGlideNs) {
				done += parts[i].distance;
				continue;
			}
			gone += (parts[i].distance * rgfxGlideEase(age)) / 65536;
			parts[kept++] = parts[i];
		}
		count = kept;
		// `done` holds the finished notches' distance less what the steps have sent.
		int64_t due = whole(done + gone, kRgfxGlideLine);
		if (due > kRgfxGlideLine)
			due = whole(done + gone, kRgfxGlideHalf);
		const int64_t most = whole(left, 1), steps = due < most ? due : most;
		done -= sign * steps * kRgfxGlideUnit;
		return static_cast<int32_t>(sign * steps);
	}

	// Drops what is left where `by` turns the other way.
	void turned(int32_t by)
	{
		if (by && (by > 0) != (sign > 0))
			end();
	}

	// Whether steps are left to take.
	bool active() const { return count != 0; }

	// Drops what is left.
	void end()
	{
		count = 0;
		done = 0;
	}

private:
	// `distance`'s units along the glide, up to a whole number of `by`; 0 where it is behind.
	int64_t whole(int64_t distance, int64_t by) const
	{
		// Not 0: `size`, as `by` is 1 or more.
		const int64_t along = sign * distance, size = by * kRgfxGlideUnit;
		return along > 0 ? (along + size - 1) / size * by : 0;
	}

	static constexpr size_t kParts = 32;
	struct Part {
		uint64_t at;
		int64_t distance;
	};
	Part parts[kParts];
	size_t count;
	int64_t done;
	uint64_t stepped;
	int32_t sign;
};

// How fast a coast slows: its speed falls to 1/e of itself over this time, so it goes this long at
// the speed it began with, in all.
constexpr uint64_t kRgfxCoastNs = 325000000ull;

// The speed a coast ends at, in 1/256 point a second: 60 points, a point a refresh at 60 Hz.
constexpr int64_t kRgfxCoastLeast = 60 * 256;

// How far into a coast its first step is, which goes out as the fingers lift: a refresh at 60 Hz, as
// the next is a refresh away.
constexpr uint64_t kRgfxCoastLeadNs = 16666667ull;

// The part of a coast's way gone after `ns`, of 65536: 1 - e^-x, x the part of kRgfxCoastNs, by its
// series, for steps up to kRgfxGlideGapNs.
inline int64_t rgfxCoastPart(uint64_t ns)
{
	const int64_t x = static_cast<int64_t>((ns << 16) / kRgfxCoastNs);
	int64_t term = x, part = 0;
	// Not 0: `n`, 2 to 7.
	for (int64_t n = 2; n < 8; n++) {
		part += term;
		term = -(term * x >> 16) / n;
	}
	return part;
}

// A gesture coasting on from the speed it ended at, on both axes: above 0 up and right.
//
// It goes out as a Mac's own trackpad's does, as momentum after the gesture's end, so an app that
// knows gestures lets a page stretched past its edge go as the fingers lift.
class RgfxCoast
{
public:
	// Coasts on from `up` and `right`, in 1/256 point a second, at `nowNs`, where either is faster
	// than kRgfxCoastLeast.
	void start(int32_t up, int32_t right, uint64_t nowNs)
	{
		const auto slow = [](int32_t v) { return v <= kRgfxCoastLeast && v >= -kRgfxCoastLeast; };
		const bool goes = !slow(up) || !slow(right);
		speed[0] = goes ? up : 0;
		speed[1] = goes ? right : 0;
		stepped = nowNs;
	}

	// The distance since the last step, in 1/256 point, in `out[0]` up and `out[1]` right: over
	// where the speed has fallen to kRgfxCoastLeast, or where no step came for kRgfxGlideGapNs.
	void step(uint64_t nowNs, int32_t out[2])
	{
		const uint64_t ns = nowNs > stepped ? nowNs - stepped : 0;
		const bool stopped = ns > kRgfxGlideGapNs;
		const int64_t part = stopped ? 0 : rgfxCoastPart(ns);
		stepped = nowNs;
		bool slow = true;
		for (int i = 0; i < 2; i++) {
			// The way of a whole coast at this speed, and the part of it gone.
			const int64_t way = speed[i] * static_cast<int64_t>(kRgfxCoastNs / 1000000) / 1000;
			out[i] = static_cast<int32_t>((way * part) / 65536);
			speed[i] -= (speed[i] * part) / 65536;
			slow = slow && speed[i] < kRgfxCoastLeast && speed[i] > -kRgfxCoastLeast;
		}
		if (slow || stopped)
			end();
	}

	// Whether it still goes.
	bool active() const { return speed[0] || speed[1]; }

	void end() { speed[0] = speed[1] = 0; }

private:
	int64_t speed[2];
	uint64_t stepped;
};

#endif // RGFX_SCROLL_GLIDE_HPP_
