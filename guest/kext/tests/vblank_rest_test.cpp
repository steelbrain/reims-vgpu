// When an arm64 guest's display has the device send its VBLANKs (RgfxVblankRest.hpp), built
// natively: none while the picture stands still, all of them while swaps come, none missed by a
// swap the host holds long, and each swap's refresh as it was with the VBLANKs always on
// (RgfxVblankClock.hpp); and that the kext's display goes by it (src/ReimsGraphicsMobile.cpp).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "RgfxVblankClock.hpp"
#include "RgfxVblankRest.hpp"

static int g_checks = 0, g_failed = 0;
#define CHECK(e)                                                                   \
	do {                                                                           \
		g_checks++;                                                                \
		if (!(e)) {                                                                \
			g_failed++;                                                            \
			std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #e); \
		}                                                                          \
	} while (0)

static constexpr uint32_t kTail = RgfxVblankRest::kTail;

// The VBLANKs and the starts of a display at `hz` over `seconds`, whose swaps are presented right
// after the refreshes `swapAt` names and answered `held` refreshes later.
struct Run {
	uint32_t vblanks = 0, starts = 0;
	bool answersWithout = false;
};
template <typename SwapAt>
static Run run(uint32_t hz, uint32_t seconds, uint32_t held, SwapAt swapAt)
{
	Run r;
	RgfxVblankRest rest;
	uint32_t answerAt = 0;
	for (uint32_t n = 1; n <= hz * seconds; n++) {
		// The refresh: its VBLANK, then the answer of the swap it shows.
		const bool came = rest.on();
		if (came) {
			r.vblanks++;
			rest.refreshed();
		}
		if (answerAt == n) {
			r.answersWithout |= !came;
			rest.answered();
			answerAt = 0;
		}
		if (!answerAt && swapAt(n)) {
			r.starts += rest.presents();
			answerAt = n + held;
		}
	}
	return r;
}

// A picture that stands still has no VBLANK, whatever came before it.
static void still()
{
	RgfxVblankRest rest;
	CHECK(!rest.on() && !rest.refreshed());
	CHECK(rest.wake() && !rest.wake());
	uint32_t n = 0;
	while (rest.on() && n < 1000) {
		n++;
		const bool rests = rest.refreshed();
		CHECK(rests == !rest.on());
	}
	CHECK(n == kTail);
	CHECK(!rest.refreshed()); // one on its way as they stopped
	CHECK(rest.wake() && rest.on());

	const Run none = run(60, 600, 1, [](uint32_t) { return false; });
	CHECK(none.vblanks == 0 && none.starts == 0);
	// One swap a minute, as a clock's: its own refresh and the tail, not 3600 VBLANKs.
	const Run clock = run(60, 600, 1, [](uint32_t n) { return n % 3600 == 1; });
	CHECK(clock.starts == 10 && clock.vblanks == 10 * (1 + kTail) && !clock.answersWithout);
	// A blinking caret, twice a second.
	const Run caret = run(120, 60, 1, [](uint32_t n) { return n % 60 == 1; });
	CHECK(caret.starts == 120 && caret.vblanks == 120 * (1 + kTail) && !caret.answersWithout);
}

// An animation of 10 frames a second or more keeps them on: one start, and every refresh's VBLANK.
static void moving()
{
	for (uint32_t hz : {60u, 120u})
		for (uint32_t fps : {10u, 12u, 15u, 20u, 24u, 30u, 60u, 120u}) {
			if (fps > hz)
				continue;
			const Run r =
			    run(hz, 60, 1, [=](uint32_t n) { return n * fps / hz != (n - 1) * fps / hz; });
			CHECK(r.starts == 1 && !r.answersWithout);
			CHECK(r.vblanks >= hz * 60 - hz / fps - 1);
		}
}

// A swap the host holds for its GPU work, however long: its answer still follows a VBLANK.
static void held()
{
	const Run r = run(60, 60, 5 * kTail, [](uint32_t n) { return n == 100; });
	CHECK(r.starts == 1 && !r.answersWithout && r.vblanks == 6 * kTail);
	// One whose present was never sent holds nothing.
	RgfxVblankRest rest;
	rest.presents();
	rest.answered();
	for (uint32_t i = 1; i < kTail; i++)
		CHECK(!rest.refreshed());
	CHECK(rest.refreshed() && !rest.on());
}

// Each swap's refresh, by a clock that has every VBLANK and by one that has those of a resting
// display alone, on a host whose clock is 7 s behind the guest's: with a window, whose answer
// follows its refresh's VBLANK, and with none, whose answer comes as the surface is shown.
static void refreshes()
{
	constexpr uint64_t kOffset = 7000000000ull, kDelivery = 90000;
	for (const uint64_t period : {16666667ull, 8333333ull})
		for (const bool window : {true, false}) {
			RgfxVblankClock always, resting;
			RgfxVblankRest rest;
			rest.wake();
			const uint64_t start = 1000000000ull;
			uint32_t swaps = 0, off = 0;
			bool shows = false, same = true;
			for (uint64_t n = 1; n <= 60 * 120; n++) {
				const uint64_t host = start + n * period, now = host + kOffset + kDelivery;
				const auto vblank = [&](RgfxVblankClock &c) {
					c.reading(now - 500, host + kDelivery, now + 500);
					return c.vblank(n, host, now + 1000);
				};
				vblank(always);
				if (rest.on()) {
					vblank(resting);
					rest.refreshed();
				} else {
					off++;
				}
				if (shows) {
					// Right after the refresh's VBLANK.
					const uint64_t shown = resting.shownAt(now + 200000, true);
					same &= shown == always.shownAt(now + 200000) && shown == host + kOffset;
					rest.answered();
					shows = false;
					swaps++;
				}
				// A swap 1, then 2, then 3 seconds after the last, then a run of them.
				if (n % 720 == 120 || n % 720 == 360 || n % 720 > 600) {
					rest.presents();
					if (window) {
						shows = true;
					} else {
						// 3 ms into the refresh, with no VBLANK since the rest.
						const uint64_t at = now + 3000000;
						const uint64_t shown = resting.shownAt(at, true);
						same &= shown == always.shownAt(at) && shown == host + kOffset;
						rest.answered();
						swaps++;
					}
				}
			}
			CHECK(same);
			CHECK(swaps > 1000 && off > 4000);
			CHECK(resting.period() == period);
		}
	// The last VBLANK before a rest taken 6 ms late, as an idle host's timer wakes: an answer 4 ms
	// into a refresh of the rest still takes that refresh's time, not the one's before it.
	{
		constexpr uint64_t kPeriod = 16666667, kStart = 1000000000;
		RgfxVblankClock c;
		for (uint64_t n = 1; n <= 12; n++) {
			const uint64_t host = kStart + n * kPeriod;
			const uint64_t taken = host + kOffset + (n == 12 ? 6000000 : 90000);
			c.reading(taken - 500, taken - kOffset, taken + 500);
			c.vblank(n, host, taken);
		}
		for (const uint64_t n : {14ull, 60ull, 7200ull}) {
			const uint64_t refresh = kStart + n * kPeriod + kOffset;
			CHECK(c.shownAt(refresh + 4000000, true) == refresh);
		}
	}
	// Without the rest's word, an answer long after the last VBLANK keeps its own time, as an
	// x86-64 display's does.
	RgfxVblankClock c;
	c.vblank(1, 1000, 1000 + kOffset);
	CHECK(c.shownAt(1000 + kOffset + 1000000000) == 1000 + kOffset + 1000000000);
}

static std::string readFile(const char *path)
{
	std::ifstream in(path);
	CHECK(in.good());
	return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The kext's display goes by it: it turns no VBLANKs on for good, wakes them ahead of each swap's
// present, and forgets the class's times as they rest.
static void source()
{
	const std::string s = readFile(RGFX_KEXT_SRC "/ReimsGraphicsMobile.cpp");
	CHECK(s.find("setPipeVblankEnabled(this, true)") == std::string::npos);
	const size_t wake = s.find("wakeMobileVblanks(true);");
	const size_t present = s.find("presented = presentOrKeep(");
	CHECK(wake != std::string::npos && present != std::string::npos && wake < present);
	CHECK(s.find("self->mobileVblanks.refreshed()") != std::string::npos);
	CHECK(s.find("rgfxLegacyResetVblankTimes(self);") != std::string::npos);
	CHECK(s.find("\"__ZN25IOMobileFramebufferLegacy23reset_vbl_timings_gatedEv\"") !=
	      std::string::npos);
	CHECK(s.find("note_vbl_ISR(static_cast<uint32_t>(self->vblankClock.period()))") !=
	      std::string::npos);
	CHECK(readFile(RGFX_KEXT_SRC "/ReimsGraphics.cpp").find("vblankClock.shownAt(nowNs, kVblanksRest)") !=
	      std::string::npos);
}

int main()
{
	still();
	moving();
	held();
	refreshes();
	source();
	if (g_failed) {
		std::fprintf(stderr, "vblank_rest_test: %d of %d checks failed\n", g_failed, g_checks);
		return 1;
	}
	std::printf("vblank_rest_test: OK (%d checks)\n", g_checks);
	return 0;
}
