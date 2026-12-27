// The display's refreshes in the guest's clock (RgfxVblankClock.hpp), built natively: a refresh's
// time is its host stamp plus the clocks' offset, the held reading of the host's clock's
// (HOST_TIME), never after its receipt, its receipt's before any reading, and never going back;
// the offset follows a drift; the period comes from the stamps; and an answer taken within a
// period after a VBLANK is that refresh's, one taken whole periods after it the refresh that many
// periods on, up to kOffPeriods, and the answers' times never go back; and after a suspension the
// offset is learnt anew.
#include <cstddef>
#include <cstdio>
#include <initializer_list>

#include "RgfxVblankClock.hpp"
#include "reims_graphics_wire.h"

// Where the framebuffer writes the held reading for the host (GUEST_TIMES): ring 0's header, in
// the producer's line, the offset at 0x18 and its bound at 0x20 (design.md, "Guest times").
static_assert(offsetof(RgfxRingHeader, guest_clock_offset_ns) == 0x18, "the offset's place");
static_assert(sizeof(RgfxRingHeader::guest_clock_offset_ns) == 8, "the offset's width");
static_assert(offsetof(RgfxRingHeader, guest_clock_bound_ns) == 0x20, "the bound's place");
static_assert(sizeof(RgfxRingHeader::guest_clock_bound_ns) == 4, "the bound's width");
static_assert(offsetof(RgfxRingHeader, consumer) == 0x40, "both in the producer's line");

static int g_checks = 0, g_failed = 0;
#define CHECK(e)                                                                   \
	do {                                                                           \
		g_checks++;                                                                \
		if (!(e)) {                                                                \
			g_failed++;                                                            \
			std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #e); \
		}                                                                          \
	} while (0)

static const uint64_t kPeriod = 8333333; // 120 Hz
static const uint64_t kOffset = 5000000000ull; // the guest's clock ahead of the host's

static void first()
{
	RgfxVblankClock c;
	CHECK(c.last() == 0 && c.next() == 0);
	CHECK(c.shownAt(123) == 123); // no VBLANK yet: the answer's own time
	// The first, before any reading: its receipt, 60 Hz assumed for the next.
	uint64_t host = 1000000;
	CHECK(c.vblank(1, host, host + kOffset + 40000) == host + kOffset + 40000);
	CHECK(c.next() == c.last() + RgfxVblankClock::kDefaultPeriodNs);
	// The period from the stamps, across a count that skips too (a VBLANK the ring had no room
	// for).
	host += kPeriod;
	c.vblank(2, host, host + kOffset + 90000);
	CHECK(c.period() == kPeriod && c.next() == c.last() + kPeriod);
	host += 2 * kPeriod;
	c.vblank(4, host, host + kOffset + 10000);
	CHECK(c.period() == kPeriod);
}

static void neverBack()
{
	// Stamps that would map behind the last time (the host's refresh thread late, then on
	// time): each later than the one before.
	RgfxVblankClock c;
	uint64_t a = c.vblank(1, 1000000, 1000000 + kOffset + 500000);
	uint64_t b = c.vblank(2, 1000001, 1000001 + kOffset);
	CHECK(b > a);
}

// A reading of the host's clock at host time `host`, `bound` either side of it in the guest's
// clock, whose offset is `offset`.
static void readAt(RgfxVblankClock &c, uint64_t host, uint64_t offset, uint64_t bound)
{
	c.reading(host + offset - bound, host, host + offset + bound);
}

// A clock with a reading and two VBLANKs at 120 Hz, the second's time in `*t` and its receipt in `*receipt`.
static RgfxVblankClock twoVblanks(uint64_t *t, uint64_t *receipt)
{
	RgfxVblankClock c;
	uint64_t host = 1000000;
	readAt(c, host, kOffset, 1000);
	c.vblank(1, host, host + kOffset + 20000);
	*t = c.vblank(2, host + kPeriod, host + kPeriod + kOffset + 20000);
	*receipt = host + kPeriod + kOffset + 20000;
	return c;
}

static void shown()
{
	uint64_t t = 0, receipt = 0;
	// Taken with the VBLANK, or later within its period: that refresh's time.
	RgfxVblankClock c = twoVblanks(&t, &receipt);
	CHECK(c.shownAt(receipt) == t);
	CHECK(c.shownAt(receipt + kPeriod - 1) == t);
	// Whole periods after it, up to kOffPeriods: the refresh that many periods on, never after
	// the answer's receipt.
	c = twoVblanks(&t, &receipt);
	CHECK(c.shownAt(receipt + kPeriod) == t + kPeriod);
	c = twoVblanks(&t, &receipt);
	CHECK(c.shownAt(receipt + 2 * kPeriod + 5) == t + 2 * kPeriod);
	c = twoVblanks(&t, &receipt);
	const uint64_t lastOn = receipt + RgfxVblankClock::kOffPeriods * kPeriod - 1;
	CHECK(c.shownAt(lastOn) == t + (RgfxVblankClock::kOffPeriods - 1) * kPeriod);
	CHECK(t + (RgfxVblankClock::kOffPeriods - 1) * kPeriod <= lastOn);
	// kOffPeriods or more after it (the VBLANKs are off), or before it: the answer's own time.
	c = twoVblanks(&t, &receipt);
	const uint64_t off = receipt + RgfxVblankClock::kOffPeriods * kPeriod;
	CHECK(c.shownAt(off) == off);
	c = twoVblanks(&t, &receipt);
	CHECK(c.shownAt(receipt - 1) == receipt - 1);
}

static void shownNeverBack()
{
	// An answer taken a period and 3 ms after the last VBLANK's receipt, before the next VBLANK
	// came, is the next refresh's: the answer after that VBLANK, that refresh's too, does not
	// go back (mapped to its receipt, the first came 3 ms after the second).
	uint64_t t = 0, receipt = 0;
	RgfxVblankClock c = twoVblanks(&t, &receipt);
	const uint64_t first = c.shownAt(receipt + kPeriod + 3000000);
	CHECK(first == t + kPeriod);
	const uint64_t host = 1000000 + 2 * kPeriod;
	const uint64_t next = c.vblank(3, host, host + kOffset + 3500000);
	CHECK(next == t + kPeriod);
	CHECK(c.shownAt(host + kOffset + 3600000) == next && next >= first);
	// Each answer after one mapped by its own time, past the VBLANKs: the next refresh's time
	// would go back, so the last answer's is taken.
	c = twoVblanks(&t, &receipt);
	const uint64_t own = receipt + RgfxVblankClock::kOffPeriods * kPeriod + 1000;
	CHECK(c.shownAt(own) == own);
	const uint64_t late = c.vblank(3, 1000000 + 2 * kPeriod, own + 2000);
	CHECK(late < own);
	CHECK(c.shownAt(own + 3000) == own);
	// Two answers in one refresh: one time.
	c = twoVblanks(&t, &receipt);
	CHECK(c.shownAt(receipt + 100) == t && c.shownAt(receipt + 200) == t);
}

static void hostTimeWords()
{
	// HI, LO, HI again: no wrap between them, a wrap before LO was read, a wrap after it.
	CHECK(RgfxVblankClock::hostTime(1, 5, 1) == ((1ull << 32) | 5));
	CHECK(RgfxVblankClock::hostTime(1, 5, 2) == ((2ull << 32) | 5));
	CHECK(RgfxVblankClock::hostTime(1, 0xfffffff0u, 2) == ((1ull << 32) | 0xfffffff0u));
}

static void readingsMapPastDelivery()
{
	// Deliveries of 170 us, but 20 us at every tenth refresh, as a vCPU awake for one takes it.
	// With a reading at each VBLANK, every refresh maps by the clocks' own offset.
	RgfxVblankClock clock;
	uint64_t host = 1000000;
	for (uint64_t n = 1; n <= 300; n++, host += kPeriod) {
		uint64_t receipt = host + kOffset + (n % 10 ? 170000 : 20000);
		readAt(clock, host, kOffset, 2000);
		CHECK(clock.vblank(n, host, receipt) == host + kOffset);
	}
}

static void shortestRoundTripHolds()
{
	RgfxVblankClock c;
	uint64_t host = 1000000;
	readAt(c, host, kOffset, 1000); // 1 us either side
	CHECK(c.vblank(1, host, host + kOffset + 90000) == host + kOffset);
	// 1 ms later, 5 us either side and 4 us off: the held one's bound has widened by 50 ns only.
	host += 1000000;
	readAt(c, host, kOffset + 4000, 5000);
	CHECK(c.vblank(2, host, host + kOffset + 90000) == host + kOffset);
	// 101 ms after the first: its bound has widened past 5 us, so the newer reading holds.
	host += 100000000;
	readAt(c, host, kOffset + 3000, 5000);
	CHECK(c.vblank(3, host, host + kOffset + 90000) == host + kOffset + 3000);
}

static void readingsFollowADrift()
{
	// The guest's clock gains 5 ppm on the host's (42 ns a refresh), its readings 2 or 2.5 us
	// either side: every refresh maps within a refresh's drift of the true offset.
	RgfxVblankClock c;
	uint64_t host = 1000000, gained = 0;
	for (uint64_t n = 1; n <= 1200; n++, host += kPeriod) {
		gained = host * 5 / 1000000;
		readAt(c, host, kOffset + gained, n % 2 ? 2000 : 2500);
		uint64_t t = c.vblank(n, host, host + kOffset + gained + 150000);
		CHECK(t <= host + kOffset + gained && t + 1000 >= host + kOffset + gained);
	}
}

static void readingsNeverAfterReceipt()
{
	// A reading that would put the refresh after its receipt: the receipt's time.
	RgfxVblankClock c;
	uint64_t host = 1000000, receipt = host + kOffset + 30000;
	readAt(c, host, kOffset + 500000, 1000);
	CHECK(c.vblank(1, host, receipt) == receipt);
	// A reading of 0 (the device reset) is not taken: a fresh clock maps to the receipt.
	RgfxVblankClock fresh;
	fresh.reading(5000, 0, 6000);
	CHECK(fresh.vblank(1, host, receipt) == receipt);
	CHECK(fresh.vblank(2, host + kPeriod, receipt + kPeriod - 10000) ==
	      receipt + kPeriod - 10000);
}

static void resumedElsewhere()
{
	// A VM suspended for a day and brought back on a host restarted since: the host's clock stands
	// near 0 and the guest's a second on from its last refresh. The first refresh maps by the first
	// reading taken since, however much looser than the one held before, or to its receipt where
	// none came: not a nanosecond after the last one, with the next one's
	// time in the past, until a reading as tight as the old one widened came.
	const uint64_t before = 90000000000000ull;
	const uint64_t restarted = 3000000000ull;
	for (bool readings : {true, false}) {
		RgfxVblankClock c;
		if (readings)
			readAt(c, before, kOffset, 1000);
		c.vblank(1, before, before + kOffset + 20000);
		const uint64_t last = c.vblank(2, before + kPeriod, before + kPeriod + kOffset + 20000);
		const uint64_t offset = last + 1000000000ull - restarted;
		c.resumed();
		CHECK(c.last() == last && c.period() == kPeriod);
		int64_t held = 0;
		uint64_t bound = 0;
		CHECK(!c.offsetAt(last, &held, &bound));
		for (uint64_t n = 0; n < 4; n++) {
			const uint64_t host = restarted + n * kPeriod;
			if (readings)
				readAt(c, host, offset, 50000);
			const uint64_t t = c.vblank(3 + n, host, host + offset + 90000);
			const uint64_t late = readings ? 0 : 90000;
			CHECK(t == host + offset + late);
			CHECK(t > last && c.period() == kPeriod && c.next() == t + kPeriod);
		}
	}
}

// What the framebuffer hands the host after each reading (offsetAt): nothing before one is held;
// then the held one's offset, its bound widened by kAgePpm of its age, whichever reading holds,
// and in the header at least 1 ns, as 0 there says none is held.
static void offsetForTheHost()
{
	RgfxVblankClock c;
	int64_t offset = 7;
	uint64_t bound = 7;
	CHECK(!c.offsetAt(1000000, &offset, &bound) && offset == 7 && bound == 7);
	uint64_t host = 1000000;
	readAt(c, host, kOffset, 2000);
	CHECK(c.offsetAt(host + kOffset + 2000, &offset, &bound));
	CHECK(offset == static_cast<int64_t>(kOffset) && bound == 2000);
	// 20 ms on, a wider reading: the held one stands, its bound 1 us wider.
	host += 20000000;
	readAt(c, host, kOffset + 4000, 6000);
	CHECK(c.offsetAt(host + kOffset - 2000, &offset, &bound));
	CHECK(offset == static_cast<int64_t>(kOffset) && bound == 2000 + 1000);
	// An offset behind the guest's clock, the guest's clock behind the host's.
	RgfxVblankClock behind;
	behind.reading(1000, 5000000, 3000);
	CHECK(behind.offsetAt(3000, &offset, &bound) && offset == 2000 - 5000000 && bound == 1000);
	CHECK(RgfxVblankClock::headerBound(0) == 1);
	CHECK(RgfxVblankClock::headerBound(1500) == 1500);
	CHECK(RgfxVblankClock::headerBound(1ull << 40) == 0xffffffffu);
}

// When the host's clock is read (readingDue): at a VBLANK with no reading held, and again as the
// held one's bound has widened past kReadBoundNs, a few times a second rather than at each refresh,
// while the refreshes stay as near the true offset under a drift; at each VBLANK of a host with
// longer round trips; and at once where a clock stood still or was set, until a reading holds.
static void readsOfTheHostsClock()
{
	const uint64_t period = 16666667, bound = 3000;
	RgfxVblankClock c;
	uint64_t host = 1000000, reads = 0;
	const auto refresh = [&](uint64_t n, uint64_t offset, uint64_t half) {
		const uint64_t receipt = host + offset + 60000;
		if (c.readingDue(host, receipt)) {
			reads++;
			readAt(c, host + 70000, offset, half);
		}
		const uint64_t t = c.vblank(n, host, receipt);
		host += period;
		return t;
	};
	uint64_t n = 1;
	for (; n <= 600; n++) {
		const uint64_t at = host, offset = kOffset + host * 45 / 1000000;
		const uint64_t t = refresh(n, offset, bound);
		CHECK(t <= at + offset && t + 8000 >= at + offset);
	}
	// 10 s at 60 Hz: a read each 140 ms, less than the 9th refresh after the one before.
	CHECK(reads > 600 / 10 && reads <= 600 / 8);
	// The guest's clock stood still for a second, or the host's did: the next VBLANK reads again,
	// and the refreshes are right from then on.
	for (const uint64_t jump : {kOffset - 1000000000ull, kOffset + 1000000000ull}) {
		c = RgfxVblankClock();
		refresh(n++, kOffset, bound);
		reads = 0;
		refresh(n++, kOffset, bound);
		CHECK(reads == 0);
		refresh(n++, jump, bound);
		CHECK(reads == 1);
		// Not as tight as the one held: due again until it holds.
		for (int i = 0; i < 4; i++)
			refresh(n++, jump, bound);
		reads = 0;
		const uint64_t at = host;
		const uint64_t t = refresh(n++, jump, bound);
		CHECK(reads == 0 && (jump < kOffset || t == at + jump));
	}
	// Round trips past the bound: read at each VBLANK. And one with no stamp of the host's.
	c = RgfxVblankClock();
	reads = 0;
	for (int i = 0; i < 30; i++)
		refresh(n++, kOffset, 40000);
	CHECK(reads == 30);
	c = RgfxVblankClock();
	refresh(n++, kOffset, bound);
	CHECK(!c.readingDue(host, host + kOffset + 60000) && c.readingDue(0, host + kOffset + 60000));
}

int main()
{
	readsOfTheHostsClock();
	first();
	neverBack();
	shown();
	shownNeverBack();
	hostTimeWords();
	readingsMapPastDelivery();
	shortestRoundTripHolds();
	readingsFollowADrift();
	readingsNeverAfterReceipt();
	resumedElsewhere();
	offsetForTheHost();
	if (g_failed) {
		std::fprintf(stderr, "vblank_clock_test: %d of %d checks failed\n", g_failed, g_checks);
		return 1;
	}
	std::printf("vblank_clock_test: OK (%d checks)\n", g_checks);
	return 0;
}
