// The native test of RgfxRingRoom.hpp: a post that found the control ring full sleeps only where
// no work-loop pass came since its mark, a pass wakes the posts counted waiting and only where
// one is, and a sleep ends at its backstop or the post's deadline, whichever comes first, and a post looks
// once more after it.
#include "RgfxRingRoom.hpp"
#include "check.hpp"

#include <cstdio>

int main()
{
	// No post waits: a pass wakes no one, and moves the passes on.
	{
		RgfxRingRoom r = {};
		const uint64_t mark = rgfxRingRoomMark(r);
		check(!rgfxRingRoomPass(r), "a pass with no post waiting wakes no one");
		check(rgfxRingRoomMark(r) == mark + 1, "a pass moves the passes on");
	}

	// A pass between a post's mark and its sleep: the post looks again at once.
	{
		RgfxRingRoom r = {};
		const uint64_t mark = rgfxRingRoomMark(r);
		rgfxRingRoomPass(r);
		rgfxRingRoomWait(r);
		check(!rgfxRingRoomSleeps(r, mark), "a post whose mark a pass passed does not sleep");
		rgfxRingRoomDone(r);
	}

	// A pass after the post counted itself waiting: the pass wakes it, and it does not sleep
	// past that pass.
	{
		RgfxRingRoom r = {};
		const uint64_t mark = rgfxRingRoomMark(r);
		rgfxRingRoomWait(r);
		check(rgfxRingRoomSleeps(r, mark), "a post with no pass since its mark sleeps");
		check(rgfxRingRoomPass(r), "a pass wakes the post counted waiting");
		check(!rgfxRingRoomSleeps(r, mark), "the woken post looks again");
		rgfxRingRoomDone(r);
		check(!rgfxRingRoomPass(r), "once the post looked again, a pass wakes no one");
	}

	// Two posts waiting: a pass wakes both, and wakes on until both looked again.
	{
		RgfxRingRoom r = {};
		const uint64_t a = rgfxRingRoomMark(r);
		rgfxRingRoomWait(r);
		const uint64_t b = rgfxRingRoomMark(r);
		rgfxRingRoomWait(r);
		check(rgfxRingRoomPass(r), "a pass wakes the posts waiting");
		check(!rgfxRingRoomSleeps(r, a) && !rgfxRingRoomSleeps(r, b), "each looks again");
		rgfxRingRoomDone(r);
		check(rgfxRingRoomPass(r), "a post still waiting is woken by the next pass");
		rgfxRingRoomDone(r);
		check(!rgfxRingRoomPass(r), "none left waiting");
	}

	// The sleep's end: the backstop, or the deadline where sooner, and the deadline where the
	// backstop would wrap.
	check(rgfxRingRoomSleepUntil(100, 10, 1000) == 110, "the backstop before the deadline");
	check(rgfxRingRoomSleepUntil(995, 10, 1000) == 1000, "the deadline before the backstop");
	check(rgfxRingRoomSleepUntil(UINT64_MAX - 5, 10, UINT64_MAX - 1) == UINT64_MAX - 1,
	      "a backstop past the clock's end is the deadline");
	check(rgfxRingRoomSleepUntil(1000, 10, 1000) == 1000, "at the deadline, the deadline");

	// A post against a ring that has room from its look `from` on, whose sleep `last` ends past the
	// deadline: the looks it takes, and whether it was put on the ring.
	{
		struct Post {
			int looks, sleeps;
			bool posted;
		};
		auto post = [](int from, int last, bool ready) {
			Post p = {};
			p.posted = rgfxRingRoomPost([] { return uint64_t{7}; }, [&] { return ++p.looks >= from; },
			                            [&] { return ready; },
			                            [&](uint64_t mark) {
				                            check(mark == 7, "it sleeps on the mark it read");
				                            return ++p.sleeps < last;
			                            });
			return p;
		};
		Post p = post(1, 9, true);
		check(p.posted && p.looks == 1 && p.sleeps == 0, "with room a post waits for nothing");
		p = post(2, 9, true);
		check(p.posted && p.sleeps == 0, "room come before the host was asked is found at once");
		p = post(4, 9, true);
		check(p.posted && p.sleeps == 1, "woken with time left, it looks again");
		// The guest's clock jumps past the deadline while the VM is paused, and the host has taken
		// from the ring by then: a post given up here loses its message.
		p = post(3, 1, true);
		check(p.posted && p.sleeps == 1, "woken past its deadline, it looks a last time");
		p = post(99, 1, true);
		check(!p.posted && p.sleeps == 1 && p.looks == 3, "and gives up where the ring is still full");
		p = post(99, 9, false);
		check(!p.posted && p.sleeps == 0, "a device that is not ready is not waited for");
	}

	// The sleeps' counts: each sleep counted, a woken one apart, the time in all and at most;
	// a line at the first sleep, then none until the interval passed.
	{
		RgfxRingRoomStats s = {};
		check(rgfxRingRoomNote(s, 300, true, 1000, 500), "the first sleep is logged");
		check(!rgfxRingRoomNote(s, 900, false, 1200, 500), "none within the interval");
		check(rgfxRingRoomNote(s, 100, true, 1500, 500), "one once the interval passed");
		check(s.sleeps == 3 && s.woken == 2, "every sleep counted, the woken ones apart");
		check(s.sleptNs == 1300 && s.mostNs == 900, "the time in all and the longest");
		RgfxRingRoomStats z = {};
		check(rgfxRingRoomNote(z, 1, false, 0, 500) && !rgfxRingRoomNote(z, 1, false, 1, 500),
		      "a first line at the clock's 0 still starts the interval");
	}

	std::printf("ring_room_test: %d checks passed\n", checks);
	return 0;
}
