// The native test of RgfxPassWanted.hpp: why an interrupt of the device's vector wants the
// framebuffer's work-loop pass. Each reason reads as its bit; the filter's look counts the
// interrupt in the room's passes before it reads the posts waiting; the pass's mark clears
// `retry`, and a retry after an interrupt's look since the mark asks for one more pass.
#include "RgfxPassWanted.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "pass_wanted_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

// The filter's look, the control ring's producer and the locks waiting given.
uint32_t look(RgfxRingRoom &room, const RgfxPassWords &w, uint64_t producer, uint32_t locks)
{
	return rgfxPassWants(room, w, [producer] { return producer; }, [locks] { return locks; });
}

// Each reason alone, and none.
void testReasons()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	check(look(room, w, 0, 0) == 0, "nothing wants a pass where nothing is owed");
	check(look(room, w, 32, 0) == kRgfxPassControl,
	      "a control record no pass has followed wants one");
	rgfxPassTook(w, 32);
	check(look(room, w, 32, 0) == 0, "once a pass took it, it wants none");
	rgfxRingRoomWait(room);
	check(look(room, w, 32, 0) == kRgfxPassRoom, "a post waiting for room wants one");
	rgfxRingRoomDone(room);
	check(look(room, w, 32, 1) == kRgfxPassLocks, "a lock waiting wants one");
	uint32_t waiting = 0;
	rgfxPassWaitBegin(waiting);
	check(waiting == 1, "a lock counts itself waiting");
	rgfxPassWaitEnd(waiting);
	check(waiting == 0, "and no longer");
	const uint64_t mark = rgfxPassMark(w, room);
	rgfxPassRetry(w, room, mark);
	check(look(room, w, 32, 0) == kRgfxPassRetry, "a post of the pass left undone wants one");
	rgfxPassMark(w, room);
	check(look(room, w, 32, 0) == 0, "the next pass's mark clears it");
}

// The filter's look counts the interrupt in the room's passes, as a pass does.
void testLookCountsPasses()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	const uint64_t mark = rgfxRingRoomMark(room);
	look(room, w, 0, 0);
	check(rgfxRingRoomMark(room) == mark + 1, "the filter's look moves the passes on");
	rgfxRingRoomWait(room);
	check(!rgfxRingRoomSleeps(room, mark),
	      "a post whose mark an interrupt passed looks again, as after a pass");
	rgfxRingRoomDone(room);
}

// The pass's retry: where no interrupt was looked at since its mark, nothing more; where one was,
// one more pass.
void testRetry()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	uint64_t mark = rgfxPassMark(w, room);
	check(!rgfxPassRetry(w, room, mark), "no interrupt since the mark: the retry waits for one");
	mark = rgfxPassMark(w, room);
	check(w.retry == 0, "the mark clears the retry");
	look(room, w, 0, 0);
	check(rgfxPassRetry(w, room, mark),
	      "an interrupt looked at during the pass: one more pass for the retry");
}
} // namespace

int main()
{
	testReasons();
	testLookCountsPasses();
	testRetry();
	std::printf("pass_wanted_test: %d checks passed\n", checks);
	return 0;
}
