// RgfxRingRoom: how a post that finds the control ring full waits for room (ReimsGraphics::post,
// postReleases and the display pipe's present). Header-only and free of the kernel's headers, so
// its native test (tests/ring_room_test.cpp) builds it as the kext does.
//
// The host takes ring 0 on a thread of its own, so a post that found no room looks again after the
// next device interrupt (an answer, a queue's completion, a refresh, and the SUBMIT_ROOM record
// the host posts once it has taken from a ring whose producer_waiting the post set), by which the
// host has moved on. Each interrupt counts in `passes`: the vector's filter
// counts it (rgfxPassInterrupt, RgfxPassWanted.hpp), and the work loop's pass, which the filter
// runs while a post is counted waiting, counts itself too. A post reads the passes so far (its
// mark) before it looks at the ring; finding no room, it counts itself waiting, then, under the
// lock the work loop wakes it under, sleeps only where no interrupt or pass came since its mark,
// until the next pass or its backstop. A pass counts itself, then wakes the waiters where any is
// counted. Each side writes its count before it reads the other's (sequentially consistent), so
// either the post sees the interrupt and looks again at once, or the filter sees the post and has
// the pass run, which wakes it: none sleeps through an interrupt that came after its look.
//
// Our own code.
#ifndef RGFX_RING_ROOM_HPP_
#define RGFX_RING_ROOM_HPP_

#include <stdint.h>

struct RgfxRingRoom {
	// The work loop's passes so far.
	uint64_t passes;
	// The posts counted waiting for room.
	uint32_t waiters;
};

// How long a post that found no room sleeps at most before it looks again where no pass wakes
// it sooner, in microseconds: the host's SUBMIT_ROOM record makes a pass once the host has taken
// from the ring, and the sleep's end is only a backstop.
constexpr uint32_t kRgfxRingRoomBackstopUs = 20000;

// A post's mark: the passes so far, read before it looks at the ring.
inline uint64_t rgfxRingRoomMark(const RgfxRingRoom &r)
{
	return __atomic_load_n(&r.passes, __ATOMIC_SEQ_CST);
}

// A post that found no room is waiting: from here a pass wakes it.
inline void rgfxRingRoomWait(RgfxRingRoom &r)
{
	__atomic_fetch_add(&r.waiters, 1, __ATOMIC_SEQ_CST);
}

// The post looked again: no longer waiting.
inline void rgfxRingRoomDone(RgfxRingRoom &r)
{
	__atomic_fetch_sub(&r.waiters, 1, __ATOMIC_SEQ_CST);
}

// Under the lock, after rgfxRingRoomWait: whether the post sleeps, no pass having come since its
// mark.
inline bool rgfxRingRoomSleeps(const RgfxRingRoom &r, uint64_t mark)
{
	return __atomic_load_n(&r.passes, __ATOMIC_SEQ_CST) == mark;
}

// The work loop's pass: whether a post waits, which the caller then wakes under the lock.
inline bool rgfxRingRoomPass(RgfxRingRoom &r)
{
	__atomic_fetch_add(&r.passes, 1, __ATOMIC_SEQ_CST);
	return __atomic_load_n(&r.waiters, __ATOMIC_SEQ_CST) != 0;
}

// Until when a post sleeps: `backstop` after `now`, or `deadline` where that comes first (each
// in the same clock's units).
inline uint64_t rgfxRingRoomSleepUntil(uint64_t now, uint64_t backstop, uint64_t deadline)
{
	const uint64_t at = now + backstop;
	return at < now || at > deadline ? deadline : at;
}

// A post that waits for room: whether it was put on the ring. `look` posts where the ring has room
// and says whether it did. `mark` answers rgfxRingRoomMark. `ask` has the host tell when it takes
// from the ring, and answers false where no post can wait any more, the device not being ready.
// `sleep` takes the mark, sleeps, and answers false once the post's deadline has passed. Room may
// have come by then all the same, as where the guest's clock jumped while the VM was paused: the
// post looks a last time.
template <class Mark, class Look, class Ask, class Sleep>
inline bool rgfxRingRoomPost(Mark mark, Look look, Ask ask, Sleep sleep)
{
	for (;;) {
		const uint64_t m = mark();
		if (look())
			return true;
		if (!ask())
			return false;
		if (look())
			return true;
		if (!sleep(m))
			return look();
	}
}

// What the posts' sleeps for room came to, for a log line (rgfxRingRoomNote): the sleeps, those
// a pass ended before their backstop, and their time, in all and at most.
struct RgfxRingRoomStats {
	uint64_t sleeps;
	uint64_t woken;
	uint64_t sleptNs;
	uint64_t mostNs;
	// When the last line was logged, in nanoseconds; 0 before the first.
	uint64_t loggedNs;
};

// Counts one sleep of `ns`, `woken` where a pass ended it: whether the counts are logged now, at
// the first sleep and then at most every `intervalNs` (`nowNs` on the same clock as loggedNs).
inline bool rgfxRingRoomNote(RgfxRingRoomStats &s, uint64_t ns, bool woken, uint64_t nowNs,
                             uint64_t intervalNs)
{
	s.sleeps++;
	s.woken += woken ? 1 : 0;
	s.sleptNs += ns;
	if (ns > s.mostNs)
		s.mostNs = ns;
	if (s.loggedNs != 0 && nowNs - s.loggedNs < intervalNs)
		return false;
	s.loggedNs = nowNs != 0 ? nowNs : 1;
	return true;
}

#endif // RGFX_RING_ROOM_HPP_
