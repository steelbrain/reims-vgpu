// RgfxPassWanted: whether an interrupt of the device's vector runs the framebuffer's work-loop pass
// (ReimsGraphics::filterAction and service). Header-only and free of the kernel's headers, so its
// native test (tests/pass_wanted_test.cpp) builds it as the kext does.
//
// The vector carries the control ring's completions and every command queue's. The vector's filter
// wakes the queues' clients itself (RgfxQueueWakes.hpp), and then answers whether the pass runs:
// only where something below wants it (rgfxFilterAnswer), so a queue's completion with nothing else
// owed costs no thread wake. IOFilterInterruptEventSource's filter answering false leaves the
// action unscheduled and the interrupt enabled (the SDK's IOFilterInterruptEventSource.h); the
// device's vector is message-signalled, so no level stays asserted. The kick, the work loop's other
// source, runs the pass whatever this answers. What only a pass does is:
// - take the control completion ring and follow up its records: a pass is wanted where the ring's
//   `producer` differs from `passConsumed`, the count the last pass's take left. Only the pass
//   stores it: a waiter's take of the ring (ReimsGraphics::takeAction) moves the ring's count, not
//   this one, so the records it took still have their pass follow;
// - wake the posts waiting for the control ring's room (RgfxRingRoom.hpp): wanted while one is
//   counted waiting;
// - wake the CPU locks waiting on the GPU's writes to a surface, or on a raised hold word: wanted
//   while one is counted waiting (rgfxPassWaitBegin);
// - retry a post of its own that found the ring full (SET_VBLANK, SET_DISPLAY_POWER,
//   GET_DISPLAYS, and what a display keeps for want of room, RgfxKeptPosts.hpp): wanted while
//   `retry` is set.
//
// Each wait pairs a store with a load against the filter's, both sequentially consistent, with a
// full fence after the store where a plain load follows it:
// - the room: a post counts itself waiting, then reads the passes against its mark; the filter
//   counts the interrupt in the passes, then reads the posts waiting. Either the post sees the
//   interrupt and looks again, or the filter sees the post;
// - the locks: a lock counts itself waiting, then reads its queues' completed seqnos; the host
//   writes a queue's completed seqno before it raises the vector for its completion, and the
//   filter reads the count after the interrupt. Either the lock sees the completion, or the filter
//   sees the lock;
// - the retry: the pass sets `retry`, then reads the passes against the mark it took after its own
//   count, before any post of its own; the filter counts the interrupt, then reads `retry`. Either
//   the pass sees an interrupt counted since its mark, and has the work loop make one more pass, or
//   the filter sees `retry`. An interrupt counted before the mark came before the post, which
//   found the ring as the host had left it by then.
//
// Our own code.
#ifndef RGFX_PASS_WANTED_HPP_
#define RGFX_PASS_WANTED_HPP_

#include "RgfxRingRoom.hpp"

#include <stdint.h>

// Why a pass is wanted, a bit each.
constexpr uint32_t kRgfxPassControl = 1u << 0;
constexpr uint32_t kRgfxPassRoom = 1u << 1;
constexpr uint32_t kRgfxPassLocks = 1u << 2;
constexpr uint32_t kRgfxPassRetry = 1u << 3;
constexpr uint32_t kRgfxPassReasons = 4;

// The words the pass leaves for the filter. Atomic.
struct RgfxPassWords {
	// The control completion ring's consumed count as the last pass's take left it.
	uint64_t passConsumed;
	// 1 where the last pass left a post of its own undone for want of room.
	uint32_t retry;
};

// The pass's take of the control ring is done, `consumed` the ring's count after it.
inline void rgfxPassTook(RgfxPassWords &w, uint64_t consumed)
{
	__atomic_store_n(&w.passConsumed, consumed, __ATOMIC_SEQ_CST);
}

// The pass's mark, after its own count of the room's passes (rgfxRingRoomPass) and before any post of
// its own: `retry` cleared, then the passes so far.
inline uint64_t rgfxPassMark(RgfxPassWords &w, const RgfxRingRoom &room)
{
	__atomic_store_n(&w.retry, 0, __ATOMIC_SEQ_CST);
	return __atomic_load_n(&room.passes, __ATOMIC_SEQ_CST);
}

// A post of the pass found no room: `retry` set, then whether an interrupt's filter counted itself
// since `mark` (it may have read `retry` clear), so the work loop makes one more pass.
inline bool rgfxPassRetry(RgfxPassWords &w, const RgfxRingRoom &room, uint64_t mark)
{
	__atomic_store_n(&w.retry, 1, __ATOMIC_SEQ_CST);
	return __atomic_load_n(&room.passes, __ATOMIC_SEQ_CST) != mark;
}

// A lock counts itself waiting, before its look at the completions; and no longer.
inline void rgfxPassWaitBegin(uint32_t &waiting)
{
	__atomic_fetch_add(&waiting, 1, __ATOMIC_SEQ_CST);
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
}

inline void rgfxPassWaitEnd(uint32_t &waiting)
{
	__atomic_fetch_sub(&waiting, 1, __ATOMIC_SEQ_CST);
}

// A waiter's take of the control completion ring, outside a pass (ReimsGraphics::takeAction), took
// `taken` records, the waiter's own answer among them where `ownAnswer`: whether it kicks the work
// loop for the pass that follows the others up. A record it took before the host's look at the
// ring's `armed` raises no interrupt (the host finds every record taken and arms the ring again),
// so no interrupt may come for it.
inline bool rgfxTakeKicks(uint64_t taken, bool ownAnswer)
{
	return taken > (ownAnswer ? 1u : 0u);
}

// The filter's look at an interrupt, in two halves: rgfxPassInterrupt counts it in the room's
// passes, as a pass counts itself (a post that marked before it looks again), then
// rgfxPassReasons reads why a pass is wanted (the kRgfxPass bits), `producer()` reading the control
// completion ring's producer and `lockWaiters()` the locks counted waiting.
inline void rgfxPassInterrupt(RgfxRingRoom &room)
{
	__atomic_fetch_add(&room.passes, 1, __ATOMIC_SEQ_CST);
}

template <class Producer, class LockWaiters>
inline uint32_t rgfxPassReasons(const RgfxRingRoom &room, const RgfxPassWords &w,
                                Producer producer, LockWaiters lockWaiters)
{
	uint32_t wants = 0;
	if (producer() != __atomic_load_n(&w.passConsumed, __ATOMIC_SEQ_CST))
		wants |= kRgfxPassControl;
	if (__atomic_load_n(&room.waiters, __ATOMIC_SEQ_CST) != 0)
		wants |= kRgfxPassRoom;
	if (lockWaiters() != 0)
		wants |= kRgfxPassLocks;
	if (__atomic_load_n(&w.retry, __ATOMIC_SEQ_CST) != 0)
		wants |= kRgfxPassRetry;
	return wants;
}

template <class Producer, class LockWaiters>
inline uint32_t rgfxPassWants(RgfxRingRoom &room, const RgfxPassWords &w, Producer producer,
                              LockWaiters lockWaiters)
{
	rgfxPassInterrupt(room);
	return rgfxPassReasons(room, w, producer, lockWaiters);
}

// The filter's answer: the pass runs where anything wants it.
inline bool rgfxFilterAnswer(uint32_t wants)
{
	return wants != 0;
}

#endif // RGFX_PASS_WANTED_HPP_
