// RgfxVectorCounts: what the device's vector and the framebuffer's work loop did since the start,
// for a walk's line. A diagnostic: nothing decides on it. Counted with relaxed atomic adds, at
// primary interrupt context among other places, and published by the accelerator as its registry
// property RgfxVectorCounts at most once a second (RgfxAccelerator::publishVectorCounts), with the
// uptime of the snapshot, so that two snapshots give exact ratios over the span between them.
//
// Our own code.
#ifndef RGFX_VECTOR_COUNTS_HPP_
#define RGFX_VECTOR_COUNTS_HPP_

#include "RgfxPassWanted.hpp"

#include <stdint.h>

struct RgfxVectorCounts {
	// The vector's filter runs.
	uint64_t interrupts;
	// Its runs that answered that the work loop's pass runs.
	uint64_t filterPasses;
	// The interrupts each reason held for (RgfxPassWanted.hpp, by its bit's place), and those any
	// held for.
	uint64_t wants[kRgfxPassReasons];
	uint64_t wanted;
	// The work loop's passes, by the source that ran them: the vector's, or the kick's.
	uint64_t vectorPasses;
	uint64_t kickPasses;
	// The passes that took no control record and found none a waiter took, woke no post waiting
	// for room, no client and no lock, and posted and fired nothing.
	uint64_t emptyPasses;
	// The clients woken by the filter's look at the queues' rings, and by the work loop's.
	uint64_t filterWakes;
	uint64_t loopWakes;
	// The work loop's wakes of the locks waiting on the GPU's writes or a hold word.
	uint64_t lockWakes;
	// The sleeps of CPU locks waiting on the GPU's writes to their surface, and the time they
	// slept in all, in ns (RgfxAcceleratorLocks.cpp, op 2).
	uint64_t lockSleeps;
	uint64_t lockSleptNs;
#if defined(__arm64e__)
	// The read-write locks that slept for the GPU's reads of their surface (RgfxSurfaceReads.hpp),
	// the time they waited in all and the longest, in ns, and those that went on with a read
	// pending at kRgfxReadWaitMs.
	uint64_t readWaits;
	uint64_t readWaitedNs;
	uint64_t readWaitMostNs;
	uint64_t readsPassed;
#endif
	// The waiters' takes of the control ring that kicked the work loop (rgfxTakeKicks), and the
	// passes that kicked it for a post of their own retried (rgfxPassRetry).
	uint64_t takeKicks;
	uint64_t retryKicks;
};

extern RgfxVectorCounts gRgfxVectorCounts;

inline void rgfxVectorCount(uint64_t &count)
{
	__atomic_fetch_add(&count, 1, __ATOMIC_RELAXED);
}

inline void rgfxVectorAdd(uint64_t &count, uint64_t by)
{
	__atomic_fetch_add(&count, by, __ATOMIC_RELAXED);
}

inline uint64_t rgfxVectorRead(const uint64_t &count)
{
	return __atomic_load_n(&count, __ATOMIC_RELAXED);
}

// The filter's reasons for one interrupt.
inline void rgfxVectorCountWants(uint32_t wants)
{
	for (uint32_t i = 0; i < kRgfxPassReasons; i++) {
		if (wants & (1u << i))
			rgfxVectorCount(gRgfxVectorCounts.wants[i]);
	}
	if (wants)
		rgfxVectorCount(gRgfxVectorCounts.wanted);
}

#endif // RGFX_VECTOR_COUNTS_HPP_
