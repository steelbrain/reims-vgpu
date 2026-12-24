// RgfxSurfaceReads: the GPU's pending reads of a cached IOSurface, and how long an arm64 guest's
// read-write lock of the surface waits for them.
//
// On an Apple GPU a read-write lock waits for the command buffers that read the surface, not only
// for those that write it (RgfxSurfaceLocks.hpp), so an app that locks a surface and draws over it
// changes no picture the GPU is still reading (measured on an M3 Max under macOS 27,
// guest/bundle/tools/lock_probe.m; an AvoidSync read-write lock waits for them too). The Macs an
// x86-64 guest follows hold no lock for a read, so only the arm64e kext waits.
//
// The reads are in the surface's block already: each process names a committed buffer that only
// reads the surface among its readers, or, where no reader slot is left, among its writers
// (RgfxSurfaceWriters; the bundle's noteReader), so a commit does nothing more for this. The lock
// takes the slots once, after its wait for the writes, so buffers committed later hold it no
// longer, and a read ends as the device completes its queue up to its seqno, which no thread of
// the guest has to take.
//
// A buffer behind an event not signalled yet holds no lock on the M3 Max, however long it waits,
// and none here: the bundle names a buffer whose waits are not met only once it is scheduled
// (rgfxNameAccesses). A read may still wait for the locking thread where its process did not know
// that a wait was unmet. So a lock waits kRgfxReadWaitMs at most, then goes on as if no read were
// pending, and the reads it waited for in vain hold no later lock of any surface
// (RgfxReadsPassed). The slots are the processes' to write, and a seqno no buffer has costs a lock
// that wait and no more.
//
// Header-only and free of the kernel's headers, so its native test (tests/surface_reads_test.cpp)
// builds it as the kext does. The caller holds one lock around every call.
//
// Our own code.
#ifndef RGFX_SURFACE_READS_HPP_
#define RGFX_SURFACE_READS_HPP_

#include "reims_graphics_wire.h"

#include <stdint.h>

// How long a lock waits for reads. An ordinary read ends within a few frames, and from this long on
// Instruments reports an app's main thread as hanging, so a lock that would never end goes on here.
constexpr uint32_t kRgfxReadWaitMs = 250;

// One queue's pending buffer that reads the surface: its seqno on the queue's ring.
struct RgfxSurfaceRead {
	uint64_t queue;
	uint64_t seqno;
};

// The surface's two records, its writers and then its readers, and the slots of both.
constexpr uint32_t kRgfxReadRecords = 2;
constexpr uint32_t kRgfxReadsMost = kRgfxReadRecords * RGFX_SURFACE_WRITER_SLOTS;

// The reads locks waited for in vain, the newest kept: a queue's up to its seqno.
struct RgfxReadsPassed {
	RgfxSurfaceRead reads[8];
	uint32_t next;
};

inline bool rgfxReadPassed(const RgfxReadsPassed &p, const RgfxSurfaceRead &read)
{
	for (const RgfxSurfaceRead &r : p.reads) {
		if (r.queue == read.queue && read.seqno <= r.seqno)
			return true;
	}
	return false;
}

// A lock gave up waiting for the `count` reads in `reads`.
inline void rgfxPassReads(RgfxReadsPassed &p, const RgfxSurfaceRead *reads, uint32_t count)
{
	for (uint32_t i = 0; i < count; i++) {
		RgfxSurfaceRead *at = nullptr;
		for (RgfxSurfaceRead &r : p.reads) {
			if (r.queue == reads[i].queue)
				at = &r;
		}
		if (at == nullptr) {
			at = &p.reads[p.next];
			p.next = (p.next + 1) % (sizeof(p.reads) / sizeof(p.reads[0]));
			*at = {reads[i].queue, 0};
		}
		if (at->seqno < reads[i].seqno)
			at->seqno = reads[i].seqno;
	}
}

// The buffers the slots of `records` name, not passed, into `reads`, which holds kRgfxReadsMost,
// once a queue at its highest seqno: how many. A slot is read as the host reads one: its queue,
// its seqno, then its queue again, and one whose queue changed meanwhile names nothing.
inline uint32_t rgfxSurfaceReads(const RgfxSurfaceWriters *records, const RgfxReadsPassed &passed,
                                 RgfxSurfaceRead *reads)
{
	uint32_t n = 0;
	for (uint32_t record = 0; record < kRgfxReadRecords; record++) {
		for (const RgfxSurfaceWriter &slot : records[record].writers) {
			const uint64_t queue = __atomic_load_n(&slot.queue_obj_id, __ATOMIC_ACQUIRE);
			if (queue == 0)
				continue;
			const uint64_t seqno = __atomic_load_n(&slot.seqno, __ATOMIC_ACQUIRE);
			if (seqno == 0 || __atomic_load_n(&slot.queue_obj_id, __ATOMIC_ACQUIRE) != queue ||
			    rgfxReadPassed(passed, {queue, seqno}))
				continue;
			uint32_t at = 0;
			while (at < n && reads[at].queue != queue)
				at++;
			if (at == n)
				reads[n++] = {queue, seqno};
			else if (reads[at].seqno < seqno)
				reads[at].seqno = seqno;
		}
	}
	return n;
}

// Leaves in `reads` those of its `count` still pending, where read i's queue lives as `lives[i]`
// says and the device completed it up to `done[i]`: how many. A queue that is gone reads nothing
// more.
inline uint32_t rgfxReadsLeft(RgfxSurfaceRead *reads, uint32_t count, const bool *lives,
                              const uint64_t *done)
{
	uint32_t n = 0;
	for (uint32_t i = 0; i < count; i++) {
		if (lives[i] && done[i] < reads[i].seqno)
			reads[n++] = reads[i];
	}
	return n;
}

// How a lock's wait for reads ended: none pending, passed after kRgfxReadWaitMs, the device
// stopped, or the lock's thread aborted.
enum class RgfxReadsWaited { kDone, kPassed, kStopped, kAborted };

// Waits for the `count` reads in `reads`. `look` leaves those still pending there, answers how
// many, and whether the device still answers through its argument; `late` answers whether the wait
// has lasted kRgfxReadWaitMs; `sleep` sleeps until a completion may have come, or not at all where
// one came since the look, and answers false where the thread was aborted.
template <typename Look, typename Late, typename Sleep>
inline RgfxReadsWaited rgfxWaitForReads(RgfxReadsPassed &passed, RgfxSurfaceRead *reads,
                                        uint32_t count, Look look, Late late, Sleep sleep)
{
	for (;;) {
		bool up = true;
		count = look(reads, count, &up);
		if (count == 0)
			return RgfxReadsWaited::kDone;
		if (!up)
			return RgfxReadsWaited::kStopped;
		if (late()) {
			rgfxPassReads(passed, reads, count);
			return RgfxReadsWaited::kPassed;
		}
		if (!sleep())
			return RgfxReadsWaited::kAborted;
	}
}

#endif // RGFX_SURFACE_READS_HPP_
