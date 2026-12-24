// The native test of RgfxSurfaceReads.hpp: a read-write lock takes the buffers a surface's readers
// and writers name, once a queue, and none of a free, emptied or changing slot; it waits until the
// device completed each or its queue is gone, the device stopped, or its thread was aborted; and
// after its bound it goes on, the reads it waited for holding no later lock and later ones of
// their queue holding one.
#include "RgfxSurfaceReads.hpp"
#include "check.hpp"

#include <cstdio>

namespace {
constexpr uint64_t kQueue = 7, kQueue2 = 9;

// The device as a lock sees it: two queues' completed seqnos, whether each lives, a clock that
// moves 20 ms a sleep, and what happens at the n-th sleep.
struct Device {
	uint64_t completed[2] = {0, 0};
	bool lives[2] = {true, true};
	bool up = true;
	uint32_t sleeps = 0, looks = 0;
	uint32_t completesAt = 0, stopsAt = 0, abortsAt = 0;

	RgfxReadsWaited wait(RgfxReadsPassed &passed, const RgfxSurfaceWriters *records)
	{
		RgfxSurfaceRead reads[kRgfxReadsMost];
		const uint32_t count = rgfxSurfaceReads(records, passed, reads);
		sleeps = looks = 0;
		return rgfxWaitForReads(
		    passed, reads, count,
		    [this](RgfxSurfaceRead *pending, uint32_t n, bool *answers) {
			    looks++;
			    bool live[kRgfxReadsMost] = {};
			    uint64_t done[kRgfxReadsMost] = {};
			    for (uint32_t i = 0; i < n; i++) {
				    const int q = pending[i].queue == kQueue ? 0 : 1;
				    live[i] = lives[q];
				    done[i] = completed[q];
			    }
			    *answers = up;
			    return rgfxReadsLeft(pending, n, live, done);
		    },
		    [this]() { return sleeps * 20 >= kRgfxReadWaitMs; },
		    [this]() {
			    sleeps++;
			    if (sleeps == completesAt)
				    completed[0] = 5;
			    if (sleeps == stopsAt)
				    up = false;
			    return sleeps != abortsAt;
		    });
	}
};
} // namespace

int main()
{
	RgfxSurfaceWriters records[kRgfxReadRecords] = {};
	RgfxSurfaceWriter *writers = records[0].writers, *readers = records[1].writers;
	RgfxReadsPassed passed = {};
	RgfxSurfaceRead reads[kRgfxReadsMost] = {};

	check(rgfxSurfaceReads(records, passed, reads) == 0, "no slot taken, no read");
	{
		Device d;
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 0,
		      "a lock with no read pending sleeps not");
	}

	// The slots: a queue's reads, once each queue.
	readers[1] = {kQueue, 5};
	check(rgfxSurfaceReads(records, passed, reads) == 1 && reads[0].queue == kQueue &&
	          reads[0].seqno == 5,
	      "a reader is a read");
	writers[0] = {kQueue, 4};
	check(rgfxSurfaceReads(records, passed, reads) == 1 && reads[0].seqno == 5,
	      "the queue among the writers too: its higher seqno");
	writers[0] = {kQueue, 6};
	check(rgfxSurfaceReads(records, passed, reads) == 1 && reads[0].seqno == 6,
	      "whichever record holds it");
	writers[0] = {};
	writers[3] = {kQueue2, 2};
	check(rgfxSurfaceReads(records, passed, reads) == 2,
	      "a read named among the writers, no reader slot being left, is one too");
	writers[3] = {kQueue2, 0};
	check(rgfxSurfaceReads(records, passed, reads) == 1, "a slot just taken or emptied names none");
	writers[3] = {};
	for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
		writers[i] = {100 + i, 1};
		readers[i] = {200 + i, 1};
	}
	check(rgfxSurfaceReads(records, passed, reads) == kRgfxReadsMost, "every slot fits");
	for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++)
		writers[i] = readers[i] = {};

	// The wait: until the device completed the read's buffer.
	readers[0] = {kQueue, 5};
	{
		Device d;
		d.completed[0] = 5;
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 0 && d.looks == 1,
		      "a read the device already completed holds no lock");
	}
	{
		Device d;
		d.completed[0] = 4;
		d.completesAt = 3;
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 3,
		      "the lock waits until the device completed the read");
	}
	{
		Device d;
		d.lives[0] = false;
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 0,
		      "a queue that is gone holds no lock, whatever its slot says");
	}
	{
		Device d;
		d.stopsAt = 2;
		check(d.wait(passed, records) == RgfxReadsWaited::kStopped && d.sleeps == 2,
		      "the device's stop ends the wait");
	}
	{
		Device d;
		d.abortsAt = 2;
		check(d.wait(passed, records) == RgfxReadsWaited::kAborted && d.sleeps == 2,
		      "so does the thread's abort");
	}

	// Two queues read it: the lock waits for both, and one done is not waited for again.
	readers[1] = {kQueue2, 3};
	{
		Device d;
		d.completed[1] = 3;
		d.completesAt = 2;
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 2,
		      "one queue's read done, the lock waits for the other's");
	}
	readers[1] = {};

	// The read that waits for the locking thread itself: the lock goes on at its bound.
	{
		Device d;
		check(d.wait(passed, records) == RgfxReadsWaited::kPassed, "a read that never ends");
		check(d.sleeps * 20 >= kRgfxReadWaitMs && (d.sleeps - 1) * 20 < kRgfxReadWaitMs,
		      "holds the lock for the bound");
		check(d.wait(passed, records) == RgfxReadsWaited::kDone && d.sleeps == 0,
		      "and no later lock");
	}
	readers[0] = {kQueue, 6};
	{
		Device d;
		d.abortsAt = 1;
		check(d.wait(passed, records) == RgfxReadsWaited::kAborted,
		      "a later buffer of that queue holds a lock again");
	}

	// The passed reads: a queue's once, at its highest, and the oldest queue's goes first.
	passed = {};
	for (uint64_t q = 1; q <= 8; q++) {
		const RgfxSurfaceRead read = {q, 10};
		rgfxPassReads(passed, &read, 1);
	}
	{
		const RgfxSurfaceRead lower = {1, 4}, higher = {1, 12}, ninth = {9, 1};
		rgfxPassReads(passed, &lower, 1);
		check(rgfxReadPassed(passed, {1, 10}), "a lower seqno takes nothing back");
		rgfxPassReads(passed, &higher, 1);
		check(rgfxReadPassed(passed, {1, 12}) && !rgfxReadPassed(passed, {1, 13}) &&
		          rgfxReadPassed(passed, {8, 10}),
		      "a higher one raises the queue's own, and no other's");
		rgfxPassReads(passed, &ninth, 1);
		check(rgfxReadPassed(passed, {9, 1}) && !rgfxReadPassed(passed, {1, 1}) &&
		          rgfxReadPassed(passed, {2, 10}),
		      "a ninth queue takes the oldest's place");
	}

	std::printf("surface_reads_test: OK (%d checks)\n", checks);
	return 0;
}
