// The native test of RgfxSurfaceLocks.hpp: a lock of a surface waits for its pending writes, from
// any task and in either mode, and for nothing a buffer only reads; a queue's writes retire in its
// order, by the bundle's retire call, or for a surface drawn in place by the device's completion;
// they go with their queue or the block they were named through, a surface's other blocks'
// staying pending; and a surface's pending queues are found.
#include "RgfxSurfaceLocks.hpp"
#include "check.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
constexpr uint64_t kSurface = 0x1000, kOther = 0x2000;
// Region offsets of a surface's blocks: one cached in place, and a copy of it.
constexpr uint64_t kBlock = 0x40000, kCopyBlock = 0x80000;
constexpr uint64_t kQueue = 7, kQueue2 = 9;
constexpr bool kInPlace = true, kCopy = false;
constexpr uint32_t kId = 42;
} // namespace

int main()
{
	RgfxLockUse uses[4] = {};
	RgfxLockQueue queues[2] = {};
	RgfxLockTable t = {uses, 0, 4, queues, 0, 2};

	check(!rgfxLockWaits(t, kSurface), "nothing pending, nothing waits");

	// WindowServer's buffer 1 writes a surface it draws in place.
	check(rgfxLockNote(t, kSurface, kQueue, 1, kId, kInPlace, kBlock), "a write is noted");
	check(rgfxLockWaits(t, kSurface), "a lock waits for it");
	check(!rgfxLockWaits(t, kOther), "another surface's lock does not wait");

	// Buffer 2 of the same queue writes it again.
	check(rgfxLockNote(t, kSurface, kQueue, 2, kId, kInPlace, kBlock), "a second write is noted");
	check(t.useCount == 1, "one use per surface and queue");

	// The device completes buffer 1: buffer 2's write holds the lock still.
	check(!rgfxLockCompleted(t, kQueue, 1), "the use stays while a write of it is pending");
	check(rgfxLockWaits(t, kSurface), "the lock still waits");
	check(!rgfxLockCompleted(t, kQueue, 1), "the same mark again changes nothing");

	// The device completes buffer 2, before the bundle's retire call: the pages hold its pixels.
	check(rgfxLockCompleted(t, kQueue, 2), "the device's completion retires a write in place");
	check(t.useCount == 0, "a retired use goes");
	check(!rgfxLockWaits(t, kSurface), "nothing waits once the device is past it");
	check(!rgfxLockRetire(t, kQueue, 2), "the bundle's later retire finds nothing");

	// A surface the bundle copies: the device's completion is not enough, the write-back is.
	check(rgfxLockNote(t, kOther, kQueue, 3, kId, kCopy, kBlock), "a copied surface's write is noted");
	check(!rgfxLockCompleted(t, kQueue, 3), "the device's completion leaves a copy's write");
	check(rgfxLockWaits(t, kOther), "a lock of the copy waits for its write-back");
	check(rgfxLockRetire(t, kQueue, 3), "the bundle's retire retires it");
	check(!rgfxLockWaits(t, kOther), "and the lock goes on");

	// A completion the commit's note comes after: the write is not kept.
	check(rgfxLockCompleted(t, kQueue, 5) == false, "a completion ahead of its note");
	check(rgfxLockNote(t, kSurface, kQueue, 4, kId, kInPlace, kBlock) && t.useCount == 0,
	      "a buffer the device already completed leaves no write in place");
	check(rgfxLockNote(t, kOther, kQueue, 4, kId, kCopy, kBlock) && t.useCount == 1,
	      "but a copy's write is kept until its retire");
	check(rgfxLockRetire(t, kQueue, 4) && t.useCount == 0, "which retires it");
	check(rgfxLockNote(t, kOther, kQueue, 4, kId, kCopy, kBlock) && t.useCount == 0,
	      "a write the bundle already retired leaves nothing");

	// Two queues: each retires in its own order.
	check(rgfxLockNote(t, kSurface, kQueue, 6, kId, kInPlace, kBlock), "WindowServer writes");
	check(rgfxLockNote(t, kSurface, kQueue2, 1, kId, kInPlace, kBlock), "an app writes too");
	check(t.useCount == 2, "one use per queue");
	{
		uint64_t qs[2] = {};
		uint32_t id = 0;
		check(rgfxLockPendingQueues(t, kSurface, true, qs, 2, &id) == 2 && id == kId &&
		          ((qs[0] == kQueue && qs[1] == kQueue2) || (qs[0] == kQueue2 && qs[1] == kQueue)),
		      "the surface's pending queues, once each");
		check(rgfxLockPendingQueues(t, kSurface, true, qs, 1, &id) == 1,
		      "no more queues than the room given");
		check(rgfxLockNote(t, kOther, kQueue, 6, kId, kCopy, kBlock), "a copy's write on the same queue");
		check(rgfxLockPendingQueues(t, kOther, true, qs, 2, &id) == 0 && id == kId,
		      "a copy's queue is not one the device's completion retires");
		check(rgfxLockPendingQueues(t, kOther, false, qs, 2, &id) == 1 && qs[0] == kQueue,
		      "but it is pending");
		check(rgfxLockForgetBlock(t, kOther, kBlock), "and goes with its block");
	}
	check(rgfxLockRetire(t, kQueue, 6), "WindowServer's write retires");
	check(rgfxLockWaits(t, kSurface), "the app's write holds the lock still");

	// The app's queue goes with its write pending: it never holds a lock again.
	check(rgfxLockForgetQueue(t, kQueue2), "the gone queue's use goes");
	check(!rgfxLockWaits(t, kSurface), "nothing waits for a gone queue");
	check(t.queueCount == 1, "the gone queue's marks go");
	check(!rgfxLockRetire(t, kQueue2, 1) && !rgfxLockCompleted(t, kQueue2, 1),
	      "a gone queue's marks are not made again by a late retire");

	// A surface's only block goes, and takes its uses with it.
	check(rgfxLockNote(t, kOther, kQueue, 7, kId, kCopy, kBlock), "a write of the other surface");
	check(rgfxLockForgetBlock(t, kOther, kBlock), "the block's use goes");
	check(!rgfxLockWaits(t, kOther), "nothing waits for a gone block's writes");

	// A full table keeps what it can and says so.
	check(rgfxLockNote(t, 0x10, kQueue, 8, kId, kCopy, kBlock) &&
	          rgfxLockNote(t, 0x20, kQueue, 8, kId, kCopy, kBlock) &&
	          rgfxLockNote(t, 0x30, kQueue, 8, kId, kCopy, kBlock) &&
	          rgfxLockNote(t, 0x40, kQueue, 8, kId, kCopy, kBlock),
	      "four uses fill the table");
	check(!rgfxLockNote(t, 0x50, kQueue, 8, kId, kCopy, kBlock), "a fifth has no room");
	check(rgfxLockNote(t, 0x40, kQueue, 9, kId, kCopy, kBlock),
	      "a kept use still takes later buffers");
	check(rgfxLockQueue(t, 0x99, true) != nullptr && rgfxLockQueue(t, 0x98, true) == nullptr,
	      "the queues fill too");
	check(!rgfxLockNote(t, 0x10, 0x98, 1, kId, kCopy, kBlock),
	      "a write of a queue with no marks is not kept");
	check(rgfxLockRetire(t, kQueue, 8) && t.useCount == 1, "buffer 8's retire leaves buffer 9's");
	check(rgfxLockWaits(t, 0x40) && !rgfxLockWaits(t, 0x10), "only the later write holds a lock");
	check(rgfxLockRetire(t, kQueue, 9) && t.useCount == 0, "the queue's retire empties the table");

	// One surface's blocks share its key: WindowServer's cached block in place, and an app's copy.
	// Each block's let-go takes the writes named through it alone.
	check(rgfxLockNote(t, kSurface, kQueue, 10, kId, kInPlace, kBlock),
	      "a write through the cached block in place");
	check(rgfxLockNote(t, kSurface, kQueue, 10, kId, kCopy, kCopyBlock),
	      "and one through the copy, in the same buffer");
	check(t.useCount == 2, "a use per block of the surface");
	check(rgfxLockForgetBlock(t, kSurface, kCopyBlock), "the copy's let-go takes its write");
	check(!rgfxLockForgetBlock(t, kSurface, kCopyBlock), "and nothing more");
	check(rgfxLockWaits(t, kSurface), "a lock still waits for the write through the cached block");
	{
		uint64_t qs[1] = {};
		uint32_t id = 0;
		check(rgfxLockPendingQueues(t, kSurface, true, qs, 1, &id) == 1 && qs[0] == kQueue,
		      "which the device's completion retires");
	}
	check(rgfxLockCompleted(t, kQueue, 10) && !rgfxLockWaits(t, kSurface), "and does");
	check(rgfxLockNote(t, kSurface, kQueue, 11, kId, kInPlace, kBlock) &&
	          rgfxLockNote(t, kSurface, kQueue, 11, kId, kCopy, kCopyBlock),
	      "both blocks written again");
	check(rgfxLockForgetBlock(t, kSurface, kBlock), "the cached block's let-go takes its write");
	check(rgfxLockWaits(t, kSurface), "the copy's write holds the lock still");
	check(!rgfxLockCompleted(t, kQueue, 11), "the device's completion leaves the copy's write");
	check(rgfxLockRetire(t, kQueue, 11) && t.useCount == 0, "its write-back's retire retires it");

	// Op 6 answers in the byte its second argument names, and no other op writes there.
	uint8_t bytes[3] = {0x11, 0, 0x22};
	const uint64_t at = reinterpret_cast<uintptr_t>(&bytes[1]);
	const uint32_t others[] = {0, 2, 3, 4, 5, 7};
	for (uint32_t op : others)
		rgfxControlAnswer(op, at);
	check(bytes[1] == 0, "no other op writes the byte");
	rgfxControlAnswer(kRgfxControlUnpurge, at);
	check(bytes[1] == 0xff, "op 6 sets the byte to 0xff");
	check(bytes[0] == 0x11 && bytes[2] == 0x22, "op 6 writes that byte alone");
	rgfxControlAnswer(kRgfxControlUnpurge, 0);
	check(true, "op 6 with no byte writes nothing");

	// Op 3 releases the reference IOSurface took for the call it ends, and no other op releases
	// one: the cache's count, as the guest's IOSurface moves it, is back to the kext's own after
	// each lock and each purgeable change, and goes to 0 at the kext's release.
	int count = 1;
	auto call = [&count](std::initializer_list<uint32_t> ops, int retained) {
		count += retained;
		for (uint32_t op : ops) {
			if (rgfxControlReleases(op))
				count--;
		}
	};
	call({0, 2, 3}, 1);
	check(count == 1, "a CPU lock of a current cache: ops 0, 2 and 3 on one reference");
	call({2, 3}, 1);
	check(count == 1, "a read-write lock of a cache not current: ops 2 and 3");
	call({7, 3}, 1);
	check(count == 1, "volatile or empty: op 7, then op 3");
	call({6, 3, 3}, 2);
	check(count == 1, "nonvolatile again, op 6's byte set: op 6, then op 3 twice, two references");
	call({6, 3, 6, 3, 5}, 2);
	check(count == 1, "nonvolatile again, op 6's byte left 0: ops 6 and 3 twice, then op 5");
	call({5, 4}, 0);
	check(count == 1, "ops 4 and 5 release nothing");
	count--;
	check(count == 0, "the kext's own release frees the cache");
	check(!rgfxControlReleases(0) && !rgfxControlReleases(2) && !rgfxControlReleases(4) &&
	          !rgfxControlReleases(5) && !rgfxControlReleases(6) && !rgfxControlReleases(7) &&
	          rgfxControlReleases(kRgfxControlDone),
	      "op 3 alone releases");

	// A lock behind a pending create: WindowServer locks a surface the app's buffer 5 writes, the
	// buffer waiting on the host for a pipeline's compile, which takes a minute. The lock waits
	// with no deadline until the device completes the buffer, then for the bundle's retire, that
	// part bounded.
	{
		RgfxLockUse behindUses[2] = {};
		RgfxLockQueue behindQueues[2] = {};
		RgfxLockTable b = {behindUses, 0, 2, behindQueues, 0, 2};
		constexpr uint64_t kMs = 1000000, kBound = 2000 * kMs;
		uint64_t deviceDoneAt = 0;
		check(rgfxLockNote(b, kSurface, kQueue, 5, kId, kCopy, kBlock) &&
		          rgfxLockNote(b, kSurface, kQueue2, 3, kId, kInPlace, kBlock),
		      "the app's buffers write the surface, a copy and in place");
		check(!rgfxLockDeviceDone(b, kSurface), "the device has completed neither buffer");
		bool gaveUp = false;
		for (uint64_t now = kMs; now <= 60000 * kMs && !gaveUp; now += 20 * kMs)
			gaveUp = rgfxLockGivesUp(b, kSurface, now, kBound, &deviceDoneAt);
		check(!gaveUp && deviceDoneAt == 0,
		      "a minute of the compile, past the old 2 s: the lock waits on, its bound not begun");
		check(!rgfxLockCompleted(b, kQueue, 4) && !rgfxLockDeviceDone(b, kSurface),
		      "the device completes the copy's queue's buffer 4: buffer 5 is pending still");
		check(rgfxLockCompleted(b, kQueue2, 3) && !rgfxLockDeviceDone(b, kSurface),
		      "the in-place buffer completes and retires: the copy's buffer holds the lock still");
		check(!rgfxLockGivesUp(b, kSurface, 61000 * kMs, kBound, &deviceDoneAt) &&
		          deviceDoneAt == 0,
		      "so the lock waits on");
		check(!rgfxLockCompleted(b, kQueue, 5) && rgfxLockWaits(b, kSurface) &&
		          rgfxLockDeviceDone(b, kSurface),
		      "the compile ends and the device completes buffer 5: the copy's retire is left");
		check(!rgfxLockGivesUp(b, kSurface, 62000 * kMs, kBound, &deviceDoneAt) &&
		          deviceDoneAt == 62000 * kMs,
		      "the bound starts at the device's completion");
		check(!rgfxLockGivesUp(b, kSurface, 62000 * kMs + kBound - 1, kBound, &deviceDoneAt),
		      "and the lock waits for the bundle's retire within it");
		check(rgfxLockRetire(b, kQueue, 5) && !rgfxLockWaits(b, kSurface),
		      "the bundle retires buffer 5 after its write-back: the lock goes on, the pages "
		      "holding the GPU's writes");
		// The retire that never comes: the process locks the surface on the thread that would
		// retire its own later buffer.
		deviceDoneAt = 0;
		check(rgfxLockNote(b, kSurface, kQueue, 6, kId, kCopy, kBlock) &&
		          !rgfxLockGivesUp(b, kSurface, 70000 * kMs, kBound, &deviceDoneAt),
		      "a later buffer's write: the lock waits for the device");
		check(!rgfxLockCompleted(b, kQueue, 6) &&
		          !rgfxLockGivesUp(b, kSurface, 71000 * kMs, kBound, &deviceDoneAt) &&
		          rgfxLockGivesUp(b, kSurface, 71000 * kMs + kBound, kBound, &deviceDoneAt),
		      "completed, never retired: the lock goes on once the bound is past");
		check(rgfxLockDeviceDone(b, kOther), "a surface with nothing pending waits for nothing");
	}

	// A process is killed while a thread of it names its buffer's writes: the note comes behind
	// the forget of its queue. The lock's look finds no such queue, and the lock goes on.
	for (const bool inPlace : {kInPlace, kCopy}) {
		RgfxLockUse lateUses[2] = {};
		RgfxLockQueue lateQueues[2] = {};
		RgfxLockTable l = {lateUses, 0, 2, lateQueues, 0, 2};
		rgfxLockForgetQueue(l, kQueue);
		check(rgfxLockNote(l, kSurface, kQueue, 8, kId, inPlace, kBlock) &&
		          rgfxLockNote(l, kSurface, kQueue2, 2, kId, kInPlace, kBlock),
		      "a write noted behind its queue's end, and one of a queue that lives");
		check(!rgfxLockLook(l, kQueue2, true, 1) && rgfxLockWaits(l, kSurface),
		      "a look at the living queue waits for its buffer");
		check(rgfxLockLook(l, kQueue, false, 0) && rgfxLockWaits(l, kSurface),
		      "the one that is gone holds the lock no more, the other still does");
		check(rgfxLockLook(l, kQueue2, true, 2) && !rgfxLockWaits(l, kSurface),
		      "its buffer done, the lock goes on");
		check(rgfxLockNote(l, kSurface, kQueue, 1, kId, kInPlace, kBlock) &&
		          rgfxLockWaits(l, kSurface),
		      "a later process's queue of the same id holds a lock from its first buffer");
	}

	std::printf("surface_locks_test: OK (%d checks)\n", checks);
	return 0;
}
