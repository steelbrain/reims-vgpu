/*
 * RgfxSubmittedWaits: the loop of a wait for a command buffer's submission that looks for its
 * record from the kext's wait (RgfxCmdBuffer's rgfxWaitSubmittedInKext, RgfxReplyReader::KextWait),
 * over its parts.
 *
 * Header-only, free of the system's headers: shell_tests.mm builds it as the bundle does.
 *
 * Our own code.
 */

#ifndef RGFX_SUBMITTED_WAITS_HPP_
#define RGFX_SUBMITTED_WAITS_HPP_

#include <atomic>
#include <cstdint>

/// Where a look found the buffer's CB_SUBMITTED (RgfxReplyReader::SubmittedLook's answers): on the
/// ring and not yet taken, taken already, or still to come.
enum class RgfxSubmittedSeen { kOnRing, kTaken, kToCome };

/// What the kext's wait answered (RgfxCompletionThread::WaitResult's answers): woken with a new
/// count, interrupted with the count unmoved, or the process's completions closed.
enum class RgfxSubmittedWoke { kWoke, kRetry, kStop };

/// The loop of a wait for a buffer's submission that sleeps in the kext beside the completion
/// thread (RgfxCmdBuffer's rgfxWaitSubmittedInKext, RgfxReplyReader::KextWait), over its parts, so
/// a test drives it with its own: `asleepAt`, the count the thread sleeps at (`awake` while it
/// does not); `done()`, whether the wait is over with no look (the buffer submitted already, or
/// its reader no longer driven); `look()`, where the record stands; and `wait(last, &now)`, the
/// kext's wait. It ends at the record found or taken, where `done()`, where the kext's wait
/// stops, and wherever sleeping could miss the record; the caller's wait goes on from there. True
/// where it found the record on the ring itself: its caller then makes the buffer submitted.
///
/// It sleeps only where the thread was asleep at the count the wait knows when the record was
/// still to come, so the count it reads must be read before the look. The thread stores that
/// count after its pass, every ring armed and drained: a record published before the store was
/// taken in the pass, so the look after it finds it taken, and one published after it raises the
/// vector, which moves the count and returns the kext's wait. Read after the look instead, the
/// count can be one the thread stored after a pass that took the record since the look: after a
/// wake the wait and the thread hold the same new count, the look finds the record still to
/// come, the host publishes it while the thread's pass runs with the ring not yet armed (no
/// vector, the count unmoved), the thread takes it, arms and sleeps at that count, and the wait
/// would then read that count, sleep with its buffer submitted, and wake only at another record's
/// vector, or never. A signal that breaks the thread's wait alone (kRetry) leaves the thread
/// asleep at the same count with no pass, so the count read before the look still holds.
template <typename Done, typename Look, typename Wait>
bool rgfxWaitSubmitted(const std::atomic<uint64_t> &asleepAt, uint64_t awake, Done done, Look look,
                       Wait wait)
{
	uint64_t seen = asleepAt.load(std::memory_order_acquire);
	while (!done()) {
		// Where the thread sleeps, before the look (above).
		const uint64_t at = asleepAt.load(std::memory_order_acquire);
		const RgfxSubmittedSeen where = look();
		if (where == RgfxSubmittedSeen::kOnRing)
			return true;
		if (where == RgfxSubmittedSeen::kTaken)
			break;
		// Beside the thread asleep at `seen` alone: awake, or asleep at a count this one has not
		// seen, it may take the record with no vector raised for it.
		if (seen == awake || at != seen)
			break;
		uint64_t now = seen;
		const RgfxSubmittedWoke woke = wait(seen, &now);
		if (woke == RgfxSubmittedWoke::kStop)
			break;
		if (woke == RgfxSubmittedWoke::kWoke)
			seen = now;
	}
	return false;
}

#endif // RGFX_SUBMITTED_WAITS_HPP_
