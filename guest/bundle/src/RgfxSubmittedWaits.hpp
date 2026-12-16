/*
 * RgfxSubmittedWaits: the process's counts of the waits for a command buffer's submission that
 * look for its record from the kext's wait (RgfxCmdBuffer's rgfxWaitSubmittedInKext,
 * RgfxReplyReader::KextWait): the waits, the kext's wakes they slept through (every record the
 * host raises the vector for wakes every waiter of the process, so a wait that sleeps wakes once
 * for its own record and once more for each other record that came first), and the waits that
 * found their buffer's record on the ring themselves rather than behind the completion thread's
 * take. One line a process at its first wait, then at most once a minute: a diagnostic, deciding
 * nothing. And the wait's loop itself (rgfxWaitSubmitted), over its parts.
 *
 * Header-only, free of the system's headers: shell_tests.mm builds it as the bundle does.
 *
 * Our own code.
 */

#ifndef RGFX_SUBMITTED_WAITS_HPP_
#define RGFX_SUBMITTED_WAITS_HPP_

#include <atomic>
#include <cstdint>

/// The counts since the process's first wait.
struct RgfxSubmittedWaitCounts {
	uint64_t waits = 0;
	uint64_t wakes = 0;
	uint64_t found = 0;
};

class RgfxSubmittedWaits {
public:
	/// The least time between two lines.
	static constexpr uint64_t kLogNs = 60ull * 1000 * 1000 * 1000;

	/// Counts one wait that woke `wakes` times in the kext and found its record itself where
	/// `found`, at `nowNs` (any monotonic clock). True, with the counts so far in `*out`, where a
	/// line is due: at the first wait, then once kLogNs passed since the last line; one caller
	/// gets each line.
	bool note(uint64_t wakes, bool found, uint64_t nowNs, RgfxSubmittedWaitCounts *out)
	{
		const uint64_t waits = m_waits.fetch_add(1, std::memory_order_relaxed) + 1;
		const uint64_t woke = m_wakes.fetch_add(wakes, std::memory_order_relaxed) + wakes;
		const uint64_t one = found ? 1 : 0;
		const uint64_t self = m_found.fetch_add(one, std::memory_order_relaxed) + one;
		// 0 until the first line: its time, never 0, is the CAS's, so one caller gets each line.
		const uint64_t at = nowNs != 0 ? nowNs : 1;
		uint64_t last = m_lastLogNs.load(std::memory_order_relaxed);
		if (last != 0 && at < last + kLogNs)
			return false;
		if (!m_lastLogNs.compare_exchange_strong(last, at, std::memory_order_relaxed))
			return false;
		out->waits = waits;
		out->wakes = woke;
		out->found = self;
		return true;
	}

private:
	std::atomic<uint64_t> m_waits{0};
	std::atomic<uint64_t> m_wakes{0};
	std::atomic<uint64_t> m_found{0};
	std::atomic<uint64_t> m_lastLogNs{0};
};

/// Where a look found the buffer's CB_SUBMITTED (RgfxReplyReader::SubmittedLook's answers): on the
/// ring and not yet taken, taken already, or still to come.
enum class RgfxSubmittedSeen { kOnRing, kTaken, kToCome };

/// What the kext's wait answered (RgfxCompletionThread::WaitResult's answers): woken with a new
/// count, interrupted with the count unmoved, or the process's completions closed.
enum class RgfxSubmittedWoke { kWoke, kRetry, kStop };

/// How a submitted wait's loop ended: whether it found the record on the ring itself (its caller
/// then makes the buffer submitted), and how many times it slept in the kext.
struct RgfxSubmittedWaitEnd {
	bool found = false;
	uint64_t wakes = 0;
};

/// The loop of a wait for a buffer's submission that sleeps in the kext beside the completion
/// thread (RgfxCmdBuffer's rgfxWaitSubmittedInKext, RgfxReplyReader::KextWait), over its parts, so
/// a test drives it with its own: `asleepAt`, the count the thread sleeps at (`awake` while it
/// does not); `done()`, whether the wait is over with no look (the buffer submitted already, or
/// its reader no longer driven); `look()`, where the record stands; and `wait(last, &now)`, the
/// kext's wait. It ends at the record found or taken, where `done()`, where the kext's wait
/// stops, and wherever sleeping could miss the record; the caller's wait goes on from there.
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
RgfxSubmittedWaitEnd rgfxWaitSubmitted(const std::atomic<uint64_t> &asleepAt, uint64_t awake,
                                       Done done, Look look, Wait wait)
{
	RgfxSubmittedWaitEnd end;
	uint64_t seen = asleepAt.load(std::memory_order_acquire);
	while (!done()) {
		// Where the thread sleeps, before the look (above).
		const uint64_t at = asleepAt.load(std::memory_order_acquire);
		const RgfxSubmittedSeen where = look();
		if (where == RgfxSubmittedSeen::kOnRing) {
			end.found = true;
			break;
		}
		if (where == RgfxSubmittedSeen::kTaken)
			break;
		// Beside the thread asleep at `seen` alone: awake, or asleep at a count this one has not
		// seen, it may take the record with no vector raised for it.
		if (seen == awake || at != seen)
			break;
		uint64_t now = seen;
		const RgfxSubmittedWoke woke = wait(seen, &now);
		end.wakes++;
		if (woke == RgfxSubmittedWoke::kStop)
			break;
		if (woke == RgfxSubmittedWoke::kWoke)
			seen = now;
	}
	return end;
}

#endif // RGFX_SUBMITTED_WAITS_HPP_
