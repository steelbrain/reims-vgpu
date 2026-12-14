/*
 * RgfxSubmittedWaits: the process's counts of the waits for a command buffer's submission that
 * look for its record from the kext's wait (RgfxCmdBuffer's rgfxWaitSubmittedInKext,
 * RgfxReplyReader::KextWait): the waits, the kext's wakes they slept through (every record the
 * host raises the vector for wakes every waiter of the process, so a wait that sleeps wakes once
 * for its own record and once more for each other record that came first), and the waits that
 * found their buffer's record on the ring themselves rather than behind the completion thread's
 * take. One line a process at its first wait, then at most once a minute: a diagnostic, deciding
 * nothing.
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

#endif // RGFX_SUBMITTED_WAITS_HPP_
