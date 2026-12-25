// RgfxOwedTakes: the command buffers whose commitAndWaitUntilSubmitted returned as they went on
// their ring, ahead of the host's take (design.md, "Submitted as it is posted").
//
// Metal's call returns once the buffer is submitted, and a CPU write the process then tells of, a
// didModifyRange or a replaceRegion of a Managed resource, is one the buffer does not see. The
// host keeps a write behind each buffer it has taken with a ticket, which it has not for one still
// on its ring, so such a write waits here for the takes of the buffers whose calls returned before
// it. Any other message the process sends goes as it goes after a plain commit.
//
// A buffer is in the list from its post until its first record. The common case, no write told of
// while one is there, takes the lock twice a buffer and waits for nothing.
//
// Our own code, free of Metal, so the shell tests drive it.
#ifndef RGFX_OWED_TAKES_HPP_
#define RGFX_OWED_TAKES_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

class RgfxOwedTakes {
public:
	RgfxOwedTakes() = default;
	RgfxOwedTakes(const RgfxOwedTakes &) = delete;
	RgfxOwedTakes &operator=(const RgfxOwedTakes &) = delete;

	/// Buffer `cb` (its object id) is on its ring, its call about to return: `wait` returns once the
	/// host has taken it, and is called with no lock held. Nothing where `taken` says, under the
	/// lock, that its first record came already.
	void add(uint64_t cb, std::function<void()> wait, const std::function<bool()> &taken)
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (taken())
			return;
		m_owed.push_back({cb, std::move(wait)});
		m_count.store(m_owed.size(), std::memory_order_release);
	}

	/// The first record of buffer `cb` came, and what its `taken` reads says so already.
	void taken(uint64_t cb)
	{
		// What the wait holds goes outside the lock.
		std::function<void()> gone;
		std::lock_guard<std::mutex> hold(m_lock);
		for (auto it = m_owed.begin(); it != m_owed.end(); ++it) {
			if (it->cb != cb)
				continue;
			gone = std::move(it->wait);
			m_owed.erase(it);
			break;
		}
		m_count.store(m_owed.size(), std::memory_order_release);
	}

	/// Returns once the host has taken every buffer that is in the list now.
	void settle()
	{
		if (m_count.load(std::memory_order_acquire) == 0)
			return;
		std::vector<std::function<void()>> waits;
		{
			std::lock_guard<std::mutex> hold(m_lock);
			waits.reserve(m_owed.size());
			for (const Owed &owed : m_owed)
				waits.push_back(owed.wait);
		}
		for (const auto &wait : waits)
			wait();
	}

	/// How many are in the list.
	size_t count() const { return m_count.load(std::memory_order_acquire); }

private:
	struct Owed {
		uint64_t cb;
		std::function<void()> wait;
	};
	std::mutex m_lock;
	std::vector<Owed> m_owed;
	// m_owed's size, for a look without the lock.
	std::atomic<size_t> m_count{0};
};

#endif // RGFX_OWED_TAKES_HPP_
