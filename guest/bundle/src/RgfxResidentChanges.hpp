/*
 * RgfxResidentChanges: the Managed buffers of a residency set whose bytes a command buffer that
 * uses the set has yet to name.
 *
 * On a GPU with memory of its own a Managed buffer has two copies, and the host brings the CPU's
 * bytes to the GPU's at the commit of a command buffer whose encoders name the buffer: that takes
 * the ranges didModifyRange: named since. A shader reaches a residency set's buffer by its address,
 * so no encoder names it, and the GPU would read the bytes of the last command buffer that did. So
 * a command buffer names, at its commit, the buffers of the sets it uses and its queue holds that
 * have a change it is the first to read (RgfxCmdBuffer's rgfxNameResidentChanges): each once as it
 * joins a set, and again after each didModifyRange: of it. The set keeps the list of those, so a
 * commit with nothing changed looks at an empty list, however many allocations the set holds.
 *
 * A buffer stays listed until a command buffer that named it has run: one of another queue, which
 * may run before that one, names it too. One of the same queue, posted after it, runs after it, and
 * does not.
 *
 * It holds a buffer only while the set does, so it makes no cycle with the buffer, which holds the
 * changes of the sets it is in (RgfxBuffer's rgfxJoin:).
 *
 * Our own ObjC++.
 */

#pragma once

#import <Foundation/Foundation.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

class RgfxResidentChanges {
public:
	/// `buffer`, which the set holds, joined it or has bytes changed since.
	void changed(id _Nonnull buffer)
	{
		std::lock_guard<std::mutex> hold(m_lock);
		Change &change = m_changes[(__bridge const void *)buffer];
		if (change.buffer != nil && !change.named)
			return; // no command buffer has named it since it was listed
		change = Change{buffer, ++m_last, 0, false};
		m_any.store(true, std::memory_order_release);
	}

	/// `buffer` left the set, which holds it past this call.
	void left(id _Nonnull buffer)
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_changes.erase((__bridge const void *)buffer);
		m_any.store(!m_changes.empty(), std::memory_order_release);
	}

	/// The buffers a command buffer of `queue` (its id, not 0) names at its commit, added to `out`.
	/// Answers the mark it gives posted and ran, 0 where it names none.
	uint64_t take(uint64_t queue, std::vector<id> &out)
	{
		if (!m_any.load(std::memory_order_acquire))
			return 0;
		std::lock_guard<std::mutex> hold(m_lock);
		uint64_t mark = 0;
		for (auto &entry : m_changes) {
			Change &change = entry.second;
			if (change.postedOn == queue)
				continue;
			change.named = true;
			out.push_back(change.buffer);
			mark = m_last;
		}
		return mark;
	}

	/// The command buffer of `queue` that `mark` was given to is on its queue's ring.
	void posted(uint64_t mark, uint64_t queue)
	{
		std::lock_guard<std::mutex> hold(m_lock);
		for (auto &entry : m_changes) {
			if (entry.second.at <= mark)
				entry.second.postedOn = queue;
		}
	}

	/// The command buffer `mark` was given to failed: the host may have taken nothing of what it
	/// named, so the next of any queue names it again.
	void failed(uint64_t mark) { posted(mark, 0); }

	/// The command buffer `mark` was given to has run. What it did not name was named by one before
	/// it on its queue.
	void ran(uint64_t mark)
	{
		std::vector<id> gone; // let go after the lock
		std::lock_guard<std::mutex> hold(m_lock);
		for (auto it = m_changes.begin(); it != m_changes.end();) {
			if (it->second.at > mark) {
				++it;
				continue;
			}
			gone.push_back(it->second.buffer);
			it = m_changes.erase(it);
		}
		m_any.store(!m_changes.empty(), std::memory_order_release);
	}

private:
	struct Change {
		id _Nullable buffer = nil;
		// Its place in the order the set's changes came.
		uint64_t at = 0;
		// The queue whose command buffer, on its ring, named it last; 0 for none.
		uint64_t postedOn = 0;
		// Whether a command buffer named it.
		bool named = false;
	};
	std::mutex m_lock;
	std::unordered_map<const void *, Change> m_changes;
	uint64_t m_last = 0;
	// Whether there is a change, which a commit reads with no lock.
	std::atomic<bool> m_any{false};
};
