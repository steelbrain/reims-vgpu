/*
 * rgfx_long_wait_writer: the bundle's RgfxRingWriter over room events whose waits last until a
 * record (or 10 s) where the writer asks for its 20 ms backstop, for a test of what ends a post's
 * wait: on a host that keeps the test's threads off a CPU for longer than the backstop, that ends
 * the wait before the test looks.
 *
 * src/RgfxRingWriter.cpp is compiled here once more, in a namespace of its own beside the bundle's
 * object, and finds there a RgfxRingRoomEvents of the test's, so the source has nothing for it.
 */
#ifndef RGFX_LONG_WAIT_WRITER_HPP_
#define RGFX_LONG_WAIT_WRITER_HPP_

// All that the writer's source includes, outside the namespace: each is guarded, so its own
// includes bring nothing into it.
#include <dispatch/dispatch.h>
#include <time.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"
#include "RgfxRingRoomEvents.hpp"
#include "RgfxRingWriter.hpp"
#include "reims_graphics_wire.h"

namespace longwait {

/// The bundle's room events, but a wait lasts kMost, and the time asked for is kept.
class RgfxRingRoomEvents : public ::RgfxRingRoomEvents {
public:
	static constexpr std::chrono::microseconds kMost = std::chrono::seconds(10);

	bool waitPast(uint64_t seen, std::chrono::microseconds most)
	{
		m_askedUs = most.count();
		return ::RgfxRingRoomEvents::waitPast(seen, kMost);
	}

	/// The time the last wait asked for; 0 before the first.
	std::chrono::microseconds asked() const { return std::chrono::microseconds(m_askedUs.load()); }

private:
	std::atomic<int64_t> m_askedUs{0};
};

#undef RGFX_RING_WRITER_HPP_
#include "../src/RgfxRingWriter.cpp"

} // namespace longwait

#endif // RGFX_LONG_WAIT_WRITER_HPP_
