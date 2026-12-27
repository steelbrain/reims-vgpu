/*
 * RgfxPieces: a command queue's command buffers in pieces (RgfxPieces.hpp).
 */

#include "RgfxPieces.hpp"

#include <mach/mach.h>
#include <pthread.h>
#include <time.h>

#include <algorithm>
#include <cstring>
#include <utility>

bool rgfxPieceTakes(const uint8_t *ops, size_t n)
{
	while (n != 0) {
		RgfxOpHeader op = {};
		if (n < sizeof(op))
			return false;
		std::memcpy(&op, ops, sizeof(op));
		if (op.len < sizeof(op) || op.len % 8 != 0 || op.len > n)
			return false;
		switch (op.tag >> 12) { // its group: ops.rs, `op_group`
		case RGFX_OP_GROUP_FRAMING:
			if (op.tag != RGFX_OP_ENCODER_BEGIN_RENDER && op.tag != RGFX_OP_ENCODER_END)
				return false;
			break;
		case RGFX_OP_GROUP_RENDER:
			if (op.tag == RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER ||
			    op.tag == RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT)
				return false;
			break;
		default:
			return false;
		}
		ops += op.len;
		n -= op.len;
	}
	return true;
}

RgfxPieces::RgfxPieces(RgfxRingWriter &ring, std::shared_ptr<RgfxMessageBlocks> blocks,
                       std::function<bool()> live, std::function<bool()> ready)
    : m_ring(ring), m_blocks(std::move(blocks)), m_live(std::move(live)), m_ready(std::move(ready))
{
}

RgfxPieces::~RgfxPieces()
{
	for (const RgfxMessageBlock &block : m_left)
		m_blocks->giveBack(block);
}

bool RgfxPieces::postAbandoned(RgfxObjId cb)
{
	if (!m_live())
		return true; // the device lets go of every buffer as it stops
	RgfxCommandBufferPiece piece = {};
	piece.cb_obj_id = cb;
	piece.flags = RGFX_PIECE_ABANDONED;
	return m_ring.tryPost(RGFX_CMD_COMMAND_BUFFER_PIECE, &piece, sizeof(piece), nullptr);
}

bool RgfxPieces::begin()
{
	std::lock_guard<std::mutex> hold(m_lock);
	while (!m_owed.empty() && postAbandoned(m_owed.back()))
		m_owed.pop_back();
	if (m_open || !m_owed.empty())
		return false;
	m_open = true;
	return true;
}

bool RgfxPieces::send(RgfxObjId cb, uint64_t before, const uint8_t *ops, size_t n, uint64_t hint,
                      std::vector<RgfxMessageBlock> &held, uint64_t *filled)
{
	if (!m_live() || !m_ready())
		return false;
	if (held.empty() || held.back().size - *filled < n) {
		// Written once and never read here, as a message copied whole at the commit is
		// (RgfxEncoder::finish).
		const uint64_t size =
		    std::max<uint64_t>(n, std::min<uint64_t>(hint > before ? hint - before : 0, kBufferOps));
		RgfxMessageBlock block = {};
		if (!m_blocks->take(size, false, &block) && !m_blocks->take(size, true, &block))
			return false;
		held.push_back(block);
		*filled = 0;
	}
	const RgfxMessageBlock &block = held.back();
	rgfxCopyToBlock(block, *filled, ops, n);
	RgfxCommandBufferPiece piece = {};
	piece.cb_obj_id = cb;
	piece.region_offset = block.offset + *filled;
	piece.before = before;
	piece.op_bytes = static_cast<uint32_t>(n);
	// The ring writer orders the block's stores before the message's publish (storeFence).
	if (!m_ring.tryPost(RGFX_CMD_COMMAND_BUFFER_PIECE, &piece, sizeof(piece), nullptr))
		return false;
	*filled += n;
	return true;
}

void RgfxPieces::ended()
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_open = false;
}

void RgfxPieces::abandon(RgfxObjId cb)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_open = false;
	if (!postAbandoned(cb))
		m_owed.push_back(cb);
}

void RgfxPieces::leave(std::vector<RgfxMessageBlock> &&blocks)
{
	if (blocks.empty())
		return;
	std::lock_guard<std::mutex> hold(m_lock);
	m_left.insert(m_left.end(), blocks.begin(), blocks.end());
	blocks.clear();
	m_anyLeft.store(true, std::memory_order_release);
}

void RgfxPieces::takeLeft(std::vector<RgfxMessageBlock> &blocks)
{
	if (!m_anyLeft.load(std::memory_order_acquire))
		return;
	std::lock_guard<std::mutex> hold(m_lock);
	blocks.insert(blocks.end(), m_left.begin(), m_left.end());
	m_left.clear();
	m_anyLeft.store(false, std::memory_order_relaxed);
}

uint64_t RgfxQueueWaits::wall()
{
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

RgfxQueueWaits::Now RgfxQueueWaits::now()
{
	Now at;
	pthread_threadid_np(nullptr, &at.thread);
	at.wall = wall();
	at.ran = ran(at.wall);
	return at;
}

uint64_t RgfxQueueWaits::ran(uint64_t at)
{
	thread_basic_info_data_t info = {};
	mach_msg_type_number_t count = THREAD_BASIC_INFO_COUNT;
	if (thread_info(pthread_mach_thread_np(pthread_self()), THREAD_BASIC_INFO,
	                reinterpret_cast<thread_info_t>(&info), &count) != KERN_SUCCESS)
		return at; // as if it never slept: no pieces
	const auto ns = [](const time_value_t &t) {
		return static_cast<uint64_t>(t.seconds) * 1000000000 +
		       static_cast<uint64_t>(t.microseconds) * 1000;
	};
	return ns(info.user_time) + ns(info.system_time);
}

void RgfxQueueWaits::committed(const Now &at)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_left = at;
	m_completedThen = m_completed;
}

void RgfxQueueWaits::completes(uint64_t wall)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_completed++;
	m_completedAt = std::max(m_completedAt, wall);
}

bool RgfxQueueWaits::makes(uint64_t thread, uint64_t wall, uint64_t (*ran)(uint64_t wall))
{
	Now left;
	uint64_t completedAt = 0;
	bool look = false;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (thread == m_left.thread) {
			left = m_left;
			completedAt = m_completedAt;
			look = m_completed != m_completedThen && wall - left.wall >= kWaitNs;
			m_left.thread = 0;
		}
	}
	uint64_t waited = 0;
	if (look) {
		const uint64_t passed = wall - left.wall, worked = ran(wall) - left.ran;
		const uint64_t slept = passed > worked ? passed - worked : 0;
		if (slept >= kWaitNs && slept > worked && wall <= completedAt + worked + kWakeNs)
			waited = std::min(slept, kMostNs);
	}
	std::lock_guard<std::mutex> hold(m_lock);
	m_mean = m_mean - m_mean / kLately + waited / kLately;
	return m_mean >= kWorthNs;
}

bool RgfxQueueWaits::makes()
{
	uint64_t thread = 0;
	pthread_threadid_np(nullptr, &thread);
	return makes(thread, wall(), &RgfxQueueWaits::ran);
}
