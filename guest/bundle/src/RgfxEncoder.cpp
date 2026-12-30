/*
 * RgfxEncoder: building the command-buffer op stream and posting it on a queue's
 * submission ring (RgfxEncoder.hpp). Each op is an RgfxOpHeader {tag, flags, len}
 * then its body; `len` is the whole op, a multiple of 8. The framing and body
 * layouts mirror the host decoder,
 * crates/reims-vgpu/src/graphics/decode/{cmdbuf,render,compute,blit}.rs.
 */

#include "RgfxEncoder.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__)
#include <emmintrin.h>
#endif

#include "RgfxPieces.hpp"

namespace {

/// The f32 bits of `value`, as a float field travels on the wire.
uint32_t f32bits(float value)
{
	uint32_t bits;
	std::memcpy(&bits, &value, sizeof(bits));
	return bits;
}

/// The f64 bits of `value`, as an `MTLViewport`/`MTLClearColor` field travels.
uint64_t f64bits(double value)
{
	uint64_t bits;
	std::memcpy(&bits, &value, sizeof(bits));
	return bits;
}

} // namespace

namespace {

/// The next command buffer's keep stamp (RgfxEncoder::keepStamp): every builder takes its own,
/// never 0, which no object records before it is first kept.
std::atomic<uint64_t> g_nextKeepStamp{1};

/// The storage a segment starts with: room for a few hundred ops.
constexpr size_t kSegmentStart = 4096;

} // namespace

bool rgfxCopyToBlock(const RgfxMessageBlock &block, uint64_t at, const uint8_t *from, size_t n)
{
	uint8_t *to = const_cast<uint8_t *>(block.ptr) + at;
#if defined(__x86_64__)
	if (!block.writeBack) {
		std::memcpy(to, from, n);
		return false;
	}
	// Streaming stores are ordered as write-combined ones are: the ring writer's storeFence orders
	// them before the message is published, and a lock before another thread takes the builder.
	auto word = [&to, &from, &n] {
		long long v;
		std::memcpy(&v, from, sizeof(v));
		_mm_stream_si64(reinterpret_cast<long long *>(to), v);
		to += sizeof(v);
		from += sizeof(v);
		n -= sizeof(v);
	};
	// Ops are whole words, and so is where they lie in a block (RGFX_COMMAND_BUFFER_OPS_OFFSET).
	while (n >= 8 && (reinterpret_cast<uintptr_t>(to) & 63) != 0)
		word();
	for (; n >= 64; to += 64, from += 64, n -= 64) {
		const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
		const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 16));
		const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 32));
		const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 48));
		_mm_stream_si128(reinterpret_cast<__m128i *>(to), a);
		_mm_stream_si128(reinterpret_cast<__m128i *>(to + 16), b);
		_mm_stream_si128(reinterpret_cast<__m128i *>(to + 32), c);
		_mm_stream_si128(reinterpret_cast<__m128i *>(to + 48), d);
	}
	while (n >= 8)
		word();
	std::memcpy(to, from, n);
	return true;
#else
	std::memcpy(to, from, n);
	return false;
#endif
}

RgfxMessageStores::~RgfxMessageStores()
{
	for (size_t i = 0; i < m_count; i++)
		std::free(m_held[i].bytes);
}

uint8_t *RgfxMessageStores::take(size_t least, size_t *size)
{
	std::lock_guard<std::mutex> hold(m_lock);
	for (size_t i = m_count; i-- > 0;) {
		if (m_held[i].size < least)
			continue;
		const Store store = m_held[i];
		for (m_count--; i < m_count; i++)
			m_held[i] = m_held[i + 1];
		*size = store.size;
		return store.bytes;
	}
	return nullptr;
}

void RgfxMessageStores::giveBack(uint8_t *store, size_t size)
{
	Store given = {store, size};
	std::lock_guard<std::mutex> hold(m_lock);
	if (m_count == kKept) {
		size_t least = 0;
		for (size_t i = 1; i < kKept; i++) {
			if (m_held[i].size < m_held[least].size)
				least = i;
		}
		if (size < m_held[least].size) {
			std::free(store);
			return;
		}
		std::free(m_held[least].bytes);
		for (m_count--; least < m_count; least++)
			m_held[least] = m_held[least + 1];
	}
	m_held[m_count++] = given;
}

RgfxEncoder::RgfxEncoder(RgfxRingWriter &ring, RgfxObjId queue_obj_id, RgfxObjId cb_obj_id,
                         size_t reserve, std::shared_ptr<RgfxMessageStores> stores)
    : m_ring(&ring), m_head{}, m_stores(std::move(stores)),
      m_keepStamp(g_nextKeepStamp.fetch_add(1, std::memory_order_relaxed))
{
	m_head.queue_obj_id = queue_obj_id;
	m_head.cb_obj_id = cb_obj_id;
	m_head.op_bytes = 0;
	// Room for the reserve, up to what the ring takes: past it the buffer grows to the queue's
	// guess, and past kPiecesFrom the message goes to a region block (setMessageBlocks, grow).
	const size_t inline_max = ring.dataSize() / 2;
	const size_t ops = std::min(reserve, inline_max);
	size_t size = kHeadroom + RGFX_COMMAND_BUFFER_OPS_OFFSET + std::max<size_t>(ops, 64);
	if (m_stores != nullptr)
		m_store = m_stores->take(size, &size);
	if (m_store == nullptr)
		m_store = static_cast<uint8_t *>(std::malloc(size));
	if (m_store == nullptr)
		std::abort();
	m_storeSize = size;
	m_ops = m_store + kHeadroom + RGFX_COMMAND_BUFFER_OPS_OFFSET;
	m_cur = m_ops;
	m_end = m_store + size;
}

RgfxEncoder::RgfxEncoder(SegmentOf of)
    : m_ring(nullptr), m_head{}, m_barrierResources(of.parent.m_barrierResources),
      m_keepStamp(of.parent.m_keepStamp), m_keep(of.parent.m_keep),
      m_keepContext(of.parent.m_keepContext)
{
	m_store = static_cast<uint8_t *>(std::malloc(kSegmentStart));
	if (m_store == nullptr)
		std::abort();
	m_storeSize = kSegmentStart;
	m_ops = m_store;
	m_cur = m_ops;
	m_end = m_store + kSegmentStart;
}

RgfxEncoder::~RgfxEncoder()
{
	if (m_pieces != nullptr) {
		abandonPieces();
		m_pieces->leave(std::move(m_pieceBlocks));
	}
	freeStore();
}

void RgfxEncoder::giveBackBlock()
{
	if (m_blocks != nullptr && m_block.ptr != nullptr)
		m_blocks->giveBack(m_block);
	m_block = {};
}

void RgfxEncoder::grow(size_t n)
{
	if (m_inBlock) {
		if (pieceToBlock())
			pieceOf(n);
		else
			backToStore(n);
		return;
	}
	if (m_piecing && m_cur != m_ops &&
	    static_cast<size_t>(m_cur - m_ops) + n > RgfxPieces::kPieceOps) {
		if (!sendPiece())
			endPieces();
		else
			endRoomAtPiece(n);
		if (static_cast<size_t>(m_end - m_cur) >= n)
			return;
	}
	const size_t used = static_cast<size_t>(m_cur - m_store);
	size_t size = std::max(used + n, 2 * m_storeSize);
	// A message that outgrows its ring grows to its queue's guess at once (setMessageBlocks), so
	// a large one is not copied again at each doubling. Past kPiecesFrom it goes to a block, of the
	// guess too, and the builder's own buffer is the piece the rest of it is built in.
	if (m_ring != nullptr) {
		const uint64_t message = RGFX_COMMAND_BUFFER_OPS_OFFSET + m_prefix +
		                         static_cast<uint64_t>(m_cur - m_ops) + n;
		const size_t guess = kHeadroom + RGFX_COMMAND_BUFFER_OPS_OFFSET + m_sizeHint;
		if (message <= kPiecesFrom) {
			if (!m_piecing && !m_ring->fits(static_cast<uint32_t>(message)))
				size = std::max(size, guess);
			size = std::min(size, kHeadroom + kPiecesFrom);
		} else {
			RgfxMessageBlock block = {};
			if (m_blocks != nullptr && m_blocks->take(std::max(used + n, guess), true, &block)) {
				m_blockOps = static_cast<uint64_t>(m_ops - m_store);
				m_sent = static_cast<uint64_t>(m_cur - m_ops);
				rgfxCopyToBlock(block, m_blockOps - m_prefix, m_ops - m_prefix,
				                m_prefix + static_cast<size_t>(m_sent));
				m_block = block;
				m_inBlock = true;
				m_piecing = false; // one op past a piece's length by far: the rest goes at the commit
				pieceOf(n);
				return;
			}
			size = std::max(size, guess);
		}
	}
	// None needed yet, or none to be had: the builder's own buffer. A message there past its ring
	// is copied into a block at the commit, where one is to be had by then (finish).
	uint8_t *to = static_cast<uint8_t *>(std::realloc(m_store, size));
	if (to == nullptr)
		std::abort(); // as std::vector's growth ends the process where memory runs out
	m_ops = to + (m_ops - m_store);
	m_cur = to + used;
	m_store = to;
	m_storeSize = size;
	m_end = to + size;
	endRoomAtPiece(n);
}

void RgfxEncoder::setPieces(RgfxPieces *pieces)
{
	m_pieces = pieces;
	m_piecing = m_pieces != nullptr;
	endRoomAtPiece(0);
}

void RgfxEncoder::endRoomAtPiece(size_t n)
{
	if (!m_piecing)
		return;
	const size_t room = static_cast<size_t>(m_store + m_storeSize - m_ops);
	const size_t ops = static_cast<size_t>(m_cur - m_ops);
	m_end = m_ops + std::min(room, std::max(RgfxPieces::kPieceOps, ops + n));
}

void RgfxEncoder::endPieces()
{
	if (!m_piecing)
		return;
	m_piecing = false;
	m_end = m_store + m_storeSize;
}

bool RgfxEncoder::sendPiece()
{
	const size_t n = static_cast<size_t>(m_cur - m_ops);
	if (m_pieced + n > RgfxPieces::kBufferOps || !rgfxPieceTakes(m_ops, n))
		return false;
	if (m_pieced == 0 && !m_pieces->begin())
		return false;
	if (!m_pieces->send(m_head.cb_obj_id, m_pieced, m_ops, n, m_sizeHint, m_pieceBlocks,
	                    &m_pieceFilled)) {
		if (m_pieced == 0)
			m_pieces->ended();
		return false;
	}
	m_pieced += n;
	m_cur = m_ops;
	return true;
}

void RgfxEncoder::abandonPieces()
{
	if (m_pieced == 0)
		return;
	m_pieces->abandon(m_head.cb_obj_id);
	m_pieced = 0;
	m_piecesTold = false;
}

void RgfxEncoder::takePieceBlocks(std::vector<RgfxMessageBlock> &blocks)
{
	if (m_pieces == nullptr)
		return;
	blocks.insert(blocks.end(), m_pieceBlocks.begin(), m_pieceBlocks.end());
	m_pieceBlocks.clear();
	m_pieceFilled = 0;
	m_pieces->takeLeft(blocks);
}

void RgfxEncoder::leavePieceBlocks(std::vector<RgfxMessageBlock> &blocks)
{
	if (m_pieces != nullptr)
		m_pieces->leave(std::move(blocks));
}

void RgfxEncoder::pieceOf(size_t n)
{
	const size_t size = std::max(kPiece, n);
	if (m_storeSize < size) {
		std::free(m_store);
		m_store = static_cast<uint8_t *>(std::malloc(size));
		if (m_store == nullptr)
			std::abort();
		m_storeSize = size;
	}
	m_ops = m_cur = m_store;
	m_end = m_store + size;
}

bool RgfxEncoder::pieceToBlock()
{
	const size_t piece = static_cast<size_t>(m_cur - m_ops);
	if (!roomInBlock(m_blockOps + m_sent + piece))
		return false;
	rgfxCopyToBlock(m_block, m_blockOps + m_sent, m_ops, piece);
	m_sent += piece;
	m_cur = m_ops;
	return true;
}

bool RgfxEncoder::roomInBlock(uint64_t bytes)
{
	if (bytes <= m_block.size)
		return true;
	RgfxMessageBlock block = {};
	if (!m_blocks->take(std::max(bytes, 2 * m_block.size), true, &block))
		return false;
	const uint64_t from = m_blockOps - m_prefix;
	std::memcpy(const_cast<uint8_t *>(block.ptr) + from, const_cast<uint8_t *>(m_block.ptr) + from,
	            static_cast<size_t>(m_prefix + m_sent));
	m_blocks->giveBack(m_block);
	m_block = block;
	return true;
}

void RgfxEncoder::backToStore(size_t n)
{
	const size_t piece = static_cast<size_t>(m_cur - m_ops);
	const size_t ops = static_cast<size_t>(m_blockOps);
	const size_t sent = static_cast<size_t>(m_sent);
	const size_t size = ops + sent + piece + std::max(n, sent);
	uint8_t *to = static_cast<uint8_t *>(std::malloc(size));
	if (to == nullptr)
		std::abort();
	std::memcpy(to + ops - m_prefix, const_cast<uint8_t *>(m_block.ptr) + ops - m_prefix,
	            m_prefix + sent);
	std::memcpy(to + ops + sent, m_ops, piece);
	freeStore();
	m_store = to;
	m_storeSize = size;
	m_ops = to + ops;
	m_cur = m_ops + sent + piece;
	m_end = to + size;
}

void RgfxEncoder::freeStore()
{
	std::free(m_store);
	m_store = m_ops = m_cur = m_end = nullptr;
	m_storeSize = 0;
	if (m_inBlock)
		giveBackBlock();
	m_inBlock = false;
	m_blockOps = m_sent = 0;
}

void RgfxEncoder::letStoreGo()
{
	if (m_stores != nullptr && m_store != nullptr && m_storeSize <= kHeadroom + kPiecesFrom) {
		m_stores->giveBack(m_store, m_storeSize);
		m_store = nullptr;
	}
	freeStore();
	m_prefix = 0;
}

void RgfxEncoder::prependSurfaceUses(const RgfxOpSurfaceUse *uses, size_t count)
{
	const size_t len = RGFX_OP_BODY_OFFSET + sizeof(RgfxOpSurfaceUse);
	const size_t bytes = count * len;
	if (bytes == 0)
		return;
	uint8_t *at = prependRoom(bytes);
	for (size_t i = 0; i < count; i++) {
		putHeader(at + i * len, RGFX_OP_SURFACE_USE, len);
		std::memcpy(at + i * len + RGFX_OP_BODY_OFFSET, &uses[i], sizeof(uses[i]));
	}
}

void RgfxEncoder::prependSurfaceOrder(const RgfxSurfaceOrderWait *waits, size_t count)
{
	const size_t len = RGFX_OP_BODY_OFFSET + count * sizeof(RgfxSurfaceOrderWait);
	uint8_t *at = prependRoom(len);
	putHeader(at, RGFX_OP_SURFACE_ORDER, len);
	if (count != 0)
		std::memcpy(at + RGFX_OP_BODY_OFFSET, waits, count * sizeof(RgfxSurfaceOrderWait));
}

void RgfxEncoder::prependCommitOrder(const RgfxSurfaceOrderWait *waits, size_t count)
{
	if (count == 0)
		return;
	const size_t len = RGFX_OP_BODY_OFFSET + count * sizeof(RgfxSurfaceOrderWait);
	uint8_t *at = prependRoom(len);
	putHeader(at, RGFX_OP_COMMIT_ORDER, len);
	std::memcpy(at + RGFX_OP_BODY_OFFSET, waits, count * sizeof(RgfxSurfaceOrderWait));
}

void RgfxEncoder::prependUploadsWritten(const RgfxUploadWritten *written, size_t count)
{
	if (count == 0)
		return;
	const size_t len = RGFX_OP_BODY_OFFSET + count * sizeof(RgfxUploadWritten);
	uint8_t *at = prependRoom(len);
	putHeader(at, RGFX_OP_UPLOADS_WRITTEN, len);
	std::memcpy(at + RGFX_OP_BODY_OFFSET, written, count * sizeof(RgfxUploadWritten));
}

void RgfxEncoder::prependPassNaming(const RgfxComputeResourceRef *named, size_t count, uint64_t usage)
{
	if (count == 0)
		return;
	constexpr size_t kPerOp = 1024;
	constexpr size_t kUse = RGFX_OP_BODY_OFFSET + sizeof(RgfxComputeOpUseResources);
	const size_t ops = (count + kPerOp - 1) / kPerOp;
	uint8_t *at = prependRoom(2 * RGFX_OP_BODY_OFFSET + ops * kUse + count * sizeof(*named));
	putHeader(at, RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_BODY_OFFSET);
	at += RGFX_OP_BODY_OFFSET;
	for (size_t from = 0; from < count; from += kPerOp) {
		RgfxComputeOpUseResources use = {};
		use.count = static_cast<uint32_t>(std::min(count - from, kPerOp));
		use.usage = usage;
		const size_t bytes = use.count * sizeof(*named);
		putHeader(at, RGFX_OP_COMPUTE_USE_RESOURCES, kUse + bytes);
		std::memcpy(at + RGFX_OP_BODY_OFFSET, &use, sizeof(use));
		std::memcpy(at + kUse, named + from, bytes);
		at += kUse + bytes;
	}
	putHeader(at, RGFX_OP_ENCODER_END, RGFX_OP_BODY_OFFSET);
}

bool RgfxEncoder::prependGuestTimes()
{
	if (!m_timesPending)
		return false;
	m_timesPending = false;
	uint8_t *at = prependRoom(kGuestTimesBytes);
	putHeader(at, RGFX_OP_GUEST_TIMES, kGuestTimesBytes);
	RgfxOpGuestTimes times = m_times;
	times.posted_ns = 0; // stamped as it goes on the ring
	std::memcpy(at + RGFX_OP_BODY_OFFSET, &times, sizeof(times));
	return true;
}

uint8_t *RgfxEncoder::prependRoom(size_t bytes)
{
	endPieces(); // what is put first is the message's
	// Before the header's room: the ops move up where the room before them is short.
	if (m_inBlock) {
		const size_t room =
		    static_cast<size_t>(m_blockOps) - RGFX_COMMAND_BUFFER_OPS_OFFSET - m_prefix;
		const size_t shift = room < bytes ? bytes - room : 0;
		if (shift == 0 || roomInBlock(m_blockOps + m_sent + shift)) {
			uint8_t *ops = const_cast<uint8_t *>(m_block.ptr) + m_blockOps;
			if (shift != 0)
				std::memmove(ops - m_prefix + shift, ops - m_prefix,
				             m_prefix + static_cast<size_t>(m_sent));
			m_blockOps += shift;
			m_prefix += bytes;
			return ops + shift - m_prefix;
		}
		backToStore(shift);
	}
	const size_t room = static_cast<size_t>(m_ops - m_store) - RGFX_COMMAND_BUFFER_OPS_OFFSET - m_prefix;
	if (room < bytes) {
		const size_t shift = bytes - room;
		if (static_cast<size_t>(m_end - m_cur) < shift) {
			grow(shift);
			// The message may lie in a block now: its room is there.
			if (m_inBlock)
				return prependRoom(bytes);
		}
		std::memmove(m_ops - m_prefix + shift, m_ops - m_prefix,
		             m_prefix + static_cast<size_t>(m_cur - m_ops));
		m_ops += shift;
		m_cur += shift;
	}
	m_prefix += bytes;
	return m_ops - m_prefix;
}

bool RgfxEncoder::fitsRing() const
{
	const uint64_t size = messageSize();
	return m_ring != nullptr && !m_inBlock && size <= UINT32_MAX &&
	       m_ring->fits(static_cast<uint32_t>(size));
}

bool RgfxEncoder::finish(uint64_t *out_seqno, const std::function<void()> &whileWaiting,
                         const std::function<void(uint64_t)> &beforePublish,
                         RgfxMessageBlock *held, RgfxPublishVia *via)
{
	if (!postMessage(out_seqno, whileWaiting, beforePublish, held, via))
		return false;
	// The host has the pieces' message: the queue's next buffer may send its own.
	if (m_pieced != 0) {
		m_pieced = 0;
		m_piecesTold = false;
		m_pieces->ended();
	}
	return true;
}

bool RgfxEncoder::postMessage(uint64_t *out_seqno, const std::function<void()> &whileWaiting,
                              const std::function<void(uint64_t)> &beforePublish,
                              RgfxMessageBlock *held, RgfxPublishVia *via)
{
	if (m_ring == nullptr || messageSize() > UINT32_MAX)
		return false;
	endPieces();
	if (m_pieced != 0 && !m_piecesTold) {
		m_piecesTold = true;
		uint8_t *at = prependRoom(kPiecesBeforeBytes);
		putHeader(at, RGFX_OP_PIECES_BEFORE, kPiecesBeforeBytes);
		RgfxOpPiecesBefore before = {};
		before.op_bytes = m_pieced;
		std::memcpy(at + RGFX_OP_BODY_OFFSET, &before, sizeof(before));
	}
	// The guest's times go first, the last op put there: the posted time is stamped as the
	// message goes on the ring, the last write before its publish.
	const bool timed = prependGuestTimes();
	// The last piece joins the rest in the block, or the rest the builder's own buffer where the
	// block is full and no larger one is to be had.
	if (m_inBlock && !pieceToBlock())
		backToStore(0);
	const uint64_t size = messageSize();
	uint8_t *message = (m_inBlock ? const_cast<uint8_t *>(m_block.ptr) + m_blockOps : m_ops) -
	                   m_prefix - RGFX_COMMAND_BUFFER_OPS_OFFSET;
	m_head.op_bytes = opBytes();
	if (m_ring->fits(static_cast<uint32_t>(size))) {
		std::memcpy(message, &m_head, sizeof(m_head));
		// A buffer whose stream ends in its ask is one the host answers at the doorbell, behind
		// a walk too (RgfxRingWriter::tryPost).
		const bool posted =
		    m_ring->post(RGFX_CMD_COMMAND_BUFFER, message, static_cast<uint32_t>(size), out_seqno,
		                 whileWaiting, beforePublish, endsInAsk(),
		                 timed ? RGFX_GUEST_TIMES_POSTED_OFFSET : 0, via);
		// Copied to the ring: the next buffer is built where this one was. One not posted keeps
		// its message, for leaveEvents.
		if (posted && m_stores != nullptr)
			letStoreGo();
		return posted;
	}
	// Out of line: a message past kPiecesFrom lies in its block already, past what is left of the
	// room before its header, and the reference names it there. The host reads the block
	// once the reference's `producer` is published, which the ring writer orders after these
	// stores (RgfxRingWriter's storeFence).
	m_head.header.type = RGFX_CMD_COMMAND_BUFFER;
	m_head.header.size = static_cast<uint32_t>(size);
	m_head.header.seqno = 0;
	std::memcpy(message, &m_head, sizeof(m_head));
	if (!m_inBlock) {
		// Built in the builder's own buffer: copied into a block now, from its start. It is never
		// read back, so a write-back one is taken only where there is no other to be had.
		RgfxMessageBlock block = {};
		if (m_blocks == nullptr ||
		    (!m_blocks->take(size, false, &block) && !m_blocks->take(size, true, &block)))
			return false;
		rgfxCopyToBlock(block, 0, message, static_cast<size_t>(size));
		m_sent = static_cast<uint64_t>(m_cur - m_ops);
		m_cur = m_ops;
		m_blockOps = RGFX_COMMAND_BUFFER_OPS_OFFSET + m_prefix;
		m_block = block;
		m_inBlock = true;
		message = const_cast<uint8_t *>(block.ptr);
	}
	RgfxCommandBufferInRegion ref = {};
	ref.region_offset =
	    m_block.offset + m_blockOps - m_prefix - RGFX_COMMAND_BUFFER_OPS_OFFSET;
	ref.byte_length = size;
	if (held != nullptr) {
		// The holder has it before the host can see the message, as the completion may come
		// before the post returns; it gives it back once the buffer is done, or goes. The
		// builder writes it no more, but for its posted time below.
		*held = m_block;
		m_inBlock = false;
	}
	// Its message is the holder's once it is posted; one not posted keeps it, for leaveEvents.
	const auto handedOver = [&](bool posted) {
		if (held != nullptr && posted) {
			m_block = {};
			letStoreGo();
		} else if (held != nullptr) {
			*held = {};
			m_inBlock = true;
		}
		return posted;
	};
	if (!timed)
		return handedOver(m_ring->post(RGFX_CMD_COMMAND_BUFFER_IN_REGION, &ref, sizeof(ref),
		                               out_seqno, whileWaiting, beforePublish, false, 0, via));
	// Its posted time goes into the block as its reference goes on the ring, under the ring's
	// lock, after the caller's beforePublish and before the publish, which the ring writer's
	// storeFence orders it before: the wait for the ring is the post's, as a message on the ring
	// is stamped.
	uint8_t *posted = message + RGFX_GUEST_TIMES_POSTED_OFFSET;
	const std::function<void(uint64_t)> stamped = [&beforePublish, posted](uint64_t seqno) {
		if (beforePublish)
			beforePublish(seqno);
		const uint64_t now = rgfxGuestClockNs();
		std::memcpy(posted, &now, sizeof(now));
	};
	return handedOver(m_ring->post(RGFX_CMD_COMMAND_BUFFER_IN_REGION, &ref, sizeof(ref), out_seqno,
	                               whileWaiting, stamped, false, 0, via));
}

bool RgfxEncoder::leaveEvents()
{
	if (m_ring == nullptr || m_ops == nullptr)
		return false;
	// None of the pieces' ops is an event's (rgfxPieceTakes): they go with the rest.
	endPieces();
	abandonPieces();
	if (m_inBlock)
		backToStore(0);
	uint8_t *const ops = m_ops - m_prefix;
	uint8_t *to = ops;
	bool signals = false;
	for (const uint8_t *at = ops; at < m_cur;) {
		RgfxOpHeader op = {};
		std::memcpy(&op, at, sizeof(op));
		signals |= op.tag == RGFX_OP_SIGNAL_EVENT;
		if (op.tag == RGFX_OP_SIGNAL_EVENT || op.tag == RGFX_OP_WAIT_EVENT ||
		    op.tag == RGFX_OP_SUBMITTED || op.tag == RGFX_OP_SCHEDULED_WANTED) {
			std::memmove(to, at, op.len);
			to += op.len;
		}
		at += op.len;
	}
	m_ops = ops;
	m_prefix = 0;
	m_cur = to;
	return signals;
}

// --- framing ----------------------------------------------------------------

void RgfxEncoder::beginRenderPass(RgfxRenderPassDesc desc,
                                  const RgfxRenderPassColorAttachment *colors, uint32_t color_count,
                                  const RgfxRenderPassSamplePositions *positions,
                                  const RgfxRenderPassVisibility *visibility,
                                  const RgfxRenderPassRateMap *rate_map)
{
	opened(RGFX_OP_ENCODER_BEGIN_RENDER);
	m_renders = true;
	desc.color_count = color_count;
	desc.flags &= ~(RGFX_PASS_FLAG_SAMPLE_POSITIONS | RGFX_PASS_FLAG_VISIBILITY_RESULT |
	                RGFX_PASS_FLAG_RATE_MAP);
	if (positions == nullptr && visibility == nullptr && rate_map == nullptr) {
		appendArrayOp(RGFX_OP_ENCODER_BEGIN_RENDER, &desc, sizeof(desc), colors, color_count,
		              sizeof(RgfxRenderPassColorAttachment));
		return;
	}
	if (positions != nullptr)
		desc.flags |= RGFX_PASS_FLAG_SAMPLE_POSITIONS;
	if (visibility != nullptr)
		desc.flags |= RGFX_PASS_FLAG_VISIBILITY_RESULT;
	if (rate_map != nullptr)
		desc.flags |= RGFX_PASS_FLAG_RATE_MAP;
	const size_t colorBytes = static_cast<size_t>(color_count) * sizeof(RgfxRenderPassColorAttachment);
	const size_t positionBytes = positions != nullptr ? sizeof(*positions) : 0;
	const size_t visibilityBytes = visibility != nullptr ? sizeof(*visibility) : 0;
	const size_t rateMapBytes = rate_map != nullptr ? sizeof(*rate_map) : 0;
	const size_t len = RGFX_OP_BODY_OFFSET + sizeof(desc) + colorBytes + positionBytes +
	                   visibilityBytes + rateMapBytes;
	uint8_t *at = reserve(len);
	putHeader(at, RGFX_OP_ENCODER_BEGIN_RENDER, len);
	at += RGFX_OP_BODY_OFFSET;
	std::memcpy(at, &desc, sizeof(desc));
	at += sizeof(desc);
	if (colorBytes)
		std::memcpy(at, colors, colorBytes);
	at += colorBytes;
	if (positionBytes)
		std::memcpy(at, positions, positionBytes);
	at += positionBytes;
	if (visibilityBytes)
		std::memcpy(at, visibility, visibilityBytes);
	at += visibilityBytes;
	if (rateMapBytes)
		std::memcpy(at, rate_map, rateMapBytes);
}

void RgfxEncoder::beginComputePass()
{
	opened(RGFX_OP_ENCODER_BEGIN_COMPUTE);
	appendOp(RGFX_OP_ENCODER_BEGIN_COMPUTE); // empty body: Metal's default pass
}

void RgfxEncoder::beginComputePass(uint32_t dispatch_type)
{
	RgfxComputePassDesc d = {};
	d.dispatch_type = dispatch_type;
	d.flags = RGFX_COMPUTE_PASS_FLAG_DISPATCH_TYPE;
	opened(RGFX_OP_ENCODER_BEGIN_COMPUTE);
	appendOp(RGFX_OP_ENCODER_BEGIN_COMPUTE, &d, sizeof(d));
}

void RgfxEncoder::beginBlitPass()
{
	opened(RGFX_OP_ENCODER_BEGIN_BLIT);
	appendOp(RGFX_OP_ENCODER_BEGIN_BLIT);
}

void RgfxEncoder::beginVideoPass(RgfxObjId session)
{
	RgfxOpVideoPass b = {};
	b.session_obj_id = session;
	opened(RGFX_OP_ENCODER_BEGIN_VIDEO);
	appendOp(RGFX_OP_ENCODER_BEGIN_VIDEO, &b, sizeof(b));
}

void RgfxEncoder::videoDecodeH264(const RgfxVideoOpDecode &body, const uint8_t *parameterSets,
                                  uint32_t size)
{
	RgfxVideoOpDecode b = body;
	b.parameter_sets_size = size;
	appendVideoDecode(RGFX_OP_VIDEO_DECODE_H264, &b, sizeof(b), parameterSets, size);
}

void RgfxEncoder::videoDecodeH265(const RgfxVideoOpDecode &body, const uint8_t *parameterSets,
                                  uint32_t size)
{
	RgfxVideoOpDecode b = body;
	b.parameter_sets_size = size;
	appendVideoDecode(RGFX_OP_VIDEO_DECODE_H265, &b, sizeof(b), parameterSets, size);
}

void RgfxEncoder::videoEncode(uint16_t tag, const RgfxVideoOpEncode &body,
                              const RgfxVideoEncodeSettings *settings)
{
	RgfxVideoOpEncode b = body;
	b.settings_size = settings != nullptr ? sizeof(*settings) : 0;
	appendVideoDecode(tag, &b, sizeof(b), reinterpret_cast<const uint8_t *>(settings),
	                  b.settings_size);
}

void RgfxEncoder::appendVideoDecode(uint16_t tag, const void *body, size_t n,
                                    const uint8_t *parameterSets, uint32_t size)
{
	const size_t padded = (static_cast<size_t>(size) + 7) & ~static_cast<size_t>(7);
	const size_t len = RGFX_OP_BODY_OFFSET + n + padded;
	uint8_t *at = reserve(len);
	putHeader(at, tag, len);
	at += RGFX_OP_BODY_OFFSET;
	std::memcpy(at, body, n);
	if (size != 0)
		std::memcpy(at + n, parameterSets, size);
	std::memset(at + n + size, 0, padded - size);
}

void RgfxEncoder::endEncoder()
{
	m_encoderOpen = false;
	appendOp(RGFX_OP_ENCODER_END);
}

// --- render ops -------------------------------------------------------------

void RgfxEncoder::renderSetViewport(double origin_x, double origin_y, double width, double height,
                                    double znear, double zfar)
{
	m_renderStateSet |= kRgfxRenderStateViewport;
	RgfxOpViewport b = {};
	b.origin_x_bits = f64bits(origin_x);
	b.origin_y_bits = f64bits(origin_y);
	b.width_bits = f64bits(width);
	b.height_bits = f64bits(height);
	b.znear_bits = f64bits(znear);
	b.zfar_bits = f64bits(zfar);
	appendOp(RGFX_OP_RENDER_SET_VIEWPORT, &b, sizeof(b));
}

void RgfxEncoder::renderSetLineWidth(float line_width)
{
	RgfxOpSetLineWidth b = {};
	b.line_width_bits = f32bits(line_width);
	appendOp(RGFX_OP_RENDER_SET_LINE_WIDTH, &b, sizeof(b));
}

void RgfxEncoder::renderSetTessellationFactorScale(float scale)
{
	m_renderStateSet |= kRgfxRenderStateTessellationScale;
	RgfxOpSetTessellationFactorScale b = {};
	b.scale_bits = f32bits(scale);
	appendOp(RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE, &b, sizeof(b));
}

void RgfxEncoder::renderSetBlendColor(float red, float green, float blue, float alpha)
{
	m_renderStateSet |= kRgfxRenderStateBlendColor;
	RgfxOpSetBlendColorRed b = {};
	b.red_bits = f32bits(red);
	b.green_bits = f32bits(green);
	b.blue_bits = f32bits(blue);
	b.alpha_bits = f32bits(alpha);
	appendOp(RGFX_OP_RENDER_SET_BLEND_COLOR_RED, &b, sizeof(b));
}

void RgfxEncoder::renderSetDepthBias(float depth_bias, float slope_scale, float clamp)
{
	m_renderStateSet |= kRgfxRenderStateDepthBias;
	RgfxOpSetDepthBias b = {};
	b.depth_bias_bits = f32bits(depth_bias);
	b.slope_scale_bits = f32bits(slope_scale);
	b.clamp_bits = f32bits(clamp);
	appendOp(RGFX_OP_RENDER_SET_DEPTH_BIAS, &b, sizeof(b));
}

void RgfxEncoder::renderSetPrimitiveRestartEnabled(uint64_t index, bool enabled)
{
	m_renderStateSet |= kRgfxRenderStatePrimitiveRestart;
	RgfxOpSetPrimitiveRestartEnabled b = {};
	b.index = index;
	b.enabled = enabled ? 1u : 0u;
	appendOp(RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED, &b, sizeof(b));
}

// The one array op of a stage's bindings: `op`'s head, then the bindings. Inlined into each kind's
// own below, whose record's size is then a constant.
template <typename Binding>
__attribute__((always_inline)) inline void RgfxEncoder::appendBindings(uint16_t op,
                                                                       uint64_t location,
                                                                       const Binding *bindings,
                                                                       uint32_t count)
{
	RgfxOpBindRange h = {};
	h.location = location;
	h.length = count;
	appendArrayOp(op, &h, sizeof(h), bindings, count, sizeof(Binding));
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxBufferBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxBufferStrideBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxTextureBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxSamplerBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxSamplerLodBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::setBindings(uint16_t op, uint64_t location,
                              const RgfxComputeVisibleFunctionTableBinding *bindings, uint32_t count)
{
	appendBindings(op, location, bindings, count);
}

void RgfxEncoder::renderDrawMeshThreadgroups(const uint64_t threadgroups_per_grid[3],
                                             const uint64_t threads_per_object_threadgroup[3],
                                             const uint64_t threads_per_mesh_threadgroup[3])
{
	RgfxOpDrawMeshThreadgroups b = {};
	std::memcpy(b.threadgroups_per_grid, threadgroups_per_grid, sizeof(b.threadgroups_per_grid));
	std::memcpy(b.threads_per_object_threadgroup, threads_per_object_threadgroup,
	            sizeof(b.threads_per_object_threadgroup));
	std::memcpy(b.threads_per_mesh_threadgroup, threads_per_mesh_threadgroup,
	            sizeof(b.threads_per_mesh_threadgroup));
	appendOp(RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS, &b, sizeof(b));
}

void RgfxEncoder::renderDrawMeshThreads(const uint64_t threads_per_grid[3],
                                        const uint64_t threads_per_object_threadgroup[3],
                                        const uint64_t threads_per_mesh_threadgroup[3])
{
	RgfxOpDrawMeshThreads b = {};
	std::memcpy(b.threads_per_grid, threads_per_grid, sizeof(b.threads_per_grid));
	std::memcpy(b.threads_per_object_threadgroup, threads_per_object_threadgroup,
	            sizeof(b.threads_per_object_threadgroup));
	std::memcpy(b.threads_per_mesh_threadgroup, threads_per_mesh_threadgroup,
	            sizeof(b.threads_per_mesh_threadgroup));
	appendOp(RGFX_OP_RENDER_DRAW_MESH_THREADS, &b, sizeof(b));
}

void RgfxEncoder::renderDrawMeshThreadgroupsIndirect(RgfxObjId indirect_buffer,
                                                     uint64_t indirect_buffer_offset,
                                                     const uint64_t threads_per_object_threadgroup[3],
                                                     const uint64_t threads_per_mesh_threadgroup[3])
{
	RgfxOpDrawMeshThreadgroupsIndirect b = {};
	b.indirect_buffer_obj_id = indirect_buffer;
	b.indirect_buffer_offset = indirect_buffer_offset;
	std::memcpy(b.threads_per_object_threadgroup, threads_per_object_threadgroup,
	            sizeof(b.threads_per_object_threadgroup));
	std::memcpy(b.threads_per_mesh_threadgroup, threads_per_mesh_threadgroup,
	            sizeof(b.threads_per_mesh_threadgroup));
	appendOp(RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT, &b, sizeof(b));
}

void RgfxEncoder::renderSetScissorRects(const RgfxOpScissorRect *rects, uint32_t count)
{
	m_renderStateSet |= kRgfxRenderStateScissor;
	RgfxOpSetScissorRects h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_RENDER_SET_SCISSOR_RECTS, &h, sizeof(h), rects, count,
	              sizeof(RgfxOpScissorRect));
}

void RgfxEncoder::renderSetViewports(const RgfxOpViewport *viewports, uint32_t count)
{
	m_renderStateSet |= kRgfxRenderStateViewport;
	RgfxOpSetViewports h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_RENDER_SET_VIEWPORTS, &h, sizeof(h), viewports, count,
	              sizeof(RgfxOpViewport));
}

void RgfxEncoder::renderSetVertexAmplificationCount(const RgfxViewMapping *mappings, uint32_t count)
{
	// The amplification count is the number of view mappings that follow.
	RgfxOpSetVertexAmplificationCount h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT, &h, sizeof(h), mappings, count,
	              sizeof(RgfxViewMapping));
}

void RgfxEncoder::renderUseHeaps(const RgfxHeapBinding *heaps, uint32_t count)
{
	RgfxOpUseHeaps h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_RENDER_USE_HEAPS, &h, sizeof(h), heaps, count, sizeof(RgfxHeapBinding));
}

void RgfxEncoder::renderUseHeapsStages(const RgfxHeapBinding *heaps, uint32_t count, uint64_t stages)
{
	RgfxOpUseHeapsStages h = {};
	h.count = count;
	h.stages = stages;
	appendArrayOp(RGFX_OP_RENDER_USE_HEAPS_STAGES, &h, sizeof(h), heaps, count,
	              sizeof(RgfxHeapBinding));
}

void RgfxEncoder::renderUseResources(const RgfxResourceBinding *resources, uint32_t count,
                                     uint64_t usage)
{
	RgfxOpUseResources h = {};
	h.count = count;
	h.usage = usage;
	appendArrayOp(RGFX_OP_RENDER_USE_RESOURCES, &h, sizeof(h), resources, count,
	              sizeof(RgfxResourceBinding));
}

void RgfxEncoder::renderUseResourcesStages(const RgfxResourceBinding *resources, uint32_t count,
                                           uint64_t usage, uint64_t stages)
{
	RgfxOpUseResourcesStages h = {};
	h.count = count;
	h.usage = usage;
	h.stages = stages;
	appendArrayOp(RGFX_OP_RENDER_USE_RESOURCES_STAGES, &h, sizeof(h), resources, count,
	              sizeof(RgfxResourceBinding));
}

void RgfxEncoder::renderMemoryBarrierResources(const RgfxResourceBinding *resources,
                                               uint32_t count, uint64_t after, uint64_t before)
{
	RgfxOpMemoryBarrierWithResources h = {};
	h.count = count;
	h.after = after;
	h.before = before;
	appendArrayOp(RGFX_OP_RENDER_MEMORY_BARRIER_WITH_RESOURCES, &h, sizeof(h), resources, count,
	              sizeof(RgfxResourceBinding));
}

// --- compute ops ------------------------------------------------------------

void RgfxEncoder::computeUseResources(const RgfxComputeResourceRef *resources,
                                      uint32_t count, uint64_t usage)
{
	RgfxComputeOpUseResources h = {};
	h.count = count;
	h.usage = usage;
	appendArrayOp(RGFX_OP_COMPUTE_USE_RESOURCES, &h, sizeof(h), resources, count,
	              sizeof(RgfxComputeResourceRef));
}

void RgfxEncoder::computeUseHeaps(const RgfxHeapBinding *heaps, uint32_t count)
{
	RgfxOpUseHeaps h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_COMPUTE_USE_HEAPS, &h, sizeof(h), heaps, count,
	              sizeof(RgfxHeapBinding));
}

void RgfxEncoder::computeMemoryBarrierResources(
    const RgfxComputeResourceRef *resources, uint32_t count)
{
	RgfxComputeOpMemoryBarrierResources h = {};
	h.count = count;
	appendArrayOp(RGFX_OP_COMPUTE_MEMORY_BARRIER_RESOURCES, &h, sizeof(h), resources, count,
	              sizeof(RgfxComputeResourceRef));
}

// --- parallel render passes ---------------------------------------------------------------

namespace {

template <typename T> void appendAll(std::vector<T> &to, std::vector<T> &from)
{
	to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
	from.clear();
}

} // namespace

void RgfxEncoder::appendSegment(RgfxEncoder &segment, uint32_t reset,
                                const RgfxRenderTargetSize &target)
{
	endPieces(); // a segment is copied by length, not op by op
	// Metal's default of each kind the segment before set (MTLRenderCommandEncoder.h).
	if (reset & kRgfxRenderStateCullMode)
		put(RGFX_OP_RENDER_SET_CULL_MODE, RgfxOpSetCullMode{.cull_mode = 0}); // MTLCullModeNone
	if (reset & kRgfxRenderStateFrontFacing)
		put(RGFX_OP_RENDER_SET_FRONT_FACING_WINDING,
		    RgfxOpSetFrontFacingWinding{.front_facing_winding = 0}); // MTLWindingClockwise
	if (reset & kRgfxRenderStateFillMode)
		put(RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE,
		    RgfxOpSetTriangleFillMode{.fill_mode = 0}); // MTLTriangleFillModeFill
	if (reset & kRgfxRenderStateDepthClipMode)
		put(RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI,
		    RgfxOpSetMode{.mode = 0}); // MTLDepthClipModeClip
	if (reset & kRgfxRenderStateDepthBias)
		renderSetDepthBias(0, 0, 0);
	if (reset & kRgfxRenderStateBlendColor)
		renderSetBlendColor(0, 0, 0, 0);
	if (reset & kRgfxRenderStateStencilReference)
		put(RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE,
		    RgfxOpSetStencilFrontReferenceValue{.front_reference_value = 0,
		                                        .back_reference_value = 0});
	if (reset & kRgfxRenderStateViewport)
		renderSetViewport(0, 0, static_cast<double>(target.width),
		                  static_cast<double>(target.height), 0, 1);
	if (reset & kRgfxRenderStateScissor)
		put(RGFX_OP_RENDER_SET_SCISSOR_RECT,
		    RgfxOpScissorRect{.x = 0, .y = 0, .width = target.width, .height = target.height});
	if (reset & kRgfxRenderStateDepthStencil)
		put(RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE,
		    RgfxOpSetDepthStencilState{.depth_stencil_state_obj_id = 0}); // nil: the default state
	if (reset & kRgfxRenderStateVisibility) // MTLVisibilityResultModeDisabled
		put(RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
		    RgfxOpSetVisibilityResultMode{.mode = 0, .offset = 0});
	if (reset & kRgfxRenderStateTessellationScale)
		renderSetTessellationFactorScale(1.0f);
	if (reset & kRgfxRenderStatePrimitiveRestart)
		renderSetPrimitiveRestartEnabled(kRgfxRestartAtAllOnes, false);
	if (reset & kRgfxRenderStateProvokingVertex)
		put(RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE, RgfxOpSetMode{.mode = 0});
	// A piece's length at a time, as a long run of ops is no one op that needs its room at once.
	for (const uint8_t *from = segment.m_ops; from != segment.m_cur;) {
		const size_t n = std::min(kPiece, static_cast<size_t>(segment.m_cur - from));
		std::memcpy(reserve(n), from, n);
		from += n;
	}
	segment.m_cur = segment.m_ops;
	appendAll(m_surfaceWrites, segment.m_surfaceWrites);
	appendAll(m_surfaceUses, segment.m_surfaceUses);
	appendAll(m_surfaceSyncs, segment.m_surfaceSyncs);
	appendAll(m_shadowUses, segment.m_shadowUses);
	for (const std::shared_ptr<RgfxHeapHome> &home : segment.m_heapHomes)
		noteHeapHome(*home);
	segment.m_heapHomes.clear();
	appendAll(m_compiles, segment.m_compiles);
	m_indirectTextureWrites = m_indirectTextureWrites || segment.m_indirectTextureWrites;
	segment.m_indirectTextureWrites = false;
}
