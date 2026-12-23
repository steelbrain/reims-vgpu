/*
 * RgfxRingWriter: the guest producer's reserve-write-publish-doorbell step
 * (RgfxRingWriter.hpp). Mirrors the host consumer in
 * crates/reims-vgpu-graphics/src/ring.rs.
 */

#include "RgfxRingWriter.hpp"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

// The ring header fields, by their offsets in RgfxRingHeader.
constexpr uint32_t kProducer = __builtin_offsetof(RgfxRingHeader, producer);
constexpr uint32_t kConsumer = __builtin_offsetof(RgfxRingHeader, consumer);
constexpr uint32_t kConsumerIdle = __builtin_offsetof(RgfxRingHeader, consumer_idle);
constexpr uint32_t kProducerWaiting = __builtin_offsetof(RgfxRingHeader, producer_waiting);

// How long a post waits for the host's room record at most where a completion thread takes it,
// before it looks again: a backstop only.
constexpr uint32_t kRoomBackstopUs = 20000;

// How often a writer's room line is logged at most, while its posts sleep for room: a summary,
// once a minute (docs/conventions.md).
constexpr uint64_t kSleepsLogNs = 60ull * 1000000000;

// A message's header is 16 bytes; sizes are a multiple of 8.
constexpr uint32_t kHeaderBytes = sizeof(RgfxMsgHeader);
constexpr uint32_t kMsgAlign = 8;

uint64_t load64(const volatile uint8_t *p)
{
	return __atomic_load_n(reinterpret_cast<const volatile uint64_t *>(p), __ATOMIC_ACQUIRE);
}

void store64(volatile uint8_t *p, uint64_t value)
{
	__atomic_store_n(reinterpret_cast<volatile uint64_t *>(p), value, __ATOMIC_RELEASE);
}

uint32_t load32(const volatile uint8_t *p)
{
	return __atomic_load_n(reinterpret_cast<const volatile uint32_t *>(p), __ATOMIC_ACQUIRE);
}

void store32(volatile uint8_t *p, uint32_t value)
{
	__atomic_store_n(reinterpret_cast<volatile uint32_t *>(p), value, __ATOMIC_SEQ_CST);
}

void fullFence()
{
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
}

// Orders every store before it, write-combined ones among them, before every store after it:
// the ring's data and the bodies and chunks a message names may lie in write-combined parts of
// their blocks (RgfxRegion.hpp, WRITE-COMBINED PARTS), and a large command buffer is copied into its
// write-back block with streaming stores (rgfxCopyToBlock). x86 keeps neither in order with other
// stores, as a release store does for ordinary ones.
void storeFence()
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_sfence();
#else
	__atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

// Copies `len` bytes to the ring at byte offset `at` (already within the data
// area, no wrap). A plain copy: storeFence orders it before the release store of
// `producer`, so the host reads it whole.
void writeBytes(volatile uint8_t *data, uint32_t at, const void *src, uint32_t len)
{
	std::memcpy(const_cast<uint8_t *>(data + at), src, len);
}

} // namespace

// What a batching writer holds (RgfxRingWriter::postLater), whole messages back to back, under
// `lock`, which each post of it to the route is made under, so they reach the ring in the order
// held. Shared with the timer that posts them `laterNs` after the first held (laterFire),
// which may outlive the writer: `open` is false once the writer went.
struct RgfxRingLater {
	std::mutex lock;
	RgfxForwardBatch post = nullptr;
	// The route that takes a queue's publish with the held (setBatchPublish), or null.
	RgfxForwardBatchPublish publishPost = nullptr;
	void *context = nullptr;
	uint32_t maxBytes = 0;
	uint64_t laterNs = kRgfxLaterNs;
	std::vector<uint8_t> held;
	// Whether any is held: set under `lock` as one is, cleared under it once none is.
	std::atomic<bool> any{false};
	// Whether a timer will post what is held.
	bool armed = false;
	bool open = true;

	// Posts what is held, from the first, at most maxBytes a call: whether none is held now.
	// With `publish`, the last call carries it (publishPost), `*published` then whether the route
	// published. With `lock` held.
	bool flush(const RgfxQueuePublish *publish = nullptr, bool *published = nullptr);

	// Whether a message of a type other than `type` is held. With `lock` held.
	bool holdsBut(uint32_t type) const;
};

bool RgfxRingLater::holdsBut(uint32_t type) const
{
	for (size_t at = 0; at < held.size();) {
		RgfxMsgHeader header;
		std::memcpy(&header, held.data() + at, sizeof(header));
		if (header.type != type)
			return true;
		at += header.size;
	}
	return false;
}

bool RgfxRingLater::flush(const RgfxQueuePublish *publish, bool *published)
{
	size_t at = 0;
	bool all = true;
	while (at < held.size()) {
		// The whole messages from `at` that one call takes (postLater holds none larger).
		size_t end = at;
		uint32_t count = 0;
		while (end < held.size()) {
			RgfxMsgHeader header;
			std::memcpy(&header, held.data() + end, sizeof(header));
			if (end - at + header.size > maxBytes)
				break;
			end += header.size;
			count++;
		}
		const uint32_t bytes = static_cast<uint32_t>(end - at);
		const uint32_t posted = publish != nullptr && end == held.size()
		                            ? publishPost(context, held.data() + at, bytes, *publish,
		                                          published)
		                            : post(context, held.data() + at, bytes);
		for (uint32_t i = 0; i < posted && i < count; i++) {
			RgfxMsgHeader header;
			std::memcpy(&header, held.data() + at, sizeof(header));
			at += header.size;
		}
		if (posted < count) {
			all = false;
			break;
		}
	}
	held.erase(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(at));
	if (held.empty())
		any.store(false, std::memory_order_release);
	return all;
}

namespace {

// The timer of what a writer holds: posts it, where the writer is still there. A post the route
// refuses waits for the writer's next post or flushLater(), as the timer is not armed again.
void laterFire(void *context)
{
	auto *later = static_cast<std::shared_ptr<RgfxRingLater> *>(context);
	{
		std::lock_guard<std::mutex> hold((*later)->lock);
		(*later)->armed = false;
		if ((*later)->open)
			(*later)->flush();
	}
	delete later;
}

// Arms `later`'s timer: it posts what is held laterNs from now.
void armLater(const std::shared_ptr<RgfxRingLater> &later)
{
	dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(later->laterNs)),
	                 dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
	                 new std::shared_ptr<RgfxRingLater>(later), &laterFire);
}

// The thread's innermost RgfxRingLaterArms, where one lives.
thread_local RgfxRingLaterArms *t_laterArms = nullptr;

} // namespace

RgfxRingLaterArms::RgfxRingLaterArms() : m_outer(t_laterArms)
{
	t_laterArms = this;
}

RgfxRingLaterArms::~RgfxRingLaterArms()
{
	t_laterArms = m_outer;
	for (const std::shared_ptr<RgfxRingLater> &later : m_arms)
		armLater(later);
}

RgfxRingWriter::RgfxRingWriter(volatile uint8_t *ring_base, uint32_t data_size, uint32_t ring_id,
                               RgfxDoorbell doorbell, void *doorbell_context)
    : m_header(ring_base), m_data(ring_base + RGFX_RING_HEADER_SIZE), m_dataSize(data_size),
      m_mask(data_size - 1), m_ringId(ring_id), m_doorbell(doorbell),
      m_doorbellContext(doorbell_context), m_forward(nullptr), m_forwardContext(nullptr),
      m_produced(0), m_nextSeqno(1)
{
	// The rings the bundle writes itself, its command queues' submission rings, are its own:
	// each is fresh, in a block the kext handed the process, with the process its single
	// producer, so the writer starts from 0. The lifecycle goes through the kext instead (the
	// forwarding writer below), which posts it on the control ring.
}

RgfxRingWriter::RgfxRingWriter(RgfxForward forward, void *forward_context, uint32_t max_size)
    : m_header(nullptr), m_data(nullptr), m_dataSize(max_size), m_mask(0), m_ringId(0),
      m_doorbell(nullptr), m_doorbellContext(nullptr), m_forward(forward),
      m_forwardContext(forward_context), m_produced(0), m_nextSeqno(1)
{
}

RgfxRingWriter::~RgfxRingWriter()
{
	if (m_later) {
		std::lock_guard<std::mutex> hold(m_later->lock);
		m_later->flush();
		m_later->open = false;
	}
	RgfxRingRoomSleeps seen;
	{
		std::lock_guard<std::mutex> hold(m_sleepsLock);
		if (!m_sleeps.unlogged())
			return;
		seen = m_sleeps;
	}
	logSleeps(seen);
}

void RgfxRingWriter::setDeferred(RgfxForwardDeferred post, RgfxAwaitAnswer await, void *context)
{
	m_deferredPost = post;
	m_await = await;
	m_deferredContext = context;
}

void RgfxRingWriter::setBatch(RgfxForwardBatch post, uint32_t max_bytes, uint64_t later_ns)
{
	if (m_forward == nullptr || post == nullptr || max_bytes < kHeaderBytes)
		return;
	auto later = std::make_shared<RgfxRingLater>();
	later->post = post;
	later->context = m_forwardContext;
	later->maxBytes = max_bytes;
	later->laterNs = later_ns;
	m_later = std::move(later);
}

bool RgfxRingWriter::postLater(uint32_t type, const void *message, uint32_t size)
{
	RgfxRingLater *later = m_later.get();
	if (later == nullptr || size < kHeaderBytes || size % kMsgAlign != 0 || size > later->maxBytes)
		return tryPost(type, message, size, nullptr);
	bool arm = false;
	{
		std::lock_guard<std::mutex> hold(later->lock);
		// A call takes at most maxBytes: the held go first where this one would not fit with them,
		// and it is refused where they do not, as a post behind them would be.
		if (later->held.size() + size > later->maxBytes && !later->flush())
			return false;
		const size_t at = later->held.size();
		later->held.resize(at + size);
		std::memcpy(later->held.data() + at, message, size);
		const RgfxMsgHeader header = { type, size, 0 };
		std::memcpy(later->held.data() + at, &header, sizeof(header));
		later->any.store(true, std::memory_order_release);
		arm = !later->armed;
		later->armed = true;
	}
	if (arm) {
		if (t_laterArms != nullptr)
			t_laterArms->m_arms.push_back(m_later);
		else
			armLater(m_later);
	}
	return true;
}

bool RgfxRingWriter::flushLater()
{
	RgfxRingLater *later = m_later.get();
	if (later == nullptr || !later->any.load(std::memory_order_acquire))
		return true;
	std::lock_guard<std::mutex> hold(later->lock);
	return later->flush();
}

void RgfxRingWriter::setBatchPublish(RgfxForwardBatchPublish post)
{
	if (m_later)
		m_later->publishPost = post;
}

bool RgfxRingWriter::publishesQueues() const
{
	return m_later != nullptr && m_later->publishPost != nullptr;
}

bool RgfxRingWriter::flushLeavesBut(uint32_t type)
{
	RgfxRingLater *later = m_later.get();
	if (later == nullptr || !later->any.load(std::memory_order_acquire))
		return false;
	std::lock_guard<std::mutex> hold(later->lock);
	return !later->flush() && later->holdsBut(type);
}

RgfxHeldPublish RgfxRingWriter::flushPublishing(const RgfxQueuePublish &publish, uint32_t but)
{
	RgfxRingLater *later = m_later.get();
	if (later == nullptr || later->publishPost == nullptr ||
	    !later->any.load(std::memory_order_acquire))
		return RgfxHeldPublish::kLeft;
	std::lock_guard<std::mutex> hold(later->lock);
	bool published = false;
	if (later->flush(&publish, &published))
		return published ? RgfxHeldPublish::kPublished : RgfxHeldPublish::kLeft;
	return later->holdsBut(but) ? RgfxHeldPublish::kRefused : RgfxHeldPublish::kLeft;
}

bool RgfxRingWriter::holdsBut(uint32_t type)
{
	RgfxRingLater *later = m_later.get();
	if (later == nullptr || !later->any.load(std::memory_order_acquire))
		return false;
	std::lock_guard<std::mutex> hold(later->lock);
	return later->holdsBut(type);
}

bool RgfxRingWriter::forwardPost(RgfxForward forward, uint32_t type, const void *message,
                                 uint32_t size, uint64_t *out_seqno, uint32_t *out_status,
                                 const std::function<void(uint64_t)> &beforePublish)
{
	// What postLater() holds goes first: refused where it does not.
	if (!flushLater())
		return false;
	// The kext stamps the seqno; the type and size are the message's own.
	uint8_t stack[256];
	std::unique_ptr<uint8_t[]> heap;
	uint8_t *buf = stack;
	if (size > sizeof(stack)) {
		heap.reset(new uint8_t[size]);
		buf = heap.get();
	}
	std::memcpy(buf, message, size);
	RgfxMsgHeader header = { type, size, 0 };
	std::memcpy(buf, &header, sizeof(header));
	// What the message names (a library's staging chunk) is written before the kext posts it.
	storeFence();
	uint64_t seqno = 0;
	if (!forward(m_forwardContext, buf, size, &seqno, out_status))
		return false;
	if (beforePublish)
		beforePublish(seqno);
	if (out_seqno)
		*out_seqno = seqno;
	return true;
}

bool RgfxRingWriter::tryPostAnswered(uint32_t type, const void *message, uint32_t size,
                                     uint64_t *out_seqno, uint32_t *out_status)
{
	if (!answers())
		return tryPost(type, message, size, out_seqno, out_status);
	if (size < kHeaderBytes || size % kMsgAlign != 0 || size > m_dataSize)
		return false;
	if (out_status)
		*out_status = kRgfxNoAnswer;
	return forwardPost(m_answeredPost, type, message, size, out_seqno, out_status, {});
}

bool RgfxRingWriter::tryPostKnown(uint32_t type, const void *message, uint32_t size,
                                  uint64_t *out_seqno, bool *out_deferred)
{
	*out_deferred = false;
	if (!defers())
		return tryPost(type, message, size, out_seqno);
	if (size < kHeaderBytes || size % kMsgAlign != 0 || size > m_dataSize)
		return false;
	// What postLater() holds goes first.
	if (!flushLater())
		return false;
	std::unique_ptr<uint8_t[]> buf(new uint8_t[size]);
	std::memcpy(buf.get(), message, size);
	RgfxMsgHeader header = { type, size, 0 };
	std::memcpy(buf.get(), &header, sizeof(header));
	storeFence();
	uint64_t seqno = 0;
	if (!m_deferredPost(m_deferredContext, buf.get(), size, &seqno, out_deferred))
		return false;
	if (out_seqno)
		*out_seqno = seqno;
	return true;
}

bool RgfxRingWriter::tryPostShared(uint32_t type, const void *message, uint32_t size,
                                   const std::array<uint8_t, 32> &key, uint64_t *out_seqno,
                                   bool *out_deferred, RgfxPipelineReflection *out_reflection)
{
	*out_deferred = false;
	if (!shares())
		return tryPost(type, message, size, out_seqno);
	if (size < kHeaderBytes || size % kMsgAlign != 0 || size > m_dataSize)
		return false;
	if (!flushLater())
		return false;
	std::unique_ptr<uint8_t[]> buf(new uint8_t[size]);
	std::memcpy(buf.get(), message, size);
	RgfxMsgHeader header = { type, size, 0 };
	std::memcpy(buf.get(), &header, sizeof(header));
	storeFence();
	uint64_t seqno = 0;
	if (!m_sharedPost(m_deferredContext, buf.get(), size, key.data(), &seqno, out_deferred,
	                  out_reflection))
		return false;
	if (out_seqno)
		*out_seqno = seqno;
	return true;
}

bool RgfxRingWriter::awaitAnswer(uint64_t seqno)
{
	return m_await != nullptr && m_await(m_deferredContext, seqno);
}

bool RgfxRingWriter::fits(uint32_t size) const
{
	if (size < kHeaderBytes || size % kMsgAlign != 0)
		return false;
	return m_forward ? size <= m_dataSize : size <= m_dataSize / 2;
}

bool RgfxRingWriter::post(uint32_t type, const void *message, uint32_t size, uint64_t *out_seqno,
                          const std::function<void()> &whileWaiting,
                          const std::function<void(uint64_t)> &beforePublish, bool answered,
                          uint32_t stampAt, RgfxPublishVia *via)
{
	if (!fits(size))
		return false;
	uint32_t sleepUs = 0;
	// Where the host posts room records (SUBMIT_ROOM), a post waits for them.
	RgfxRingRoomEvents *records = m_roomRecords ? m_room.get() : nullptr;
	for (;;) {
		// The device stopped: nothing goes on the ring, which may be gone from the process.
		if (m_room && m_room->stopped())
			return false;
		// The room records so far, read before the look: one that comes after it ends the wait.
		const uint64_t seen = records ? records->seen() : 0;
		if (tryPost(type, message, size, out_seqno, nullptr, beforePublish, answered, stampAt, via))
			return true;
		if (via != nullptr && via->refused)
			return false;
		// Where the host posts room records, it is told a post waits, then the ring is looked
		// at once more: either this look finds what the host took, or the host's next take finds
		// the flag and posts a record.
		if (records) {
			store32(m_header + kProducerWaiting, 1);
			fullFence();
			if (tryPost(type, message, size, out_seqno, nullptr, beforePublish, answered, stampAt,
			            via))
				return true;
			if (via != nullptr && via->refused)
				return false;
		}
		// The host takes the ring on a thread of its own: make sure it is awake, then let it.
		if (m_doorbell && (sleepUs == 0 || load32(m_header + kConsumerIdle) == RGFX_CONSUMER_ASLEEP))
			m_doorbell(m_doorbellContext, m_ringId);
		if (whileWaiting)
			whileWaiting();
		sleepUs = sleepUs == 0 ? 20 : std::min<uint32_t>(sleepUs * 2, 1000);
		const auto from = std::chrono::steady_clock::now();
		bool byRecord = false;
		if (records)
			byRecord = records->waitPast(
			    seen, std::chrono::microseconds(whileWaiting ? sleepUs : kRoomBackstopUs));
		else if (m_room)
			m_room->waitPast(m_room->seen(), std::chrono::microseconds(sleepUs)); // or the stop
		else
			std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
		noteSleep(from, byRecord);
	}
}

void RgfxRingWriter::noteSleep(std::chrono::steady_clock::time_point from, bool byRecord)
{
	const auto to = std::chrono::steady_clock::now();
	const auto ns = [](std::chrono::steady_clock::duration d) {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
	};
	RgfxRingRoomSleeps seen;
	{
		std::lock_guard<std::mutex> hold(m_sleepsLock);
		if (!m_sleeps.note(ns(to - from), byRecord, ns(to.time_since_epoch()), kSleepsLogNs))
			return;
		seen = m_sleeps;
	}
	logSleeps(seen);
}

void RgfxRingWriter::logSleeps(const RgfxRingRoomSleeps &seen) const
{
	os_log(rgfxLog(),
	       "RGFX: ring %u room: %llu sleeps (%llu ended by a SUBMIT_ROOM record), %llu us asleep "
	       "in all, %llu us at most",
	       m_ringId, seen.sleeps, seen.woken, seen.sleptNs / 1000, seen.mostNs / 1000);
}

bool RgfxRingWriter::tryPost(uint32_t type, const void *message, uint32_t size, uint64_t *out_seqno,
                             uint32_t *out_status,
                             const std::function<void(uint64_t)> &beforePublish, bool answered,
                             uint32_t stampAt, RgfxPublishVia *via)
{
	if (size < kHeaderBytes || size % kMsgAlign != 0 || size > m_dataSize)
		return false;
	if (out_status)
		*out_status = kRgfxNoAnswer;

	if (m_forward)
		return forwardPost(m_forward, type, message, size, out_seqno, out_status, beforePublish);

	std::lock_guard<std::mutex> guard(m_lock);

	uint64_t used = m_produced - load64(m_header + kConsumer);
	uint32_t offset = static_cast<uint32_t>(m_produced) & m_mask;
	uint32_t tail = m_dataSize - offset;
	// A message never wraps: pad the bytes left before the ring's end when the
	// message would not fit there.
	uint32_t pad = tail < size ? tail : 0;
	if (used > m_dataSize || static_cast<uint64_t>(m_dataSize) - used < static_cast<uint64_t>(pad) + size)
		return false;

	// Where it goes back to, should the held before it be refused (`via`).
	const uint64_t producedBefore = m_produced;
	if (pad) {
		// A pad is a type-0 message covering the bytes left (8 or more); its
		// seqno is not written.
		uint32_t padHeader[2] = { RGFX_MSG_PAD, pad };
		writeBytes(m_data, offset, padHeader, sizeof(padHeader));
		m_produced += pad;
		offset = 0;
	}

	uint64_t seqno = m_nextSeqno++;
	// Copy the caller's payload, then stamp the header over its first 16 bytes.
	writeBytes(m_data, offset, message, size);
	RgfxMsgHeader header = { type, size, seqno };
	writeBytes(m_data, offset, &header, sizeof(header));
	m_produced += size;
	if (beforePublish)
		beforePublish(seqno);
	// The message's posted time, the last write before the publish (GUEST_TIMES).
	if (stampAt != 0 && stampAt % 8 == 0 && stampAt <= size - sizeof(uint64_t)) {
		const uint64_t now = rgfxGuestClockNs();
		writeBytes(m_data, offset + stampAt, &now, sizeof(now));
	}

	storeFence();
	if (via != nullptr && via->control != nullptr) {
		// The held messages go first, and the kext publishes this ring after them, as below: one
		// call where two were made (the held, then the doorbell).
		const RgfxQueuePublish publish = {via->queue, m_produced, answered,
		                                  answered && m_doorbellAsks};
		switch (via->control->flushPublishing(publish, RGFX_CMD_OBJECT_DESTROY)) {
		case RgfxHeldPublish::kPublished:
			if (out_seqno)
				*out_seqno = seqno;
			return true;
		case RgfxHeldPublish::kRefused:
			// A held message the buffer may name never went (RgfxSerializer::postHeldCreates): the
			// buffer comes off the ring unseen, and fails.
			m_produced = producedBefore;
			m_nextSeqno = seqno;
			via->refused = true;
			return false;
		case RgfxHeldPublish::kLeft:
			break;
		}
	}
	store64(m_header + kProducer, m_produced);
	fullFence();
	// A walking host comes back to the ring by itself: it is rung only for what it answers in
	// the doorbell's write, which the write names apart where the host takes that.
	const uint32_t idle = load32(m_header + kConsumerIdle);
	if (m_doorbell && (idle == RGFX_CONSUMER_ASLEEP || (idle == RGFX_CONSUMER_WALKING && answered)))
		m_doorbell(m_doorbellContext,
		           answered && m_doorbellAsks ? m_ringId | RGFX_DOORBELL_ASKS : m_ringId);

	if (out_seqno)
		*out_seqno = seqno;
	return true;
}
