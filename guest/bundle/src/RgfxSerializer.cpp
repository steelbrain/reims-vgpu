/*
 * RgfxSerializer: building each object-lifecycle wire message and posting it on
 * the control ring (RgfxSerializer.hpp).
 */

#include "RgfxSerializer.hpp"
#include "RgfxCaps.hpp"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"

#include "RgfxIcbSlotTable.hpp"
#include "RgfxKextMessage.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <vector>

namespace {

/// The f32 bits of `value`, as the wire stores a float field.
uint32_t floatBits(float value)
{
	uint32_t bits;
	std::memcpy(&bits, &value, sizeof(bits));
	return bits;
}

/// `n` rounded up to a multiple of 8, as every ring message's size is.
uint64_t roundUp8(uint64_t n)
{
	return (n + 7) & ~static_cast<uint64_t>(7);
}

/// Appends to `tail`, what follows the fixed `head` bytes of a message, and answers the offset of
/// what it appended from the message's start.
struct TailAppend {
	uint32_t head;
	std::vector<uint8_t> &tail;

	uint32_t operator()(const void *data, size_t n) const
	{
		const uint32_t at = static_cast<uint32_t>(head + tail.size());
		if (n != 0) {
			const uint8_t *b = static_cast<const uint8_t *>(data);
			tail.insert(tail.end(), b, b + n);
		}
		return at;
	}

	/// Appends the `count` items at `items`, setting `at` to their offset and `n` to their count.
	template <typename T>
	void run(const T *items, uint32_t count, uint32_t &at, uint32_t &n) const
	{
		at = (*this)(items, size_t(count) * sizeof(T));
		n = count;
	}

	/// Appends the bytes of `name`, a C string or null, setting `at` to their offset and `len` to
	/// their count.
	void name(const char *name, uint32_t &at, uint32_t &len) const
	{
		run(name, name != nullptr ? static_cast<uint32_t>(std::strlen(name)) : 0, at, len);
	}
};

/// The message of `type` of the `head_n` bytes at `head` and `tail` after them, zeros to a multiple
/// of 8; empty, and logged, where it is longer than any message may be (RGFX_MESSAGE_IN_BLOCK_MAX).
/// One too large for the control ring goes in a block (RgfxKextMessage).
std::vector<uint8_t> wholeMessage(uint32_t type, const void *head, uint32_t head_n,
                                  const std::vector<uint8_t> &tail)
{
	const uint64_t total = roundUp8(head_n + tail.size());
	if (total > RGFX_MESSAGE_IN_BLOCK_MAX) {
		rgfxLogUnsent(type, total, "it is larger than any message may be");
		return {};
	}
	std::vector<uint8_t> message(static_cast<size_t>(total), 0);
	std::memcpy(message.data(), head, head_n);
	if (!tail.empty())
		std::memcpy(message.data() + head_n, tail.data(), tail.size());
	return message;
}

/// wholeMessage of `msg` with its header stamped, as a question to the device goes (`ask`).
template <typename Msg>
std::vector<uint8_t> wholeQuestion(uint32_t type, Msg &msg, const std::vector<uint8_t> &tail)
{
	msg.header.type = type;
	msg.header.size = static_cast<uint32_t>(roundUp8(sizeof(msg) + tail.size()));
	return wholeMessage(type, &msg, sizeof(msg), tail);
}

} // namespace

uint64_t RgfxRetireGate::committed()
{
	std::lock_guard<std::mutex> hold(m_lock);
	const uint64_t serial = ++m_last;
	m_inFlight.insert(serial);
	return serial;
}

void RgfxRetireGate::completed(uint64_t serial)
{
	std::vector<std::function<void()>> run;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_inFlight.erase(serial);
		// Each give-back stamped below the oldest buffer still in flight waited for none of it.
		const uint64_t oldest = m_inFlight.empty() ? UINT64_MAX : *m_inFlight.begin();
		auto end = m_held.lower_bound(oldest);
		for (auto it = m_held.begin(); it != end; ++it)
			run.push_back(std::move(it->second));
		m_held.erase(m_held.begin(), end);
	}
	// Out of the lock: what a give-back lets go of may destroy more objects, whose give-backs
	// come here.
	for (auto &after : run)
		after();
}

uint64_t RgfxRetireGate::stamp() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_last;
}

void RgfxRetireGate::release(uint64_t stamp, std::function<void()> after)
{
	bool waits = false;
	size_t logPeak = 0;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		waits = !m_closed && !m_inFlight.empty() && *m_inFlight.begin() <= stamp;
		if (waits) {
			m_held.emplace(stamp, std::move(after));
			if (m_held.size() > m_peak) {
				m_peak = m_held.size();
				// The context ends only with its process: each power of two from 64 the peak
				// reaches is logged then, as well as the peak at the end.
				if (m_peak >= 64 && (m_peak & (m_peak - 1)) == 0)
					logPeak = m_peak;
			}
		}
	}
	if (!waits) {
		if (after)
			after();
		return;
	}
	if (logPeak != 0)
		os_log(rgfxLog(),
		       "RGFX: %zu destroys' give-backs wait at once for the command buffers committed "
		       "before them",
		       logPeak);
}

void RgfxRetireGate::close()
{
	std::multimap<uint64_t, std::function<void()>> run;
	size_t peak = 0;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (m_closed)
			return;
		m_closed = true;
		run.swap(m_held);
		peak = m_peak;
	}
	for (auto &held : run)
		held.second();
	if (peak != 0)
		os_log(rgfxLog(),
		       "RGFX: the context's end: at most %zu destroys' give-backs waited at once for the "
		       "command buffers committed before them",
		       peak);
}

size_t RgfxRetireGate::held() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_held.size();
}

size_t RgfxRetireGate::peak() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_peak;
}

RgfxSerializer::RgfxSerializer(RgfxRingWriter &control, RgfxIdSpace &ids)
    : m_control(control), m_ids(ids), m_writes(std::make_shared<WaitingWrites>())
{
	m_writes->control = &m_control;
}

RgfxSerializer::~RgfxSerializer()
{
	// The timer may fire after: it finds no route, and posts nothing.
	{
		std::lock_guard<std::mutex> lock(m_writes->lock);
		m_writes->control = nullptr;
	}
	m_retires.close();
}

RgfxCreated RgfxSerializer::createQueue(uint64_t submit_offset, uint64_t complete_offset,
                                        uint32_t submit_data_size, uint32_t complete_data_size,
                                        uint32_t max_command_buffer_count)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxQueueCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.submit_offset = submit_offset;
	msg.complete_offset = complete_offset;
	msg.submit_data_size = submit_data_size;
	msg.complete_data_size = complete_data_size;
	if (m_queueOpen != nullptr) {
		uint32_t granted = 0;
		out.posted = m_queueOpen(m_queueOpenContext, msg, max_command_buffer_count, &granted);
		out.queueFlags = out.posted ? granted : 0;
		return out;
	}
	post(RGFX_CMD_QUEUE_CREATE, msg, out);
	return out;
}

void RgfxSerializer::setQueueOpener(QueueOpenFn open, void *context)
{
	m_queueOpen = open;
	m_queueOpenContext = context;
}

void RgfxSerializer::setQueueCloser(QueueCloseFn close, void *context)
{
	m_queueClose = close;
	m_queueCloseContext = context;
}

void RgfxSerializer::setAsker(AskFn ask, void *context)
{
	m_ask = ask;
	m_askContext = context;
}

void RgfxSerializer::setEventSharer(EventShareFn share, EventTakeFn take, void *context)
{
	m_eventShare = share;
	m_eventTake = take;
	m_eventContext = context;
}

uint32_t RgfxSerializer::shareEvent(RgfxObjId event)
{
	return m_eventShare ? m_eventShare(m_eventContext, event) : 0;
}

RgfxCreated RgfxSerializer::takeSharedEvent(uint32_t port, uint64_t *value)
{
	RgfxCreated out = {};
	*value = 0;
	if (!m_eventTake || port == 0)
		return out;
	out.obj_id = m_ids.allocObjId();
	out.posted = m_eventTake(m_eventContext, port, out.obj_id, value);
	return out;
}

size_t RgfxSerializer::SizeKeyHash::operator()(const SizeKey &key) const
{
	uint64_t h = 1469598103934665603ull; // FNV-1a
	for (uint8_t b : key) {
		h ^= b;
		h *= 1099511628211ull;
	}
	return static_cast<size_t>(h);
}

namespace {
// The most shapes heapTextureSizeAndAlign keeps answers of; past it they are dropped and asked
// again. An app sizes a few shapes, over and over.
constexpr size_t kKeptSizes = 4096;
} // namespace

bool RgfxSerializer::heapTextureSizeAndAlign(const RgfxTextureDescriptor &desc, uint64_t *size,
                                             uint64_t *align)
{
	if (m_ask == nullptr)
		return false;
	SizeKey key;
	std::memcpy(key.data(), &desc, sizeof(desc));
	{
		std::lock_guard<std::mutex> guard(m_sizesLock);
		auto it = m_sizes.find(key);
		if (it != m_sizes.end()) {
			*size = it->second.size;
			*align = it->second.align;
			return true;
		}
	}
	RgfxHeapTextureSizeAndAlign msg = {};
	msg.header.type = RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN;
	msg.header.size = sizeof(msg);
	msg.obj_id = m_ids.allocObjId();
	msg.desc = desc;
	RgfxSizeAndAlign answer = {};
	uint32_t length = 0;
	if (!m_ask(m_askContext, &msg, sizeof(msg), &answer, sizeof(answer), &length) ||
	    length < sizeof(answer) || answer.header.type != RGFX_EVT_SIZE_AND_ALIGN ||
	    answer.status != RGFX_STATUS_OK)
		return false;
	*size = answer.size;
	*align = answer.align;
	std::lock_guard<std::mutex> guard(m_sizesLock);
	if (m_sizes.size() >= kKeptSizes)
		m_sizes.clear();
	m_sizes[key] = {answer.size, answer.align};
	return true;
}

// One ARGUMENT_LAYOUT through `ask`: the head, then its tail (the descriptors, or the name and
// the constants), its offsets set as `fill` appends them. Answers the COMPLETE's status, or
// kRgfxNoAnswer.
template <typename Fill>
static uint32_t askArgumentLayout(RgfxSerializer::AskFn ask, void *askContext, RgfxIdSpace &ids,
                                  uint32_t source, uint64_t reply_offset, uint64_t reply_length,
                                  Fill fill)
{
	if (ask == nullptr)
		return kRgfxNoAnswer;
	std::vector<uint8_t> tail;
	TailAppend append{sizeof(RgfxArgumentLayoutQuery), tail};
	RgfxArgumentLayoutQuery msg = {};
	msg.obj_id = ids.allocObjId();
	msg.reply_offset = reply_offset;
	msg.reply_length = reply_length;
	msg.source = source;
	fill(msg, append);
	const std::vector<uint8_t> buf = wholeQuestion(RGFX_CMD_ARGUMENT_LAYOUT, msg, tail);
	if (buf.empty())
		return kRgfxNoAnswer;
	RgfxComplete answer = {};
	uint32_t length = 0;
	if (!ask(askContext, buf.data(), static_cast<uint32_t>(buf.size()), &answer, sizeof(answer),
	         &length) ||
	    length < sizeof(answer) || answer.header.type != RGFX_EVT_COMPLETE)
		return kRgfxNoAnswer;
	return answer.status;
}

uint32_t RgfxSerializer::argumentLayoutOfDescriptors(const RgfxArgumentDescriptor *descriptors,
                                                     uint32_t count, uint64_t reply_offset,
                                                     uint64_t reply_length)
{
	return askArgumentLayout(
	    m_ask, m_askContext, m_ids, RGFX_ARGUMENT_SOURCE_DESCRIPTORS, reply_offset, reply_length,
	    [&](RgfxArgumentLayoutQuery &msg, auto &append) {
		    append.run(descriptors, count, msg.descriptors_offset, msg.count);
	    });
}

uint32_t RgfxSerializer::argumentLayoutOfFunction(RgfxObjId library, const char *entry_point,
                                                  const RgfxFunctionConstant *constants,
                                                  uint32_t constant_count, uint32_t buffer_index,
                                                  uint64_t reply_offset, uint64_t reply_length)
{
	return askArgumentLayout(
	    m_ask, m_askContext, m_ids, RGFX_ARGUMENT_SOURCE_FUNCTION, reply_offset, reply_length,
	    [&](RgfxArgumentLayoutQuery &msg, auto &append) {
		    msg.library_obj_id = library;
		    msg.buffer_index = buffer_index;
		    append.name(entry_point, msg.name_offset, msg.name_len);
		    append.run(constants, constant_count, msg.constants_offset, msg.constant_count);
	    });
}

void RgfxSerializer::destroyQueue(RgfxObjId obj_id)
{
	if (m_queueClose != nullptr) {
		m_queueClose(m_queueCloseContext, obj_id);
		return;
	}
	destroy(obj_id);
}

RgfxCreated RgfxSerializer::createHeap(uint64_t size_bytes, uint32_t options, int32_t heap_type,
                                       uint64_t align)
{
	RgfxCreated out = {};
	// In a Private block where the context takes them (a heap that is not Shared is the GPU's
	// alone), apart from every buffer's, at a multiple of kHeapAddressAlign from the block's first
	// byte. No address left for it: no object, as Metal answers one it cannot place.
	bool elsewhere = false;
	out.gpu_address = m_ids.allocPrivateAddress(RgfxPrivateHolds::Anything, size_bytes, align,
	                                            kHeapAddressAlign, &elsewhere);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxHeapCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = out.gpu_address;
	msg.size_bytes = size_bytes;
	msg.options = RgfxHostResourceOptions(options);
	msg.heap_type = heap_type;
	post(RGFX_CMD_HEAP_CREATE, msg, out);
	return elsewhere ? atHostAddress(out) : out;
}

RgfxCreated RgfxSerializer::createHeapOverHostMemory(uint64_t size_bytes, uint32_t options,
                                                     int32_t heap_type, uint64_t region_offset,
                                                     uint64_t align)
{
	RgfxCreated out = {};
	// No address left for it: no object, as Metal answers one it cannot place.
	out.gpu_address = m_ids.allocAddress(size_bytes, align);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxHeapOverHostMemory msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = out.gpu_address;
	msg.region_offset = region_offset;
	msg.size_bytes = size_bytes;
	msg.options = RgfxHostResourceOptions(options);
	msg.heap_type = heap_type;
	post(RGFX_CMD_HEAP_OVER_HOST_MEMORY, msg, out);
	return regionImported(out);
}

RgfxCreated RgfxSerializer::createHeapOverHostMemoryAtHostAddress(uint64_t size_bytes,
                                                                  uint32_t options,
                                                                  int32_t heap_type,
                                                                  uint64_t region_offset)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxHeapOverHostMemory msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = 0; // the host's own
	msg.region_offset = region_offset;
	msg.size_bytes = size_bytes;
	msg.options = RgfxHostResourceOptions(options);
	msg.heap_type = heap_type;
	post(RGFX_CMD_HEAP_OVER_HOST_MEMORY, msg, out);
	if (!out.posted)
		return out; // the caller sees it refused
	RgfxPagesAnswer answer = {};
	const bool answered = askAddress(out.obj_id, &answer);
	if (answered && answer.status == RGFX_STATUS_OK && answer.gpu_address != 0) {
		out.gpu_address = answer.gpu_address;
		out.sharesAddress = true;
		return out;
	}
	// Refused, or at an address no answer gave: no object, as Metal answers where memory runs
	// out, and `status` the answer's (kRgfxNoAnswer for none).
	destroy(out.obj_id);
	RgfxCreated none = {};
	none.status = answered ? answer.status : kRgfxNoAnswer;
	return none;
}

RgfxCreated RgfxSerializer::createHeapOverPool(uint64_t size_bytes, uint32_t options,
                                               int32_t heap_type, uint64_t pool_offset,
                                               uint64_t align)
{
	RgfxCreated out = {};
	// No address left for it: no object, as for a heap over host memory.
	const uint64_t gpu_address = m_ids.allocAddress(size_bytes, align);
	if (gpu_address == 0)
		return out;
	return createHeapOverPoolAt(size_bytes, options, heap_type, pool_offset, gpu_address);
}

RgfxCreated RgfxSerializer::createHeapOverPoolAt(uint64_t size_bytes, uint32_t options,
                                                 int32_t heap_type, uint64_t pool_offset,
                                                 uint64_t gpu_address)
{
	RgfxCreated out = {};
	out.gpu_address = gpu_address;
	out.obj_id = m_ids.allocObjId();
	out.posted = makeHeapOverPoolAgain(out.obj_id, size_bytes, options, heap_type, pool_offset,
	                                   gpu_address);
	return out;
}

bool RgfxSerializer::makeHeapOverPoolAgain(RgfxObjId heap, uint64_t size_bytes, uint32_t options,
                                           int32_t heap_type, uint64_t pool_offset,
                                           uint64_t gpu_address)
{
	// HEAP_OVER_HOST_MEMORY's message, its region_offset the block's offset in the pool.
	RgfxHeapOverHostMemory msg = {};
	msg.obj_id = heap;
	msg.gpu_address = gpu_address;
	msg.region_offset = pool_offset;
	msg.size_bytes = size_bytes;
	msg.options = RgfxHostResourceOptions(options);
	msg.heap_type = heap_type;
	RgfxCreated out = {};
	post(RGFX_CMD_HEAP_OVER_POOL, msg, out);
	return out.posted;
}

RgfxCreated RgfxSerializer::makeHeapAgain(RgfxObjId heap, uint64_t size_bytes, uint32_t options,
                                          int32_t heap_type)
{
	bool elsewhere = false;
	RgfxCreated out = {};
	out.gpu_address = m_ids.allocPrivateAddress(RgfxPrivateHolds::Anything, size_bytes,
	                                            kDefaultAddressAlign, kHeapAddressAlign, &elsewhere);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = heap;
	RgfxHeapCreate msg = {};
	msg.obj_id = heap;
	msg.gpu_address = out.gpu_address;
	msg.size_bytes = size_bytes;
	msg.options = RgfxHostResourceOptions(options);
	msg.heap_type = heap_type;
	post(RGFX_CMD_HEAP_CREATE, msg, out);
	// Where the host gave no block for it, it says whether it made one, and where (atHostAddress),
	// but the id stays the caller's.
	RgfxPagesAnswer answer = {};
	const bool answered = out.posted && elsewhere && askAddress(heap, &answer);
	if (!out.posted || (answered && answer.status == RGFX_STATUS_REFUSED)) {
		releaseAddress(out.gpu_address);
		return RgfxCreated{};
	}
	if (answered && answer.status == RGFX_STATUS_OK && answer.gpu_address != 0) {
		releaseAddress(out.gpu_address); // nothing lies at the pick
		out.gpu_address = answer.gpu_address;
		out.sharesAddress = true;
	}
	return out;
}

RgfxCreated RgfxSerializer::createBuffer(uint64_t length, uint32_t options, uint64_t align)
{
	RgfxCreated out = {};
	// In a Private block where the context takes them (a buffer the device makes is the GPU's
	// alone). No address left for it: no object, as Metal answers one it cannot place.
	bool elsewhere = false;
	out.gpu_address =
	    m_ids.allocPrivateAddress(RgfxPrivateHolds::Buffers, length, align, 0, &elsewhere);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	// No one waits for it, and it names no block: held where the route batches, as a heap-placed
	// buffer is (postUnwaited).
	RgfxBufferCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = out.gpu_address;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	out.posted = postUnwaited(RGFX_CMD_BUFFER_CREATE, &msg, sizeof(msg), &out.seqno);
	return elsewhere ? atHostAddress(out) : out;
}

RgfxCreated RgfxSerializer::atHostAddress(const RgfxCreated &created)
{
	RgfxPagesAnswer answer = {};
	RgfxCreated out = madeOrNone(created, &answer);
	if (out.obj_id != 0 && answer.status == RGFX_STATUS_OK && answer.gpu_address != 0) {
		// Nothing lies at the pick.
		releaseAddress(out.gpu_address);
		out.gpu_address = answer.gpu_address;
		out.sharesAddress = true;
	}
	return out;
}

RgfxCreated RgfxSerializer::madeOrNone(const RgfxCreated &created, RgfxPagesAnswer *answer)
{
	*answer = {};
	// One not posted, the caller gives back (refused).
	if (!created.posted)
		return created;
	if (!askAddress(created.obj_id, answer)) {
		*answer = {};
		return created;
	}
	if (answer->status != RGFX_STATUS_REFUSED)
		return created;
	destroy(created.obj_id, [this, address = created.gpu_address, id = created.resource_id] {
		releaseAddress(address);
		releaseResourceId(id);
	});
	return RgfxCreated{};
}

RgfxCreated RgfxSerializer::madeOverBytes(const RgfxCreated &created, bool asked)
{
	if (!asked || !makesMayCopyBack())
		return created;
	RgfxPagesAnswer answer = {};
	return madeOrNone(created, &answer);
}

RgfxCreated RgfxSerializer::regionImported(const RgfxCreated &created)
{
	if (m_pagesLater)
		return created; // an import there writes nothing
	RgfxPagesAnswer answer = {};
	return madeOrNone(created, &answer);
}

RgfxCreated RgfxSerializer::asTold(const RgfxCreated &created, uint64_t bytes)
{
	bytes = std::max<uint64_t>(bytes, 1);
	// The word is as old as the process's last batch, or another host's after a resume: a large
	// texture's own batch, which would go within a millisecond, goes now and brings it anew.
	if (bytes >= kFreshRoomBytes)
		(void)m_control.flushLater();
	const uint32_t told = m_memoryRoom.load(std::memory_order_relaxed);
	const uint64_t unasked =
	    m_texturesUnasked.fetch_add(bytes, std::memory_order_relaxed) + bytes;
	if (told == 0 || unasked <= (uint64_t{told} - 1) << 19)
		return created;
	m_texturesUnasked.store(0, std::memory_order_relaxed);
	RgfxPagesAnswer answer = {};
	return madeOrNone(created, &answer);
}

RgfxCreated RgfxSerializer::createBufferOverHostMemory(uint64_t length, uint32_t options,
                                                       uint64_t region_offset, uint64_t align)
{
	return regionImported(postBufferOverHostMemory(length, options, region_offset, align));
}

RgfxCreated RgfxSerializer::createBufferOverImportedMemory(uint64_t length, uint32_t options,
                                                           uint64_t region_offset)
{
	return postBufferOverHostMemory(length, options, region_offset, kDefaultAddressAlign);
}

RgfxCreated RgfxSerializer::postBufferOverHostMemory(uint64_t length, uint32_t options,
                                                     uint64_t region_offset, uint64_t align)
{
	RgfxCreated out = {};
	// No address left for it: no object, as Metal answers one it cannot place.
	out.gpu_address = m_ids.allocAddress(length, align);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxBufferOverHostMemory msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = out.gpu_address;
	msg.region_offset = region_offset;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	post(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createBufferOverHostMemoryAtHostAddress(uint64_t length,
                                                                    uint32_t options,
                                                                    uint64_t region_offset)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxBufferOverHostMemory msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = 0; // the host's own
	msg.region_offset = region_offset;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	post(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, msg, out);
	return regionImported(out);
}

RgfxCreated RgfxSerializer::createBufferOverSurfacePages(uint64_t length, uint32_t options,
                                                         uint64_t block_offset,
                                                         uint64_t block_size)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxBufferOverSurfacePages msg = {};
	msg.obj_id = out.obj_id;
	msg.block_offset = block_offset;
	msg.block_size = block_size;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	post(RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createManagedBuffer(RgfxObjId cpu_buffer, uint64_t length,
                                                uint32_t options, uint64_t zeroFrom,
                                                uint64_t align, uint64_t offset,
                                                uint64_t copy_address)
{
	RgfxCreated out = {};
	if (length > UINT64_MAX - offset)
		return out;
	if (m_managedAtCopy) {
		// Its bytes are its CPU copy's, at the copy's address: no pick of its own.
		if (copy_address == 0 || copy_address < offset)
			return out;
		out.gpu_address = copy_address - offset;
		out.sharesAddress = true;
	} else {
		// The GPU copy's address, in a Private block where the context takes them, the pick
		// holding the span from `offset` before it; no address left for it: no object, as for
		// a buffer over host memory.
		out.gpu_address =
		    m_ids.allocPrivateAddress(RgfxPrivateHolds::Buffers, length + offset, align);
		if (out.gpu_address == 0)
			return out;
	}
	postManagedBuffer(&out, cpu_buffer, length, options, zeroFrom, out.gpu_address + offset);
	return out;
}

RgfxCreated RgfxSerializer::createManagedBufferLater(RgfxObjId cpu_buffer, uint64_t length,
                                                     uint32_t options, uint64_t zeroFrom)
{
	RgfxCreated out = {};
	out.sharesAddress = true;
	postManagedBuffer(&out, cpu_buffer, length, options, zeroFrom, 0);
	return out;
}

void RgfxSerializer::postManagedBuffer(RgfxCreated *out, RgfxObjId cpu_buffer, uint64_t length,
                                       uint32_t options, uint64_t zeroFrom, uint64_t gpu_address)
{
	out->obj_id = m_ids.allocObjId();
	RgfxManagedBufferCreateWhole msg = {};
	msg.create.obj_id = out->obj_id;
	msg.create.gpu_address = gpu_address;
	msg.create.cpu_buffer_obj_id = cpu_buffer;
	msg.create.length = length;
	msg.create.options = RgfxHostResourceOptions(options);
	msg.zero.zero_from = zeroFrom < length ? zeroFrom : length;
	out->posted = postUnwaited(RGFX_CMD_MANAGED_BUFFER_CREATE, &msg, sizeof(msg), &out->seqno);
}

RgfxCreated RgfxSerializer::createBufferOverPages(uint64_t length, uint32_t options,
                                                  uint64_t block_offset, uint64_t block_size,
                                                  uint64_t offset)
{
	RgfxCreated out = {};
	// The pick holds the span from the page the buffer starts in. No address left for it: no
	// object, as Metal answers one it cannot place.
	if (length > UINT64_MAX - offset)
		return out;
	out.gpu_address = m_ids.allocAddress(length + offset, kDefaultAddressAlign);
	if (out.gpu_address == 0)
		return out;
	out.obj_id = m_ids.allocObjId();
	postBufferOverPages(out, length, options, block_offset, block_size, offset);
	return out;
}

RgfxCreated RgfxSerializer::createBufferOverPagesAt(uint64_t length, uint32_t options,
                                                    uint64_t block_offset, uint64_t block_size,
                                                    uint64_t offset, uint64_t gpu_address)
{
	RgfxCreated out = {};
	if (gpu_address == 0 || length > UINT64_MAX - offset ||
	    gpu_address > UINT64_MAX - (length + offset))
		return out;
	out.gpu_address = gpu_address;
	out.obj_id = m_ids.allocObjId();
	postBufferOverPages(out, length, options, block_offset, block_size, offset);
	return out;
}

RgfxCreated RgfxSerializer::createBufferOverPagesLater(uint64_t length, uint32_t options,
                                                       uint64_t block_offset,
                                                       uint64_t block_size, uint64_t offset)
{
	RgfxCreated out = {};
	if (length > UINT64_MAX - offset)
		return out;
	out.obj_id = m_ids.allocObjId();
	postBufferOverPages(out, length, options, block_offset, block_size, offset);
	// Over the app's pages it takes no memory; a copy of them, which the host makes where its GPU
	// takes no import of them, does.
	const uint32_t told = m_memoryRoom.load(std::memory_order_relaxed);
	if (told == 0 || length <= (uint64_t{told} - 1) << 20)
		return out;
	RgfxPagesAnswer answer = {};
	return madeOrNone(out, &answer);
}

uint64_t RgfxSerializer::pagesBufferAddress(RgfxObjId buffer)
{
	RgfxPagesAnswer answer = {};
	if (!askAddress(buffer, &answer) || answer.status != RGFX_STATUS_OK)
		return 0;
	return answer.gpu_address;
}

bool RgfxSerializer::askAddress(RgfxObjId object, RgfxPagesAnswer *answer)
{
	// The ask does not go through the control ring's writer: the create it asks about may be held.
	if (m_ask == nullptr || !m_control.flushLater())
		return false;
	RgfxPagesBufferAddress msg = {};
	msg.header.type = RGFX_CMD_PAGES_BUFFER_ADDRESS;
	msg.header.size = sizeof(msg);
	msg.obj_id = object;
	uint32_t length = 0;
	return m_ask(m_askContext, &msg, sizeof(msg), answer, sizeof(*answer), &length) &&
	       length >= sizeof(*answer) && answer->header.type == RGFX_EVT_COMPLETE;
}

bool RgfxSerializer::managedTexturePlace(RgfxObjId texture, bool *over)
{
	*over = false;
	// The ask does not go through the control ring's writer: the create it asks about may be held.
	if (m_ask == nullptr || !m_control.flushLater())
		return false;
	RgfxManagedTexturePlace msg = {};
	msg.header.type = RGFX_CMD_MANAGED_TEXTURE_PLACE;
	msg.header.size = sizeof(msg);
	msg.obj_id = texture;
	RgfxComplete answer = {};
	uint32_t length = 0;
	if (!m_ask(m_askContext, &msg, sizeof(msg), &answer, sizeof(answer), &length) ||
	    length < sizeof(answer) || answer.header.type != RGFX_EVT_COMPLETE)
		return false;
	*over = answer.status == RGFX_STATUS_OK;
	return true;
}

void RgfxSerializer::postBufferOverPages(RgfxCreated &out, uint64_t length, uint32_t options,
                                         uint64_t block_offset, uint64_t block_size,
                                         uint64_t offset)
{
	RgfxBufferOverPages msg = {};
	msg.obj_id = out.obj_id;
	// 0, the host's address, where the create picked none (createBufferOverPagesLater).
	msg.gpu_address = out.gpu_address != 0 ? out.gpu_address + offset : 0;
	msg.block_offset = block_offset;
	msg.block_size = block_size;
	msg.offset = offset;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	post(RGFX_CMD_BUFFER_OVER_PAGES, msg, out);
}

RgfxCreated RgfxSerializer::createBufferAtOffset(RgfxObjId heap, uint64_t offset, uint64_t length,
                                                 uint32_t options)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();
	out.posted = postBufferAtOffset(out.obj_id, heap, offset, length, options, &out.seqno);
	return out;
}

bool RgfxSerializer::makeBufferAtOffsetAgain(RgfxObjId buffer, RgfxObjId heap, uint64_t offset,
                                             uint64_t length, uint32_t options)
{
	uint64_t seqno = 0;
	return postBufferAtOffset(buffer, heap, offset, length, options, &seqno);
}

bool RgfxSerializer::postBufferAtOffset(RgfxObjId buffer, RgfxObjId heap, uint64_t offset,
                                        uint64_t length, uint32_t options, uint64_t *seqno)
{
	// A heap-placed buffer's address is the heap's plus the offset; the host
	// derives it from the heap it pinned, so none is sent.
	RgfxBufferAtOffset msg = {};
	msg.obj_id = buffer;
	msg.heap_obj_id = heap;
	msg.offset = offset;
	msg.length = length;
	msg.options = RgfxHostResourceOptions(options);
	return postUnwaited(RGFX_CMD_BUFFER_AT_OFFSET, &msg, sizeof(msg), seqno);
}

bool RgfxSerializer::postUnwaited(uint32_t type, const void *message, uint32_t size,
                                  uint64_t *out_seqno)
{
	return m_control.batches() ? m_control.postLater(type, message, size)
	                           : m_control.tryPost(type, message, size, out_seqno);
}

void RgfxSerializer::releaseResourceId(uint64_t resource_id)
{
	m_ids.freeResourceId(resource_id);
}

void RgfxSerializer::releaseAddress(uint64_t gpu_address)
{
	m_ids.freeAddress(gpu_address);
}

bool RgfxSerializer::refused(const RgfxCreated &created)
{
	if (created.posted)
		return false;
	if (!created.sharesAddress)
		m_ids.freeAddress(created.gpu_address);
	m_ids.freeResourceId(created.resource_id);
	return true;
}

RgfxCreated RgfxSerializer::createTexture(const RgfxTextureDescriptor &desc, RgfxObjId heap,
                                          uint64_t heap_offset, uint64_t align, uint64_t span)
{
	RgfxCreated out = {};
	// Device-placed: a picked GPU address, its range the texture's bytes; heap_obj_id stays 0. No
	// address left for it: no object, as for a heap.
	if (heap == RGFX_OBJ_NONE) {
		out.gpu_address = m_ids.allocAddress(std::max<uint64_t>(span, 1), align);
		if (out.gpu_address == 0)
			return out;
	}
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0) {
		m_ids.freeAddress(out.gpu_address);
		return RgfxCreated{};
	}
	out.obj_id = m_ids.allocObjId();

	RgfxTextureCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.resource_id = out.resource_id;
	msg.desc = desc;
	msg.gpu_address = out.gpu_address;
	if (heap != RGFX_OBJ_NONE) {
		msg.heap_obj_id = heap;
		msg.heap_offset = heap_offset;
	}
	out.posted = postUnwaited(RGFX_CMD_TEXTURE_CREATE, &msg, sizeof(msg), &out.seqno);
	// One placed in a heap takes the heap's memory.
	return heap == RGFX_OBJ_NONE ? asTold(out, span) : out;
}

bool RgfxSerializer::bufferDidModifyRange(RgfxObjId buffer, uint64_t location, uint64_t length)
{
	RgfxBufferDidModifyRange msg = {};
	msg.obj_id = buffer;
	msg.location = location;
	msg.length = length;
	return postWrite(buffer, RGFX_CMD_BUFFER_DID_MODIFY_RANGE, &msg, sizeof(msg), true);
}

bool RgfxSerializer::textureDidModifyData(RgfxObjId texture,
                                          const RgfxTextureDidModifyDataCause &cause)
{
	RgfxModifiedTextureMessage msg = {};
	msg.modified.obj_id = texture;
	if (!m_textureCreator)
		return postWrite(texture, RGFX_CMD_TEXTURE_DID_MODIFY_DATA, &msg.modified,
		                 sizeof(msg.modified));
	msg.cause = cause;
	return postWrite(texture, RGFX_CMD_TEXTURE_DID_MODIFY_DATA, &msg, sizeof(msg));
}

namespace {

// Whether a write of `type` is a note: it has the host copy the CPU copy's bytes as they are when
// it takes it, so a second equal to one waiting brings nothing more.
bool rgfxWriteIsNote(uint32_t type)
{
	return type == RGFX_CMD_BUFFER_DID_MODIFY_RANGE || type == RGFX_CMD_TEXTURE_REPLACE_REGION ||
	       type == RGFX_CMD_TEXTURE_DID_MODIFY_DATA;
}

} // namespace

bool RgfxSerializer::postWrite(RgfxObjId obj, uint32_t type, const void *message, uint32_t size,
                               bool unwaited)
{
	if (tryWrite(type, message, size, unwaited))
		return true;
	waitWrite(obj, type, message, size);
	return false;
}

bool RgfxSerializer::tryWrite(uint32_t type, const void *message, uint32_t size, bool unwaited)
{
	if (rgfxWriteIsNote(type))
		m_owedTakes.settle();
	if (m_writes->waiting.load(std::memory_order_acquire) && !postWaitingWrites())
		return false;
	uint64_t seqno = 0;
	return unwaited ? postUnwaited(type, message, size, &seqno)
	                : m_control.tryPost(type, message, size, &seqno);
}

void RgfxSerializer::waitWrite(RgfxObjId obj, uint32_t type, const void *message, uint32_t size)
{
	WaitingWrites &w = *m_writes;
	const uint8_t *bytes = static_cast<const uint8_t *>(message);
	bool lost = false, stopped = false;
	{
		std::lock_guard<std::mutex> lock(w.lock);
		stopped = w.stopped;
		const bool equal =
		    rgfxWriteIsNote(type) &&
		    std::any_of(w.writes.begin(), w.writes.end(), [&](const WaitingWrite &n) {
			    return n.type == type && n.bytes.size() == size &&
			           std::memcmp(n.bytes.data() + sizeof(RgfxMsgHeader),
			                       bytes + sizeof(RgfxMsgHeader), size - sizeof(RgfxMsgHeader)) == 0;
		    });
		if (!stopped && !equal) {
			if (w.writes.size() < kMaxWaitingWrites && w.bytes + size <= kMaxWaitingWriteBytes) {
				w.writes.push_back({obj, type, std::vector<uint8_t>(bytes, bytes + size)});
				w.bytes += size;
			} else {
				lost = w.lost = true;
			}
		}
		w.waiting.store(true, std::memory_order_release);
		if (!stopped && !w.armed && !w.writes.empty())
			armWriteRetry();
	}
	// None waits once the device stopped: every command buffer fails from then on.
	if (stopped)
		return;
	static char site, lostSite;
	if (lost && rgfxLogFirst(&lostSite))
		std::fprintf(stderr,
		             "RGFX: a write (message type %u) into 0x%llx was lost behind the writes "
		             "waiting (at most %zu, %zu bytes): every command buffer committed from now on "
		             "fails\n",
		             type, static_cast<unsigned long long>(obj), kMaxWaitingWrites,
		             kMaxWaitingWriteBytes);
	else if (!lost && rgfxLogFirst(&site, type))
		std::fprintf(stderr,
		             "RGFX: a write (message type %u) into 0x%llx was not posted: it waits, and "
		             "the command buffers committed until it goes fail\n",
		             type, static_cast<unsigned long long>(obj));
}

bool RgfxSerializer::WaitingWrites::postLocked()
{
	while (!writes.empty()) {
		if (stopped || control == nullptr)
			return false;
		const WaitingWrite &n = writes.front();
		uint64_t seqno = 0;
		if (!control->tryPost(n.type, n.bytes.data(), static_cast<uint32_t>(n.bytes.size()),
		                      &seqno))
			return false;
		bytes -= n.bytes.size();
		writes.pop_front();
	}
	if (lost || stopped)
		return false;
	waiting.store(false, std::memory_order_release);
	return true;
}

bool RgfxSerializer::postWaitingWrites()
{
	if (!m_writes->waiting.load(std::memory_order_acquire))
		return true;
	std::lock_guard<std::mutex> lock(m_writes->lock);
	return m_writes->postLocked();
}

bool RgfxSerializer::writesQueued()
{
	if (!m_writes->waiting.load(std::memory_order_acquire))
		return false;
	std::lock_guard<std::mutex> lock(m_writes->lock);
	return !m_writes->writes.empty();
}

void RgfxSerializer::stopWaitingWrites()
{
	std::lock_guard<std::mutex> lock(m_writes->lock);
	m_writes->stopped = true;
	m_writes->writes.clear();
	m_writes->bytes = 0;
	m_writes->waiting.store(true, std::memory_order_release);
}

void RgfxSerializer::forgetWaitingWrites(RgfxObjId obj)
{
	if (!m_writes->waiting.load(std::memory_order_acquire))
		return;
	WaitingWrites &w = *m_writes;
	std::lock_guard<std::mutex> lock(w.lock);
	for (auto it = w.writes.begin(); it != w.writes.end();) {
		if (it->obj == obj) {
			w.bytes -= it->bytes.size();
			it = w.writes.erase(it);
		} else {
			++it;
		}
	}
	if (w.writes.empty() && !w.lost && !w.stopped)
		w.waiting.store(false, std::memory_order_release);
}

void RgfxSerializer::armWriteRetry()
{
	m_writes->armed = true;
	dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(kWriteRetryNs)),
	                 dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
	                 new std::shared_ptr<WaitingWrites>(m_writes), &retryWaitingWrites);
}

void RgfxSerializer::retryWaitingWrites(void *context)
{
	std::unique_ptr<std::shared_ptr<WaitingWrites>> held(
	    static_cast<std::shared_ptr<WaitingWrites> *>(context));
	WaitingWrites &w = **held;
	std::lock_guard<std::mutex> lock(w.lock);
	w.armed = false;
	if (w.postLocked() || w.stopped || w.control == nullptr || w.writes.empty())
		return;
	// Refused again: another try a turn later.
	w.armed = true;
	dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(kWriteRetryNs)),
	                 dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), held.release(),
	                 &retryWaitingWrites);
}

bool RgfxSerializer::bufferEscaped(RgfxObjId buffer, uint32_t kind)
{
	RgfxBufferEscaped msg = {};
	msg.obj_id = buffer;
	msg.kind = kind;
	uint64_t seqno = 0;
	return postUnwaited(RGFX_CMD_BUFFER_ESCAPED, &msg, sizeof(msg), &seqno);
}

RgfxCreated RgfxSerializer::createManagedTexture(const RgfxTextureDescriptor &desc,
                                                 RgfxObjId cpu_buffer, uint32_t bytes_per_block,
                                                 uint32_t block_width, uint32_t block_height,
                                                 uint32_t flags, uint64_t align, uint64_t span)
{
	RgfxCreated out = {};
	// The GPU copy's address; no address left for it: no object, as for a device-placed texture.
	out.gpu_address = m_ids.allocAddress(std::max<uint64_t>(span, 1), align);
	if (out.gpu_address == 0)
		return out;
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0) {
		m_ids.freeAddress(out.gpu_address);
		return RgfxCreated{};
	}
	out.obj_id = m_ids.allocObjId();

	RgfxManagedTextureCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.gpu_address = out.gpu_address;
	msg.resource_id = out.resource_id;
	msg.cpu_buffer_obj_id = cpu_buffer;
	msg.bytes_per_block = bytes_per_block;
	msg.block_width = block_width;
	msg.block_height = block_height;
	msg.flags = flags;
	msg.desc = desc;
	out.posted = postUnwaited(RGFX_CMD_MANAGED_TEXTURE_CREATE, &msg, sizeof(msg), &out.seqno);
	return asTold(out, span);
}

bool RgfxSerializer::textureReplaceRegion(RgfxObjId texture, uint32_t level, uint32_t slice,
                                          const uint32_t origin[3], const uint32_t size[3])
{
	RgfxTextureReplaceRegion msg = {};
	msg.obj_id = texture;
	msg.level = level;
	msg.slice = slice;
	for (int i = 0; i < 3; i++) {
		msg.origin[i] = origin[i];
		msg.size[i] = size[i];
	}
	return postWrite(texture, RGFX_CMD_TEXTURE_REPLACE_REGION, &msg, sizeof(msg));
}

RgfxCreated RgfxSerializer::createTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
                                                    uint64_t bytes_per_row,
                                                    const RgfxTextureDescriptor &desc,
                                                    const RgfxTextureFromBufferCreator &creator,
                                                    bool answered, bool asked)
{
	RgfxCreated out = {};
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxCreatorTextureMessage msg = {};
	msg.texture.obj_id = out.obj_id;
	msg.texture.resource_id = out.resource_id;
	msg.texture.buffer_obj_id = buffer;
	msg.texture.offset = offset;
	msg.texture.bytes_per_row = bytes_per_row;
	msg.texture.desc = desc;
	msg.creator = creator;
	// The creator where the kext took TEXTURE_CREATOR; the struct alone otherwise, as before it.
	const uint32_t size = m_textureCreator ? sizeof(msg) : sizeof(msg.texture);
	out.posted = answered ? m_control.tryPostAnswered(RGFX_CMD_TEXTURE_FROM_BUFFER, &msg, size,
	                                                  &out.seqno, &out.status)
	                      : m_control.tryPost(RGFX_CMD_TEXTURE_FROM_BUFFER, &msg, size, &out.seqno);
	return madeOverBytes(out, asked);
}

RgfxCreated RgfxSerializer::createSharedTexture(const RgfxTextureDescriptor &desc, uint64_t span)
{
	RgfxCreated out = takeTextureIds();
	if (out.resource_id == 0)
		return out;
	RgfxSharedTextureCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.resource_id = out.resource_id;
	msg.desc = desc;
	post(RGFX_CMD_SHARED_TEXTURE_CREATE, msg, out);
	return asTold(out, span);
}

RgfxCreated RgfxSerializer::takeTextureIds()
{
	RgfxCreated out = {};
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0)
		return out;
	out.obj_id = m_ids.allocObjId();
	return out;
}

RgfxCreated RgfxSerializer::createLinearTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
                                                          uint64_t bytes_per_row,
                                                          uint64_t bytes_per_image,
                                                          const RgfxTextureDescriptor &desc,
                                                          bool answered, bool asked)
{
	RgfxCreated out = {};
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxLinearTextureFromBuffer msg = {};
	msg.obj_id = out.obj_id;
	msg.resource_id = out.resource_id;
	msg.buffer_obj_id = buffer;
	msg.offset = offset;
	msg.bytes_per_row = bytes_per_row;
	msg.bytes_per_image = bytes_per_image;
	msg.desc = desc;
	out.posted = answered ? m_control.tryPostAnswered(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, &msg,
	                                                  sizeof(msg), &out.seqno, &out.status)
	                      : m_control.tryPost(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, &msg,
	                                          sizeof(msg), &out.seqno);
	return madeOverBytes(out, asked);
}

RgfxCreated RgfxSerializer::createTextureView(const RgfxTextureView &view)
{
	RgfxCreated out = {};
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxTextureView msg = view;
	msg.header = {};
	msg.obj_id = out.obj_id;
	msg.resource_id = out.resource_id;
	out.posted = postUnwaited(RGFX_CMD_TEXTURE_VIEW, &msg, sizeof(msg), &out.seqno);
	return out;
}

RgfxCreated RgfxSerializer::createTextureFromIOSurface(RgfxObjId buffer, uint64_t offset,
                                                       uint64_t bytes_per_row,
                                                       uint32_t iosurface_id, uint32_t plane,
                                                       const RgfxTextureDescriptor &desc,
                                                       uint64_t writers_offset,
                                                       const RgfxSurfaceFacts &facts)
{
	RgfxCreated out = {};
	out.resource_id = m_ids.allocResourceId();
	if (out.resource_id == 0)
		return out;
	out.obj_id = m_ids.allocObjId();

	RgfxSurfaceTextureMessage msg = {};
	msg.texture.obj_id = out.obj_id;
	msg.texture.resource_id = out.resource_id;
	msg.texture.buffer_obj_id = buffer;
	msg.texture.offset = offset;
	msg.texture.bytes_per_row = bytes_per_row;
	msg.texture.iosurface_id = iosurface_id;
	msg.texture.plane = plane;
	msg.texture.desc = desc;
	msg.texture.writers_offset = writers_offset;
	msg.facts = facts;
	post(RGFX_CMD_TEXTURE_FROM_IOSURFACE, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createSampler(const RgfxSamplerParams &params)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxSamplerCreateWhole msg = {};
	msg.create.obj_id = out.obj_id;
	msg.create.min_filter = params.min_filter;
	msg.create.mag_filter = params.mag_filter;
	msg.create.mip_filter = params.mip_filter;
	msg.create.s_address_mode = params.s_address_mode;
	msg.create.t_address_mode = params.t_address_mode;
	msg.create.r_address_mode = params.r_address_mode;
	msg.create.border_color = params.border_color;
	msg.create.compare_function = params.compare_function;
	msg.create.max_anisotropy = params.max_anisotropy;
	msg.create.lod_min_clamp_bits = floatBits(params.lod_min_clamp);
	msg.create.lod_max_clamp_bits = floatBits(params.lod_max_clamp);
	msg.create.flags = params.flags;
	msg.ext.reduction_mode = params.reduction_mode;
	msg.ext.lod_bias_bits = floatBits(params.lod_bias);
	if (m_ask == nullptr) {
		post(RGFX_CMD_SAMPLER_CREATE, msg, out);
		return out;
	}
	msg.create.header.type = RGFX_CMD_SAMPLER_CREATE;
	msg.create.header.size = sizeof(msg);
	RgfxSamplerState answer = {};
	uint32_t length = 0;
	out.posted = m_ask(m_askContext, &msg, sizeof(msg), &answer, sizeof(answer), &length) &&
	             length >= sizeof(answer) && answer.header.type == RGFX_EVT_SAMPLER_STATE;
	out.status = out.posted ? answer.status : kRgfxNoAnswer;
	out.seqno = out.posted ? answer.header.seqno : 0;
	out.resource_id = out.posted && answer.status == RGFX_STATUS_OK ? answer.gpu_resource_id : 0;
	return out;
}

// One RATE_MAP_CREATE or RATE_MAP_RESET of `shape` under `obj_id` through `ask`: the head, the
// layers' records, then their samples, each the bits of its float. Answers the RATE_MAP_STATE's
// status, with the state in `*state`, or kRgfxNoAnswer (nothing posted where the message is longer
// than any may be).
static uint32_t askRateMap(RgfxSerializer::AskFn ask, void *askContext, uint32_t type,
                           RgfxObjId obj_id, const RgfxRateMapShape &shape,
                           RgfxRateMapState *state)
{
	*state = {};
	if (ask == nullptr)
		return kRgfxNoAnswer;
	const uint64_t layersOffset = sizeof(RgfxRateMapCreate);
	uint64_t samplesOffset = layersOffset + shape.layers.size() * sizeof(RgfxRateMapLayer);
	uint64_t total = samplesOffset;
	for (const RgfxRateMapShape::Layer &layer : shape.layers)
		total += layer.samples.size() * sizeof(uint32_t);
	total = (total + 7) & ~uint64_t(7);
	if (total > RGFX_MESSAGE_IN_BLOCK_MAX) {
		rgfxLogUnsent(type, total, "it is larger than any message may be");
		return kRgfxNoAnswer;
	}
	std::vector<uint8_t> buf(static_cast<size_t>(total), 0);
	RgfxRateMapCreate msg = {};
	msg.header.type = type;
	msg.header.size = static_cast<uint32_t>(total);
	msg.obj_id = obj_id;
	msg.screen_width = shape.screen_width;
	msg.screen_height = shape.screen_height;
	msg.screen_depth = shape.screen_depth;
	msg.flags = shape.mutability_set ? RGFX_RATE_MAP_MUTABILITY_SET : 0;
	msg.mutability = shape.mutability_set ? shape.mutability : 0;
	msg.layer_count = static_cast<uint32_t>(shape.layers.size());
	msg.layers_offset = static_cast<uint32_t>(layersOffset);
	std::memcpy(buf.data(), &msg, sizeof(msg));
	for (size_t i = 0; i < shape.layers.size(); i++) {
		const RgfxRateMapShape::Layer &layer = shape.layers[i];
		RgfxRateMapLayer record = {};
		record.horizontal_count = layer.horizontal_count;
		record.vertical_count = layer.vertical_count;
		record.samples_offset = static_cast<uint32_t>(samplesOffset);
		std::memcpy(buf.data() + layersOffset + i * sizeof(record), &record, sizeof(record));
		for (float sample : layer.samples) {
			const uint32_t bits = floatBits(sample);
			std::memcpy(buf.data() + samplesOffset, &bits, sizeof(bits));
			samplesOffset += sizeof(bits);
		}
	}
	RgfxRateMapState answer = {};
	uint32_t length = 0;
	if (!ask(askContext, buf.data(), static_cast<uint32_t>(total), &answer, sizeof(answer),
	         &length) ||
	    length < sizeof(answer) || answer.header.type != RGFX_EVT_RATE_MAP_STATE)
		return kRgfxNoAnswer;
	*state = answer;
	return answer.status;
}

RgfxCreated RgfxSerializer::createRateMap(const RgfxRateMapShape &shape, RgfxRateMapState *state)
{
	RgfxCreated out = {};
	*state = {};
	out.status = kRgfxNoAnswer;
	if (!m_rateMaps)
		return out;
	out.obj_id = m_ids.allocObjId();
	out.status = askRateMap(m_ask, m_askContext, RGFX_CMD_RATE_MAP_CREATE, out.obj_id, shape,
	                        state);
	out.posted = out.status != kRgfxNoAnswer;
	out.seqno = out.posted ? state->header.seqno : 0;
	return out;
}

uint32_t RgfxSerializer::resetRateMap(RgfxObjId map, const RgfxRateMapShape &shape,
                                      RgfxRateMapState *state)
{
	*state = {};
	if (!m_rateMaps)
		return kRgfxNoAnswer;
	return askRateMap(m_ask, m_askContext, RGFX_CMD_RATE_MAP_RESET, map, shape, state);
}

uint32_t RgfxSerializer::queryRateMap(RgfxObjId map, uint32_t query, uint64_t at,
                                      RgfxObjId buffer, float x, float y, uint64_t values[3])
{
	values[0] = values[1] = values[2] = 0;
	if (!m_rateMaps || m_ask == nullptr)
		return kRgfxNoAnswer;
	RgfxRateMapQuery msg = {};
	msg.header.type = RGFX_CMD_RATE_MAP_QUERY;
	msg.header.size = sizeof(msg);
	msg.obj_id = map;
	msg.at = at;
	msg.buffer_obj_id = buffer;
	msg.query = query;
	msg.x_bits = floatBits(x);
	msg.y_bits = floatBits(y);
	RgfxRateMapAnswer answer = {};
	uint32_t length = 0;
	if (!m_ask(m_askContext, &msg, sizeof(msg), &answer, sizeof(answer), &length) ||
	    length < sizeof(answer) || answer.header.type != RGFX_EVT_RATE_MAP_ANSWER)
		return kRgfxNoAnswer;
	if (answer.status == RGFX_STATUS_OK)
		std::memcpy(values, answer.values, sizeof(answer.values));
	return answer.status;
}

RgfxCreated RgfxSerializer::createIcb(const RgfxIcbCreate &desc)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxIcbCreate msg = desc;
	msg.obj_id = out.obj_id;
	if (m_ask == nullptr) {
		post(RGFX_CMD_ICB_CREATE, msg, out);
		return out;
	}
	msg.header.type = RGFX_CMD_ICB_CREATE;
	msg.header.size = sizeof(msg);
	RgfxIcbState answer = {};
	uint32_t length = 0;
	out.posted = m_ask(m_askContext, &msg, sizeof(msg), &answer, sizeof(answer), &length) &&
	             length >= sizeof(answer) && answer.header.type == RGFX_EVT_ICB_STATE;
	out.status = out.posted ? answer.status : kRgfxNoAnswer;
	out.seqno = out.posted ? answer.header.seqno : 0;
	out.resource_id = out.posted && answer.status == RGFX_STATUS_OK ? answer.gpu_resource_id : 0;
	return out;
}

void RgfxSerializer::icbRecord(RgfxObjId icb, uint16_t op, uint32_t index, const void *body,
                               uint16_t size)
{
	const uint32_t recordBytes = sizeof(RgfxIcbRecord) + size;
	const uint32_t cap = icbMessageCap();
	std::lock_guard<std::mutex> lock(m_icbLock);
	// The buffer's run of records, most often the last one begun.
	IcbMessage *message = nullptr;
	for (size_t i = m_icbMessages.size(); i-- > 0;) {
		if (m_icbMessages[i].icb == icb) {
			message = &m_icbMessages[i];
			break;
		}
	}
	if (message != nullptr && message->bytes.size() + recordBytes > cap) {
		// Its message is full: it goes now, and a new one takes the record. The records of other
		// buffers wait: no record names another buffer's commands.
		postIcbMessage(*message, nullptr);
		message->bytes.resize(sizeof(RgfxIcbWrite));
	}
	if (message == nullptr) {
		m_icbMessages.push_back({icb, std::vector<uint8_t>(sizeof(RgfxIcbWrite))});
		message = &m_icbMessages.back();
		message->bytes.reserve(1024);
	}
	const size_t at = message->bytes.size();
	message->bytes.resize(at + recordBytes);
	RgfxIcbRecord record = {op, static_cast<uint16_t>(recordBytes), index};
	std::memcpy(message->bytes.data() + at, &record, sizeof(record));
	if (size != 0)
		std::memcpy(message->bytes.data() + at + sizeof(record), body, size);
	m_icbPending.store(true, std::memory_order_release);
}

uint32_t RgfxSerializer::icbMessageCap() const
{
	return m_control.fits(m_control.dataSize()) ? m_control.dataSize() : m_control.dataSize() / 2;
}

void RgfxSerializer::postIcbMessage(IcbMessage &message, RgfxIcbFlush *flush)
{
	if (message.bytes.size() <= sizeof(RgfxIcbWrite))
		return;
	RgfxIcbWrite head = {};
	head.obj_id = message.icb;
	std::memcpy(message.bytes.data(), &head, sizeof(head));
	const auto start = std::chrono::steady_clock::now();
	const uint32_t size = static_cast<uint32_t>(message.bytes.size());
	// Refused (the kext's control ring stayed full, or the device stopped), it waits: the command
	// buffers committed until it goes fail (postWaitingWrites).
	(void)postWrite(message.icb, RGFX_CMD_ICB_WRITE, message.bytes.data(), size);
	if (flush != nullptr) {
		flush->messages++;
		flush->bytes += size;
		flush->nanoseconds += static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
		                                                         start)
		        .count());
	}
}

template <typename Run>
void RgfxSerializer::postIcbSlots(uint32_t type, const std::vector<Run> &runs, RgfxIcbFlush *flush)
{
	const uint32_t cap = icbMessageCap();
	const size_t most = (cap - sizeof(RgfxIcbSlots)) / sizeof(Run);
	std::vector<uint8_t> bytes;
	for (size_t at = 0; at < runs.size(); at += most) {
		const size_t n = std::min(most, runs.size() - at);
		RgfxIcbSlots head = {};
		head.obj_id = runs[at].icb_obj_id;
		head.run_count = static_cast<uint32_t>(n);
		const uint32_t size = static_cast<uint32_t>(sizeof(head) + n * sizeof(Run));
		bytes.resize(size);
		std::memcpy(bytes.data(), &head, sizeof(head));
		std::memcpy(bytes.data() + sizeof(head), &runs[at], n * sizeof(Run));
		const auto start = std::chrono::steady_clock::now();
		if (!tryWrite(type, bytes.data(), size, false)) {
			// Refused, as an ICB_WRITE, it waits (postWaitingWrites): a message for each buffer's
			// runs, so a buffer's destroy drops its own alone (forgetWaitingWrites), whose slots'
			// block goes back after it.
			for (size_t from = at; from < at + n;) {
				size_t to = from + 1;
				while (to < at + n && runs[to].icb_obj_id == runs[from].icb_obj_id)
					to++;
				RgfxIcbSlots one = {};
				one.obj_id = runs[from].icb_obj_id;
				one.run_count = static_cast<uint32_t>(to - from);
				const uint32_t oneSize =
				    static_cast<uint32_t>(sizeof(one) + (to - from) * sizeof(Run));
				std::vector<uint8_t> part(oneSize);
				std::memcpy(part.data(), &one, sizeof(one));
				std::memcpy(part.data() + sizeof(one), &runs[from], (to - from) * sizeof(Run));
				waitWrite(one.obj_id, type, part.data(), oneSize);
				from = to;
			}
		}
		if (flush != nullptr) {
			flush->messages++;
			flush->bytes += size;
			flush->nanoseconds += static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(
			        std::chrono::steady_clock::now() - start)
			        .count());
		}
	}
}

void RgfxSerializer::postIcbSlots(const std::vector<RgfxIcbSlotRun> &runs,
                                  const std::vector<RgfxIcbSlotPagesRun> &pagesRuns,
                                  RgfxIcbFlush *flush)
{
	postIcbSlots(RGFX_CMD_ICB_SLOTS, runs, flush);
	postIcbSlots(RGFX_CMD_ICB_SLOTS_IN_PAGES, pagesRuns, flush);
}

RgfxIcbFlush RgfxSerializer::flushIcbWrites()
{
	RgfxIcbFlush flush = {};
	if (!m_icbPending.load(std::memory_order_acquire))
		return flush;
	// The posts are made under the lock, so a flush that finds writes pending returns only once
	// they are on the ring, whichever thread posts them. Each table's flag is cleared before its
	// chunks are taken, so a write after the take puts it on the list again (RgfxIcbSlotTable.hpp).
	std::lock_guard<std::mutex> lock(m_icbLock);
	if (!m_icbSlots.empty()) {
		std::vector<RgfxIcbSlotRun> runs;
		std::vector<RgfxIcbSlotPagesRun> pagesRuns;
		for (RgfxIcbSlotTable *slots : m_icbSlots) {
			slots->pending.store(false, std::memory_order_seq_cst);
			slots->takeRuns(runs, pagesRuns);
		}
		m_icbSlots.clear();
		postIcbSlots(runs, pagesRuns, &flush);
	}
	for (IcbMessage &message : m_icbMessages)
		postIcbMessage(message, &flush);
	m_icbMessages.clear();
	m_icbPending.store(false, std::memory_order_release);
	return flush;
}

void RgfxSerializer::icbSlotsPending(RgfxIcbSlotTable *slots)
{
	std::lock_guard<std::mutex> lock(m_icbLock);
	if (slots->pending.exchange(true, std::memory_order_seq_cst))
		return;
	m_icbSlots.push_back(slots);
	m_icbPending.store(true, std::memory_order_release);
}

void RgfxSerializer::flushIcbSlots(RgfxIcbSlotTable *slots)
{
	std::lock_guard<std::mutex> lock(m_icbLock);
	std::vector<RgfxIcbSlotRun> runs;
	std::vector<RgfxIcbSlotPagesRun> pagesRuns;
	slots->takeRuns(runs, pagesRuns);
	postIcbSlots(runs, pagesRuns, nullptr);
}

void RgfxSerializer::forgetIcbSlots(RgfxIcbSlotTable *slots)
{
	{
		std::lock_guard<std::mutex> lock(m_icbLock);
		m_icbSlots.erase(std::remove(m_icbSlots.begin(), m_icbSlots.end(), slots),
		                 m_icbSlots.end());
	}
	releaseIcbSlotBytes(slots->bytes());
}

bool RgfxSerializer::reserveIcbSlotBytes(uint64_t bytes)
{
	uint64_t held = m_icbSlotBytes.load(std::memory_order_relaxed);
	do {
		if (bytes > kIcbSlotBytes - held)
			return false;
	} while (!m_icbSlotBytes.compare_exchange_weak(held, held + bytes, std::memory_order_relaxed));
	return true;
}

void RgfxSerializer::releaseIcbSlotBytes(uint64_t bytes)
{
	m_icbSlotBytes.fetch_sub(bytes, std::memory_order_relaxed);
}

RgfxCreated RgfxSerializer::createDepthStencil(uint32_t depth_compare, bool depth_write_enabled,
                                               const RgfxStencilDescriptor &front,
                                               const RgfxStencilDescriptor &back)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxDepthStencilCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.depth_compare = depth_compare;
	msg.depth_write_enabled = depth_write_enabled ? 1u : 0u;
	msg.front = front;
	msg.back = back;
	post(RGFX_CMD_DEPTH_STENCIL_CREATE, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createLibrary(const void *bytes, uint64_t byte_length,
                                          const uint8_t *key)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	// The message is the header struct, then the bytes, rounded up to a multiple
	// of 8. A library larger than the ring cannot be posted in one message; the
	// caller retries or (a later transport piece) places large AIR in a region
	// block.
	uint64_t total = roundUp8(RGFX_LIBRARY_BYTES_OFFSET + byte_length);
	if (total > m_control.dataSize() || total > UINT32_MAX) {
		out.posted = false;
		return out;
	}
	std::vector<uint8_t> buf(static_cast<size_t>(total), 0);
	RgfxLibraryCreate head = {};
	head.obj_id = out.obj_id;
	head.byte_length = byte_length;
	if (key) {
		head.flags = RGFX_LIBRARY_FLAG_KEYED;
		std::memcpy(head.key, key, sizeof(head.key));
	}
	std::memcpy(buf.data(), &head, sizeof(head));
	if (byte_length)
		std::memcpy(buf.data() + RGFX_LIBRARY_BYTES_OFFSET, bytes,
		            static_cast<size_t>(byte_length));
	out.posted = m_control.tryPost(RGFX_CMD_LIBRARY_CREATE, buf.data(),
	                               static_cast<uint32_t>(total), &out.seqno, &out.status);
	return out;
}

RgfxCreated RgfxSerializer::createDynamicLibrary(RgfxObjId library)
{
	RgfxCreated out = {};
	out.status = kRgfxNoAnswer;
	out.obj_id = m_ids.allocObjId();
	RgfxDynamicLibraryCreate m = {};
	m.obj_id = out.obj_id;
	m.library_obj_id = library;
	out.posted = m_control.tryPost(RGFX_CMD_DYNAMIC_LIBRARY_CREATE, &m, sizeof(m), &out.seqno,
	                               &out.status);
	return out;
}

RgfxCreated RgfxSerializer::lookupLibrary(const uint8_t *key, uint64_t slice_size)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();
	RgfxLibraryLookup m = {};
	m.obj_id = out.obj_id;
	m.slice_size = slice_size;
	std::memcpy(m.key, key, sizeof(m.key));
	out.posted =
	    m_control.tryPost(RGFX_CMD_LIBRARY_LOOKUP, &m, sizeof(m), &out.seqno, &out.status);
	return out;
}

RgfxObjId RgfxSerializer::allocLibraryId()
{
	return m_ids.allocObjId();
}

bool RgfxSerializer::postLibraryChunk(RgfxObjId obj_id, uint64_t region_offset, uint64_t byte_length,
                                      uint64_t total_length, uint64_t chunk_offset,
                                      uint64_t ack_offset, uint64_t ack_value, const uint8_t *key,
                                      uint32_t *out_status)
{
	RgfxLibraryFromRegion m = {};
	m.obj_id = obj_id;
	m.region_offset = region_offset;
	m.byte_length = byte_length;
	m.total_length = total_length;
	m.chunk_offset = chunk_offset;
	m.ack_offset = ack_offset;
	m.ack_value = ack_value;
	if (key) {
		m.flags = RGFX_LIBRARY_FLAG_KEYED;
		std::memcpy(m.key, key, sizeof(m.key));
	}
	return m_control.tryPost(RGFX_CMD_LIBRARY_FROM_REGION, &m, sizeof(m), nullptr, out_status);
}

namespace {

/// The record of linked function `r`, its name, constants, group name and specialized name appended
/// to a create's tail.
RgfxLinkedFunction linkedFunctionRecord(const TailAppend &append, const RgfxLinkedFunctionRef &r)
{
	RgfxLinkedFunction m = {};
	m.library_obj_id = r.function.library;
	append.name(r.function.entry_point, m.name_offset, m.name_len);
	append.run(r.function.constants, r.function.constant_count, m.constants_offset,
	           m.constant_count);
	m.list = r.list;
	m.options = r.options;
	if (r.list == RGFX_LINKED_GROUP && r.group != nullptr)
		append.name(r.group, m.group_offset, m.group_len);
	if (r.specialized_name != nullptr)
		append.name(r.specialized_name, m.specialized_name_offset, m.specialized_name_len);
	return m;
}

/// Appends `count` linked functions to a pipeline create's tail, each as linkedFunctionRecord does,
/// then their records, setting `at` to the records' offset and `n` to their count.
void appendLinkedFunctions(const TailAppend &append, const RgfxLinkedFunctionRef *refs,
                           uint32_t count, uint32_t &at, uint32_t &n)
{
	std::vector<RgfxLinkedFunction> records(count);
	for (uint32_t i = 0; i < count; i++)
		records[i] = linkedFunctionRecord(append, refs[i]);
	append.run(records.data(), count, at, n);
}

} // namespace

void RgfxSerializer::setLibraryKey(RgfxObjId obj_id, const uint8_t *key)
{
	RgfxLibraryContentKey k;
	std::memcpy(k.data(), key, k.size());
	std::lock_guard<std::mutex> hold(m_libraryKeysLock);
	m_libraryKeys[obj_id] = k;
}

void RgfxSerializer::postPipeline(uint32_t type, const void *head, uint32_t head_n,
                                  const std::vector<uint8_t> &tail, RgfxCreated &out,
                                  RgfxPipelinePost *post)
{
	const std::vector<uint8_t> built = wholeMessage(type, head, head_n, tail);
	if (built.empty()) {
		out.posted = false;
		return;
	}
	const uint8_t *message = built.data();
	const uint32_t size = static_cast<uint32_t>(built.size());
	if (post != nullptr && post->known != nullptr && m_control.defers()) {
		post->key = RgfxKnownPipelines::keyOf(type, message, size);
		post->keyed = true;
		if (post->known->find(post->key, &post->reflection, &post->compiled)) {
			out.posted = m_control.tryPostKnown(type, message, size, &out.seqno, &post->deferred);
			return;
		}
	}
	// A create another process's equal create was answered for, where the kext keeps the answer:
	// posted without waiting, and known to this process from then on.
	RgfxPipelineKey shared;
	if (post != nullptr && m_sharesPipelines && m_control.shares() &&
	    rgfxSharedPipelineKey(
	        type, message, size,
	        [this](uint64_t id, RgfxLibraryContentKey *key) {
		        std::lock_guard<std::mutex> hold(m_libraryKeysLock);
		        auto found = m_libraryKeys.find(id);
		        if (found == m_libraryKeys.end())
			        return false;
		        *key = found->second;
		        return true;
	        },
	        &shared)) {
		out.posted = m_control.tryPostShared(type, message, size, shared, &out.seqno,
		                                     &post->deferred, &post->reflection);
		if (out.posted && post->deferred && post->keyed) {
			post->compiled = std::make_shared<std::atomic<bool>>(false);
			post->known->learn(post->key, post->reflection, post->compiled);
		}
		return;
	}
	out.posted = m_control.tryPost(type, message, size, &out.seqno);
}

RgfxCreated RgfxSerializer::createRenderPipeline(const RgfxRenderPipelineParams &p,
                                                 RgfxPipelinePost *post)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxRenderPipelineCreate msg = p.msg;
	msg.obj_id = out.obj_id;
	msg.vertex_library_obj_id = p.vertex.library;
	msg.fragment_library_obj_id = p.fragment.library;
	msg.flags |= (p.private_state != nullptr ? RGFX_RENDER_PIPELINE_PRIVATE_STATE : 0) |
	             (m_sharesPipelines ? RGFX_RENDER_PIPELINE_ANSWER_KEY : 0);

	// The functions, label and vertex descriptor go in the message tail, each addressed by a byte
	// offset from the message start; the private state, where the create carries it, follows the
	// head first of all.
	std::vector<uint8_t> tail;
	const TailAppend append{sizeof(msg), tail};
	if (p.private_state != nullptr)
		(void)append(p.private_state, sizeof(*p.private_state));
	append.name(p.vertex.entry_point, msg.vertex_name_offset, msg.vertex_name_len);
	append.name(p.fragment.entry_point, msg.fragment_name_offset, msg.fragment_name_len);
	append.name(p.label, msg.label_offset, msg.label_len);
	append.run(p.vertex.constants, p.vertex.constant_count, msg.vertex_constants_offset,
	           msg.vertex_constant_count);
	append.run(p.fragment.constants, p.fragment.constant_count, msg.fragment_constants_offset,
	           msg.fragment_constant_count);
	append.run(p.vertex_layouts, p.vertex_layout_count, msg.vertex_layouts_offset,
	           msg.vertex_layout_count);
	append.run(p.vertex_attributes, p.vertex_attribute_count, msg.vertex_attributes_offset,
	           msg.vertex_attribute_count);
	appendLinkedFunctions(append, p.vertex_linked, p.vertex_linked_count, msg.vertex_linked_offset,
	                      msg.vertex_linked_count);
	appendLinkedFunctions(append, p.fragment_linked, p.fragment_linked_count,
	                      msg.fragment_linked_offset, msg.fragment_linked_count);

	postPipeline(RGFX_CMD_RENDER_PIPELINE_CREATE, &msg, sizeof(msg), tail, out, post);
	return out;
}

RgfxCreated RgfxSerializer::createMeshRenderPipeline(const RgfxMeshRenderPipelineParams &p)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxMeshRenderPipelineCreate msg = p.msg;
	msg.obj_id = out.obj_id;
	msg.object_library_obj_id = p.object.library;
	msg.mesh_library_obj_id = p.mesh.library;
	msg.fragment_library_obj_id = p.fragment.library;

	// The functions, label, constants and linked functions go in the message tail, as a render
	// pipeline's.
	std::vector<uint8_t> tail;
	const TailAppend append{sizeof(msg), tail};
	append.name(p.object.entry_point, msg.object_name_offset, msg.object_name_len);
	append.name(p.mesh.entry_point, msg.mesh_name_offset, msg.mesh_name_len);
	append.name(p.fragment.entry_point, msg.fragment_name_offset, msg.fragment_name_len);
	append.name(p.label, msg.label_offset, msg.label_len);
	append.run(p.object.constants, p.object.constant_count, msg.object_constants_offset,
	           msg.object_constant_count);
	append.run(p.mesh.constants, p.mesh.constant_count, msg.mesh_constants_offset,
	           msg.mesh_constant_count);
	append.run(p.fragment.constants, p.fragment.constant_count, msg.fragment_constants_offset,
	           msg.fragment_constant_count);
	appendLinkedFunctions(append, p.object_linked, p.object_linked_count, msg.object_linked_offset,
	                      msg.object_linked_count);
	appendLinkedFunctions(append, p.mesh_linked, p.mesh_linked_count, msg.mesh_linked_offset,
	                      msg.mesh_linked_count);
	appendLinkedFunctions(append, p.fragment_linked, p.fragment_linked_count,
	                      msg.fragment_linked_offset, msg.fragment_linked_count);

	postPipeline(RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, &msg, sizeof(msg), tail, out, nullptr);
	return out;
}

RgfxCreated RgfxSerializer::createComputePipeline(const RgfxComputePipelineParams &p,
                                                  RgfxPipelinePost *post)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxComputePipelineCreate msg = p.msg;
	msg.obj_id = out.obj_id;
	msg.function_library_obj_id = p.function.library;
	msg.flags |= m_sharesPipelines ? RGFX_COMPUTE_PIPELINE_ANSWER_KEY : 0;

	const uint32_t head = sizeof(msg);
	std::vector<uint8_t> tail;
	const TailAppend append{head, tail};
	append.name(p.function.entry_point, msg.name_offset, msg.name_len);
	append.run(p.function.constants, p.function.constant_count, msg.constants_offset,
	           msg.constant_count);
	append.run(p.stage_input_layouts, p.stage_input_layout_count, msg.stage_input_layouts_offset,
	           msg.stage_input_layout_count);
	append.run(p.stage_input_attributes, p.stage_input_attribute_count,
	           msg.stage_input_attributes_offset, msg.stage_input_attribute_count);
	appendLinkedFunctions(append, p.linked, p.linked_count, msg.linked_offset, msg.linked_count);
	// The dynamic libraries end the message: their install names first, then, from a multiple of
	// 8, the run of records the host reads from the message's end.
	if (p.library_count > 0) {
		std::vector<RgfxPipelineLibrary> records(p.library_count);
		for (uint32_t i = 0; i < p.library_count; i++) {
			records[i].obj_id = p.libraries[i].library;
			if (const char *name = p.libraries[i].install_name)
				append.name(name, records[i].name_offset, records[i].name_len);
		}
		tail.resize(roundUp8(head + tail.size()) - head, 0);
		append(records.data(), records.size() * sizeof(RgfxPipelineLibrary));
		msg.library_count = p.library_count;
	}

	postPipeline(RGFX_CMD_COMPUTE_PIPELINE_CREATE, &msg, head, tail, out, post);
	return out;
}

// Asks `ask` the `size` bytes at `message`, a FUNCTION_HANDLE_CREATE or FUNCTION_TABLE_CREATE
// whose header is stamped, into `out` and `*state`: the answer's status, or kRgfxNoAnswer.
static void askFunctionPointer(RgfxSerializer::AskFn ask, void *askContext, const uint8_t *message,
                               uint32_t size, RgfxCreated &out, RgfxFunctionPointerState *state)
{
	RgfxFunctionPointerState answer = {};
	uint32_t length = 0;
	out.posted = ask(askContext, message, size, &answer, sizeof(answer), &length) &&
	             length >= sizeof(answer) &&
	             answer.header.type == RGFX_EVT_FUNCTION_POINTER_STATE;
	out.status = out.posted ? answer.status : kRgfxNoAnswer;
	out.seqno = out.posted ? answer.header.seqno : 0;
	if (out.posted) {
		*state = answer;
		out.resource_id = answer.status == RGFX_STATUS_OK ? answer.gpu_resource_id : 0;
	}
}

RgfxCreated RgfxSerializer::createFunctionHandle(RgfxObjId pipeline,
                                                 const RgfxLinkedFunctionRef &function,
                                                 RgfxFunctionPointerState *state)
{
	RgfxCreated out = {};
	*state = {};
	out.status = kRgfxNoAnswer;
	if (m_ask == nullptr)
		return out;
	out.obj_id = m_ids.allocObjId();
	std::vector<uint8_t> tail;
	const TailAppend append{sizeof(RgfxFunctionHandleCreate), tail};
	RgfxFunctionHandleCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.pipeline_obj_id = pipeline;
	msg.function = linkedFunctionRecord(append, function);
	const std::vector<uint8_t> buf =
	    wholeQuestion(RGFX_CMD_FUNCTION_HANDLE_CREATE, msg, tail);
	if (buf.empty())
		return out;
	askFunctionPointer(m_ask, m_askContext, buf.data(), static_cast<uint32_t>(buf.size()), out,
	                   state);
	return out;
}

RgfxCreated RgfxSerializer::createFunctionTable(RgfxObjId pipeline, uint64_t count,
                                                RgfxFunctionPointerState *state)
{
	RgfxCreated out = {};
	*state = {};
	out.status = kRgfxNoAnswer;
	if (m_ask == nullptr)
		return out;
	out.obj_id = m_ids.allocObjId();
	RgfxFunctionTableCreate msg = {};
	msg.header.type = RGFX_CMD_FUNCTION_TABLE_CREATE;
	msg.header.size = sizeof(msg);
	msg.obj_id = out.obj_id;
	msg.pipeline_obj_id = pipeline;
	msg.function_count = count;
	askFunctionPointer(m_ask, m_askContext, reinterpret_cast<const uint8_t *>(&msg), sizeof(msg),
	                   out, state);
	return out;
}

bool RgfxSerializer::setFunctionTable(RgfxObjId table, uint64_t first, const RgfxObjId *handles,
                                      uint64_t count)
{
	const uint64_t head = sizeof(RgfxFunctionTableSet);
	const uint64_t room = m_control.dataSize() / 2;
	const uint64_t run = room > head ? (room - head) / sizeof(RgfxObjId) : 0;
	if (run == 0)
		return false;
	uint64_t done = 0;
	do {
		const uint64_t n = std::min(count - done, run);
		std::vector<uint8_t> buf(static_cast<size_t>(head + n * sizeof(RgfxObjId)), 0);
		RgfxFunctionTableSet msg = {};
		msg.obj_id = table;
		msg.first = first + done;
		msg.count = n;
		std::memcpy(buf.data(), &msg, sizeof(msg));
		if (n)
			std::memcpy(buf.data() + head, handles + done, n * sizeof(RgfxObjId));
		// Refused, the run waits, and the runs after it wait behind it (postWaitingWrites).
		(void)postWrite(table, RGFX_CMD_FUNCTION_TABLE_SET, buf.data(),
		                static_cast<uint32_t>(buf.size()));
		done += n;
	} while (done < count);
	return true;
}

RgfxCreated RgfxSerializer::createEvent()
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxObjectCreate msg = {};
	msg.obj_id = out.obj_id;
	post(RGFX_CMD_EVENT_CREATE, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createFence()
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxObjectCreate msg = {};
	msg.obj_id = out.obj_id;
	post(RGFX_CMD_FENCE_CREATE, msg, out);
	return out;
}

RgfxCreated RgfxSerializer::createSharedEvent(uint64_t initial_value)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxSharedEventCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.initial_value = initial_value;
	post(RGFX_CMD_SHARED_EVENT_CREATE, msg, out);
	return out;
}

bool RgfxSerializer::setSharedEventValue(RgfxObjId event, uint64_t value)
{
	RgfxSharedEventSetValue msg = {};
	msg.obj_id = event;
	msg.value = value;
	return postWrite(event, RGFX_CMD_SHARED_EVENT_SET_VALUE, &msg, sizeof(msg));
}

RgfxCreated RgfxSerializer::createVideoSession(uint32_t codec, uint32_t direction)
{
	RgfxCreated out = {};
	out.obj_id = m_ids.allocObjId();

	RgfxVideoSessionCreate msg = {};
	msg.obj_id = out.obj_id;
	msg.codec = codec;
	msg.direction = direction;
	post(RGFX_CMD_VIDEO_SESSION_CREATE, msg, out);
	return out;
}

bool RgfxSerializer::postDestroy(RgfxObjId obj_id)
{
	RgfxObjectDestroy msg = {};
	msg.obj_id = obj_id;
	return m_control.tryPost(RGFX_CMD_OBJECT_DESTROY, &msg, sizeof(msg), nullptr);
}

bool RgfxSerializer::destroy(RgfxObjId obj_id, std::function<void()> after, bool atOnce)
{
	// What it gives back waits, once the destroy is on the ring or held to go, for the command
	// buffers committed before now (RgfxRetireGate).
	if (after) {
		const uint64_t stamp = m_retires.stamp();
		after = [this, stamp, after = std::move(after)]() mutable {
			m_retires.release(stamp, std::move(after));
		};
	}
	{
		std::lock_guard<std::mutex> hold(m_libraryKeysLock);
		m_libraryKeys.erase(obj_id);
	}
	// A waiting record may name the object (a pipeline or a buffer the app lets go after
	// encoding it), so the records go first.
	flushIcbWrites();
	// The writes into it that wait never go: no command buffer committed after this reads it. The
	// other writes waiting go first (postWaitingDestroys): one may name it.
	forgetWaitingWrites(obj_id);
	// Refused just now: it waits for the next destroy or commit.
	auto noteRefused = [obj_id] {
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true))
			std::fprintf(stderr,
			             "RGFX: the destroy of 0x%llx was not posted: it waits, and what the "
			             "object lies over stays the host's, until a later destroy or commit posts "
			             "it\n",
			             static_cast<unsigned long long>(obj_id));
	};
	// Held to go with others, before anything the process posts after it: what it lay over goes
	// to the gate now, as anything that takes it again is posted after the destroy. Behind the
	// writes and destroys refused before, which go first; refused (they or the held before it
	// were), it waits behind them, never held, so no post that flushes the held takes it past a
	// write waiting.
	if (m_control.batches()) {
		bool posted = postWaitingDestroys();
		if (posted) {
			RgfxObjectDestroy msg = {};
			msg.obj_id = obj_id;
			const uint32_t type = RGFX_CMD_OBJECT_DESTROY;
			posted = atOnce ? m_control.tryPost(type, &msg, sizeof(msg), nullptr)
			                : m_control.postLater(type, &msg, sizeof(msg));
		}
		if (posted) {
			if (after)
				after();
			return true;
		}
		{
			std::lock_guard<std::mutex> lock(m_destroyLock);
			m_destroys.push_back({obj_id, std::move(after)});
			m_destroysWaiting.store(true, std::memory_order_release);
		}
		noteRefused();
		return false;
	}
	// With none waiting, it goes at once; else behind those waiting, writes first, which go first.
	const bool behind = m_destroysWaiting.load(std::memory_order_acquire) || writesQueued();
	if (!behind && postDestroy(obj_id)) {
		if (after)
			after();
		return true;
	}
	{
		std::lock_guard<std::mutex> lock(m_destroyLock);
		m_destroys.push_back({obj_id, std::move(after)});
		m_destroysWaiting.store(true, std::memory_order_release);
	}
	if (behind)
		return postWaitingDestroys();
	noteRefused();
	return false;
}

bool RgfxSerializer::postHeldCreates()
{
	return !m_control.flushLeavesBut(RGFX_CMD_OBJECT_DESTROY);
}

bool RgfxSerializer::postWaitingDestroys()
{
	// The writes waiting first: one may name an object a destroy drops. One lost, or the device's
	// stop, holds back no destroy: no write of theirs waits to go first.
	if (!postWaitingWrites() && writesQueued())
		return false;
	if (!m_destroysWaiting.load(std::memory_order_acquire))
		return true;
	for (;;) {
		WaitingDestroy posted;
		{
			std::lock_guard<std::mutex> lock(m_destroyLock);
			if (m_destroys.empty()) {
				m_destroysWaiting.store(false, std::memory_order_release);
				return true;
			}
			if (!postDestroy(m_destroys.front().obj))
				return false;
			posted = std::move(m_destroys.front());
			m_destroys.pop_front();
		}
		// Out of the lock: what it gives back may let go of more objects, whose destroys come
		// here.
		if (posted.after)
			posted.after();
	}
}
