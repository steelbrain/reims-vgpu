/*
 * RgfxUploads: see RgfxUploads.h. Our own ObjC++; no Apple private SPI.
 */

#import "RgfxUploads.h"

#import "RgfxBuffer.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "RgfxLog.hpp"
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"

namespace {

uint64_t alignUp(uint64_t v, uint64_t a)
{
	return (v + a - 1) & ~(a - 1);
}

} // namespace

RgfxUploadPool::RgfxUploadPool(RgfxRegion *region, RgfxSerializer *serializer,
                               id<MTLDevice> device, RgfxSlabs *slabs, bool managed)
    : m_region(region), m_serializer(serializer), m_slabs(slabs), m_managed(managed),
      m_device(device)
{
}

bool RgfxUploadPool::take(uint64_t size, RgfxUploadChunk *chunk)
{
	{
		std::lock_guard<std::mutex> hold(m_lock);
		for (size_t i = m_free.size(); i-- > 0;) {
			if (m_free[i].size >= size) {
				*chunk = std::move(m_free[i]);
				m_free.erase(m_free.begin() + static_cast<std::ptrdiff_t>(i));
				return true;
			}
		}
	}
	if (m_serializer == nullptr) {
		return false;
	}
	uint64_t bytes = alignUp(size > RgfxUploadArena::kUploadChunkSize
	                             ? size
	                             : RgfxUploadArena::kUploadChunkSize,
	                         RgfxRegion::kDefaultBlockAlign);
	const MTLResourceOptions options =
	    m_managed ? MTLResourceStorageModeManaged : MTLResourceStorageModeShared;
	// A buffer of the slabs.
	if (m_slabs != nullptr) {
		RgfxBuffer *buffer = [RgfxBuffer bufferForDeviceWithLength:static_cast<NSUInteger>(bytes)
		                                                   options:options
		                                                     bytes:nullptr
		                                                 maxLength:0
		                                                     slabs:m_slabs
		                                                    device:m_device
		                                                serializer:m_serializer];
		if (buffer != nil) {
			{
				std::lock_guard<std::mutex> hold(m_lock);
				m_made++;
			}
			chunk->buffer = buffer;
			// The chunk holds the buffer; read without a message, which would park it in the
			// caller's autorelease pool (RgfxBufferContents).
			chunk->bytes = static_cast<uint8_t *>(RgfxBufferContents(buffer));
			chunk->size = bytes;
			return true;
		}
	}
	// Where the slabs are the Shared pool's, a chunk is the pool's or none: the region is behind
	// none of the process's buffers (RgfxSlabs.hpp, THE SOURCE), and the command buffer fails as
	// Metal's does where its memory runs out.
	if (m_region == nullptr || (m_slabs != nullptr && !m_slabs->inRegion())) {
		return false;
	}
	RgfxRegion::Block block = m_region->allocate(bytes);
	if (!block.ok) {
		return false;
	}
	uint8_t *ptr = const_cast<uint8_t *>(block.ptr);
	// A buffer over the block: the host reads a Shared one's bytes in place, and a Managed one's
	// CPU copy is them. The block goes back once the buffer's destroy has gone.
	RgfxRegion *region = m_region;
	const uint64_t offset = block.offset;
	RgfxBuffer *buffer =
	    [RgfxBuffer bufferOverHostMemoryWithContents:ptr
	                                    regionOffset:block.offset
	                                          length:static_cast<NSUInteger>(bytes)
	                                         options:options
	                                     deallocator:^{ region->release(offset); }
	                                          device:m_device
	                                      serializer:m_serializer];
	if (buffer == nil) {
		m_region->release(block.offset);
		return false;
	}
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_made++;
	}
	chunk->buffer = buffer;
	chunk->bytes = ptr;
	chunk->size = bytes;
	return true;
}

void RgfxUploadPool::giveBack(std::vector<RgfxUploadChunk> &chunks)
{
	std::lock_guard<std::mutex> hold(m_lock);
	for (RgfxUploadChunk &c : chunks) {
		c.written = 0;
		m_free.push_back(c);
	}
	chunks.clear();
}

uint64_t RgfxUploadPool::made() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_made;
}

RgfxBodyPool::RgfxBodyPool(RgfxRegion *region) : m_region(region)
{
}

RgfxBodyPool::~RgfxBodyPool()
{
	if (m_region != nullptr) {
		for (const RgfxBodyBlock &b : m_free) {
			m_region->release(b.offset);
		}
	}
}

bool RgfxBodyPool::take(uint64_t size, bool writeBack, RgfxBodyBlock *block)
{
	uint64_t bytes = kGranule;
	while (bytes < size && bytes <= (UINT64_MAX >> 1)) {
		bytes <<= 1;
	}
	if (bytes < size) {
		return false;
	}
	{
		std::lock_guard<std::mutex> hold(m_lock);
		size_t best = m_free.size();
		for (size_t i = 0; i < m_free.size(); i++) {
			const bool fits = m_free[i].writeBack == writeBack && m_free[i].size >= bytes;
			if (fits && (best == m_free.size() || m_free[i].size < m_free[best].size))
				best = i;
		}
		if (best != m_free.size()) {
			*block = m_free[best];
			m_free.erase(m_free.begin() + static_cast<std::ptrdiff_t>(best));
			return true;
		}
	}
	if (m_region == nullptr) {
		return false;
	}
	// One that is only written, never read back here, is write-combined where the kext maps parts
	// so.
	constexpr uint64_t align = RgfxRegion::kDefaultBlockAlign;
	RgfxRegion::Block made =
	    writeBack ? m_region->allocate(bytes, align) : m_region->allocate(bytes, align, 0);
	if (!made.ok) {
		return false;
	}
	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_made++;
	}
	*block = {made.offset, made.ptr, bytes, writeBack};
	return true;
}

void RgfxBodyPool::giveBack(const RgfxBodyBlock &block)
{
	if (block.ptr == nullptr)
		return; // none was had: a buffer whose message found no block
	std::lock_guard<std::mutex> hold(m_lock);
	m_free.push_back(block);
}

uint64_t RgfxBodyPool::made() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_made;
}

RgfxUploadArena::RgfxUploadArena(std::shared_ptr<RgfxUploadPool> pool) : m_pool(std::move(pool))
{
}

RgfxUploadArena::~RgfxUploadArena()
{
	giveBack();
}

bool RgfxUploadArena::refill(RgfxUploadCursor &cursor, const void *bytes, uint64_t length,
                             __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset)
{
	if (m_pool == nullptr) {
		m_failed.store(true, std::memory_order_release);
		return false;
	}
	os_unfair_lock_lock(&m_lock);
	const uint64_t generation = m_generation.load(std::memory_order_relaxed);
	// An encoder's first put, or one whose run went with a giveBack, fills on in the spare run;
	// a run that is full is left, as a chunk too full for the bytes always was.
	if (cursor.bytes == nullptr || cursor.generation != generation) {
		cursor = m_spare;
		m_spare = {};
	}
	uint64_t at = alignUp(cursor.at);
	if (cursor.bytes == nullptr || at > cursor.size || length > cursor.size - at) {
		noteWritten(cursor); // the run it leaves
		RgfxUploadChunk chunk = {};
		// Rare: a chunk a 64 KiB of bytes, from the pool, which may make one.
		if (!m_pool->take(length == 0 ? 1 : length, &chunk)) {
			cursor = {};
			os_unfair_lock_unlock(&m_lock);
			m_failed.store(true, std::memory_order_release);
			return false;
		}
		m_chunks.push_back(chunk);
		cursor.buffer = chunk.buffer;
		cursor.bytes = chunk.bytes;
		// A chunk is kUploadChunkSize at least.
		cursor.size = chunk.size - kUploadSlack;
		cursor.generation = generation;
		cursor.chunk = m_chunks.size() - 1;
		at = 0;
	}
	os_unfair_lock_unlock(&m_lock);
	if (length > 0 && bytes != nullptr) {
		std::memcpy(cursor.bytes + at, bytes, static_cast<size_t>(length));
	}
	cursor.at = at + length;
	*buffer = cursor.buffer;
	*offset = at;
	return true;
}

void RgfxUploadArena::release(RgfxUploadCursor &cursor)
{
	if (cursor.bytes == nullptr)
		return;
	auto room = [](const RgfxUploadCursor &c) {
		const uint64_t at = alignUp(c.at);
		return at < c.size ? c.size - at : 0;
	};
	os_unfair_lock_lock(&m_lock);
	noteWritten(cursor);
	if (cursor.generation == m_generation.load(std::memory_order_relaxed) &&
	    (m_spare.bytes == nullptr || room(cursor) > room(m_spare)))
		m_spare = cursor;
	os_unfair_lock_unlock(&m_lock);
	cursor = {};
}

void RgfxUploadArena::noteWritten(const RgfxUploadCursor &cursor)
{
	// A run of an older generation's lies in a chunk given back: nothing of this buffer's.
	if (cursor.bytes == nullptr || cursor.generation != m_generation.load(std::memory_order_relaxed) ||
	    cursor.chunk >= m_chunks.size())
		return;
	RgfxUploadChunk &chunk = m_chunks[cursor.chunk];
	chunk.written = std::max(chunk.written, std::min(cursor.at, chunk.size));
}

std::vector<RgfxUploadWritten> RgfxUploadArena::tellWritten()
{
	std::vector<RgfxUploadWritten> records;
	if (m_pool == nullptr || !m_pool->managed())
		return records;
	// Each chunk's extent is noted as its runs end (release, refill): its encoders have ended.
	std::vector<std::pair<id<MTLBuffer>, uint64_t>> written;
	os_unfair_lock_lock(&m_lock);
	written.reserve(m_chunks.size());
	for (const RgfxUploadChunk &c : m_chunks) {
		if (c.written != 0)
			written.emplace_back(c.buffer, c.written);
	}
	os_unfair_lock_unlock(&m_lock);
	// The chunks are the arena's until giveBack, after the host completed the buffer.
	for (const auto &[buffer, length] : written) {
		const uint64_t objId = [buffer isKindOfClass:[RgfxBuffer class]]
		                           ? [static_cast<RgfxBuffer *>(buffer) rgfxRangeObjId]
		                           : 0;
		if (objId != 0)
			records.push_back(RgfxUploadWritten{objId, length});
		else
			[buffer didModifyRange:NSMakeRange(0, static_cast<NSUInteger>(length))];
	}
	return records;
}

void RgfxUploadArena::giveBack()
{
	std::vector<RgfxUploadChunk> chunks;
	os_unfair_lock_lock(&m_lock);
	chunks.swap(m_chunks);
	m_spare = {};
	m_generation.fetch_add(1, std::memory_order_relaxed);
	os_unfair_lock_unlock(&m_lock);
	if (m_pool != nullptr && !chunks.empty()) {
		m_pool->giveBack(chunks);
	}
}

RgfxCopyReserve::RgfxCopyReserve(RgfxRegion *region, RgfxSerializer *serializer,
                                 id<MTLDevice> device, RgfxSlabs *slabs,
                                 const RgfxPoolSlabSource *pool)
    : m_region(region), m_serializer(serializer), m_slabs(slabs), m_pool(pool), m_device(device)
{
	std::lock_guard<std::mutex> hold(m_lock);
	m_startRefused = make();
	if (m_startRefused != nullptr)
		rgfxLogLine(@"RGFX: the copy reserve was not made at the device's start: %s; a CPU copy whose "
		            @"staging buffer the Shared pool refuses makes it once more, and the process ends "
		            @"where that is refused too",
		            m_startRefused);
}

RgfxCopyReserve::~RgfxCopyReserve()
{
	// The buffer's destroy goes first, then its block.
	m_buffer = nil;
	if (m_blockHeld && m_region != nullptr)
		m_region->release(m_block.offset);
}

const char *RgfxCopyReserve::make()
{
	if (m_region == nullptr || m_serializer == nullptr)
		return "the device has no region or no route to the host";
	if (!m_blockHeld) {
		const RgfxRegion::Block block = m_region->allocate(kSize);
		if (!block.ok)
			return "the device region had no block of 64 KiB";
		m_block = block;
		m_blockHeld = true;
	}
	uint8_t *bytes = const_cast<uint8_t *>(m_block.ptr);
	RgfxBuffer *buffer = [RgfxBuffer bufferOverRegionAtHostAddress:bytes
	                                                  regionOffset:m_block.offset
	                                                        length:kSize
	                                                       options:MTLResourceStorageModeShared
	                                                   deallocator:nil
	                                                        device:m_device
	                                                    serializer:m_serializer];
	if (buffer == nil)
		return "the buffer's create went nowhere (the kext refused its post, or the ring had no "
		       "room), or the host refused it";
	// The host answers the buffer's address once it has carried the create out: none where it
	// refused it, whose uses it would drop. Where the create itself waited for that, it made none
	// then (RgfxSerializer::regionImported).
	if (m_serializer->pagesLater() && m_serializer->pagesBufferAddress([buffer rgfxObjId]) == 0)
		return "the host refused the buffer over its block";
	m_buffer = buffer;
	return nullptr;
}

bool RgfxCopyReserve::held()
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_buffer != nil;
}

uint64_t RgfxCopyReserve::objId()
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_buffer != nil ? [static_cast<RgfxBuffer *>(m_buffer) rgfxObjId] : 0;
}

void RgfxCopyReserve::use(
    uint64_t staging,
    const std::function<void(id<MTLBuffer> buffer, uint8_t *bytes, uint64_t size)> &body)
{
	std::lock_guard<std::mutex> hold(m_lock);
	if (m_buffer == nil) {
		// The make at need: the start's, once; where it is refused the process ends here.
		if (const char *why = make())
			end(staging, why);
	}
	body(m_buffer, const_cast<uint8_t *>(m_block.ptr), kSize);
}

void RgfxCopyReserve::end(uint64_t staging, const char *why)
{
	RgfxSlabs::Stats stats = {};
	if (m_slabs != nullptr)
		stats = m_slabs->stats();
	const uint64_t refused = m_pool != nullptr ? m_pool->takes().refused : 0;
	rgfxLogDeathLine(@"RGFX: a CPU copy has no memory for its bytes: the Shared pool refused its staging "
	                 @"buffer of %llu bytes (this process holds %llu bytes of the pool's blocks; %llu "
	                 @"of its takes refused), the copy reserve was refused at the device's start "
	                 @"(%s) and again at need (%s); the process ends rather than drop the bytes",
	                 static_cast<unsigned long long>(staging),
	                 static_cast<unsigned long long>(stats.slabBytes),
	                 static_cast<unsigned long long>(refused),
	                 m_startRefused != nullptr ? m_startRefused : "made", why);
	abort();
}
