/*
 * RgfxLibraryStream: a library streamed through a staging window made for it
 * (RgfxLibraryStream.hpp).
 */

#include "RgfxLibraryStream.hpp"

#include <atomic>
#include <cstring>
#include <mutex>
#include <unistd.h>

#include "RgfxLog.hpp"
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"

RgfxStagingShape rgfxStagingShape(uint64_t length, uint64_t chunkMax, uint32_t blocksMax)
{
	const uint64_t chunks = (length + chunkMax - 1) / chunkMax;
	const uint64_t even = (length + chunks - 1) / chunks;
	RgfxStagingShape s = {};
	s.chunk = (even + kRgfxStagingPage - 1) / kRgfxStagingPage * kRgfxStagingPage;
	s.blocks = chunks < blocksMax ? static_cast<uint32_t>(chunks) : blocksMax;
	s.bytes = kRgfxStagingPage + s.blocks * s.chunk;
	return s;
}

bool rgfxStagingSmaller(uint64_t *chunkMax, uint32_t *blocksMax)
{
	if (*blocksMax > 2) {
		*blocksMax = 2;
		return true;
	}
	if (*chunkMax <= kRgfxStagingPage)
		return false;
	const uint64_t next = *chunkMax / 4;
	*chunkMax = next < kRgfxStagingPage ? kRgfxStagingPage : next;
	return true;
}

uint64_t rgfxStreamIdleUs(uint64_t looks)
{
	return looks <= 50 ? 200 : looks <= 250 ? 1000 : 5000;
}

namespace {
std::atomic<bool> g_streamsStopped{false};
} // namespace

void rgfxStreamsStop()
{
	g_streamsStopped.store(true, std::memory_order_release);
}

bool rgfxStreamsStopped()
{
	return g_streamsStopped.load(std::memory_order_acquire);
}

bool rgfxStreamIdleSleep(void *, uint64_t looks)
{
	usleep(static_cast<useconds_t>(rgfxStreamIdleUs(looks)));
	return !rgfxStreamsStopped();
}

namespace {

// One stream's window: its block, its chunks' size and blocks, and each block's place, its ack
// slot and the ack its last chunk asked for (0: none).
struct Window {
	uint64_t offset = 0;
	RgfxStagingShape shape = {};
	uint64_t blockOffset[kRgfxStagingBlocks] = {};
	volatile uint8_t *block[kRgfxStagingBlocks] = {};
	uint64_t ackOffset[kRgfxStagingBlocks] = {};
	volatile uint64_t *ack[kRgfxStagingBlocks] = {};
	uint64_t expected[kRgfxStagingBlocks] = {};
};

// Streams in the process go one at a time, so it holds one window at most.
std::mutex &streamLock()
{
	static std::mutex *lock = new std::mutex(); // never destroyed: libraries come at any time
	return *lock;
}

// Each chunk's ack value, unique in the process.
uint64_t g_nextToken = 1;

// The window for `length` bytes: the shape for the largest chunks the region has room for.
bool makeWindow(RgfxRegion &region, uint64_t length, Window *w)
{
	uint64_t chunkMax = kRgfxStagingChunkMax;
	uint32_t blocksMax = kRgfxStagingBlocks;
	uint64_t lastBytes = 0;
	do {
		const RgfxStagingShape s = rgfxStagingShape(length, chunkMax, blocksMax);
		if (s.bytes == lastBytes)
			continue; // a library of fewer chunks than that: the same window again
		lastBytes = s.bytes;
		// The chunks, which the process only writes, past the acks' page, which it reads:
		// write-combined where the kext maps parts so.
		RgfxRegion::Block b =
		    region.allocate(s.bytes, RgfxRegion::kDefaultBlockAlign, kRgfxStagingPage);
		if (!b.ok)
			continue;
		w->offset = b.offset;
		w->shape = s;
		for (uint32_t i = 0; i < s.blocks; i++) {
			w->ackOffset[i] = b.offset + 64 * static_cast<uint64_t>(i);
			w->ack[i] = reinterpret_cast<volatile uint64_t *>(b.ptr + 64 * i);
			__atomic_store_n(w->ack[i], 0, __ATOMIC_RELEASE);
			w->blockOffset[i] = b.offset + kRgfxStagingPage + s.chunk * i;
			w->block[i] = b.ptr + kRgfxStagingPage + s.chunk * i;
		}
		if (s.chunk < rgfxStagingShape(length, kRgfxStagingChunkMax, 2).chunk) {
			static std::atomic<bool> logged{false};
			if (!logged.exchange(true))
				os_log(rgfxLog(),
				       "RGFX: a library of %llu bytes streams in chunks of %llu bytes: the region "
				       "had no room for a larger window (logged once)",
				       (unsigned long long)length, (unsigned long long)s.chunk);
		}
		return true;
	} while (rgfxStagingSmaller(&chunkMax, &blocksMax));
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true))
		os_log_error(rgfxLog(),
		             "RGFX: no room in the region for a library's staging window, even of %llu "
		             "bytes: the library of %llu bytes is not made (logged once)",
		             (unsigned long long)rgfxStagingShape(length, kRgfxStagingPage, 2).bytes,
		             (unsigned long long)length);
	return false;
}

// Waits, with no deadline, for the host to have copied block `i`'s last chunk out (none posted:
// no wait), `idle` between looks: whether it did, false where `idle` ended the wait first (the
// device stopped).
bool awaitBlock(const Window &w, uint32_t i, RgfxStreamIdle idle, void *idleContext)
{
	for (uint64_t looks = 0; __atomic_load_n(w.ack[i], __ATOMIC_ACQUIRE) != w.expected[i];) {
		if (!idle(idleContext, ++looks))
			return false;
	}
	return true;
}

} // namespace

bool rgfxStreamLibrary(RgfxRegion &region, RgfxSerializer &ser, const uint8_t *bytes,
                       uint64_t length, const uint8_t *key, RgfxObjId *outObjId,
                       uint32_t *outStatus, RgfxStreamIdle idle, void *idleContext)
{
	if (bytes == nullptr || length == 0)
		return false;
	std::lock_guard<std::mutex> guard(streamLock());
	Window w;
	if (!makeWindow(region, length, &w))
		return false;
	const uint64_t chunk = w.shape.chunk;
	const RgfxObjId objId = ser.allocLibraryId();
	bool streamed = true, copiedOut = true;
	uint32_t i = 0;
	for (uint64_t at = 0; at < length; at += chunk, i = (i + 1) % w.shape.blocks) {
		const uint64_t n = length - at < chunk ? length - at : chunk;
		if (!awaitBlock(w, i, idle, idleContext)) {
			streamed = copiedOut = false;
			break;
		}
		std::memcpy(const_cast<uint8_t *>(w.block[i]), bytes + at, n);
		const uint64_t token = g_nextToken++;
		bool posted = false;
		for (int r = 0; r < 2000 && !posted; r++) {
			posted = ser.postLibraryChunk(objId, w.blockOffset[i], n, length, at, w.ackOffset[i],
			                              token, key, outStatus);
			if (!posted)
				usleep(1000);
		}
		if (!posted) {
			streamed = false;
			break;
		}
		w.expected[i] = token;
	}
	// The window goes back once the host has copied out every chunk it took (the last chunk's
	// answer comes once the library is made from them all, so this rarely waits); a wait the
	// device's stop ended keeps it, as the host may have read it still.
	for (uint32_t b = 0; copiedOut && b < w.shape.blocks; b++)
		copiedOut = awaitBlock(w, b, idle, idleContext);
	if (copiedOut) {
		region.release(w.offset);
	} else {
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true))
			os_log_error(rgfxLog(),
			             "RGFX: the device stopped before the host copied a library's chunk out of "
			             "its staging window: the library is not made, and the window's %llu bytes "
			             "are kept (logged once)",
			             (unsigned long long)w.shape.bytes);
	}
	if (!streamed || !copiedOut)
		return false;
	*outObjId = objId;
	return true;
}
