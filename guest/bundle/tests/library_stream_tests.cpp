/*
 * library_stream_tests: a library streamed through a staging window made for it
 * (RgfxLibraryStream.hpp), against a host of the test's own on the kext's forwarding route: the
 * window's shape for each library, its fallbacks where the region refuses it, the chunks' bytes
 * and order, and the window going back once every chunk is copied out, an ack that comes late,
 * past any fixed bound, waited for, and a wait for one the device's stop ends.
 * Part of the serialiser check (serializer_tests.cpp calls rgfxLibraryStreamTests). No Metal.
 */

#include <cstdint>
#include <cstring>
#include <vector>

#include "RgfxLibraryStream.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK, g_checks

void rgfxLibraryStreamTests();

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kMiB = 1ull << 20;

// The region's memory and the kext's blocks over it: first fit from the floor, each take and give
// logged; a take larger than `largest` refused, as a fragmented region refuses it.
struct Blocks {
	std::vector<uint8_t> mem;
	struct Held {
		uint64_t offset, size;
	};
	std::vector<Held> held;
	std::vector<uint64_t> takes, gives; // sizes asked for, offsets given back
	uint64_t largest = ~0ull;

	explicit Blocks(uint64_t bytes) : mem(RGFX_ALLOCATIONS_OFFSET + bytes, 0xee) {}

	static bool alloc(void *context, uint64_t size, uint64_t align, uint64_t *offset)
	{
		Blocks *b = static_cast<Blocks *>(context);
		b->takes.push_back(size);
		if (size > b->largest)
			return false;
		uint64_t at = RGFX_ALLOCATIONS_OFFSET;
		for (bool moved = true; moved;) {
			moved = false;
			at = (at + align - 1) & ~(align - 1);
			for (const Held &h : b->held)
				if (at < h.offset + h.size && h.offset < at + size) {
					at = h.offset + h.size;
					moved = true;
				}
		}
		if (at + size > b->mem.size())
			return false;
		b->held.push_back({at, size});
		*offset = at;
		return true;
	}

	static void release(void *context, uint64_t offset)
	{
		Blocks *b = static_cast<Blocks *>(context);
		b->gives.push_back(offset);
		for (size_t i = 0; i < b->held.size(); i++)
			if (b->held[i].offset == offset) {
				b->held.erase(b->held.begin() + i);
				return;
			}
	}
};

// The host: takes each LIBRARY_FROM_REGION off the forward, appends its chunk's bytes, and writes
// its ack, answering the last chunk with `answer`. The chunk at `late` it acks late, as a host
// whose lane takes the chunk behind a compile does: its ack is held until the stream has idled
// past `lateUs` (idle), each chunk noting whether the late ack had come by its post. Where the
// stream has idled past `stopUs` first, the device stops: the held ack never comes, and the idle
// answers that the wait ends, counting each look it is asked after the stop.
struct Host {
	Blocks *blocks;
	std::vector<uint8_t> library;
	std::vector<RgfxLibraryFromRegion> chunks;
	std::vector<bool> afterLate;
	uint32_t answer = RGFX_STATUS_OK;
	uint64_t late = ~0ull;
	uint64_t lateUs = 0;
	bool held = false, acked = false;
	uint64_t heldAt = 0, heldValue = 0;
	uint64_t idledUs = 0, idles = 0;
	uint64_t stopUs = ~0ull;
	bool stopped = false;
	uint64_t looksStopped = 0;
	uint64_t nextSeqno = 1;

	void ack(uint64_t at, uint64_t value)
	{
		std::memcpy(blocks->mem.data() + at, &value, sizeof(value));
	}

	// The stream's idle, which sleeps not: counts what rgfxStreamIdleSleep would have slept, and
	// acks the late chunk once that passes `lateUs`, unless it passed `stopUs` first. Past a
	// thousand looks after the stop it acks all the same, so a stream that does not see the stop
	// ends (and the test then fails) rather than looking for good.
	static bool idle(void *context, uint64_t looks)
	{
		Host *h = static_cast<Host *>(context);
		CHECK(looks >= 1);
		h->idles++;
		h->idledUs += rgfxStreamIdleUs(looks);
		if (h->idledUs > h->stopUs)
			h->stopped = true;
		if (h->stopped && ++h->looksStopped > 1000 && h->held) {
			h->ack(h->heldAt, h->heldValue);
			h->held = false;
		}
		if (h->held && !h->stopped && h->idledUs > h->lateUs) {
			h->ack(h->heldAt, h->heldValue);
			h->held = false;
			h->acked = true;
		}
		return !h->stopped;
	}

	static bool forward(void *context, const void *message, uint32_t size, uint64_t *out_seqno,
	                    uint32_t *out_status)
	{
		Host *h = static_cast<Host *>(context);
		*out_seqno = h->nextSeqno++;
		if (out_status)
			*out_status = kRgfxNoAnswer;
		RgfxLibraryFromRegion m = {};
		CHECK(size == sizeof(m));
		std::memcpy(&m, message, sizeof(m));
		CHECK(m.header.type == RGFX_CMD_LIBRARY_FROM_REGION);
		CHECK(m.chunk_offset == h->library.size()); // in order
		h->chunks.push_back(m);
		h->afterLate.push_back(h->acked);
		const uint8_t *base = h->blocks->mem.data();
		h->library.insert(h->library.end(), base + m.region_offset,
		                  base + m.region_offset + m.byte_length);
		if (m.chunk_offset == h->late) {
			h->held = true;
			h->heldAt = m.ack_offset;
			h->heldValue = m.ack_value;
		} else {
			h->ack(m.ack_offset, m.ack_value);
		}
		if (m.chunk_offset + m.byte_length >= m.total_length && out_status)
			*out_status = h->answer;
		return true;
	}
};

std::vector<uint8_t> pattern(uint64_t n)
{
	std::vector<uint8_t> v(n);
	for (uint64_t i = 0; i < n; i++)
		v[i] = static_cast<uint8_t>(i * 131 + (i >> 12));
	return v;
}

// Streams `length` bytes through a region of `regionBytes` whose largest take is `largest`:
// what the host made, the window's takes and gives, and the stream's answer.
struct Run {
	bool ok;
	uint32_t status;
	Host host;
	std::vector<uint64_t> takes, gives;
	size_t heldAfter;
};

Run stream(uint64_t length, uint64_t regionBytes, uint64_t largest, uint64_t late = ~0ull,
           uint64_t lateUs = 0, uint64_t stopUs = ~0ull)
{
	Blocks blocks(regionBytes);
	blocks.largest = largest;
	RgfxRegion region(blocks.mem.data(), blocks.mem.size());
	region.setBlockSource(&Blocks::alloc, &Blocks::release, &blocks);
	Run run = {};
	run.host.blocks = &blocks;
	run.host.late = late;
	run.host.lateUs = lateUs;
	run.host.stopUs = stopUs;
	RgfxRingWriter writer(&Host::forward, &run.host, 4096);
	RgfxIdSpace ids;
	RgfxSerializer ser(writer, ids);
	const std::vector<uint8_t> lib = pattern(length);
	RgfxObjId objId = 0;
	run.status = kRgfxNoAnswer;
	run.ok = rgfxStreamLibrary(region, ser, lib.data(), lib.size(), nullptr, &objId, &run.status,
	                           &Host::idle, &run.host);
	if (run.ok) {
		CHECK(objId != 0);
		CHECK(run.host.library == lib); // every byte, in order
		for (const RgfxLibraryFromRegion &c : run.host.chunks)
			CHECK(c.obj_id == objId && c.total_length == length);
	}
	run.takes = blocks.takes;
	run.gives = blocks.gives;
	run.heldAfter = blocks.held.size();
	return run;
}

// The window's shape: a chunk block for each chunk of a library, up to kRgfxStagingBlocks, each
// chunk the library split evenly in whole pages, so the window is never more than the library and
// five pages; where the region refuses it, two blocks, then smaller chunks in turn, down to a page.
void test_staging_shapes()
{
	constexpr uint32_t kBlocks = kRgfxStagingBlocks;
	RgfxStagingShape s = rgfxStagingShape(12296, kRgfxStagingChunkMax, kBlocks); // Photo Booth's
	CHECK(s.chunk == 4 * kPage && s.blocks == 1 && s.bytes == 5 * kPage);
	s = rgfxStagingShape(kPage, kRgfxStagingChunkMax, kBlocks);
	CHECK(s.chunk == kPage && s.blocks == 1 && s.bytes == 2 * kPage);
	s = rgfxStagingShape(kRgfxStagingChunkMax, kRgfxStagingChunkMax, kBlocks);
	CHECK(s.chunk == kRgfxStagingChunkMax && s.blocks == 1);
	s = rgfxStagingShape(3 * kMiB, kRgfxStagingChunkMax, kBlocks); // two chunks of 1.5 MiB
	CHECK(s.chunk == 3 * kMiB / 2 && s.blocks == 2 && s.bytes == kPage + 3 * kMiB);
	s = rgfxStagingShape(6 * kMiB, kRgfxStagingChunkMax, kBlocks);
	CHECK(s.chunk == 2 * kMiB && s.blocks == 3 && s.bytes == kPage + 6 * kMiB);
	s = rgfxStagingShape(160000000, kRgfxStagingChunkMax, kBlocks); // QuartzCore's: 77 chunks
	CHECK(s.blocks == 4 && s.chunk <= kRgfxStagingChunkMax && 77 * s.chunk >= 160000000 &&
	      76 * s.chunk < 160000000);
	CHECK(s.bytes <= kPage + 8 * kMiB); // the most of the region any library's window takes
	for (uint64_t length = 1; length < 300 * kMiB; length = length * 3 + 7) {
		uint64_t max = kRgfxStagingChunkMax;
		uint32_t blocks = kBlocks;
		do {
			const RgfxStagingShape t = rgfxStagingShape(length, max, blocks);
			const uint64_t chunks = (length + t.chunk - 1) / t.chunk;
			CHECK(t.chunk % kPage == 0 && t.chunk >= kPage && t.chunk <= max);
			CHECK(t.blocks == (chunks < blocks ? chunks : blocks));
			CHECK(t.bytes == kPage + t.blocks * t.chunk);
			CHECK(t.bytes <= length + 5 * kPage && t.bytes <= kPage + blocks * max);
		} while (rgfxStagingSmaller(&max, &blocks));
	}
	uint64_t max = kRgfxStagingChunkMax;
	uint32_t blocks = kBlocks;
	std::vector<uint64_t> sizes = {blocks * max};
	while (rgfxStagingSmaller(&max, &blocks))
		sizes.push_back(blocks * max);
	CHECK((sizes == std::vector<uint64_t>{8 * kMiB, 4 * kMiB, kMiB, 256 * 1024, 64 * 1024,
	                                      16 * 1024, 2 * kPage}));
}

// A library through a window made for it: the window is its size, not a process-long one, and
// goes back once the stream is done, so a second stream takes a window of its own.
void test_window_made_and_given_back()
{
	Run small = stream(12296, 128 * kMiB, ~0ull);
	CHECK(small.ok && small.status == RGFX_STATUS_OK);
	CHECK((small.takes == std::vector<uint64_t>{5 * kPage}));
	CHECK(small.gives.size() == 1 && small.heldAfter == 0);
	CHECK(small.host.chunks.size() == 1 && small.host.chunks[0].byte_length == 12296);

	Run big = stream(11 * kMiB, 128 * kMiB, ~0ull); // six chunks through four blocks
	CHECK(big.ok && big.status == RGFX_STATUS_OK);
	const RgfxStagingShape s =
	    rgfxStagingShape(11 * kMiB, kRgfxStagingChunkMax, kRgfxStagingBlocks);
	CHECK((big.takes == std::vector<uint64_t>{s.bytes}) && s.blocks == 4);
	CHECK(big.host.chunks.size() == 6 && big.gives.size() == 1 && big.heldAfter == 0);
	// The four blocks in turn, each ack slot in the window's first page.
	for (size_t i = 1; i < big.host.chunks.size(); i++) {
		const RgfxLibraryFromRegion &c = big.host.chunks[i], &first = big.host.chunks[0];
		CHECK(c.region_offset == first.region_offset + i % 4 * s.chunk);
		CHECK(c.ack_offset == first.ack_offset + i % 4 * 64);
		CHECK(c.ack_value > big.host.chunks[i - 1].ack_value);
	}
}

// Where the region refuses the window, one of two blocks and then smaller chunks are asked for in
// turn, and the library still streams whole; a region with no room even for page-sized chunks
// refuses the library, holding nothing.
void test_window_falls_back()
{
	Run frag = stream(10 * kMiB, 128 * kMiB, 80 * 1024); // gaps of 80 KiB at most
	CHECK(frag.ok && frag.status == RGFX_STATUS_OK);
	CHECK(frag.takes.size() > 1 && frag.takes.back() <= 80 * 1024);
	for (size_t i = 1; i < frag.takes.size(); i++)
		CHECK(frag.takes[i] < frag.takes[i - 1]);
	CHECK(frag.host.chunks.size() > 2 && frag.gives.size() == 1 && frag.heldAfter == 0);

	Run half = stream(10 * kMiB, 128 * kMiB, 5 * kMiB); // room for two chunks of 2 MiB, not four
	CHECK(half.ok && half.host.chunks.size() == 5 && half.heldAfter == 0);
	CHECK((half.takes == std::vector<uint64_t>{kPage + 8 * kMiB, kPage + 4 * kMiB}));
	CHECK(half.host.chunks[0].region_offset == half.host.chunks[2].region_offset);

	Run tiny = stream(12296, 128 * kMiB, 3 * kPage); // a page of acks and one page a chunk
	CHECK(tiny.ok && tiny.host.chunks.size() == 4 && tiny.takes.back() == 3 * kPage);

	Run none = stream(12296, 128 * kMiB, 2 * kPage - 1);
	CHECK(!none.ok && none.host.chunks.empty() && none.gives.empty() && none.heldAfter == 0);
	CHECK(none.takes.back() == 3 * kPage); // the last ask: two page-sized chunk blocks
}

// The device's refusal of the library is its answer; the window still goes back. A chunk the host
// acks late, behind a compile, past the ten seconds a stream once waited, is waited for with no
// deadline: the stream goes on once it comes, and the window goes back only then.
void test_refused_and_late()
{
	{
		Blocks blocks(16 * kMiB);
		RgfxRegion region(blocks.mem.data(), blocks.mem.size());
		region.setBlockSource(&Blocks::alloc, &Blocks::release, &blocks);
		Host host;
		host.blocks = &blocks;
		host.answer = RGFX_STATUS_REFUSED;
		RgfxRingWriter writer(&Host::forward, &host, 4096);
		RgfxIdSpace ids;
		RgfxSerializer ser(writer, ids);
		const std::vector<uint8_t> lib = pattern(20000);
		RgfxObjId objId = 0;
		uint32_t status = 0;
		CHECK(rgfxStreamLibrary(region, ser, lib.data(), lib.size(), nullptr, &objId, &status));
		CHECK(status == RGFX_STATUS_REFUSED && blocks.gives.size() == 1 && blocks.held.empty());
	}
	constexpr uint64_t kPastTenSeconds = 10ull * 1000 * 1000 + 1;
	// Room for chunks of 512 KiB: six, the fifth (at 2 MiB) acked late. The stream is done, the
	// device made the library, and the window goes back once the late ack comes.
	Run lastLate = stream(3 * kMiB, 16 * kMiB, 2 * kMiB + kPage, /*late*/ 2 * kMiB,
	                      kPastTenSeconds);
	CHECK(lastLate.ok && lastLate.status == RGFX_STATUS_OK);
	CHECK(lastLate.host.chunks.size() == 6 && lastLate.host.chunks[0].byte_length == 512 * 1024);
	CHECK(lastLate.host.acked && lastLate.host.idledUs > kPastTenSeconds);
	CHECK(lastLate.gives.size() == 1 && lastLate.heldAfter == 0);
	// The idle's sleeps back off: 200 us at first, 5 ms once the wait is long.
	CHECK(rgfxStreamIdleUs(1) == 200 && rgfxStreamIdleUs(50) == 200 &&
	      rgfxStreamIdleUs(51) == 1000 && rgfxStreamIdleUs(251) == 5000 &&
	      rgfxStreamIdleUs(1ull << 40) == 5000);
	CHECK(lastLate.host.idles < 2500); // ten seconds in a few thousand looks, not fifty thousand
	// The first chunk acked late: its block is written again only once the ack comes, so the third
	// chunk, the first block's next, is posted after it, and the stream goes on whole.
	Run firstLate = stream(3 * kMiB, 16 * kMiB, 2 * kMiB + kPage, /*late*/ 0, kPastTenSeconds);
	CHECK(firstLate.ok && firstLate.status == RGFX_STATUS_OK);
	CHECK(firstLate.host.chunks.size() == 6 && firstLate.host.acked);
	CHECK(!firstLate.host.afterLate[0] && !firstLate.host.afterLate[1] &&
	      firstLate.host.afterLate[2]);
	CHECK(firstLate.host.chunks[2].region_offset == firstLate.host.chunks[0].region_offset);
	CHECK(firstLate.gives.size() == 1 && firstLate.heldAfter == 0);
	// Every ack on time: the stream never idles past them.
	Run onTime = stream(3 * kMiB, 16 * kMiB, 2 * kMiB + kPage);
	CHECK(onTime.ok && onTime.host.idles == 0 && !onTime.host.acked);
}

// A chunk whose ack the device's stop leaves unsent: the wait for it ends at the stop, with no
// look after it, the stream fails, and the window is kept, as the host may have read it still. So
// it does for the last chunk's ack, waited for before the window goes back, and for the first
// chunk's, waited for before its block is written again. The default idle answers so once the
// device stopped (rgfxStreamsStop, which the bundle calls as the kext closes the process's
// completions); a stream begun after the stop ends at its first look for an ack. Runs last: the
// stop is the process's.
void test_stopped()
{
	constexpr uint64_t kSecond = 1000 * 1000;
	Run lastUnacked = stream(3 * kMiB, 16 * kMiB, 2 * kMiB + kPage, /*late*/ 2 * kMiB,
	                         /*lateUs*/ ~0ull, /*stopUs*/ kSecond);
	CHECK(!lastUnacked.ok && lastUnacked.host.stopped);
	CHECK(lastUnacked.host.chunks.size() == 6);
	CHECK(lastUnacked.host.looksStopped == 1);
	CHECK(lastUnacked.gives.empty() && lastUnacked.heldAfter == 1);
	Run firstUnacked = stream(3 * kMiB, 16 * kMiB, 2 * kMiB + kPage, /*late*/ 0,
	                          /*lateUs*/ ~0ull, /*stopUs*/ kSecond);
	CHECK(!firstUnacked.ok && firstUnacked.host.stopped);
	CHECK(firstUnacked.host.chunks.size() == 2); // the third waits for the first's block
	CHECK(firstUnacked.host.looksStopped == 1);
	CHECK(firstUnacked.gives.empty() && firstUnacked.heldAfter == 1);

	CHECK(!rgfxStreamsStopped() && rgfxStreamIdleSleep(nullptr, 1));
	rgfxStreamsStop();
	CHECK(rgfxStreamsStopped() && !rgfxStreamIdleSleep(nullptr, 1));
}

} // namespace

void rgfxLibraryStreamTests()
{
	test_staging_shapes();
	test_window_made_and_given_back();
	test_window_falls_back();
	test_refused_and_late();
	test_stopped();
}
