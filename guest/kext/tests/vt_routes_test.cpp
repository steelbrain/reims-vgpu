// The native test of RgfxVtRoutes.hpp: which clients a host message goes to, the `-uui` the kext
// sends as a client lets go of a UUID, the runs a message of a client's buffer lies in, and
// whether the caps list a decoder for the VideoToolbox service to serve.
#include "RgfxVtRoutes.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
// A `vtpv` header of `type` for `uuid`.
void header(uint8_t out[kRgfxVtHeaderBytes], const char (&type)[5], uint8_t uuid)
{
	std::memset(out, 0, kRgfxVtHeaderBytes);
	const uint8_t head[8] = {0, 0, 0, 48, 'v', 't', 'p', 'v'};
	std::memcpy(out, head, sizeof(head));
	std::memcpy(out + 8, type, 4);
	std::memset(out + 16, uuid, kRgfxVtUuidBytes);
}

// A client's queue, as an IOSharedDataQueue is to it: `rings` counts the messages that came to it
// empty, for which alone it wakes its reader. A message's place is its own for good.
struct FakeQueue {
	std::vector<std::vector<uint8_t>> all;
	size_t head = 0;
	uint32_t rings = 0;

	FakeQueue() { all.reserve(1000); }
	const void *peek() const { return head == all.size() ? nullptr : &all[head]; }
	bool dequeue(void *data, uint32_t *size)
	{
		const uint32_t capacity = *size;
		*size = static_cast<uint32_t>(all[head].size());
		if (*size > capacity)
			return false;
		std::memcpy(data, all[head++].data(), *size);
		return true;
	}
	void enqueue(const std::vector<uint8_t> &message)
	{
		rings += !peek();
		all.push_back(message);
	}
};

// A client as the service holds one: its queue, the messages kept for it and what is known of its
// reader. `deliver` and `ready` are the service's, message by message.
struct FakeClient {
	FakeQueue queue;
	std::vector<std::vector<uint8_t>> kept;
	RgfxVtReader reader;
	bool full = false; // the queue, where it has any message

	void deliver(uint8_t n)
	{
		if (kept.empty() && !(full && queue.peek()))
			queue.enqueue({n, n});
		else
			kept.push_back({n, n});
	}
	// The reader says that it is ready for more: whether that rang it.
	bool ready(uint32_t capacity = 4)
	{
		const uint32_t rang = queue.rings;
		uint8_t bytes[4];
		const bool may = reader.ready(
		    queue, bytes, capacity, [&](uint32_t at, const uint8_t *message, uint32_t length) {
			    kept.insert(kept.begin() + at, std::vector<uint8_t>(message, message + length));
			    return true;
		    });
		if (may) {
			for (const std::vector<uint8_t> &message : kept)
				queue.enqueue(message);
			kept.clear();
			reader.queued(queue);
		}
		return queue.rings != rang;
	}
	// The reader reads up to `most` messages, each into `read`.
	void reads(std::vector<uint8_t> &read, uint32_t most)
	{
		uint8_t bytes[4];
		for (uint32_t length = 4; most-- && queue.peek(); length = 4)
			if (queue.dequeue(bytes, &length))
				read.push_back(bytes[0]);
	}
};
} // namespace

int main()
{
	static_assert(RGFX_FEATURE_VT_MESSAGES == (1ull << 52), "VT_MESSAGES is bit 52");
	static_assert(RGFX_CMD_VT_MESSAGE == 0x2fa, "VT_MESSAGE is 0x2fa");
	static_assert(RGFX_EVT_VT_STATUS == 0x40d && RGFX_EVT_VT_MESSAGE == 0x40e,
	              "VT_STATUS and VT_MESSAGE are 0x40d and 0x40e");
	static_assert(sizeof(RgfxVtMessage) == RGFX_VT_MESSAGE_RUNS_OFFSET, "runs follow the struct");
	static_assert(sizeof(RgfxVtHostMessage) == RGFX_VT_HOST_MESSAGE_BYTES_OFFSET,
	              "bytes follow the struct");

	// What a host message is: for its UUID, a `Bye!` for all, a `rels` box, or unreadable.
	{
		uint8_t m[kRgfxVtHeaderBytes];
		uint8_t uuid[kRgfxVtUuidBytes] = {};
		header(m, "decs", 0x5a);
		check(rgfxVtHostMessage(m, sizeof(m), uuid) == kRgfxVtForUuid && uuid[0] == 0x5a &&
		          uuid[15] == 0x5a,
		      "a vtpv message goes to its UUID's clients");
		header(m, "Bye!", 0);
		check(rgfxVtHostMessage(m, sizeof(m), uuid) == kRgfxVtByeAll, "a Bye! goes to all");
		check(rgfxVtHostMessage(m, 47, uuid) == kRgfxVtUnreadable, "47 bytes are no header");
		m[3] = 40;
		check(rgfxVtHostMessage(m, sizeof(m), uuid) == kRgfxVtUnreadable,
		      "a header atom under 48 bytes is unreadable");
		const uint8_t rels[16] = {0, 0, 0, 16, 'r', 'e', 'l', 's'};
		check(rgfxVtHostMessage(rels, sizeof(rels), uuid) == kRgfxVtReleases, "a rels box");
	}

	// The `-uui`: Apple's kext's 48 bytes.
	{
		uint8_t uuid[kRgfxVtUuidBytes];
		std::memset(uuid, 0x11, sizeof(uuid));
		uint8_t m[kRgfxVtHeaderBytes];
		std::memset(m, 0xee, sizeof(m));
		rgfxVtForgetMessage(m, uuid);
		uint8_t expected[kRgfxVtHeaderBytes] = {0, 0, 0, 48, 'v', 't', 'p', 'v', '-', 'u', 'u', 'i'};
		std::memset(expected + 16, 0x11, kRgfxVtUuidBytes);
		check(!std::memcmp(m, expected, sizeof(m)), "the -uui is a bare header of the UUID");
	}

	// Routes: each UUID's clients once each, a deregistration of a held UUID says so, and a
	// client's close lets go of each UUID it held, each once.
	{
		static RgfxVtRoutes routes;
		routes.count = 0;
		int a = 0, b = 0;
		bool aGone = false, bGone = false;
		uint8_t u1[kRgfxVtUuidBytes], u2[kRgfxVtUuidBytes];
		std::memset(u1, 1, sizeof(u1));
		std::memset(u2, 2, sizeof(u2));
		check(routes.add(u1, &a, aGone) && routes.add(u1, &a, aGone) &&
		          routes.add(u1, &b, bGone) && routes.add(u2, &a, aGone),
		      "registrations are taken, a repeat too");
		const void *clients[4];
		check(routes.clientsOf(u1, clients, 4) == 2 && clients[0] == &a && clients[1] == &b,
		      "a UUID's clients, each once, in order");
		check(routes.clientsOf(u2, clients, 4) == 1 && clients[0] == &a, "the other UUID's");
		check(routes.remove(u1, &b) && !routes.remove(u1, &b),
		      "a held UUID's deregistration says so, an unheld one's does not");
		check(routes.clientsOf(u1, clients, 4) == 1, "the UUID's other client stays");
		uint8_t held[4][kRgfxVtUuidBytes];
		check(routes.removeClient(&a, held, 4) == 2 && held[0][0] == 1 && held[1][0] == 2,
		      "a close lets go of each UUID once, in order");
		check(routes.count == 0, "no route is left");
		for (uint32_t i = 0; i < kRgfxVtRoutesMax; i++)
			routes.add(u1, &a, aGone);
		check(!routes.add(u1, &b, bGone), "a full table takes no more");
	}

	// A client that closed registers no more: no route to it is left for a host message to follow.
	{
		static RgfxVtRoutes routes;
		routes.count = 0;
		int a = 0, b = 0;
		bool aGone = false, bGone = false;
		uint8_t u1[kRgfxVtUuidBytes], u2[kRgfxVtUuidBytes];
		std::memset(u1, 1, sizeof(u1));
		std::memset(u2, 2, sizeof(u2));
		check(routes.add(u1, &a, aGone) && routes.add(u1, &b, bGone), "two clients of a UUID");
		uint8_t held[4][kRgfxVtUuidBytes];
		check(routes.closeClient(&a, aGone, held, 4) == 1 && held[0][0] == 1 && aGone,
		      "a close lets go of the client's UUID");
		check(!routes.add(u1, &a, aGone) && !routes.add(u2, &a, aGone),
		      "a registration after the close is refused");
		const void *clients[4];
		check(routes.clientsOf(u1, clients, 4) == 1 && clients[0] == &b &&
		          routes.clientsOf(u2, clients, 4) == 0,
		      "no route to the closed client is left");
		check(routes.add(u2, &b, bGone), "the other client still registers");
		check(routes.closeClient(&b, bGone, nullptr, 0) == 0 && routes.count == 0,
		      "a close with no room for its UUIDs lets go of them all the same");
	}

	// The runs of a message: the first `length` bytes of the buffer's runs.
	{
		const RgfxPageRun buffer[2] = {{0x10000, 0x4000}, {0x40000, 0x8000}};
		RgfxPageRun out[2];
		check(rgfxVtMessageRuns(buffer, 2, 48, out, 2) == 1 && out[0].address == 0x10000 &&
		          out[0].length == 48,
		      "a short message in the first run");
		check(rgfxVtMessageRuns(buffer, 2, 0x5000, out, 2) == 2 && out[1].address == 0x40000 &&
		          out[1].length == 0x1000,
		      "a longer one into the second");
		check(rgfxVtMessageRuns(buffer, 2, 0xc001, out, 2) == 0, "more than the runs hold");
		check(rgfxVtMessageRuns(buffer, 2, 0x5000, out, 1) == 0, "more runs than fit");
	}

	// A host `rels` names the lends it lets go of, each big-endian.
	{
		const uint8_t rels[24] = {0, 0, 0, 24, 'r', 'e', 'l', 's', 0, 0, 0, 0, 0, 0, 0, 7,
		                          0, 0, 0, 1, 0, 0, 0, 2};
		uint64_t out[2] = {};
		check(rgfxVtReleasedLends(rels, sizeof(rels), out, 2) == 2 && out[0] == 7 &&
		          out[1] == 0x100000002ull,
		      "a rels of two lends");
		check(rgfxVtReleasedLends(rels, sizeof(rels), out, 1) == 1 && out[0] == 7,
		      "at most what fits");
		check(rgfxVtReleasedLends(rels, 20, out, 2) == 0, "a box its size does not span");
		check(rgfxVtReleasedLends(rels, 8, out, 2) == 0, "a box of no lend");
	}

	// A VT_MESSAGE that lends surfaces: its struct, its runs, then each surface's record and runs.
	{
		const RgfxPageRun runs[1] = {{0x10000, 0x200}};
		const RgfxPageRun first[2] = {{0x80000, 0x1000}, {0x90000, 0x2000}};
		const RgfxPageRun second[1] = {{0xa0000, 0x3000}};
		RgfxVtLent lent[2] = {};
		lent[0].record.lend = 3;
		lent[0].record.run_count = 2;
		lent[0].runs = first;
		lent[1].record.lend = 4;
		lent[1].record.run_count = 1;
		lent[1].runs = second;
		uint8_t out[512];
		const uint32_t size = rgfxVtPackMessage(0x200, runs, 1, lent, 2, out, sizeof(out));
		const uint32_t expected = RGFX_VT_MESSAGE_RUNS_OFFSET + 16 + 2 * sizeof(RgfxVtSurface) +
		                          3 * 16;
		RgfxVtMessage head;
		std::memcpy(&head, out, sizeof(head));
		check(size == expected && head.length == 0x200 && head.run_count == 1 &&
		          head.surface_count == 2 && head.surfaces[0] == 3 && head.surfaces[1] == 4 &&
		          head.surfaces[2] == 0,
		      "the struct names the lends");
		RgfxVtSurface record;
		RgfxPageRun run;
		const uint32_t second_at = RGFX_VT_MESSAGE_RUNS_OFFSET + 16 + sizeof(RgfxVtSurface) + 32;
		std::memcpy(&record, out + second_at, sizeof(record));
		std::memcpy(&run, out + second_at + sizeof(record), sizeof(run));
		check(record.lend == 4 && run.address == 0xa0000 && run.length == 0x3000,
		      "the second surface's record and run follow the first's");
		check(rgfxVtPackMessage(0x200, runs, 1, lent, 2, out, expected - 1) == 0,
		      "a message that does not fit");
		RgfxVtLent six[6] = {};
		check(rgfxVtPackMessage(0x200, runs, 1, six, 6, out, sizeof(out)) == 0,
		      "more surfaces than a message names");
		// A surface whose runs are its run table's: the flag stays in its record, and its runs
		// are counted without it.
		lent[1].record.run_count = 1 | RGFX_VT_SURFACE_RUN_TABLE;
		check(rgfxVtSurfaceRuns(lent[1].record) == 1, "a run table's runs are counted");
		check(rgfxVtPackMessage(0x200, runs, 1, lent, 2, out, sizeof(out)) == expected,
		      "a message lending a run table packs as one lending runs");
		std::memcpy(&record, out + second_at, sizeof(record));
		std::memcpy(&run, out + second_at + sizeof(record), sizeof(run));
		check(record.run_count == (1 | RGFX_VT_SURFACE_RUN_TABLE) && run.address == 0xa0000,
		      "the record keeps the flag, the table's run follows it");
		// A surface the host is to read in its device cache: each one's follows them all.
		lent[1].cache = 0x40000;
		check(rgfxVtPackMessage(0x200, runs, 1, lent, 2, out, sizeof(out)) == expected + 16,
		      "a message that names a cache has one for each surface");
		uint64_t caches[2];
		std::memcpy(caches, out + expected, sizeof(caches));
		check(caches[0] == 0 && caches[1] == 0x40000, "0 for the surface in its pages");
		check(rgfxVtPackMessage(0x200, runs, 1, lent, 2, out, expected + 15) == 0,
		      "the caches are of its size");
	}

	// An encoder's source frame is the one surface the host reads alone.
	{
		uint8_t message[kRgfxVtHeaderBytes] = {0, 0, 0, 48, 'v', 't', 'p', 'v', 'e', 'f', 'r', 'm'};
		check(rgfxVtLendsSource(message, sizeof(message)), "an efrm lends a source");
		check(!rgfxVtLendsSource(message, sizeof(message) - 1), "a message short of its header");
		check(!rgfxVtLendsSource(nullptr, sizeof(message)), "no message");
		message[8] = 'd';
		check(!rgfxVtLendsSource(message, sizeof(message)), "a dfrm lends an output");
	}

	// The room each surface a message lends has for its runs: what the message, its runs and the
	// surfaces before it leave, shared evenly with those after it.
	{
		RgfxVtLent lent[2] = {};
		const uint32_t max = 16384, surface = sizeof(RgfxVtSurface) + 8;
		const uint32_t alone = (max - RGFX_VT_MESSAGE_RUNS_OFFSET - 16 - surface) / 16;
		check(rgfxVtSurfaceRunsRoom(1, lent, 0, 0, max) == alone, "one surface takes the rest");
		check(rgfxVtSurfaceRunsRoom(1, lent, 0, 1, max) ==
		          ((max - RGFX_VT_MESSAGE_RUNS_OFFSET - 16) / 2 - surface) / 16,
		      "two surfaces share it");
		lent[0].record.run_count = 100 | RGFX_VT_SURFACE_RUN_TABLE;
		check(rgfxVtSurfaceRunsRoom(1, lent, 1, 0, max) ==
		          (max - RGFX_VT_MESSAGE_RUNS_OFFSET - 16 - 2 * surface - 100 * 16) / 16,
		      "the surface after one lent takes what it left");
		check(rgfxVtSurfaceRunsRoom(1020, lent, 0, 0, max) == 0, "a message's runs fill it");
		// A surface given its room packs into the message.
		RgfxPageRun one[1] = {{0x4000, 0x4000}};
		static RgfxPageRun many[1024];
		lent[0].record.run_count = alone;
		lent[0].runs = many;
		lent[0].cache = 0x40000;
		static uint8_t out[16384];
		check(rgfxVtPackMessage(0x200, one, 1, lent, 1, out, max) != 0, "its room fits");
		lent[0].record.run_count = alone + 1;
		check(rgfxVtPackMessage(0x200, one, 1, lent, 1, out, max) == 0, "a run more does not");
	}

	// A reader that stops at messages it can't place is rung for those behind them, and reads each
	// message once and in order, whatever came meanwhile.
	for (uint32_t stops = 1; stops <= 5; stops++) {
		FakeClient client;
		std::vector<uint8_t> read, sent;
		uint32_t rung = 0;
		for (uint8_t n = 0; n < 60; n++) {
			client.full = n % 7 > 4; // now and then
			client.deliver(n);
			sent.push_back(n);
			if (n % 4 != 3 || client.queue.rings == rung)
				continue; // busy, or asleep
			rung = client.queue.rings;
			client.reads(read, stops);
			client.ready();
		}
		client.full = false;
		for (int i = 0; i < 100 && client.queue.rings != rung; i++) {
			rung = client.queue.rings;
			client.reads(read, stops);
			client.ready();
		}
		check(read == sent, "a reader that stops early reads every message, once and in order");
		check(!client.queue.peek() && client.kept.empty(), "nothing is left for it");
	}

	// A reader that reads nothing when it is rung is not rung for ever, and is again once it reads.
	{
		FakeClient client;
		std::vector<uint8_t> read;
		for (uint8_t n = 1; n <= 3; n++)
			client.deliver(n);
		uint32_t rung = 0;
		while (rung < 100 && client.ready())
			rung++;
		check(rung == kRgfxVtRingsUnread, "a reader that reads nothing is rung a few times");
		client.deliver(4);
		check(!client.ready(), "and no more");
		client.reads(read, 1);
		check(client.ready(), "one that reads a message again is rung for the next");
		client.reads(read, 9);
		check(client.ready() == false && read == std::vector<uint8_t>({1, 2, 3, 4}),
		      "and has had each once, in order");
	}

	// Where a message can't be taken, none behind it is read before those already taken.
	{
		FakeClient client;
		std::vector<uint8_t> read;
		client.deliver(1);
		client.queue.enqueue({2, 2, 2});
		client.deliver(3);
		check(!client.ready(2), "a message past the room for it is not taken");
		client.deliver(4);
		check(!client.ready() && client.kept.size() == 2, "and nothing is queued behind it again");
		client.reads(read, 9);
		check(!client.ready() && read == std::vector<uint8_t>({2, 3}), "not even once those are read");
	}

	// The service serves a host whose caps list a decode entry of H.264 or HEVC with a profile.
	{
		RgfxVideoCaps caps = {};
		check(!rgfxVtServesDecoders(caps), "an older host's caps serve nothing");
		caps.version = RGFX_VIDEO_CAPS_VERSION;
		caps.codec_count = 1;
		caps.codecs[0].codec = RGFX_VIDEO_CODEC_H264;
		caps.codecs[0].direction = RGFX_VIDEO_ENCODE;
		caps.codecs[0].profiles = RGFX_VIDEO_H264_HIGH;
		check(!rgfxVtServesDecoders(caps), "an encoder alone serves nothing");
		caps.codecs[0].direction = RGFX_VIDEO_DECODE;
		check(rgfxVtServesDecoders(caps), "an H.264 decoder is served");
		caps.codecs[0].profiles = 0;
		check(!rgfxVtServesDecoders(caps), "a decoder of no profile is not");
		caps.codecs[1] = caps.codecs[0];
		caps.codecs[1].codec = RGFX_VIDEO_CODEC_HEVC;
		caps.codecs[1].profiles = RGFX_VIDEO_HEVC_MAIN;
		check(!rgfxVtServesDecoders(caps), "an entry past the count is not read");
		caps.codec_count = 2;
		check(rgfxVtServesDecoders(caps), "an HEVC decoder is served");
	}

	// The service serves an arm64 guest of macOS 14 and later.
	check(!rgfxVtServesRelease(22, false), "none on arm64 macOS 13");
	check(rgfxVtServesRelease(23, false) && rgfxVtServesRelease(24, false) &&
	          rgfxVtServesRelease(25, false) && rgfxVtServesRelease(26, false),
	      "arm64 macOS 14, 15, 26 and 27 are served");
	// And an x86-64 guest of macOS 14 alone: 15's and 26's VideoToolbox ends its waits for the
	// host at once, and a program that opens the service on 26 loses AppleGVA's H.264.
	check(!rgfxVtServesRelease(20, true) && !rgfxVtServesRelease(21, true) &&
	          !rgfxVtServesRelease(22, true),
	      "none on x86-64 macOS 11 to 13");
	check(rgfxVtServesRelease(23, true), "x86-64 macOS 14 is served");
	check(!rgfxVtServesRelease(24, true) && !rgfxVtServesRelease(25, true),
	      "none on x86-64 macOS 15 and 26");

	std::printf("vt_routes_test: %d checks passed\n", checks);
	return 0;
}
