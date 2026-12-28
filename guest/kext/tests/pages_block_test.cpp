// The native test of RgfxPagesBlock.hpp: a pages block's range rounded out to whole pages with
// the call's offset in the first, its runs counted and then written as one per stretch of
// contiguous segments, and its size in whole pages; and a span's runs and length taken to the
// end of its last 16 KiB page, as PAGES_16K names them, a carrying deferral's zeros among them;
// and how a block's pages are wired, and marked, for memory the process maps writable or
// read-only; and the physical alignment of the kext's chunks; and what a pages block's
// SURFACE_PAGES answer gives.
#include "RgfxPagesBlock.hpp"
#include "check.hpp"

#include <cstdio>
#include <vector>

namespace {
constexpr uint64_t kPage = 0x1000;

// A wired range's segments: `pages` physical pages in order, each answered as a segment of its
// own from the byte asked to its page's end, as getPhysicalSegment answers across pages that are
// not contiguous.
struct Pages {
	std::vector<uint64_t> pages;
	uint64_t operator()(uint64_t at, uint64_t *bytes) const
	{
		const uint64_t i = at / kPage;
		if (i >= pages.size() || pages[i] == 0) {
			*bytes = 0;
			return 0;
		}
		*bytes = kPage - at % kPage;
		return pages[i] + at % kPage;
	}
};
} // namespace

int main()
{
	RgfxPagesRange r = {};
	check(rgfxPagesRange(0x7000'0123, 0x2000, kPage, &r), "a range across three pages");
	check(r.base == 0x7000'0000 && r.length == 0x3000 && r.offset == 0x123,
	      "rounded out, the first byte's offset kept");
	check(rgfxPagesRange(0x7000'0000, 0x1000, kPage, &r) && r.base == 0x7000'0000 &&
	          r.length == 0x1000 && r.offset == 0,
	      "a page is itself");
	check(rgfxPagesRange(0x7000'0fff, 1, kPage, &r) && r.length == 0x1000 && r.offset == 0xfff,
	      "a page's last byte");
	check(!rgfxPagesRange(0x7000'0000, 0, kPage, &r), "an empty range");
	check(!rgfxPagesRange(UINT64_MAX - 0x10, 0x20, kPage, &r), "a range that wraps");
	check(!rgfxPagesRange(UINT64_MAX - 0x1800, 0x1000, kPage, &r), "one whose last page wraps");
	check(!rgfxPagesRange(0x1000, kRgfxPagesBlockMaxBytes + 1, kPage, &r), "one past the most");
	check(rgfxPagesRange(0, kRgfxPagesBlockMaxBytes, kPage, &r), "the most");
	check(!rgfxPagesRange(0x1000, 0x1000, 0x1800, &r), "a page that is no power of two");

	// Pages 0x10 and 0x11 meet, and 0x40, 0x41 and 0x42.
	Pages pages = {{0x10'000, 0x11'000, 0x40'000, 0x41'000, 0x42'000}};
	const uint64_t length = 5 * kPage;
	check(rgfxPagesRuns(length, pages, nullptr, 0) == 2, "counted: two stretches");
	pages.pages = {0x10'000, 0x11'000, 0x40'000, 0x30'000, 0x31'000};
	check(rgfxPagesRuns(length, pages, nullptr, 0) == 3, "three where the third page meets none");
	RgfxPageRun runs[3] = {};
	check(rgfxPagesRuns(length, pages, runs, 3) == 3, "written: as many as counted");
	check(runs[0].address == 0x10'000 && runs[0].length == 0x2000, "the first stretch");
	check(runs[1].address == 0x40'000 && runs[1].length == 0x1000, "the lone page");
	check(runs[2].address == 0x30'000 && runs[2].length == 0x2000, "the last stretch");
	check(rgfxPagesRuns(length, pages, runs, 2) == 0, "more runs than room: none");
	// A range that ends inside a segment takes its bytes alone.
	check(rgfxPagesRuns(kPage + 0x10, pages, runs, 3) == 1 && runs[0].length == 0x1010,
	      "a range ending inside a page");
	pages.pages = {0x10'000, 0};
	check(rgfxPagesRuns(2 * kPage, pages, nullptr, 0) == 0, "a page with no segment: none");
	check(rgfxPagesRuns(0, pages, nullptr, 0) == 0, "no bytes, no runs");

	check(rgfxPagesBlockSize(1, kPage) == kPage, "one run takes a page");
	check(rgfxPagesBlockSize(256, kPage) == kPage, "256 runs fill one");
	check(rgfxPagesBlockSize(257, kPage) == 2 * kPage, "257 take two");
	check(rgfxPagesBlockSize(1u << 24, kPage) == (1ull << 28), "a 64 GiB range of lone pages");

	// PAGES_16K: a span named in whole 16 KiB pages, as the guest's IOSurfaces' lengths are not
	// (0xfd2000 for 1920 x 1080 of 8 bytes, in 1013 runs whose last is 8 KiB).
	check(rgfxToPageEnd(0xfd2000, kRgfxPage16K) == 0xfd4000, "a 1080p surface to its page's end");
	check(rgfxToPageEnd(0x1000, kRgfxPage16K) == kRgfxPage16K, "a 4 KiB surface takes its page");
	check(rgfxToPageEnd(0x8000, kRgfxPage16K) == 0x8000, "whole pages are themselves");
	check(rgfxToPageEnd(0x1000, kPage) == 0x1000, "4 KiB pages leave 4 KiB lengths");
	RgfxPageRun span[3] = {{0x8000'0000, 0x8000}, {0x9000'0000, 0x4000}, {0xa000'0000, 0x2000}};
	rgfxRunsToPageEnd(span, 3, kRgfxPage16K);
	check(span[0].address == 0x8000'0000 && span[0].length == 0x8000 &&
	          span[1].address == 0x9000'0000 && span[1].length == 0x4000,
	      "the runs before the last stay as they are");
	check(span[2].address == 0xa000'0000 && span[2].length == 0x4000,
	      "the last run ends at its page's end");
	check(span[0].length + span[1].length + span[2].length ==
	          rgfxToPageEnd(0x8000 + 0x4000 + 0x2000, kRgfxPage16K),
	      "the runs cover the span's length taken to its page's end");
	RgfxPageRun lone = {0x8000'2000, 0x1000};
	rgfxRunsToPageEnd(&lone, 1, kRgfxPage16K);
	check(lone.address == 0x8000'2000 && lone.length == 0x2000,
	      "a run inside a page ends at that page's end, its start kept");
	RgfxPageRun whole = {0x8000'0000, 0x4000};
	rgfxRunsToPageEnd(&whole, 1, kRgfxPage16K);
	check(whole.length == 0x4000, "a whole page stays whole");
	rgfxRunsToPageEnd(nullptr, 0, kRgfxPage16K);
	// A carrying deferral's runs (RgfxDeferCarry.hpp): a resident page at its guest address, the
	// rest zeros to the surface's end in whole 4 KiB pages. The zeros are taken to the 16 KiB
	// page's end by where they lie, so the runs, each whole 4 KiB pages, sum to the length
	// postPages sends: of a surface of whole 16 KiB pages (0x300000), and of one that is not
	// (0x2fd000, 1920 x 1088 at 1.5 bytes a pixel). Page 0 resident, then page 1 after zeros.
	for (uint64_t length : {0x300000ull, 0x2fd000ull}) {
		for (uint64_t resident : {0ull, kRgfxPage16K}) {
			RgfxPageRun carry[3] = {};
			uint32_t n = 0;
			if (resident)
				carry[n++] = {RGFX_PAGE_RUN_ZEROS, resident};
			carry[n++] = {0x8000'4000, kRgfxPage16K};
			carry[n++] = {RGFX_PAGE_RUN_ZEROS, length - resident - kRgfxPage16K};
			rgfxRunsToPageEnd(carry, n, kRgfxPage16K);
			check(carry[n - 2].address == 0x8000'4000 && carry[n - 2].length == kRgfxPage16K,
			      "a carry's resident page stays as it is");
			uint64_t sum = 0;
			for (uint32_t i = 0; i < n; i++) {
				check(carry[i].length % kPage == 0, "a carry's runs are whole 4 KiB pages");
				sum += carry[i].length;
			}
			check(carry[n - 1].address == RGFX_PAGE_RUN_ZEROS,
			      "a carry's last run stays zeros");
			check(sum == rgfxToPageEnd(length, kRgfxPage16K),
			      "a carry's runs cover the surface taken to its 16 KiB page's end");
		}
	}

	// Writable memory: wired for reading and writing, a block of the process's, whatever the
	// word.
	const uint64_t pagesWord = RGFX_FEATURE_PAGES_BUFFERS;
	const uint64_t readOnlyWord = RGFX_FEATURE_PAGES_BUFFERS | RGFX_FEATURE_READ_ONLY_PAGES;
	const uint64_t unchangingWord = readOnlyWord | RGFX_FEATURE_UNCHANGING_PAGES;
	for (uint64_t word : {pagesWord, readOnlyWord, unchangingWord}) {
		const RgfxPagesWiring w = rgfxPagesWiring(kRgfxPagesWritable, word);
		check(w.access == RgfxPagesAccess::kReadWrite && w.flags == RGFX_SURFACE_PAGES_PRIVATE,
		      "writable memory is wired for reading and writing, unmarked");
	}
	// Read-only memory: wired for reading alone and marked read-only where the host took
	// READ_ONLY_PAGES, which holds every object over the block to leave its pages as they are;
	// else no block, as a host that does not know the mark would not hold it.
	const uint32_t readOnly = RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY;
	for (uint64_t word : {readOnlyWord, unchangingWord}) {
		const RgfxPagesWiring ro = rgfxPagesWiring(0, word);
		check(ro.access == RgfxPagesAccess::kRead && ro.flags == readOnly,
		      "read-only memory is wired for reading alone, marked read-only");
	}
	check(rgfxPagesWiring(0, pagesWord).access == RgfxPagesAccess::kRefused,
	      "read-only memory makes no block where the host did not take READ_ONLY_PAGES");
	check(rgfxPagesWiring(0, 0).access == RgfxPagesAccess::kRefused,
	      "nor with no feature at all");
	// Unchanging memory, read-only memory its process can never write: wired for reading as
	// read-only memory is, marked unchanging, and copy-on-write where named so, where the host took
	// UNCHANGING_PAGES; else no block, as a host that does not know the mark could not tell its
	// pages from any read-only memory's.
	const RgfxPagesWiring file = rgfxPagesWiring(kRgfxPagesUnchanging, unchangingWord);
	check(file.access == RgfxPagesAccess::kRead &&
	          file.flags == (readOnly | RGFX_SURFACE_PAGES_UNCHANGING),
	      "unchanging memory is wired for reading, marked unchanging");
	const RgfxPagesWiring cow =
	    rgfxPagesWiring(kRgfxPagesUnchanging | kRgfxPagesCopyOnWrite, unchangingWord);
	check(cow.access == RgfxPagesAccess::kRead &&
	          cow.flags ==
	              (readOnly | RGFX_SURFACE_PAGES_UNCHANGING | RGFX_SURFACE_PAGES_COPY_ON_WRITE),
	      "unchanging copy-on-write memory is marked copy-on-write too");
	for (uint64_t word : {pagesWord, readOnlyWord})
		check(rgfxPagesWiring(kRgfxPagesUnchanging, word).access == RgfxPagesAccess::kRefused,
		      "unchanging memory makes no block where the host did not take UNCHANGING_PAGES");
	// The host may refuse read-only memory's block, which it copies, for want of memory, where it
	// says so in FEATURES_EXT: every process's but WindowServer's; writable memory's never.
	const uint32_t noMemory = RGFX_FEATURE_EXT_PAGES_NO_MEMORY;
	for (uint32_t flags : {readOnly, file.flags, cow.flags}) {
		check(rgfxPagesFlagsSent(flags, false, noMemory) == (flags | RGFX_SURFACE_PAGES_REFUSABLE),
		      "a program's read-only memory is marked refusable");
		check(rgfxPagesFlagsSent(flags, true, noMemory) == flags, "WindowServer's is not");
		check(rgfxPagesFlagsSent(flags, false, ~noMemory) == flags,
		      "nor any on a host that does not know the mark");
	}
	check(rgfxPagesFlagsSent(RGFX_SURFACE_PAGES_PRIVATE, false, noMemory) ==
	          RGFX_SURFACE_PAGES_PRIVATE,
	      "writable memory is never refusable");
	// Why read-only memory is not unchanging: carried on in the block's flags where the host
	// took UNCHANGING_PAGES, any value of the four bits, and dropped where it did not.
	for (uint64_t why : {uint64_t{RGFX_PAGES_WHY_SHADOWED}, uint64_t{RGFX_PAGES_WHY_REFUSED},
	                     uint64_t{0xf}}) {
		const RgfxPagesWiring said = rgfxPagesWiring(why << kRgfxPagesWhyShift, unchangingWord);
		check(said.access == RgfxPagesAccess::kRead &&
		          said.flags == (readOnly | static_cast<uint32_t>(why << RGFX_SURFACE_PAGES_WHY_SHIFT)),
		      "read-only memory's why is carried on in its flags");
		check((said.flags & RGFX_SURFACE_PAGES_WHY_MASK) >> RGFX_SURFACE_PAGES_WHY_SHIFT == why,
		      "in the wire's why bits");
		const RgfxPagesWiring unsaid = rgfxPagesWiring(why << kRgfxPagesWhyShift, readOnlyWord);
		check(unsaid.access == RgfxPagesAccess::kRead && unsaid.flags == readOnly,
		      "and dropped where the host did not take UNCHANGING_PAGES");
	}
	check(kRgfxPagesWhyShift == RGFX_SURFACE_PAGES_WHY_SHIFT &&
	          uint64_t{kRgfxPagesWhyMask} == RGFX_SURFACE_PAGES_WHY_MASK,
	      "the call's why bits are the wire's");
	// A sole holder's memory, named unchanging alone: wired for reading as unchanging memory is,
	// marked unchanging and not copy-on-write, its wiring saying so for the kext's check of its own
	// writable blocks; no other memory's says so.
	const RgfxPagesWiring sole =
	    rgfxPagesWiring(kRgfxPagesUnchanging | kRgfxPagesSoleHolder, unchangingWord);
	check(sole.access == RgfxPagesAccess::kRead &&
	          sole.flags == (readOnly | RGFX_SURFACE_PAGES_UNCHANGING) && sole.soleHolder,
	      "a sole holder's memory is wired for reading, marked unchanging, checked by the kext");
	check(!file.soleHolder && !cow.soleHolder && !rgfxPagesWiring(0, unchangingWord).soleHolder &&
	          !rgfxPagesWiring(kRgfxPagesWritable, unchangingWord).soleHolder,
	      "no other memory's wiring is a sole holder's");
	for (uint64_t word : {pagesWord, readOnlyWord})
		check(rgfxPagesWiring(kRgfxPagesUnchanging | kRgfxPagesSoleHolder, word).access ==
		          RgfxPagesAccess::kRefused,
		      "a sole holder's memory makes no block where the host did not take UNCHANGING_PAGES");
	// What names no mapping: writable and unchanging, copy-on-write and not unchanging, a sole
	// holder's not unchanging or copy-on-write too, a why with writable or unchanging memory or a
	// sole holder's, a bit of no meaning.
	const uint64_t why = uint64_t{RGFX_PAGES_WHY_SHADOWED} << kRgfxPagesWhyShift;
	for (uint64_t how : {uint64_t{kRgfxPagesWritable | kRgfxPagesUnchanging},
	                     uint64_t{kRgfxPagesCopyOnWrite},
	                     uint64_t{kRgfxPagesWritable | kRgfxPagesCopyOnWrite},
	                     uint64_t{kRgfxPagesHowBits}, uint64_t{kRgfxPagesSoleHolder},
	                     uint64_t{kRgfxPagesSoleHolder | kRgfxPagesWritable},
	                     uint64_t{kRgfxPagesSoleHolder | kRgfxPagesUnchanging | kRgfxPagesCopyOnWrite},
	                     kRgfxPagesSoleHolder | why,
	                     kRgfxPagesSoleHolder | kRgfxPagesUnchanging | why, uint64_t{1u << 4},
	                     kRgfxPagesWritable | why, kRgfxPagesUnchanging | why, uint64_t{1u << 12}})
		check(rgfxPagesWiring(how, unchangingWord).access == RgfxPagesAccess::kBadArgument,
		      "a mapping no memory has is a bad argument");

	// A sole holder's runs, sorted and made apart for the kext's check (rgfxRunsSorted): runs that
	// meet or overlap are one, in address order.
	RgfxPageRun mixed[] = {{0x9000, 0x1000}, {0x2000, 0x2000}, {0x4000, 0x1000},
	                       {0x3000, 0x3000}, {0x2'0000, 0x1000}, {0x2000, 0x1000}};
	check(rgfxRunsSorted(mixed, 6) == 3, "six runs, four meeting or overlapping: three apart");
	check(mixed[0].address == 0x2000 && mixed[0].length == 0x4000 && mixed[1].address == 0x9000 &&
	          mixed[1].length == 0x1000 && mixed[2].address == 0x2'0000 &&
	          mixed[2].length == 0x1000,
	      "in address order, the meeting ones one run");
	check(rgfxRunsSorted(nullptr, 0) == 0, "no runs: none");
	std::vector<RgfxPageRun> reversed;
	for (uint64_t i = 0; i < 1000; i++)
		reversed.push_back({(1000 - i) * 0x2000, 0x1000});
	check(rgfxRunsSorted(reversed.data(), 1000) == 1000, "a thousand runs apart stay apart");
	bool ascending = true;
	for (uint64_t i = 0; i < 1000; i++)
		ascending = ascending && reversed[i].address == (i + 1) * 0x2000;
	check(ascending, "sorted from the last to the first");
	// Whether bytes share one with the runs (rgfxRunsMeet).
	check(rgfxRunsMeet(mixed, 3, 0x5000, 0x1000), "bytes inside a run meet it");
	check(!rgfxRunsMeet(mixed, 3, 0x6000, 0x3000), "bytes between two runs, touching both: none");
	check(rgfxRunsMeet(mixed, 3, 0x8fff, 2), "bytes over a run's first byte meet it");
	check(rgfxRunsMeet(mixed, 3, 0x5fff, 1), "and over its last");
	check(!rgfxRunsMeet(mixed, 3, 0x1000, 0x1000), "bytes before the first run: none");
	check(rgfxRunsMeet(mixed, 3, 0x1000, 0x1001), "bytes reaching the first run's first byte");
	check(!rgfxRunsMeet(mixed, 3, 0x2'1000, 0x1000), "bytes past the last run: none");
	check(rgfxRunsMeet(mixed, 3, 0, UINT64_MAX) && rgfxRunsMeet(mixed, 3, 0x2'0800, UINT64_MAX),
	      "bytes to the end of the space, the end taken at its last byte");
	check(!rgfxRunsMeet(mixed, 3, 0x5000, 0), "no bytes: none");
	check(!rgfxRunsMeet(nullptr, 0, 0x5000, 0x1000), "no runs: none");
	check(kRgfxPagesWritable == 1, "1, as the kexts before the bits took writable memory");

	// The chunks' physical mask: each chunk at a multiple of its own 64 KiB, on 4 KiB and on
	// 16 KiB pages; a mask that clears only the page's bits gives the page alone.
	check(rgfxPhysicalMaskAlignment(kRgfxPagesChunkMask, kPage) == kRgfxPagesChunk,
	      "the chunks' mask: 64 KiB");
	check(rgfxPhysicalMaskAlignment(kRgfxPagesChunkMask, kRgfxPage16K) == kRgfxPagesChunk,
	      "the chunks' mask on 16 KiB pages: 64 KiB");
	check(rgfxPhysicalMaskAlignment(0x0000'FFFF'FFFF'F000ull, kPage) == kPage,
	      "a mask clear of the page's bits alone: the page");
	check(rgfxPhysicalMaskAlignment(0x0000'FFFF'FFFF'F000ull, kRgfxPage16K) == kRgfxPage16K,
	      "raised to the page");
	check(rgfxPhysicalMaskAlignment(0x0000'0000'FFFF'FFFFull, kPage) == kPage,
	      "a 32-bit mask asks no more than the page");
	check(rgfxPhysicalMaskAlignment(0, kPage) == kPage, "no mask: the page");
	check(kRgfxPagesChunkMask == (((1ull << 48) - 1) & ~uint64_t{kRgfxPagesChunk - 1}),
	      "any multiple of 64 KiB of guest RAM below 2^48");
	// A block of four such chunks, two of them meeting: its runs start and end at multiples of
	// the chunk, so every boundary between two lies on the host's 64 KiB granule.
	Pages chunks = {};
	for (uint64_t chunk : {0x4'0000ull, 0x5'0000ull, 0x9'0000ull, 0x2'0000ull})
		for (uint64_t at = 0; at < kRgfxPagesChunk; at += kPage)
			chunks.pages.push_back(chunk + at);
	RgfxPageRun chunkRuns[4] = {};
	check(rgfxPagesRuns(4 * kRgfxPagesChunk, chunks, chunkRuns, 4) == 3,
	      "four chunks, two meeting: three runs");
	for (const RgfxPageRun &run : {chunkRuns[0], chunkRuns[1], chunkRuns[2]})
		check(run.address % kRgfxPagesChunk == 0 && run.length % kRgfxPagesChunk == 0,
		      "each run of chunks starts and ends at a multiple of 64 KiB");
	check(chunkRuns[0].length == 2 * kRgfxPagesChunk, "the two chunks that meet are one run");

	// A pages block's SURFACE_PAGES answer: the address an RgfxPagesAnswer carries where OK, none
	// where it refuses or is a COMPLETE alone, and no answer where shorter than a COMPLETE.
	RgfxPagesAnswer answer = {};
	answer.status = RGFX_STATUS_OK;
	answer.gpu_address = 1ull << 43;
	uint32_t status = 0;
	uint64_t gpuAddress = 1;
	check(rgfxPagesAnswer(answer, sizeof(RgfxPagesAnswer), &status, &gpuAddress) &&
	          status == RGFX_STATUS_OK && gpuAddress == 1ull << 43,
	      "an answer of 32 bytes, OK: its address");
	gpuAddress = 1;
	check(rgfxPagesAnswer(answer, sizeof(RgfxComplete), &status, &gpuAddress) &&
	          status == RGFX_STATUS_OK && gpuAddress == 0,
	      "a COMPLETE alone, OK: no address");
	answer.status = RGFX_STATUS_REFUSED;
	gpuAddress = 1;
	check(rgfxPagesAnswer(answer, sizeof(RgfxPagesAnswer), &status, &gpuAddress) &&
	          status == RGFX_STATUS_REFUSED && gpuAddress == 0,
	      "an answer of 32 bytes refused: no address");
	check(!rgfxPagesAnswer(answer, sizeof(RgfxComplete) - 1, &status, &gpuAddress),
	      "fewer bytes than a COMPLETE: no answer");
	check(sizeof(RgfxComplete) == 24 && sizeof(RgfxPagesAnswer) == 32,
	      "a COMPLETE of 24 bytes, a pages answer of 32");

	std::printf("pages_block_test: OK (%d checks)\n", checks);
	return 0;
}
