// The native test of RgfxBlockTable.hpp: a block is given out again only once the device has
// answered its release OK, a pinned block is not freed, and a client's blocks go at its close only
// where the close was answered.
#include "RgfxBlockTable.hpp"
#include "check.hpp"

#include <cstdio>
#include <vector>

namespace {
constexpr uint64_t kStart = 0x10000;
constexpr uint64_t kEnd = 0x20000;

struct Table {
	RgfxBlock blocks[8] = {};
	RgfxBlockTable t = {blocks, 0, 8, kStart, kEnd, 0, 0, 0, 0, 0, 0, 0};
};

const char kA = 0, kB = 0;
const void *const a = &kA;
const void *const b = &kB;
// The walk rgfxBlockPin and rgfxBlockPinAny made before rgfxBlockHolding's binary search, kept
// as the test's oracle: the first block from the first that holds the span, or -1 where a block
// that starts past `offset` comes first.
int64_t walkHolding(const RgfxBlockTable &t, uint64_t offset, uint64_t length)
{
	for (uint32_t i = 0; i < t.count; i++) {
		const RgfxBlock &blk = t.blocks[i];
		if (blk.offset > offset)
			return -1;
		if (offset - blk.offset <= blk.size && length <= blk.size - (offset - blk.offset))
			return static_cast<int64_t>(i);
	}
	return -1;
}
} // namespace

// rgfxBlockHolding finds, in a table of 4096 blocks of many sizes, with gaps between some and
// none between others, the block the old walk found for every span: each block's whole span, a
// byte inside it, the empty span at its end (the block's own, though the next starts there), a
// span across its end, the gap after it; before the first block and past the last. And
// rgfxBlockPin and rgfxBlockPinAny answer by it: the first block, the last, one in the middle,
// another owner's, one not live, and a miss.
void block_pin_finds_every_entry_of_a_large_table()
{
	constexpr uint32_t kBlocks = 4096;
	constexpr uint64_t kPage = kRgfxBlockPage;
	std::vector<RgfxBlock> blocks(kBlocks);
	RgfxBlockTable t = {blocks.data(), 0, kBlocks, kStart, 0, 0, 0, 0, 0, 0, 0, 0};
	uint64_t at = kStart;
	for (uint32_t i = 0; i < kBlocks; i++) {
		RgfxBlock &blk = blocks[i];
		blk.offset = at;
		blk.size = kPage * (1 + (i * 7) % 13);
		blk.owner = i % 5 == 3 ? b : a;
		blk.serial = i + 1;
		blk.state = i % 11 == 6 ? kRgfxBlockFreed : kRgfxBlockLive;
		at += blk.size + (i % 3 == 0 ? kPage * (i % 4) : 0);
		t.count++;
	}
	t.end = at + kPage;
	uint64_t spans = 0;
	auto same = [&](uint64_t offset, uint64_t length) {
		spans++;
		return rgfxBlockHolding(t, offset, length) == walkHolding(t, offset, length);
	};
	bool all = same(0, 1) && same(kStart - 1, 1) && same(at, 0) && same(at + kPage, 1) &&
	           same(UINT64_MAX, 1);
	for (uint32_t i = 0; i < kBlocks && all; i++) {
		const RgfxBlock &blk = blocks[i];
		const uint64_t end = blk.offset + blk.size;
		all = same(blk.offset, blk.size) && same(blk.offset, 0) &&
		      same(blk.offset + blk.size / 2, 1) && same(end - 1, 1) && same(end, 0) &&
		      same(end - 1, 2) && same(end, 1) && same(blk.offset, blk.size + 1);
	}
	check(all, "the binary search finds the block the walk found, for every span");
	check(spans > 8 * kBlocks, "every span looked at");
	check(rgfxBlockHolding(t, blocks[0].offset, 1) == 0, "the first block");
	check(rgfxBlockHolding(t, blocks[kBlocks - 1].offset + 1, 1) == kBlocks - 1, "the last block");
	check(rgfxBlockHolding(t, blocks[2048].offset + 5, 3) == 2048, "a block in the middle");
	check(rgfxBlockHolding(t, blocks[3].offset + blocks[3].size, kPage) == -1,
	      "a miss: the gap after a block");
	check(rgfxBlockHolding(t, blocks[0].offset + blocks[0].size, 0) == 0,
	      "an empty span at a block's end is that block's");

	RgfxBlockPin pin = {};
	check(rgfxBlockPin(t, a, blocks[0].offset, kPage, &pin) && pin.offset == blocks[0].offset &&
	          pin.serial == 1 && blocks[0].pins == 1,
	      "the first block pinned");
	check(rgfxBlockPin(t, a, blocks[kBlocks - 1].offset, blocks[kBlocks - 1].size, &pin) &&
	          pin.serial == kBlocks,
	      "the last block pinned");
	check(rgfxBlockPin(t, a, blocks[2047].offset + kPage / 2, 8, &pin) && pin.serial == 2048,
	      "a block in the middle pinned");
	check(!rgfxBlockPin(t, a, blocks[3].offset, kPage, &pin) && blocks[3].pins == 0,
	      "another owner's block is not pinned");
	check(rgfxBlockPinAny(t, blocks[3].offset, kPage, &pin) && blocks[3].pins == 1,
	      "but pinned for anyone");
	check(!rgfxBlockPin(t, a, blocks[6].offset, kPage, &pin) &&
	          !rgfxBlockPinAny(t, blocks[6].offset, kPage, &pin) && blocks[6].pins == 0,
	      "a block not live is pinned by neither");
	check(!rgfxBlockPin(t, a, blocks[3].offset + blocks[3].size, kPage, &pin) &&
	          !rgfxBlockPinAny(t, at, kPage, &pin),
	      "a miss pins nothing");
}

int main()
{
	block_pin_finds_every_entry_of_a_large_table();
	{
		Table x;
		uint64_t first = 0, second = 0, third = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &first) == kRgfxBlockOk &&
		          first == kStart,
		      "the first block starts the span");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1800, 0x1000, &second) == kRgfxBlockOk &&
		          second == kStart + 0x1000,
		      "the next fits behind it, a whole number of pages");
		check(rgfxBlockFree(x.t, b, first) == kRgfxBlockBadArgument,
		      "a client frees only its own block");
		check(rgfxBlockFree(x.t, a, first + 0x10) == kRgfxBlockBadArgument,
		      "a free names a block's start");

		// Freed, the block is no one's and not given out again until the device answers OK.
		check(rgfxBlockFree(x.t, a, first) == kRgfxBlockOk, "a free");
		check(rgfxBlockFree(x.t, a, first) == kRgfxBlockBadArgument, "a second free of it");
		RgfxBlockPin pin;
		check(!rgfxBlockPin(x.t, a, first, 0x10, &pin), "a freed block is not named");
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &third) == kRgfxBlockOk &&
		          third == kStart + 0x3000,
		      "a freed block is not given out");
		RgfxBlock release;
		check(rgfxBlockNextRelease(x.t, &release, nullptr) && release.offset == first &&
		          release.context == 1 && release.size == 0x1000,
		      "its release is to be posted");
		check(!rgfxBlockNextRelease(x.t, &release, nullptr), "once");
		// An answer for another allocation at the offset finds nothing.
		rgfxBlockReleased(x.t, first, release.serial + 100, true);
		check(rgfxBlockIndex(x.t, first) == 0, "a stale answer keeps the block");
		rgfxBlockReleased(x.t, first, release.serial, true);
		check(rgfxBlockIndex(x.t, first) < 0, "OK gives it out again");
		uint64_t again = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &again) == kRgfxBlockOk && again == first,
		      "to the next client that asks");

		// A refused release keeps the block.
		check(rgfxBlockFree(x.t, a, third) == kRgfxBlockOk, "a free");
		check(rgfxBlockNextRelease(x.t, &release, nullptr) && release.offset == third, "its release");
		rgfxBlockReleased(x.t, third, release.serial, false);
		check(rgfxBlockIndex(x.t, third) >= 0 &&
		          x.t.blocks[rgfxBlockIndex(x.t, third)].state == kRgfxBlockKept,
		      "a refused release keeps it");
		check(!rgfxBlockNextRelease(x.t, &release, nullptr), "and is not posted again");
	}
	{
		// Memory a pages block wires already (rgfxBlockWiresPages): the same first page and bytes,
		// any process's, until its last block is out of the table.
		Table x;
		int wire = 0;
		uint64_t mine = 0, theirs = 0;
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &mine);
		check(!rgfxBlockWiresPages(x.t, 0, 0), "a block of no pages wires none");
		rgfxBlockSetPages(x.t, mine, 0x400000, 0x8000);
		check(!rgfxBlockWiresPages(x.t, 0x400000, 0x8000), "nor one whose pages are not wired yet");
		rgfxBlockSetWired(x.t, mine, &wire);
		check(rgfxBlockWiresPages(x.t, 0x400000, 0x8000), "a live block's pages are wired");
		check(!rgfxBlockWiresPages(x.t, 0x400000, 0x9000) &&
		          !rgfxBlockWiresPages(x.t, 0x401000, 0x8000),
		      "more of them, or others, are not known to be");
		rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &theirs);
		rgfxBlockSetPages(x.t, theirs, 0x400000, 0x8000);
		rgfxBlockSetWired(x.t, theirs, &wire);
		RgfxBlock release;
		rgfxBlockFree(x.t, a, mine);
		rgfxBlockNextRelease(x.t, &release, nullptr);
		rgfxBlockReleased(x.t, mine, release.serial, true);
		check(rgfxBlockWiresPages(x.t, 0x400000, 0x8000), "the other's block keeps them wired");
		const char closing = 0;
		rgfxBlockHand(x.t, b, &closing);
		while (rgfxBlockTakeWired(x.t, &closing)) {
		}
		check(!rgfxBlockWiresPages(x.t, 0x400000, 0x8000), "until its process's end unwires them");
		// The offset's next block is a new one, of no pages.
		uint64_t again = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &again) == kRgfxBlockOk && again == mine,
		      "the offset is given out again");
		rgfxBlockSetWired(x.t, again, &wire);
		check(!rgfxBlockWiresPages(x.t, 0x400000, 0x8000), "with none of the old block's pages");
	}
	{
		// A pinned block is not freed; an unpin of a block gone since touches nothing.
		Table x;
		uint64_t at = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x2000, 0x1000, &at) == kRgfxBlockOk, "a block");
		RgfxBlockPin pin;
		check(!rgfxBlockPin(x.t, b, at, 0x10, &pin), "another client does not pin it");
		check(!rgfxBlockPin(x.t, a, at + 0x1000, 0x1001, &pin), "nor a span past its end");
		check(rgfxBlockPin(x.t, a, at + 0x1000, 0x1000, &pin) && pin.offset == at,
		      "its owner pins a span in it");
		uint64_t size = 0;
		check(rgfxBlockFreeable(x.t, a, at, &size) == kRgfxBlockBusy && size == 0,
		      "pinned, it may not be freed");
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockBusy, "pinned, it is busy");
		rgfxBlockUnpin(x.t, pin);
		check(rgfxBlockFreeable(x.t, b, at, &size) == kRgfxBlockBadArgument,
		      "another client may not free it");
		check(rgfxBlockFreeable(x.t, a, at + 0x1000, &size) == kRgfxBlockBadArgument,
		      "nor its owner a span in it");
		check(rgfxBlockFreeable(x.t, a, at, &size) == kRgfxBlockOk && size == 0x2000,
		      "unpinned, its owner may free its bytes");
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockOk, "unpinned, it is freed");
		check(rgfxBlockFreeable(x.t, a, at, &size) == kRgfxBlockBadArgument,
		      "freed, it may not be freed again");
		RgfxBlock release;
		check(rgfxBlockNextRelease(x.t, &release, nullptr), "its release");
		rgfxBlockReleased(x.t, at, release.serial, true);
		uint64_t next = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x2000, 0x1000, &next) == kRgfxBlockOk && next == at,
		      "given out again");
		rgfxBlockUnpin(x.t, pin);
		check(x.t.blocks[0].pins == 0, "a stale unpin touches nothing");
		check(rgfxBlockPin(x.t, b, next, 0x10, &pin), "the new owner pins it");
		rgfxBlockUnpin(x.t, RgfxBlockPin{at, release.serial});
		check(x.t.blocks[0].pins == 1, "nor the new owner's pin");
	}
	{
		// A close answered frees every block of the client, but a releasing one, which stays, no
		// one's, until its release's answer; one not answered keeps them all from use, save a
		// releasing one the device answers OK.
		Table x;
		uint64_t live = 0, freed = 0, releasing = 0, other = 0;
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &live);
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &freed);
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &releasing);
		rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &other);
		rgfxBlockFree(x.t, a, releasing);
		RgfxBlock release;
		check(rgfxBlockNextRelease(x.t, &release, nullptr) && release.offset == releasing, "releasing");
		rgfxBlockFree(x.t, a, freed);

		// Pages blocks of each client's hold their wired pages: the answered close's are taken
		// out, each once, before its blocks go; the other client's stay with its block.
		int pagesA = 0, pagesA2 = 0, pagesB = 0;
		check(rgfxBlockSetWired(x.t, live, &pagesA) && rgfxBlockSetWired(x.t, releasing, &pagesA2) &&
		          rgfxBlockSetWired(x.t, other, &pagesB),
		      "pages blocks hold their wired pages");
		Table y = x;
		y.t.blocks = y.blocks;
		void *took[2] = {rgfxBlockTakeWired(x.t, a), rgfxBlockTakeWired(x.t, a)};
		check(took[0] == &pagesA && took[1] == &pagesA2, "the closed client's wired pages, in order");
		check(rgfxBlockTakeWired(x.t, a) == nullptr, "each once");
		check(rgfxBlockFreeOwner(x.t, a) == 3 && x.t.count == 2 &&
		          x.t.blocks[0].offset == releasing && x.t.blocks[0].owner == rgfxBlockNoOwner() &&
		          x.t.blocks[1].owner == b,
		      "an answered close frees the client's blocks, but the releasing one");
		check(x.t.blocks[1].wired == &pagesB, "the other client's pages stay wired");
		// The releasing block stays its release's, its wired pages taken: the release worker
		// may post its release only now, and its answer unwires nothing.
		check(rgfxBlockReleasingAt(x.t, releasing, release.serial) && !x.t.blocks[0].wired,
		      "a releasing block stays its release's past its owner's close");
		RgfxBlockPin none;
		check(!rgfxBlockPin(x.t, a, releasing, 0x10, &none) &&
		          rgfxBlockFree(x.t, a, releasing) == kRgfxBlockBadArgument,
		      "and is its closed owner's no more");
		// The other offsets are given out again, but not the releasing block's, whose release
		// would end the new block's grant at the device.
		uint64_t again = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &again) == kRgfxBlockOk &&
		          again == kStart,
		      "the first freed offset is given out again");
		uint64_t reused = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &reused) == kRgfxBlockOk &&
		          reused == kStart + 0x1000,
		      "and the second's");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &reused) == kRgfxBlockOk &&
		          reused == other + 0x1000,
		      "but not the releasing block's while its release is unanswered");
		void *wired = &pagesB;
		rgfxBlockReleased(x.t, releasing, release.serial, true, &wired);
		check(wired == nullptr && rgfxBlockIndex(x.t, releasing) < 0,
		      "its answer, after the close, unwires nothing and frees the block");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &reused) == kRgfxBlockOk &&
		          reused == releasing,
		      "whose offset is given out again only then");
		rgfxBlockFree(x.t, b, reused);
		RgfxBlock newer;
		check(rgfxBlockNextRelease(x.t, &newer, nullptr) && newer.offset == releasing &&
		          newer.serial != release.serial,
		      "the new block's release, of another serial");
		rgfxBlockReleased(x.t, releasing, release.serial, true, &wired);
		check(wired == nullptr && rgfxBlockReleasingAt(x.t, releasing, newer.serial),
		      "a stale answer of the old release frees nothing of the new");

		check(rgfxBlockKeepOwner(y.t, a) == 3 && y.t.count == 4, "an unanswered close keeps them");
		RgfxBlockPin pin;
		check(!rgfxBlockPin(y.t, a, live, 0x10, &pin), "kept blocks are no one's");
		check(!rgfxBlockNextRelease(y.t, &release, nullptr), "and not released");
		uint64_t at = 0;
		check(rgfxBlockAlloc(y.t, b, 2, 0x1000, 0x1000, &at) == kRgfxBlockOk &&
		          at == kStart + 0x4000,
		      "nor given out");
		rgfxBlockReleased(y.t, releasing, release.serial, true);
		check(rgfxBlockIndex(y.t, releasing) < 0, "a releasing one answered OK goes");
	}
	{
		// A block given out pinned is busy until its grant is posted, and dropped where it
		// could not be.
		Table x;
		uint64_t at = 0, next = 0;
		RgfxBlockPin pin;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at, &pin) == kRgfxBlockOk &&
		          pin.offset == at,
		      "a block given out pinned");
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockBusy, "is busy before its grant");
		rgfxBlockUnpin(x.t, pin);
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockOk, "and freed after it");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &next, &pin) == kRgfxBlockOk &&
		          next == at + 0x1000,
		      "another");
		rgfxBlockDrop(x.t, RgfxBlockPin{next, pin.serial + 1});
		check(rgfxBlockIndex(x.t, next) >= 0, "a drop of another allocation keeps it");
		rgfxBlockDrop(x.t, pin);
		check(rgfxBlockIndex(x.t, next) < 0, "a drop takes it back");
	}
	{
		Table x;
		uint64_t at = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0, 0x1000, &at) == kRgfxBlockBadArgument, "size 0");
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x3000, &at) == kRgfxBlockBadArgument,
		      "an alignment not a power of two");
		check(rgfxBlockAlloc(x.t, a, 1, kEnd, 0x1000, &at) == kRgfxBlockNoSpace,
		      "more than the span");
		for (int i = 0; i < 8; i++)
			rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at);
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at) == kRgfxBlockTableFull,
		      "a full table");
	}
	{
		// A shared block: pinned whoever owns it, released naming its last holder's context,
		// and kept for good where that holder's close was not answered.
		Table x;
		uint64_t at = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x2000, 0x1000, &at) == kRgfxBlockOk, "a block");
		RgfxBlockPin pin;
		check(rgfxBlockPinAny(x.t, at + 0x1000, 0x1000, &pin) && pin.offset == at,
		      "any client's span in it pins it");
		check(!rgfxBlockPinAny(x.t, at + 0x1000, 0x1001, &pin), "a span past it does not");
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockBusy, "pinned, it is not freed");
		rgfxBlockUnpin(x.t, pin);
		rgfxBlockSetContext(x.t, at, 9);
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockOk, "unpinned, it is");
		check(!rgfxBlockPinAny(x.t, at, 0x10, &pin), "a freed block is not pinned");
		RgfxBlock release;
		check(rgfxBlockNextRelease(x.t, &release, nullptr) && release.context == 9,
		      "its release names the context set");
		uint64_t kept = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &kept) == kRgfxBlockOk, "another");
		rgfxBlockKeepAt(x.t, kept);
		check(rgfxBlockFree(x.t, b, kept) == kRgfxBlockBadArgument &&
		          !rgfxBlockPinAny(x.t, kept, 0x10, &pin),
		      "a kept block is no one's");
		check(!rgfxBlockNextRelease(x.t, &release, nullptr), "nor released");
	}
	{
		// An in-place block's wired pages are held by the block until its release is answered
		// OK, then handed back for the caller to unwire; a refused release keeps the block and
		// is posted again after a context close.
		Table x;
		int pagesA = 0, pagesB = 0;
		void *wireA = &pagesA, *wireB = &pagesB;
		uint64_t a1 = 0, b1 = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &a1) == kRgfxBlockOk, "a block");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &b1) == kRgfxBlockOk, "another");
		check(x.t.blocks[rgfxBlockIndex(x.t, a1)].wired == nullptr &&
		          !x.t.blocks[rgfxBlockIndex(x.t, a1)].refused,
		      "a fresh block holds no wire and is not refused");
		check(rgfxBlockSetWired(x.t, a1, wireA) && rgfxBlockSetWired(x.t, b1, wireB),
		      "an in-place block's wire attaches");
		check(!rgfxBlockSetWired(x.t, 0x999000, wireA), "no wire attaches to a block not there");

		// The first block's release is answered OK: the block goes and hands back its wire.
		check(rgfxBlockFree(x.t, a, a1) == kRgfxBlockOk, "a free");
		RgfxBlock rel;
		check(rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == a1, "its release");
		void *got = reinterpret_cast<void *>(0x1);
		rgfxBlockReleased(x.t, a1, rel.serial, true, &got);
		check(got == wireA && rgfxBlockIndex(x.t, a1) < 0, "OK hands back the wire and frees it");

		// The second block's release is refused: it is kept, marked refused, and keeps its wire.
		check(rgfxBlockFree(x.t, b, b1) == kRgfxBlockOk, "a free");
		check(rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == b1, "its release");
		got = reinterpret_cast<void *>(0x1);
		rgfxBlockReleased(x.t, b1, rel.serial, false, &got);
		int64_t bi = rgfxBlockIndex(x.t, b1);
		check(bi >= 0 && x.t.blocks[bi].state == kRgfxBlockKept && x.t.blocks[bi].refused &&
		          x.t.blocks[bi].wired == wireB,
		      "a refused release keeps the block, marks it refused and keeps its wire");
		check(got == nullptr, "and hands back no wire");
		check(!rgfxBlockNextRelease(x.t, &rel, nullptr), "it is not posted again on its own");

		// A context close posts refused releases again; this time OK frees it and hands the wire.
		check(rgfxBlockRetryRefused(x.t) == 1, "a close posts the refused release again");
		bi = rgfxBlockIndex(x.t, b1);
		check(bi >= 0 && x.t.blocks[bi].state == kRgfxBlockFreed && !x.t.blocks[bi].refused,
		      "the refused block is freed again, no longer refused");
		check(rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == b1, "its release once more");
		got = reinterpret_cast<void *>(0x1);
		rgfxBlockReleased(x.t, b1, rel.serial, true, &got);
		check(got == wireB && rgfxBlockIndex(x.t, b1) < 0, "OK hands back the wire and frees it");
		check(rgfxBlockRetryRefused(x.t) == 0, "no refused blocks are left");
	}
	{
		// A release answered with the GPU lost keeps its block for good: it holds the wire its
		// surface's cache gave it, or its own, no close posts its release again or takes its wire,
		// and its span goes to no other block.
		Table x;
		int cachePages = 0, ownPages = 0;
		uint64_t cached = 0, own = 0, none = 0;
		for (uint64_t *at : {&cached, &own, &none})
			check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, at) == kRgfxBlockOk, "a block");
		check(rgfxBlockSetWired(x.t, own, &ownPages), "its own wire");
		RgfxBlock rel;
		for (const uint64_t at : {cached, own, none}) {
			check(rgfxBlockFree(x.t, a, at) == kRgfxBlockOk &&
			          rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == at,
			      "its release");
			void *wire = at == none ? nullptr : &cachePages;
			check(!rgfxBlockLost(x.t, at, rel.serial + 1, wire), "another block's answer");
			check(rgfxBlockLost(x.t, at, rel.serial, wire) == (at == cached),
			      "the cache's wire is kept where the block has none of its own");
			const RgfxBlock &b = x.t.blocks[rgfxBlockIndex(x.t, at)];
			check(b.state == kRgfxBlockKept && !b.refused &&
			          b.wired == (at == cached ? static_cast<void *>(&cachePages)
			                      : at == own  ? static_cast<void *>(&ownPages)
			                                   : nullptr),
			      "a block kept with the GPU lost keeps its wire");
		}
		check(rgfxBlockRetryRefused(x.t) == 0, "no close posts its release again");
		check(rgfxBlockTakeWired(x.t, a) == nullptr && rgfxBlockFreeOwner(x.t, a) == 0 &&
		          x.t.count == 3,
		      "nor lets it go");
	}
	{
		// Before a client's close is posted its blocks are held: a freed one is not released, a
		// refused one not posted again by another context's close, and a releasing one goes at its
		// answer as before; the close's answer frees them all.
		Table x;
		uint64_t live = 0, freed = 0, refused = 0, releasing = 0;
		uint64_t *const made[] = {&live, &freed, &refused, &releasing};
		for (uint64_t *at : made)
			check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, at) == kRgfxBlockOk, "a block");
		RgfxBlock rel, posted;
		rgfxBlockFree(x.t, a, refused);
		check(rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == refused, "posted");
		rgfxBlockReleased(x.t, refused, rel.serial, false);
		rgfxBlockFree(x.t, a, releasing);
		check(rgfxBlockNextRelease(x.t, &posted, nullptr) && posted.offset == releasing, "posted too");
		rgfxBlockFree(x.t, a, freed);
		check(rgfxBlockHand(x.t, a, a) == 4, "the client's four blocks held for its close");
		check(!rgfxBlockNextRelease(x.t, &rel, nullptr), "its freed block is not released behind the close");
		check(rgfxBlockRetryRefused(x.t) == 0, "nor its refused one posted again by another close");
		rgfxBlockReleased(x.t, releasing, posted.serial, true);
		check(rgfxBlockIndex(x.t, releasing) < 0, "a release posted before goes at its answer");
		check(rgfxBlockFreeOwner(x.t, a) == 3 && x.t.count == 0, "the close's answer frees the rest");
	}
	{
		// A cached surface block kept instead of released (a create in flight names it) holds the
		// cache's wiring of its pages where it holds none of a holder's: the device may still map
		// them in place, and no answer ever hands the wiring back, however many come.
		Table x;
		int cachePages = 0, holderPages = 0, other = 0;
		uint64_t dormant = 0, held = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &dormant) == kRgfxBlockOk &&
		          rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &held) == kRgfxBlockOk,
		      "two surface blocks");
		RgfxBlockPin pin;
		check(rgfxBlockPinAny(x.t, dormant, 0x10, &pin) &&
		          rgfxBlockFree(x.t, a, dormant) == kRgfxBlockBusy,
		      "a create in flight names the first: it is not freed");
		rgfxBlockKeepAt(x.t, dormant);
		check(rgfxBlockHoldWire(x.t, dormant, &cachePages),
		      "kept with no holder's wiring, it holds the cache's");
		check(!rgfxBlockHoldWire(x.t, dormant, &other), "and keeps it: a second is not taken");
		rgfxBlockUnpin(x.t, pin);
		RgfxBlock rel;
		check(!rgfxBlockNextRelease(x.t, &rel, nullptr), "its release is never posted");
		check(rgfxBlockRetryRefused(x.t) == 0, "nor posted again by a close");
		void *got = reinterpret_cast<void *>(0x1);
		for (uint64_t serial = 0; serial < 64; serial++)
			rgfxBlockReleased(x.t, dormant, serial, true, &got);
		const int64_t di = rgfxBlockIndex(x.t, dormant);
		check(got == nullptr && di >= 0 && x.t.blocks[di].wired == &cachePages,
		      "no answer hands its wiring back: its pages stay wired for good");
		// The other is kept holding its last holder's wiring: the cache's goes, the block's own
		// holding the same pages.
		check(rgfxBlockSetWired(x.t, held, &holderPages), "a holder's wiring");
		rgfxBlockKeepAt(x.t, held);
		check(!rgfxBlockHoldWire(x.t, held, &cachePages),
		      "a block holding a holder's wiring takes no cache's");
		check(!rgfxBlockHoldWire(x.t, 0x999000, &cachePages), "nor does a block not there");
		check(!rgfxBlockHoldWire(x.t, held, nullptr), "and no wiring is none to hold");
	}
	{
		// A block kept for good (a close not answered, or a create naming it) is not posted
		// again by a later close: it is not `refused`.
		Table x;
		uint64_t a1 = 0, a2 = 0;
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &a1);
		rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &a2);
		// One kept at (a shared block whose close was not answered), one kept across a close.
		rgfxBlockKeepAt(x.t, a1);
		check(rgfxBlockKeepOwner(x.t, a) == 1, "the owner's other block is kept across a close");
		check(rgfxBlockRetryRefused(x.t) == 0, "neither kept-for-good block is posted again");

		// But a block refused and only then kept-for-good (its owner's close not answered) is
		// cleared of refused, so it is never posted again either.
		uint64_t b1 = 0;
		rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &b1);
		rgfxBlockFree(x.t, b, b1);
		RgfxBlock rel;
		rgfxBlockNextRelease(x.t, &rel, nullptr);
		rgfxBlockReleased(x.t, b1, rel.serial, false);
		check(x.t.blocks[rgfxBlockIndex(x.t, b1)].refused, "refused first");
		check(rgfxBlockKeepOwner(x.t, b) == 1, "then its owner's close is not answered");
		check(!x.t.blocks[rgfxBlockIndex(x.t, b1)].refused &&
		          rgfxBlockRetryRefused(x.t) == 0,
		      "a kept-for-good block is no longer refused");
	}
	{
		// WindowServer's reserve: the last 4 pages and the last 2 entries are its alone.
		Table x;
		x.t.reserveBytes = 0x4000;
		x.t.reserveEntries = 2;
		uint64_t o[8] = {};
		check(rgfxBlockAlloc(x.t, a, 1, 0x4000, 0x1000, &o[0], nullptr, true) == kRgfxBlockOk &&
		          o[0] == kStart,
		      "WindowServer takes the first gap, outside the reserve, while there is room");
		check(rgfxBlockAlloc(x.t, b, 2, 0x4000, 0x1000, &o[1]) == kRgfxBlockOk &&
		          rgfxBlockAlloc(x.t, b, 2, 0x4000, 0x1000, &o[2]) == kRgfxBlockOk,
		      "another process takes the rest of the room");
		uint64_t none = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &none) == kRgfxBlockNoSpace,
		      "but not the reserve");
		check(rgfxBlockAlloc(x.t, a, 1, 0x4000, 0x1000, &o[3], nullptr, true) == kRgfxBlockOk &&
		          o[3] == kEnd - 0x4000,
		      "which WindowServer reaches once the rest is full");
		check(x.t.reservedCount == 2 && x.t.reservedBytes == 0x8000,
		      "WindowServer's blocks are counted");
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &none, nullptr, true) ==
		          kRgfxBlockNoSpace,
		      "and the reserve runs out too");
		// Its block leaves the table at its release: no longer counted, the peak kept.
		check(rgfxBlockFree(x.t, a, o[3]) == kRgfxBlockOk, "WindowServer frees its block");
		RgfxBlock rel;
		check(rgfxBlockNextRelease(x.t, &rel, nullptr) && rel.offset == o[3], "its release is posted");
		rgfxBlockReleased(x.t, o[3], rel.serial, true);
		check(x.t.reservedCount == 1 && x.t.reservedBytes == 0x4000 &&
		          x.t.reservedPeakCount == 2 && x.t.reservedPeakBytes == 0x8000,
		      "a released block is no longer counted, the peak stays");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &none) == kRgfxBlockNoSpace,
		      "the freed reserve is still not another process's");
	}
	{
		// A block may not reach into the reserve, nor be larger than the room outside it.
		Table x;
		x.t.reserveBytes = 0x4000;
		uint64_t at = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0xd000, 0x1000, &at) == kRgfxBlockNoSpace,
		      "a block larger than the room outside the reserve is refused");
		check(rgfxBlockAlloc(x.t, b, 2, 0xc000, 0x1000, &at) == kRgfxBlockOk && at == kStart,
		      "one that fits beside it is not");
		Table y;
		y.t.reserveBytes = 0x4000;
		check(rgfxBlockAlloc(y.t, a, 1, 0xd000, 0x1000, &at, nullptr, true) == kRgfxBlockOk,
		      "WindowServer's may reach into it");
		Table z;
		z.t.reserveBytes = 0x20000;
		check(rgfxBlockAlloc(z.t, b, 2, 0x1000, 0x1000, &at) == kRgfxBlockNoSpace,
		      "a reserve past the range leaves the others no room");
		check(rgfxBlockAlloc(z.t, a, 1, 0x1000, 0x1000, &at, nullptr, true) == kRgfxBlockOk,
		      "and WindowServer all of it");
	}
	{
		// The last 2 of the 8 entries are WindowServer's.
		Table x;
		x.t.reserveEntries = 2;
		uint64_t at = 0;
		int made = 0;
		while (rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &at) == kRgfxBlockOk)
			made++;
		check(made == 6, "another process gets all but the reserved entries");
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &at) == kRgfxBlockTableFull,
		      "and then the table is full for it");
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at, nullptr, true) == kRgfxBlockOk &&
		          rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at, nullptr, true) == kRgfxBlockOk,
		      "but not for WindowServer, to the last entry");
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at, nullptr, true) ==
		          kRgfxBlockTableFull,
		      "past which it is full for WindowServer too");
		check(x.t.reservedPeakCount == 2, "the peak counts WindowServer's entries");
	}
	{
		// The kext's own table: with every entry outside WindowServer's reserve held by other
		// processes, WindowServer is still given three times the most blocks it was measured
		// to hold (1358, with some 70 processes open), and the others none.
		static RgfxBlock big[kRgfxMaxBlocks];
		const uint64_t page = 0x1000;
		RgfxBlockTable t = {big, 0, kRgfxMaxBlocks, page, page + 2ull * kRgfxMaxBlocks * page,
		                    0, 0, 0, 0, 0, 0, 0};
		t.reserveEntries = kRgfxWindowServerReserveEntries;
		uint64_t at = 0;
		uint32_t others = 0;
		while (rgfxBlockAlloc(t, b, 2, page, page, &at) == kRgfxBlockOk)
			others++;
		check(others == kRgfxMaxBlocks - kRgfxWindowServerReserveEntries,
		      "the other processes fill every entry outside the reserve");
		uint32_t ws = 0;
		while (rgfxBlockAlloc(t, a, 1, page, page, &at, nullptr, true) == kRgfxBlockOk)
			ws++;
		check(ws >= 3 * 1358, "WindowServer gets three times its measured blocks");
		check(t.reservedPeakCount == ws, "and its peak counts them");
	}
	{
		// A BLOCK_UNSHARE a let-go posts out of the lock holds back the block's release until it
		// is posted (RgfxSurfaceBlocks.hpp's rgfxSurfaceAskWaits holds back the asks of it).
		Table x;
		uint64_t at = 0;
		check(rgfxBlockAlloc(x.t, a, 1, 0x1000, 0x1000, &at) == kRgfxBlockOk, "a block");
		RgfxBlockPin first = {}, second = {};
		check(!rgfxBlockBeginUnshare(x.t, at + 0x1000, &first), "no block there: no mark");
		check(!rgfxBlockUnsharing(x.t, at), "no unshare yet");
		check(rgfxBlockBeginUnshare(x.t, at, &first) && rgfxBlockBeginUnshare(x.t, at, &second) &&
		          rgfxBlockUnsharing(x.t, at),
		      "two unshares to post");
		check(!rgfxBlockEndUnshare(x.t, first), "one posted, the block not freed: no release due");
		check(rgfxBlockFree(x.t, a, at) == kRgfxBlockOk, "an unshare does not keep the free back");
		RgfxBlock next = {};
		check(!rgfxBlockNextRelease(x.t, &next, nullptr), "but the release waits for the other unshare");
		check(rgfxBlockEndUnshare(x.t, second) && !rgfxBlockUnsharing(x.t, at),
		      "the last posted: the release is due");
		check(!rgfxBlockEndUnshare(x.t, second), "a mark ends once");
		check(rgfxBlockNextRelease(x.t, &next, nullptr) && next.offset == at, "and is posted");
		rgfxBlockReleased(x.t, at, next.serial, true);
		uint64_t again = 0;
		check(rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &again) == kRgfxBlockOk && again == at &&
		          !rgfxBlockUnsharing(x.t, again),
		      "the span given out again starts with no unshare");
		check(!rgfxBlockEndUnshare(x.t, first), "nor does an old mark reach it");
	}
	{
		// With no reserve, every allocation is as before.
		Table x;
		uint64_t at = 0;
		int made = 0;
		while (rgfxBlockAlloc(x.t, b, 2, 0x1000, 0x1000, &at) == kRgfxBlockOk)
			made++;
		check(made == 8 && x.t.reservedCount == 0, "no reserve: every entry is anyone's");
	}
	std::printf("blocks_test: OK (%d checks)\n", checks);
	return 0;
}
