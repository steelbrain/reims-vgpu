// The native test of RgfxReleaseTable.hpp: releases in flight are answered in any order, an answer
// that comes before its entry is marked posted still finds it, and one not answered in time is
// told of once and stays in flight, holding its block, until its answer retires it. A release
// whose block's pages are named first waits off the ring, holding its entry and its block, while
// the others are posted, answered and retired, and is posted once named. A context whose releases
// are not answered takes half the table at the most, and the others' blocks are released past its.
#include "RgfxBlockTable.hpp"
#include "RgfxReleaseTable.hpp"
#include "check.hpp"

#include <cstdio>

namespace {
struct Table {
	RgfxReleaseEntry entries[4] = {};
	RgfxReleaseTable t = {entries, 4, 0};
};

// Reserves an entry for the block at `offset`, posts it as seqno `seqno` at `now`.
int32_t post(Table &x, uint64_t offset, uint64_t seqno, uint64_t now)
{
	const int32_t at = rgfxReleaseReserve(x.t);
	if (at < 0)
		return at;
	x.entries[at].offset = offset;
	x.entries[at].seqno = seqno;
	rgfxReleasePosted(x.t, static_cast<uint32_t>(at), now);
	return at;
}

// A guest's freed blocks and its releases in flight, as the kext's release worker has them.
struct Guest {
	RgfxBlock blocks[1024] = {};
	RgfxBlockTable t = {blocks, 0, 1024, 0, 0, 0, 0, 0, 0, 0, 0, 0};
	RgfxReleaseEntry entries[kRgfxMaxReleases] = {};
	RgfxReleaseTable releases = {entries, kRgfxMaxReleases, 0};
	uint64_t seqno = 0;
	// The blocks made so far: the last one's offset, in pages, and its serial.
	uint64_t made = 0;

	// `n` more blocks of `context`, freed, after the ones there.
	void freed(uint32_t context, uint32_t n)
	{
		for (; n; n--, t.count++) {
			RgfxBlock &b = blocks[t.count];
			b = {};
			b.serial = ++made;
			b.offset = made * 0x1000;
			b.size = 0x1000;
			b.context = context;
			b.state = kRgfxBlockFreed;
		}
	}
	// The worker's run: posts what the table and the shares allow.
	void run()
	{
		for (;;) {
			const int32_t at = rgfxReleaseReserve(releases);
			if (at < 0)
				return;
			RgfxReleaseShares shares;
			rgfxReleaseSharesOf(releases, static_cast<uint32_t>(at), &shares);
			RgfxBlock block = {};
			if (!rgfxBlockNextRelease(t, &block, &shares)) {
				rgfxReleaseUnposted(releases, static_cast<uint32_t>(at));
				return;
			}
			entries[at].offset = block.offset;
			entries[at].serial = block.serial;
			entries[at].context = block.context;
			entries[at].seqno = ++seqno;
			rgfxReleasePosted(releases, static_cast<uint32_t>(at), 1);
		}
	}
	uint32_t inFlight(uint32_t context) const
	{
		uint32_t n = 0;
		for (const RgfxReleaseEntry &e : entries)
			n += e.state == kRgfxReleasePosted && e.context == context;
		return n;
	}
	// The device answers `n` of `context`'s releases, and the worker runs again.
	void answer(uint32_t context, uint32_t n)
	{
		for (const RgfxReleaseEntry &e : entries) {
			if (n && e.state == kRgfxReleasePosted && e.context == context) {
				check(rgfxReleaseAnswer(releases, e.seqno, 0), "an answer to a release");
				n--;
			}
		}
		check(n == 0, "as many were in flight");
		RgfxReleaseEntry e;
		bool answered = false;
		while (rgfxReleaseTakeDone(releases, 1, 1000, &e, &answered))
			rgfxBlockReleased(t, e.offset, e.serial, true);
		run();
	}
};

// One process's releases, unanswered while its command buffer waits for a compile, leave room for
// every other's; it goes on at its own answers alone, and all its blocks go in the end.
void one_context_leaves_the_others_room()
{
	Guest g;
	g.freed(1, 300);
	g.run();
	check(g.inFlight(1) == 128 && g.releases.inFlight == 128, "a context alone: half the table");
	// WindowServer's, whose offsets lie past every waiting block of the first context's.
	g.freed(2, 1);
	g.run();
	check(g.inFlight(2) == 1, "another context's block is released past them");
	g.answer(2, 1);
	check(g.inFlight(2) == 0 && g.inFlight(1) == 128, "and answered, the first no further");
	// A second context whose releases are not answered, then a third.
	g.freed(3, 300);
	g.run();
	check(g.inFlight(3) == 64 && g.inFlight(1) == 128, "a second one: half of what is left");
	g.freed(2, 40);
	g.run();
	check(g.inFlight(2) == 32, "the third has the half of the rest in flight");
	g.answer(2, 32);
	check(g.inFlight(2) == 8, "and the rest at its own answers");
	g.answer(2, 8);
	check(g.inFlight(1) == 128 && g.inFlight(3) == 64, "the two waiting hold what they held");
	// The first context's answers come: its other blocks go, with none of another's answered.
	for (uint32_t left = 300; left;) {
		const uint32_t n = g.inFlight(1);
		check(n != 0, "a context with blocks to release has releases in flight");
		if (!n)
			return;
		g.answer(1, n);
		left -= n;
	}
	check(g.inFlight(1) == 0 && g.t.count == 300, "every block of the first context's went");
	while (g.inFlight(3))
		g.answer(3, g.inFlight(3));
	check(g.t.count == 0 && g.releases.inFlight == 0, "and of the second's");
}

// A block whose pages are being named, off the ring, counts in its context's share.
void a_named_block_counts_as_its_contexts()
{
	Guest g;
	g.freed(1, 129);
	g.run();
	g.answer(1, 128);
	check(g.inFlight(1) == 1, "one left");
	const int32_t at = rgfxReleaseReserve(g.releases);
	g.entries[at].context = 1;
	rgfxReleaseNaming(g.releases, static_cast<uint32_t>(at));
	g.freed(1, 200);
	g.run();
	check(g.inFlight(1) == 127 && g.releases.inFlight == 128, "128 with the one being named");
}
} // namespace

int main()
{
	constexpr uint64_t kTimeout = 1000;
	{
		// Three releases in flight, answered last first.
		Table x;
		check(post(x, 0x1000, 11, 10) >= 0 && post(x, 0x2000, 12, 10) >= 0 &&
		          post(x, 0x3000, 13, 10) >= 0,
		      "three releases posted");
		check(x.t.inFlight == 3, "all three in flight");
		RgfxReleaseEntry e;
		bool answered = false;
		check(!rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered), "none done yet");
		check(rgfxReleaseAnswer(x.t, 13, 0), "the last posted answered first");
		check(rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered) && answered &&
		          e.offset == 0x3000 && e.status == 0,
		      "and retired first, the others still waiting");
		check(!rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered), "the others are not done");
		check(rgfxReleaseAnswer(x.t, 11, 2) && rgfxReleaseAnswer(x.t, 12, 0),
		      "the first two answered, one refused");
		bool sawRefused = false, sawOk = false;
		while (rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered)) {
			check(answered, "an answered release");
			sawRefused |= e.offset == 0x1000 && e.status == 2;
			sawOk |= e.offset == 0x2000 && e.status == 0;
		}
		check(sawRefused && sawOk, "each answer its own release's");
		check(x.t.inFlight == 0, "nothing in flight");
	}
	{
		// The answer comes before the poster marks the entry posted: the post wrote the seqno
		// before the message was published.
		Table x;
		const int32_t at = rgfxReleaseReserve(x.t);
		x.entries[at].offset = 0x5000;
		x.entries[at].seqno = 21;
		check(rgfxReleaseAnswer(x.t, 21, 0), "an answer to a release still posting");
		rgfxReleasePosted(x.t, static_cast<uint32_t>(at), 30);
		check(x.entries[at].state == kRgfxReleaseAnswered, "stays answered once marked posted");
		RgfxReleaseEntry e;
		bool answered = false;
		check(rgfxReleaseTakeDone(x.t, 30, kTimeout, &e, &answered) && answered &&
		          e.offset == 0x5000,
		      "and is retired");
	}
	{
		// What is not a release in flight is not taken.
		Table x;
		post(x, 0x1000, 31, 10);
		check(!rgfxReleaseAnswer(x.t, 0, 0), "seqno 0 names none");
		check(!rgfxReleaseAnswer(x.t, 99, 0), "another message's answer is not a release's");
		check(rgfxReleaseAnswer(x.t, 31, 0), "its own is");
		check(!rgfxReleaseAnswer(x.t, 31, 0), "a second answer to it is not taken");
		const int32_t at = rgfxReleaseReserve(x.t);
		check(!rgfxReleaseAnswer(x.t, 0, 0), "a reserved entry has no seqno to answer");
		rgfxReleaseUnposted(x.t, static_cast<uint32_t>(at));
		check(x.t.inFlight == 1, "an entry not posted is free again");
	}
	{
		// Not answered in time: told of once, the oldest first in the timer's eyes, and kept in
		// flight, so its block and its surface stay the device's, until its answer comes.
		Table x;
		post(x, 0x1000, 41, 100);
		post(x, 0x2000, 42, 500);
		check(rgfxReleaseOldest(x.t) == 100, "the oldest waiting");
		RgfxReleaseEntry e;
		bool answered = true;
		check(!rgfxReleaseTakeDone(x.t, 100 + kTimeout - 1, kTimeout, &e, &answered),
		      "not before its time");
		check(rgfxReleaseTakeDone(x.t, 100 + kTimeout, kTimeout, &e, &answered) && !answered &&
		          e.offset == 0x1000,
		      "told of as late at its time");
		check(x.t.inFlight == 2 && x.entries[0].state == kRgfxReleaseLate,
		      "and still in flight, not retired");
		check(rgfxReleaseOldest(x.t) == 500, "the next oldest is the timer's");
		check(!rgfxReleaseTakeDone(x.t, 100 + 100 * kTimeout, kTimeout, &e, &answered) ||
		          e.offset != 0x1000,
		      "a late release is told of once, however long it waits");
		check(x.t.inFlight == 2, "and nothing was retired for the wait");
		check(rgfxReleaseAnswer(x.t, 41, 2), "the late answer finds its release");
		check(rgfxReleaseTakeDone(x.t, 100 + 100 * kTimeout, kTimeout, &e, &answered) &&
		          answered && e.offset == 0x1000 && e.status == 2,
		      "which it retires with its status");
		check(x.t.inFlight == 1, "only then is its entry free");
	}
	{
		// Never answered: the release holds its entry for good, and the table's room shrinks by
		// it, rather than its block going out again.
		Table x;
		post(x, 0x1000, 45, 100);
		RgfxReleaseEntry e;
		bool answered = true;
		check(rgfxReleaseTakeDone(x.t, 100 + kTimeout, kTimeout, &e, &answered) && !answered,
		      "late");
		for (uint64_t now = 100 + kTimeout; now < 100 + 1000 * kTimeout; now += kTimeout)
			check(!rgfxReleaseTakeDone(x.t, now, kTimeout, &e, &answered),
			      "a release never answered is never retired");
		check(x.t.inFlight == 1, "it stays in flight");
		check(rgfxReleaseOldest(x.t) == 0, "and arms no timer");
		check(post(x, 0x2000, 46, 200) >= 0 && rgfxReleaseAnswer(x.t, 46, 0) &&
		          rgfxReleaseTakeDone(x.t, 300, kTimeout, &e, &answered) && answered &&
		          e.offset == 0x2000,
		      "the other entries go on");
	}
	{
		// A full table reserves nothing until an entry is retired.
		Table x;
		for (uint64_t i = 0; i < 4; i++)
			check(post(x, 0x1000 * (i + 1), 50 + i, 10) >= 0, "a release posted");
		check(rgfxReleaseReserve(x.t) < 0, "the table is full");
		check(rgfxReleaseAnswer(x.t, 52, 0), "one answered");
		RgfxReleaseEntry e;
		bool answered = false;
		check(rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered), "and retired");
		check(rgfxReleaseReserve(x.t) >= 0, "which frees an entry");
	}
	{
		// A release whose deferred block's pages are named first is handed to the naming worker:
		// no answer, lateness or timer looks at it, and the releases after it go on.
		Table x;
		const int32_t naming = rgfxReleaseReserve(x.t);
		check(naming >= 0, "an entry reserved for a block whose pages are named first");
		x.entries[naming].offset = 0x5000;
		x.entries[naming].serial = 7;
		check(rgfxReleaseNextNaming(x.t) < 0, "nothing to name before it is handed over");
		rgfxReleaseNaming(x.t, static_cast<uint32_t>(naming));
		check(rgfxReleaseNextNaming(x.t) == naming, "the naming worker finds it");
		check(rgfxReleaseTakeNamed(x.t) < 0, "not named yet: the release worker posts nothing");
		check(!rgfxReleaseAnswer(x.t, 0, 0), "no seqno: no answer finds it");
		const int32_t other = post(x, 0x6000, 61, 10);
		check(other >= 0 && other != naming, "the next block's release is posted meanwhile");
		check(rgfxReleaseOldest(x.t) == 10, "the timer is the posted release's alone");
		RgfxReleaseEntry e;
		bool answered = false;
		check(rgfxReleaseTakeDone(x.t, 10 + kTimeout, kTimeout, &e, &answered) && !answered &&
		          e.offset == 0x6000,
		      "the posted one is late, the naming one never");
		check(!rgfxReleaseTakeDone(x.t, 10 + 100 * kTimeout, kTimeout, &e, &answered),
		      "however long the naming takes");
		check(rgfxReleaseAnswer(x.t, 61, 0) &&
		          rgfxReleaseTakeDone(x.t, 20, kTimeout, &e, &answered) && answered &&
		          e.offset == 0x6000,
		      "and the posted one is answered and retired while the naming waits");
		check(x.t.inFlight == 1 && x.entries[naming].state == kRgfxReleaseNaming,
		      "the naming one holds its entry");
		rgfxReleaseNamed(x.t, static_cast<uint32_t>(naming), 2);
		check(rgfxReleaseNextNaming(x.t) < 0, "named: nothing left to name");
		check(rgfxReleaseTakeNamed(x.t) == naming && x.entries[naming].attach == 2 &&
		          x.entries[naming].offset == 0x5000 && x.entries[naming].serial == 7 &&
		          x.entries[naming].state == kRgfxReleasePosting,
		      "the release worker takes it back, posting, with its block and what the naming did");
		check(rgfxReleaseTakeNamed(x.t) < 0, "once");
		x.entries[naming].seqno = 62;
		rgfxReleasePosted(x.t, static_cast<uint32_t>(naming), 30);
		check(rgfxReleaseAnswer(x.t, 62, 0) &&
		          rgfxReleaseTakeDone(x.t, 40, kTimeout, &e, &answered) && answered &&
		          e.offset == 0x5000 && x.t.inFlight == 0,
		      "then it is posted, answered and retired as any other");
		rgfxReleaseNamed(x.t, static_cast<uint32_t>(naming), 1);
		check(rgfxReleaseTakeNamed(x.t) < 0, "a naming done for an entry not naming is not taken");
	}
	one_context_leaves_the_others_room();
	a_named_block_counts_as_its_contexts();
	std::printf("release_table_test: OK (%d checks)\n", checks);
	return 0;
}
