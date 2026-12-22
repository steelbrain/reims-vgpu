// The native test of RgfxSurfaceHold.hpp: the kext takes SURFACE_HOLD (bit 2) and DISPLAY_RATE
// (bit 3) of FEATURES_EXT where offered, never bit 1, the hold with its word in the block's
// header, so on a host that offers bit 1 it takes no hold and answers no create, both halves off;
// says so in its own word; admits the answered flag only for a texture over a buffer where it
// took the hold; posts such a create as an ask its context's close waits for. The hold word lies in the block's own part,
// past every byte the kext maps into a holder's window and before the runs, where the host finds
// it: no user client can store into it. A lock on a raised hold word marks it waited and waits
// until the host lowers it, however long that takes, as a host thread does here around a span of
// its own, and ends its wait with the word still raised where the device stops or the thread is
// aborted; and a lock whose surface takes a new block while it waits moves its generation in the
// new block's header before it waits on that block's word. Built for the x86-64 kext's values
// and, as surface_hold_arm64_test, for the arm64e kext's 16 KiB windows.
#include "RgfxBlockZero.hpp"
#include "RgfxSurfaceBlocks.hpp"
#include "RgfxSurfaceHold.hpp"
#include "RgfxWindowSpans.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {
void check(bool ok, const char *what)
{
	if (!ok) {
		std::fprintf(stderr, "surface_hold_test: FAILED: %s\n", what);
		std::exit(1);
	}
}
} // namespace

int main()
{
	// The take: SURFACE_HOLD alone, as offered, on bit 2; bit 1, the hold with its word in the
	// block's header that an older host offers, never.
	check(RGFX_FEATURE_EXT_SURFACE_HOLD == (1u << 2), "the hold is bit 2");

	// A stale install's pair (b): this kext on a host from before the hold word left the block's
	// header. That host offers the hold at bit 1, beside the names, takes bit 1 alone of a write,
	// and reads back what it took. The kext writes nothing of that offer, so the host takes no
	// hold, makes no image in place by a copy and answers no create; and the kext reads back no
	// SURFACE_HOLD, its flag (DRIVER_FEATURES_EXT & SURFACE_HOLD, as RgfxAccelerator::surfaceHold
	// reads it, which also gates the lock's wait on a word), so its own word answers no create and
	// it admits no answered Submit. Both halves are off, as before the hold existed, never one
	// alone: even a host that read back bit 1 would turn neither on.
	{
		const uint32_t olderHold = 1u << 1;
		const uint32_t offered = olderHold | RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES;
		const uint32_t written = rgfxDriverFeaturesExt(offered);
		check(written == 0, "(b) this kext on an older host writes nothing: the host takes no hold");
		const uint32_t readBack = written & offered & olderHold;
		const bool hold = (readBack & RGFX_FEATURE_EXT_SURFACE_HOLD) != 0;
		check(!hold, "(b) the kext reads back no hold");
		check((rgfxHoldKextWord(kRgfxKextFeatureAnsweredCreates, readBack) &
		       kRgfxKextFeatureAnsweredCreates) == 0,
		      "(b) creates not answered: the kext's word says none");
		check(!rgfxSubmitAnsweredAdmitted(RGFX_CMD_TEXTURE_FROM_BUFFER, hold) &&
		          !rgfxSubmitAnsweredAdmitted(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, hold),
		      "(b) creates not answered: no answered Submit admitted");
		check((olderHold & RGFX_FEATURE_EXT_SURFACE_HOLD) == 0 &&
		          (rgfxHoldKextWord(kRgfxKextFeatureAnsweredCreates, olderHold) &
		           kRgfxKextFeatureAnsweredCreates) == 0,
		      "(b) bit 1 read back turns on neither half");
	}

	check(rgfxDriverFeaturesExt(0) == 0, "nothing offered, nothing taken");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) ==
	          RGFX_FEATURE_EXT_SURFACE_HOLD,
	      "the hold alone of the offer: the names are used with no take");
	// The display's rate (bit 3), taken where offered: each mode set then tells the host the
	// mode's rate. A host from before it offers no bit 3, so this kext takes none there and tells
	// no rate, and the host lists its screen's rate alone, as before.
	check(RGFX_FEATURE_EXT_DISPLAY_RATE == (1u << 3), "the display's rate is bit 3");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_DISPLAY_RATE) == RGFX_FEATURE_EXT_DISPLAY_RATE,
	      "the display's rate taken where offered");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD |
	                             RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) &
	       RGFX_FEATURE_EXT_DISPLAY_RATE) == 0,
	      "an older host's offer: no display rate taken");
	// The stop request (bit 5), taken where offered by the x86-64 kext alone, so the host never
	// asks an arm64 guest to shut down (RgfxStopRequest.hpp).
	check(RGFX_FEATURE_EXT_STOP_REQUEST == (1u << 5), "the stop request is bit 5");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_STOP_REQUEST) ==
	          (RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_STOP_REQUEST),
	      "the stop request taken where offered, by the x86-64 kext alone");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE) &
	       RGFX_FEATURE_EXT_STOP_REQUEST) == 0,
	      "an older host's offer: no stop request taken");
	// The queue's count (bit 6), taken where offered by both kexts: each queue's create then
	// carries the count of command buffers the bundle holds it to (RgfxFeatures.hpp,
	// rgfxQueueTail). A host from before it offers no bit 6, so this kext sends it no count.
	check(RGFX_FEATURE_EXT_QUEUE_COUNT == (1u << 6), "the queue's count is bit 6");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_QUEUE_COUNT) == RGFX_FEATURE_EXT_QUEUE_COUNT,
	      "the queue's count taken where offered, by both kexts");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE |
	                             RGFX_FEATURE_EXT_STOP_REQUEST) &
	       RGFX_FEATURE_EXT_QUEUE_COUNT) == 0,
	      "an older host's offer: no queue count taken");
	// The creator (bit 7), taken where offered by both kexts: the bundle then names each texture
	// over a buffer's creator and tells the host every tiled texture's changes
	// (rgfxCreatorKextWord). A host from before it offers no bit 7, so this kext sends what it
	// sent before.
	check(RGFX_FEATURE_EXT_TEXTURE_CREATOR == (1u << 7), "the creator is bit 7");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_TEXTURE_CREATOR) ==
	          RGFX_FEATURE_EXT_TEXTURE_CREATOR,
	      "the creator taken where offered, by both kexts");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE |
	                             RGFX_FEATURE_EXT_STOP_REQUEST | RGFX_FEATURE_EXT_QUEUE_COUNT) &
	       RGFX_FEATURE_EXT_TEXTURE_CREATOR) == 0,
	      "an older host's offer: no creator taken");
	// The resume (bit 8), taken where offered by the x86-64 kext alone (RgfxResumed.hpp). A host
	// from before it offers no bit 8, and suspends no VM.
	check(RGFX_FEATURE_EXT_RESUMED == (1u << 8), "the resume is bit 8");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_RESUMED) ==
	          (RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_RESUMED),
	      "the resume taken where offered, by the x86-64 kext alone");
	// Managed textures of two copies where the create asks it (bit 9), taken where offered by both
	// kexts: the bundle then asks it (rgfxManagedTwoCopiesKextWord). A host from before it, or one
	// whose GPU has memory of its own, offers no bit 9, and is asked for none.
	check(RGFX_FEATURE_EXT_MANAGED_TWO_COPIES == (1u << 9), "the two copies are bit 9");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_MANAGED_TWO_COPIES) ==
	          RGFX_FEATURE_EXT_MANAGED_TWO_COPIES,
	      "the two copies taken where offered, by both kexts");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE |
	                             RGFX_FEATURE_EXT_STOP_REQUEST | RGFX_FEATURE_EXT_QUEUE_COUNT |
	                             RGFX_FEATURE_EXT_TEXTURE_CREATOR | RGFX_FEATURE_EXT_RESUMED) &
	       RGFX_FEATURE_EXT_MANAGED_TWO_COPIES) == 0,
	      "an older host's offer: no two copies taken");
	// The host's pick of the two copies, asked of it (bit 10), taken where offered by both kexts,
	// beside bit 9 or not. A host from before it offers bit 9 alone, and is asked for two copies by
	// the creates, as before (rgfxManagedPlaceKextWord).
	check(RGFX_FEATURE_EXT_MANAGED_PLACE == (1u << 10), "the host's pick is bit 10");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_MANAGED_PLACE) == RGFX_FEATURE_EXT_MANAGED_PLACE,
	      "the host's pick taken where offered, by both kexts");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_MANAGED_TWO_COPIES |
	                            RGFX_FEATURE_EXT_MANAGED_PLACE) ==
	          (RGFX_FEATURE_EXT_MANAGED_TWO_COPIES | RGFX_FEATURE_EXT_MANAGED_PLACE),
	      "both taken where both are offered");
	check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_TEXTURE_CREATOR |
	                             RGFX_FEATURE_EXT_MANAGED_TWO_COPIES) &
	       RGFX_FEATURE_EXT_MANAGED_PLACE) == 0,
	      "an older host's offer: no pick of the host's taken");
	check(rgfxDriverFeaturesExt(~0u) ==
	          (RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE |
	           (RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_STOP_REQUEST) |
	           RGFX_FEATURE_EXT_QUEUE_COUNT | RGFX_FEATURE_EXT_TEXTURE_CREATOR |
	           (RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_RESUMED) |
	           RGFX_FEATURE_EXT_MANAGED_TWO_COPIES | RGFX_FEATURE_EXT_MANAGED_PLACE),
	      "no unknown bit taken");
	// Displays connected or not (bit 4): the x86-64 kext takes it only where BAR 5 maps the
	// scanouts' whole span, where the displays after display 0 then scan out; the arm64e kext
	// never does. Without BAR 5 the kext drives the displays as before the bit.
	check(RGFX_FEATURE_EXT_DISPLAY_CONNECT == (1u << 4), "displays connected or not is bit 4");
	{
		const uint32_t connect = RGFX_GUEST_ARM64 ? 0u : RGFX_FEATURE_EXT_DISPLAY_CONNECT;
		check((rgfxDriverFeaturesExt(~0u, RGFX_SCANOUTS_SPAN) &
		       RGFX_FEATURE_EXT_DISPLAY_CONNECT) == connect,
		      "taken where BAR 5 maps the span, by the x86-64 kext alone");
		check((rgfxDriverFeaturesExt(~0u, RGFX_SCANOUTS_SPAN - 1) &
		       RGFX_FEATURE_EXT_DISPLAY_CONNECT) == 0,
		      "not taken where BAR 5 is short of the span");
		check((rgfxDriverFeaturesExt(~0u) & RGFX_FEATURE_EXT_DISPLAY_CONNECT) == 0,
		      "not taken without BAR 5");
		check((rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_DISPLAY_RATE, RGFX_SCANOUTS_SPAN) &
		       RGFX_FEATURE_EXT_DISPLAY_CONNECT) == 0,
		      "not taken where the host does not offer it");
	}

	// Where the hold word lies: past every byte of the block a holder's window maps (the span the
	// kext maps in, and zeroes, for each holder: rgfxWindowSpanLength, rgfxSurfaceZeroSpan) and
	// before the runs, where the host finds it (RGFX_SURFACE_HOLD_ROOM before them), outside the
	// block's first RGFX_SURFACE_HOLD_ROOM bytes, which the host takes for none. No user client
	// maps it, so none can raise it; only the kext and the host write it.
	for (const uint64_t size :
	     {uint64_t{1}, uint64_t{32}, uint64_t{0xfff}, uint64_t{0x1000}, uint64_t{0x1001},
	      uint64_t{0x3fff}, uint64_t{0x4000}, uint64_t{0x4001}, uint64_t{0x71000},
	      uint64_t{0xfd3000}}) {
		const uint64_t block = RGFX_ALLOCATIONS_OFFSET + 0x40000;
		const uint64_t word = block + rgfxSurfaceHoldFrom(size);
		const uint64_t runs = block + rgfxSurfaceRunsFrom(size);
		const RgfxZeroSpan mapped = rgfxSurfaceZeroSpan(block, size);
		check(mapped.length == rgfxWindowSpanLength(size) && mapped.length >= size,
		      "a holder maps its block's whole window pages");
		check(word >= mapped.offset + mapped.length, "the word lies past every byte a holder maps");
		check(word % kRgfxWindowPage == 0, "on a window page of its own");
		check(word + sizeof(uint32_t) <= runs, "before the runs");
		check(runs - RGFX_SURFACE_HOLD_ROOM == word, "where the host finds it, by the runs");
		check(word >= block + RGFX_SURFACE_HOLD_ROOM, "past the block's first page, the header's");
		check(runs % 8 == 0 && (runs - block) % 0x1000 == 0, "the runs page-aligned, as written");
	}

	// The kext's word: the answered creates only where the hold was taken.
	check(rgfxHoldKextWord(0, RGFX_FEATURE_EXT_SURFACE_HOLD) == kRgfxKextFeatureAnsweredCreates,
	      "taken: answered");
	check(rgfxHoldKextWord(kRgfxKextFeatureAnsweredCreates, 0) == 0, "not taken: none");

	// The kext's word: the creator only where TEXTURE_CREATOR was taken, the rest kept.
	check(rgfxCreatorKextWord(kRgfxKextFeaturePagesBlock, RGFX_FEATURE_EXT_TEXTURE_CREATOR) ==
	          (kRgfxKextFeaturePagesBlock | kRgfxKextFeatureTextureCreator),
	      "taken: the creator");
	check(rgfxCreatorKextWord(kRgfxKextFeaturePagesBlock | kRgfxKextFeatureTextureCreator,
	                          RGFX_FEATURE_EXT_QUEUE_COUNT) == kRgfxKextFeaturePagesBlock,
	      "not taken: no creator");
	// And the two copies only where MANAGED_TWO_COPIES was taken.
	check(rgfxManagedTwoCopiesKextWord(kRgfxKextFeaturePagesBlock,
	                                   RGFX_FEATURE_EXT_MANAGED_TWO_COPIES) ==
	          (kRgfxKextFeaturePagesBlock | kRgfxKextFeatureManagedTwoCopies),
	      "taken: the two copies");
	check(rgfxManagedTwoCopiesKextWord(kRgfxKextFeaturePagesBlock | kRgfxKextFeatureManagedTwoCopies,
	                                   RGFX_FEATURE_EXT_TEXTURE_CREATOR) == kRgfxKextFeaturePagesBlock,
	      "not taken: no two copies");
	// And the host's pick only where MANAGED_PLACE was taken, whatever the two copies' bit says.
	check(rgfxManagedPlaceKextWord(kRgfxKextFeatureManagedTwoCopies,
	                               RGFX_FEATURE_EXT_MANAGED_TWO_COPIES |
	                                   RGFX_FEATURE_EXT_MANAGED_PLACE) ==
	          (kRgfxKextFeatureManagedTwoCopies | kRgfxKextFeatureManagedPlace),
	      "taken: the host's pick");
	check(rgfxManagedPlaceKextWord(kRgfxKextFeatureManagedTwoCopies | kRgfxKextFeatureManagedPlace,
	                               RGFX_FEATURE_EXT_MANAGED_TWO_COPIES) ==
	          kRgfxKextFeatureManagedTwoCopies,
	      "not taken: none, and the two copies as before");

	// The flag: a texture over a buffer, where the kext took the hold.
	check(rgfxSubmitAnsweredAdmitted(RGFX_CMD_TEXTURE_FROM_BUFFER, true), "a texture over a buffer");
	check(rgfxSubmitAnsweredAdmitted(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, true), "a linear one");
	check(!rgfxSubmitAnsweredAdmitted(RGFX_CMD_TEXTURE_FROM_BUFFER, false), "no hold taken");
	check(!rgfxSubmitAnsweredAdmitted(RGFX_CMD_BUFFER_OVER_PAGES, true), "nothing else");

	// An answered Submit is an ask of its context: a close that begins while it sits between its
	// read of the context's state and its post waits for it, so its create goes before the
	// context's CONTEXT_CLOSE, which the host would answer it no more after; a plain one is not.
	{
		RgfxAskGate gate = {};
		bool asked = false;
		const bool open = rgfxSubmitOpen(gate, true, kRgfxSubmitAnswered, &asked);
		// The close begins after the Submit read its context open, before its post.
		rgfxAskClose(gate);
		check(!rgfxAskDrained(gate), "the close waits for the answered create's post and answer");
		check(open && asked, "answered: open, an ask begun");
		bool late = true;
		check(!rgfxSubmitOpen(gate, true, kRgfxSubmitAnswered, &late) && !late,
		      "none begins once the close began");
		check(rgfxAskEnd(gate) && rgfxAskDrained(gate), "its end lets the close go on");
		RgfxAskGate plain = {};
		bool plainAsked = true;
		check(rgfxSubmitOpen(plain, true, 0, &plainAsked) && !plainAsked, "plain: open, no ask");
		rgfxAskClose(plain);
		check(rgfxAskDrained(plain), "the close waits for no plain create");
		check(!rgfxSubmitOpen(plain, false, 0, &plainAsked), "plain: closed");
		RgfxAskGate shut = {};
		check(!rgfxSubmitOpen(shut, false, kRgfxSubmitAnswered, &asked) && !asked,
		      "answered: a closed context begins nothing");
	}

	// A word never raised: no wait, the word untouched.
	volatile uint32_t word = 0;
	volatile uint32_t *at = &word;
	uint32_t waits = 0;
	check(rgfxHoldWait(at, [] { return true; }, &waits) == RgfxHoldWaited::kLowered &&
	          waits == 0 && word == 0,
	      "a lowered word: no wait");

	// A word the host raised: the lock marks it waited and waits until the host lowers it, and
	// the host's lowering swap reads the mark.
	word = RGFX_SURFACE_HOLD_RAISED;
	std::atomic<uint32_t> seen{0};
	std::thread host([&] {
		while ((__atomic_load_n(&word, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_WAITED) == 0)
			std::this_thread::yield();
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
		seen = __atomic_exchange_n(&word, 0u, __ATOMIC_SEQ_CST);
	});
	waits = 0;
	const auto start = std::chrono::steady_clock::now();
	const RgfxHoldWaited ended = rgfxHoldWait(
	    at,
	    [] {
		    std::this_thread::sleep_for(std::chrono::milliseconds(kRgfxHoldWaitMs));
		    return true;
	    },
	    &waits);
	host.join();
	check(ended == RgfxHoldWaited::kLowered, "lowered");
	check(waits >= 1, "waited");
	check(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(5),
	      "until the host lowered it");
	check(seen == (RGFX_SURFACE_HOLD_RAISED | RGFX_SURFACE_HOLD_WAITED),
	      "the host's swap read the lock's mark");

	// A wait that points the word elsewhere (its block gone): the lock goes on there.
	word = RGFX_SURFACE_HOLD_RAISED;
	waits = 0;
	static volatile uint32_t gone = 0;
	check(rgfxHoldWait(
	          at,
	          [&at] {
		          at = &gone;
		          return true;
	          },
	          &waits) == RgfxHoldWaited::kLowered &&
	          waits == 1,
	      "a word that went is no hold");
	at = &word;

	// After a sleep, where the lock waits (rgfxHoldWordNow): its own block's word, with no
	// generation moved; nothing once the block went; a new block's word once the lock's
	// generation moved in the new block's header.
	{
		volatile uint32_t own = RGFX_SURFACE_HOLD_RAISED, other = 0;
		static volatile uint32_t none = 0;
		int moved = 0;
		const auto move = [&moved] { moved++; };
		check(rgfxHoldWordNow(&own, &own, &none, move) == &own && moved == 0,
		      "its own block's word: no generation moved");
		check(rgfxHoldWordNow(&own, nullptr, &none, move) == &none && moved == 0,
		      "a block gone: nothing to wait on");
		check(rgfxHoldWordNow(&own, &other, &none, move) == &other && moved == 1,
		      "a new block's word, the lock's generation moved there first");
	}

	// A lock that sleeps on its block's raised word while the surface's block goes and another
	// is cached, whose word the host raises for a make: the lock's generation goes into the new
	// block's header before the lock reads the new word, and the lock waits until the host
	// lowers it, so the host either reads the generation at its fence or keeps the lock's
	// writes out of its span.
	{
		std::atomic<volatile uint32_t *> table{nullptr};
		volatile uint32_t oldWord = RGFX_SURFACE_HOLD_RAISED, newWord = RGFX_SURFACE_HOLD_RAISED;
		volatile uint64_t newGen = 0;
		static volatile uint32_t none = 0;
		volatile uint32_t *on = &oldWord;
		std::atomic<uint64_t> genAtLowering{0};
		std::thread newHost([&] {
			while ((__atomic_load_n(&newWord, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_WAITED) == 0)
				std::this_thread::yield();
			genAtLowering = __atomic_load_n(&newGen, __ATOMIC_SEQ_CST);
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			__atomic_exchange_n(&newWord, 0u, __ATOMIC_SEQ_CST);
		});
		uint32_t sleeps = 0;
		const auto start = std::chrono::steady_clock::now();
		const RgfxHoldWaited ended = rgfxHoldWait(
		    on,
		    [&] {
			    std::this_thread::sleep_for(std::chrono::milliseconds(kRgfxHoldWaitMs));
			    // The first sleep: the old block went (its word lowered as its span ended), and
			    // the surface's new block is cached.
			    if (sleeps++ == 0) {
				    __atomic_store_n(&oldWord, 0u, __ATOMIC_SEQ_CST);
				    table = &newWord;
			    }
			    on = rgfxHoldWordNow(on, table.load(), &none,
			                         [&] { __atomic_store_n(&newGen, 7ull, __ATOMIC_RELEASE); });
			    return true;
		    },
		    &waits);
		newHost.join();
		check(ended == RgfxHoldWaited::kLowered, "a new block's word: lowered");
		check(newGen == 7, "the lock's generation in the new block's header");
		check(genAtLowering == 7, "stored before the lock marked the new word waited");
		check(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(5),
		      "waited until the host lowered the new block's word");
	}

	// A wait that gives up (the thread aborted, the device stopped): the lock goes on.
	word = RGFX_SURFACE_HOLD_RAISED;
	waits = 0;
	check(rgfxHoldWait(at, [] { return false; }, &waits) == RgfxHoldWaited::kGaveUp && waits == 1,
	      "given up");

	// What ends a wait on a word still raised, as the kext's lock sleeps (rgfxHoldSleep): the
	// device's stop or reset (quiesce, which wakes the sleeping lock and answers no more), at once
	// and without a sleep; the thread's abort, which interrupts the sleep; and the device's stop
	// while the lock sleeps on. Each sleep that went on lowers the word after 50 of them, so a
	// wait the stop did not end ends anyway, and fails the check rather than hanging.
	{
		struct Sleeps {
			volatile uint32_t &word;
			uint32_t sleeps = 0, rewatches = 0, ups = 0;
			uint32_t stopAfter;  // ups that answer before the device stops; ~0u for never
			bool aborts;         // the sleep is interrupted
			uint64_t wakes = 0;
			bool wait()
			{
				return rgfxHoldSleep(
				    [this] { return wakes; }, [this] { return ups++ < stopAfter; },
				    [this] {
					    sleeps++;
					    if (sleeps == 50)
						    __atomic_store_n(&word, 0u, __ATOMIC_SEQ_CST);
					    return !aborts;
				    },
				    [this] { rewatches++; });
			}
		};
		// The device stopped (or is resetting) as the lock looks: it goes on at once.
		word = RGFX_SURFACE_HOLD_RAISED;
		waits = 0;
		Sleeps stopped{word, 0, 0, 0, 0, false};
		check(rgfxHoldWait(at, [&stopped] { return stopped.wait(); }, &waits) ==
		          RgfxHoldWaited::kGaveUp,
		      "a device stop ends the wait");
		check(stopped.sleeps == 0 && stopped.rewatches == 0, "with no sleep");
		check(word == (RGFX_SURFACE_HOLD_RAISED | RGFX_SURFACE_HOLD_WAITED),
		      "the word left raised, the lock's mark set");
		// The device stops while the lock sleeps on its word: the next look ends the wait.
		word = RGFX_SURFACE_HOLD_RAISED;
		waits = 0;
		Sleeps later{word, 0, 0, 0, 3, false};
		check(rgfxHoldWait(at, [&later] { return later.wait(); }, &waits) ==
		              RgfxHoldWaited::kGaveUp &&
		          later.sleeps == 3 && waits == 4,
		      "a device stop mid-wait ends it at the next look");
		check((word & RGFX_SURFACE_HOLD_RAISED) != 0, "the word still raised");
		// The thread is aborted: its sleep is interrupted, and the lock goes on.
		word = RGFX_SURFACE_HOLD_RAISED;
		waits = 0;
		Sleeps aborted{word, 0, 0, 0, ~0u, true};
		check(rgfxHoldWait(at, [&aborted] { return aborted.wait(); }, &waits) ==
		              RgfxHoldWaited::kGaveUp &&
		          aborted.sleeps == 1 && aborted.rewatches == 0,
		      "a thread abort ends the wait");
		// A wake since the look began: no sleep, the word looked at again where it lies now.
		uint64_t wakes = 0;
		uint32_t slept = 0, rewatched = 0;
		check(rgfxHoldSleep([&wakes] { return wakes; }, [&wakes] { return ++wakes != 0; },
		                    [&slept] { return ++slept != 0; }, [&rewatched] { rewatched++; }) &&
		          slept == 0 && rewatched == 1,
		      "a wake meanwhile: no sleep");
		// A device up and asleep for a lowered word: the wait goes on until the host lowers it.
		word = RGFX_SURFACE_HOLD_RAISED;
		waits = 0;
		Sleeps up{word, 0, 0, 0, ~0u, false};
		check(rgfxHoldWait(at, [&up] { return up.wait(); }, &waits) == RgfxHoldWaited::kLowered &&
		          up.sleeps == 50,
		      "a device that answers: the lock waits for the word");
	}

	// A word the host holds raised for long: the lock waits it out, with no bound of its own, and
	// goes on once the host lowers it. Each wait passes 1 ms on the lock's clock.
	word = RGFX_SURFACE_HOLD_RAISED;
	waits = 0;
	uint64_t clockMs = 0;
	check(rgfxHoldWait(
	          at,
	          [&clockMs, &word] {
		          if (++clockMs == 5000)
			          word = 0;
		          return true;
	          },
	          &waits) == RgfxHoldWaited::kLowered &&
	          waits == 5000,
	      "a span of 5 s is waited out");
	return 0;
}
