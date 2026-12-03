// The native test of RgfxSurfaceHold.hpp: the kext takes SURFACE_HOLD alone of FEATURES_EXT, says
// so in its own word, admits the answered flag only for a texture over a buffer where it took the
// hold, and a lock on a raised hold word marks it waited and waits until the host lowers it, as a
// host thread does here around a span of its own.
#include "RgfxSurfaceHold.hpp"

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
	// The take: SURFACE_HOLD alone, as offered.
	check(rgfxDriverFeaturesExt(0) == 0, "nothing offered, nothing taken");
	check(rgfxDriverFeaturesExt(RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) ==
	          RGFX_FEATURE_EXT_SURFACE_HOLD,
	      "the hold alone of the offer: the names are used with no take");
	check(rgfxDriverFeaturesExt(~0u) == RGFX_FEATURE_EXT_SURFACE_HOLD, "no unknown bit taken");

	// The kext's word: the answered creates only where the hold was taken.
	check(rgfxHoldKextWord(0, RGFX_FEATURE_EXT_SURFACE_HOLD) == kRgfxKextFeatureAnsweredCreates,
	      "taken: answered");
	check(rgfxHoldKextWord(kRgfxKextFeatureAnsweredCreates, 0) == 0, "not taken: none");

	// The flag: a texture over a buffer, where the kext took the hold.
	check(rgfxSubmitAnsweredAdmitted(RGFX_CMD_TEXTURE_FROM_BUFFER, true), "a texture over a buffer");
	check(rgfxSubmitAnsweredAdmitted(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, true), "a linear one");
	check(!rgfxSubmitAnsweredAdmitted(RGFX_CMD_TEXTURE_FROM_BUFFER, false), "no hold taken");
	check(!rgfxSubmitAnsweredAdmitted(RGFX_CMD_BUFFER_OVER_PAGES, true), "nothing else");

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

	// A wait that gives up (the thread aborted, the device stopped): the lock goes on.
	word = RGFX_SURFACE_HOLD_RAISED;
	waits = 0;
	check(rgfxHoldWait(at, [] { return false; }, &waits) == RgfxHoldWaited::kGaveUp && waits == 1,
	      "given up");
	return 0;
}
