// RgfxSurfaceHold: the kext's side of the device's SURFACE_HOLD (RGFX_FEATURE_EXT_SURFACE_HOLD,
// design.md, "The surface hold").
//
// A host whose GPU shares the CPU's memory may make an image in place over a cached surface's
// pages by copying the bytes under it out and back around the image's first layout move, so a
// CPU write of those bytes between the two copies is lost. Around that span the host raises the
// block's hold word, and after a full fence reads the surface's CPU generation again, refusing
// the make where it moved. The word lies in the block's own part, past the span its holders map
// (rgfxSurfaceHoldFrom, RgfxSurfaceBlocks.hpp): the first word of the RGFX_SURFACE_HOLD_ROOM
// bytes before its runs, where the host finds it. No process maps it, so only the kext and the
// host write it, and no process holds another's locks by it. A read-write CPU lock stores the
// new generation, and after a full fence reads the word: while it is raised, the lock sets
// RGFX_SURFACE_HOLD_WAITED beside it and waits, so the host, which lowers the word once the bytes
// are back, wakes it (RGFX_EVT_SURFACE_HOLD_LOWERED). One of the two sees the other's write:
// either the host reads the lock's generation and makes nothing in place, or the lock goes on
// once the bytes are back.
//
// Where the kext took the hold, it also posts each texture over a pages buffer the bundle asks it
// to wait for (kRgfxSubmitAnswered) as a create the device answers once made, and says so in its
// own word (kRgfxKextFeatureAnsweredCreates).
//
// Header-only and free of the kernel's headers, so its native test (tests/surface_hold_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_SURFACE_HOLD_HPP_
#define RGFX_SURFACE_HOLD_HPP_

#include "RgfxAskGate.hpp"
#include "RgfxUserClientABI.hpp"
#include "reims_graphics_wire.h"

#include <stdint.h>

// The bound on one wait of a lock on a raised hold word, in milliseconds: the device's vector
// wakes the lock as the host lowers the word, so the bound only backs up a wake that was not
// posted.
constexpr uint32_t kRgfxHoldWaitMs = 1;

// The bound on a lock's whole wait on a raised hold word, in milliseconds, past which the lock
// goes on with the word still raised (rgfxHoldWait's kPastBound). The host's span took 0.65 ms on
// an M3 Max and 3.5 ms on an Iris Xe for a 1080p image in its seam's tests, and up to 63.9 ms on
// the Iris Xe (m3-max-83207) and 33.0 ms on the UHD 630 (m3-max-83316) in guests' walks, where
// the make that copies the bytes out and back shares its batch and signal with the guest's
// command buffers of the same submission: 1 s is about 15 times the walks' worst. Past the
// bound, a span the host raised that long (only while its make shares its batch with a guest
// command buffer of over 1 s) loses that lock's writes to the pages inside it.
constexpr uint32_t kRgfxHoldWaitMostMs = 1000;

// The bits of FEATURES_EXT `offered` the kext takes in DRIVER_FEATURES_EXT: SURFACE_HOLD (bit 2),
// with its word in the block's own part. Bit 1, the hold with its word in the block's header,
// which hosts built before the word moved offer, is never taken, so such a host gives this kext
// no hold.
inline uint32_t rgfxDriverFeaturesExt(uint32_t offered)
{
	return offered & RGFX_FEATURE_EXT_SURFACE_HOLD;
}

// The kext's word the Features call answers (`kext`) with kRgfxKextFeatureAnsweredCreates where
// the kext took SURFACE_HOLD (`takenExt`, DRIVER_FEATURES_EXT as it reads), and without it
// otherwise: a host that offers no hold answers no create over pages.
inline uint64_t rgfxHoldKextWord(uint64_t kext, uint32_t takenExt)
{
	return (takenExt & RGFX_FEATURE_EXT_SURFACE_HOLD) != 0
	           ? kext | kRgfxKextFeatureAnsweredCreates
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureAnsweredCreates);
}

// Whether a Submit (kRgfxAccelMethodSubmit) of message type `type` with kRgfxSubmitAnswered may
// be posted so: a texture over a buffer, and the kext took the hold (`answers`).
inline bool rgfxSubmitAnsweredAdmitted(uint32_t type, bool answers)
{
	return answers &&
	       (type == RGFX_CMD_TEXTURE_FROM_BUFFER || type == RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER);
}

// Whether a Submit of `flags` finds its client's context open, `open` (hasContext), read under
// the client's list lock, which guards `gate`, the client's asks (RgfxAskGate.hpp). An answered
// one (kRgfxSubmitAnswered) is an ask of the context, begun only while it is open and its close
// has not begun, `*asked` set for the caller to end once its wait for the answer ended: the close
// waits for it, so its create goes onto the ring before the context's CONTEXT_CLOSE, and the
// host, which answers it only while the buffer it names is the context's, answers it. Any other
// Submit reads `open` alone: one posted behind the close gets its destroy behind it
// (rgfxSubmitDestroysBehind), and waits for no answer the close would keep from it.
inline bool rgfxSubmitOpen(RgfxAskGate &gate, bool open, uint64_t flags, bool *asked)
{
	const bool answered = (flags & kRgfxSubmitAnswered) != 0;
	*asked = answered && rgfxAskBegin(gate, open);
	return answered ? *asked : open;
}

// How a lock's wait on a raised hold word ended (rgfxHoldWait).
enum class RgfxHoldWaited : uint32_t {
	// The word was lowered, or never raised.
	kLowered,
	// `wait` gave up: the thread was aborted, or the device stopped.
	kGaveUp,
	// The word stayed raised for the whole bound (kRgfxHoldWaitMostMs).
	kPastBound,
};

// One wait of a lock on a raised hold word (rgfxHoldWait's `wait`), under the locks' lock, which
// `up` and `sleep` may let go of and take again: `woken`, the device's wakes counted, read first;
// then false, the lock to go on with the word still raised, where the device answers no more
// (`up()` false: it stopped or is resetting, quiesce, which wakes every sleeping lock, or never
// started); else, where no wake came since `woken` (`wakes()`), `sleep()`, which sleeps until
// woken or kRgfxHoldWaitMs passes and answers false where the thread was aborted, the lock then
// going on too; else `rewatch()`, which points the wait where the word lies now
// (rgfxHoldWordNow), and true.
template <typename Wakes, typename Up, typename Sleep, typename Rewatch>
inline bool rgfxHoldSleep(Wakes wakes, Up up, Sleep sleep, Rewatch rewatch)
{
	const uint64_t woken = wakes();
	if (!up())
		return false;
	if (wakes() == woken && !sleep())
		return false;
	rewatch();
	return true;
}

// A read-write lock's side of the hold, once it stored the surface's new CPU generation: a full
// fence, then, while `word` is raised, RGFX_SURFACE_HOLD_WAITED set beside it and `wait()` called,
// which sleeps until woken or kRgfxHoldWaitMs passes, may point `word` at where the word lies
// now, and answers false where the lock is to go on without the word lowered; and where
// `elapsedMs()`, the milliseconds since the lock began to wait, reaches `mostMs` with the word
// still raised, the lock goes on (kPastBound). `*waits` counts the calls.
template <typename Wait, typename Elapsed>
inline RgfxHoldWaited rgfxHoldWait(volatile uint32_t *&word, Wait wait, Elapsed elapsedMs,
                                   uint64_t mostMs, uint32_t *waits)
{
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	while ((__atomic_load_n(word, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_RAISED) != 0) {
		__atomic_fetch_or(word, RGFX_SURFACE_HOLD_WAITED, __ATOMIC_SEQ_CST);
		// Lowered meanwhile: the host's swap read no WAITED, so no wake comes, and none is needed.
		if ((__atomic_load_n(word, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_RAISED) == 0)
			break;
		if (elapsedMs() >= mostMs)
			return RgfxHoldWaited::kPastBound;
		(*waits)++;
		if (!wait())
			return RgfxHoldWaited::kGaveUp;
	}
	return RgfxHoldWaited::kLowered;
}

// rgfxHoldWait with no bound on the whole wait, for a caller that keeps none of its own: the
// native test's spans, which it lowers itself.
template <typename Wait>
inline RgfxHoldWaited rgfxHoldWait(volatile uint32_t *&word, Wait wait, uint32_t *waits)
{
	return rgfxHoldWait(word, wait, [] { return uint64_t{0}; }, UINT64_MAX, waits);
}

// Where a read-write lock that waits on its cached block's raised hold word `word` (rgfxHoldWait)
// waits once a sleep ends, the hold word of its surface's cached block now being `now` (nullptr
// where the surface has none): on `word` while it is still the block's; on nothing (`lowered`)
// once the block went, as the host answers a block's release only once a make's span over its
// pages has ended, and the kext lets the block's header go with the block, so its word is not
// read again; and on a new block's word, which may be raised for a make over the same pages,
// once `moveGen()` has moved the surface's CPU generation in the new block's header for this lock
// and a full fence follows, so either the host reads the lock's generation at that make's fence
// or the lock waits until the make's bytes are back. The block's entry is found again after each
// sleep, as the table may grow, or the block go and the surface take another, meanwhile.
template <typename MoveGen>
inline volatile uint32_t *rgfxHoldWordNow(volatile uint32_t *word, volatile uint32_t *now,
                                         volatile uint32_t *lowered, MoveGen moveGen)
{
	if (now == nullptr)
		return lowered;
	if (now != word) {
		moveGen();
		__atomic_thread_fence(__ATOMIC_SEQ_CST);
	}
	return now;
}

#endif // RGFX_SURFACE_HOLD_HPP_
