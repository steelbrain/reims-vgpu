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
#include "RgfxResumed.hpp"
#include "RgfxStopRequest.hpp"
#include "RgfxUserClientABI.hpp"
#include "reims_graphics_wire.h"

#ifndef RGFX_GUEST_ARM64
#define RGFX_GUEST_ARM64 0
#endif

#include <stdint.h>

// The bound on one wait of a lock on a raised hold word, in milliseconds: the device's vector
// wakes the lock as the host lowers the word, so the bound only backs up a wake that was not
// posted.
constexpr uint32_t kRgfxHoldWaitMs = 1;

// The bits of FEATURES_EXT `offered` the kext takes in DRIVER_FEATURES_EXT: SURFACE_HOLD (bit 2),
// with its word in the block's own part; DISPLAY_RATE (bit 3), with which each mode set tells
// the host the mode's rate (ReimsGraphics::setScanout); DISPLAY_CONNECT (bit 4), the x86-64
// kext alone, where BAR 5 maps `scanoutsBar` bytes, RGFX_SCANOUTS_SPAN or more: the device then
// lists every display, each connected or not, and the displays after display 0 scan out in BAR 5
// (RgfxDisplayTable.hpp, rgfxDisplayRoom); the arm64e kext never takes it, as an arm64 guest's
// processes count its displays once (design.md, "Multiple displays"); STOP_REQUEST (bit 5), both
// kexts, by which the host asks the guest to shut down (RgfxStopRequest.hpp); QUEUE_COUNT (bit 6), both kexts, with which each queue's
// QUEUE_CREATE carries the count of command buffers the bundle holds it to (rgfxQueueTail,
// RgfxFeatures.hpp); TEXTURE_CREATOR (bit 7), both kexts, with which the bundle names each
// texture over a buffer's creator and tells the host every tiled texture's changes
// (rgfxCreatorKextWord); RESUMED (bit 8, kRgfxResumedTaken), both kexts, by which the
// host says the VM came back from a suspend (RgfxResumed.hpp); MANAGED_PLACE (bit 10), both
// kexts, with which the host picks which Managed textures are two copies and the bundle asks it
// which a texture is (rgfxManagedPlaceKextWord); MANAGED_OWN_COPY (bit 12), both kexts, with
// which the host may make two copies of one later, as the bundle answers the ID of a view of it
// where MANAGED_PLACE was taken (-[RgfxTexture rgfxShaderIndex]); COMMAND_BUFFER_PIECES
// (bit 13), both kexts, with which the bundle sends a long command buffer's first ops before its
// commit (rgfxPiecesKextWord); and BATTERY (bit 18), both kexts, by which the host says what its
// battery is (RgfxBattery.hpp). Bit 1, the hold with its word in
// the block's header, which hosts built before the word moved offer, is never taken, so such a host
// gives this kext no hold. A host that offers no DISPLAY_RATE lists its screen's rate alone, and is
// told none; one that offers no QUEUE_COUNT is sent no count, and makes each queue as it did before
// the bit; one that offers no TEXTURE_CREATOR is sent the messages as before the bit; and one that
// offers no MANAGED_PLACE is asked nothing of a Managed texture's place. One that offers no
// COMMAND_BUFFER_PIECES gets every command buffer whole.
inline uint32_t rgfxDriverFeaturesExt(uint32_t offered, uint64_t scanoutsBar = 0)
{
	uint32_t carried = RGFX_FEATURE_EXT_SURFACE_HOLD | RGFX_FEATURE_EXT_DISPLAY_RATE |
	                   RGFX_FEATURE_EXT_STOP_REQUEST | RGFX_FEATURE_EXT_QUEUE_COUNT |
	                   RGFX_FEATURE_EXT_TEXTURE_CREATOR | kRgfxResumedTaken |
	                   RGFX_FEATURE_EXT_MANAGED_PLACE | RGFX_FEATURE_EXT_MANAGED_OWN_COPY |
	                   RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES | RGFX_FEATURE_EXT_BATTERY;
	if (!RGFX_GUEST_ARM64 && scanoutsBar >= RGFX_SCANOUTS_SPAN)
		carried |= RGFX_FEATURE_EXT_DISPLAY_CONNECT;
	return offered & carried;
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

// The kext's word the Features call answers (`kext`) with kRgfxKextFeatureTextureCreator where
// the kext took TEXTURE_CREATOR (`takenExt`, DRIVER_FEATURES_EXT as it reads), and without it
// otherwise: the bundle then sends each TEXTURE_FROM_BUFFER with its creator, and a
// TEXTURE_DID_MODIFY_DATA with its cause for every tiled texture, of one level too; a host that
// does not offer it is sent neither, as before the bit.
inline uint64_t rgfxCreatorKextWord(uint64_t kext, uint32_t takenExt)
{
	return (takenExt & RGFX_FEATURE_EXT_TEXTURE_CREATOR) != 0
	           ? kext | kRgfxKextFeatureTextureCreator
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureTextureCreator);
}

// The kext's word the Features call answers (`kext`) with kRgfxKextFeatureManagedPlace where the
// kext took MANAGED_PLACE (`takenExt`, DRIVER_FEATURES_EXT as it reads), and without it otherwise:
// the host then picks which Managed textures are two copies, and the bundle asks it which one is
// where a CPU read needs to know; a host that does not offer it is asked nothing.
inline uint64_t rgfxManagedPlaceKextWord(uint64_t kext, uint32_t takenExt)
{
	return (takenExt & RGFX_FEATURE_EXT_MANAGED_PLACE) != 0
	           ? kext | kRgfxKextFeatureManagedPlace
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureManagedPlace);
}

// The kext's word the Features call answers (`kext`) with kRgfxKextFeatureCommandBufferPieces where
// the kext took COMMAND_BUFFER_PIECES (`takenExt`, DRIVER_FEATURES_EXT as it reads), and without it
// otherwise: the host then takes COMMAND_BUFFER_PIECEs on a queue's ring; one that does not offer
// it is sent none.
inline uint64_t rgfxPiecesKextWord(uint64_t kext, uint32_t takenExt)
{
	return (takenExt & RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES) != 0
	           ? kext | kRgfxKextFeatureCommandBufferPieces
	           : kext & ~static_cast<uint64_t>(kRgfxKextFeatureCommandBufferPieces);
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
// fence, then, while `word` is raised, RGFX_SURFACE_HOLD_WAITED set beside it and `wait()` called
// (rgfxHoldSleep), which sleeps until woken or kRgfxHoldWaitMs passes, may point `word` at where
// the word lies now, and answers false where the lock is to go on without the word lowered.
// `*waits` counts the calls. The lock waits as long as the host's span lasts: only the kext and
// the host write the word, and the host lowers it on every exit of a make whose span it opened,
// so a lock that went on with it raised would lose its writes to the span's copy back.
template <typename Wait>
inline RgfxHoldWaited rgfxHoldWait(volatile uint32_t *&word, Wait wait, uint32_t *waits)
{
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	while ((__atomic_load_n(word, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_RAISED) != 0) {
		__atomic_fetch_or(word, RGFX_SURFACE_HOLD_WAITED, __ATOMIC_SEQ_CST);
		// Lowered meanwhile: the host's swap read no WAITED, so no wake comes, and none is needed.
		if ((__atomic_load_n(word, __ATOMIC_SEQ_CST) & RGFX_SURFACE_HOLD_RAISED) == 0)
			break;
		(*waits)++;
		if (!wait())
			return RgfxHoldWaited::kGaveUp;
	}
	return RgfxHoldWaited::kLowered;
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
