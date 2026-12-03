// RgfxContextNumbers: the numbers the kext gives the processes' contexts.
//
// A context's number c makes its object ids, from c << RGFX_CONTEXT_OBJ_ID_SHIFT up to the next
// number's, so a number is the top 24 bits of a 64-bit id, and a doorbell page's bind carries as
// many (RGFX_DOORBELL_PAGE_BIND_CONTEXT_SHIFT): the numbers run from 1 below
// kRgfxContextNumberLimit, 2^24. Numbers are handed out in turn from where the last was taken,
// wrapping past the last to 1 and skipping those held, so a number freed is the last one the next
// opens take.
//
// A number is given out again only once nothing of its context can reach the device any more. It
// is taken with two holds, dropped one each:
//   - the close's: dropped once the device has answered the context's CONTEXT_CLOSE OK, holding
//     nothing in the number's range from then on (or where no framebuffer had started, which
//     holds nothing of it); a close answered late drops it at its answer, and one refused never;
//   - the client's: dropped when the process's user client is freed, so no call of the client's
//     is in flight: a create the client posted after its close (a submit checked before it) is
//     destroyed behind on the ring (RgfxSubmitGate.hpp's rgfxSubmitDestroysBehind), so both are
//     carried out before any create of a later context of the same number.
// So no later context's create lands on an id the device still holds of an earlier one, and no
// late message of an earlier context's reaches an object of a later one.
//
// Each context open holds one of kRgfxContextUnits units of GPU addresses until its close, and a
// close refused or late keeps them too (RgfxContextSlots.hpp), so no more numbers than those
// units, and the clients not yet freed, are held at once: far below the limit. Where every number
// below it is held, or kRgfxContextNumbersMax are, an open takes none: the caller refuses it, as
// when no units are free, and an open after a number is given back takes that one.
//
// The caller holds the contexts' lock. Header-only and free of the kernel's headers, so its
// native test (tests/context_numbers_test.cpp) builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_CONTEXT_NUMBERS_HPP_
#define RGFX_CONTEXT_NUMBERS_HPP_

#include <stdint.h>

#include "RgfxContextSlots.hpp"
#include "reims_graphics_wire.h"

// The numbers run below this: a number of 2^24 or more would carry its object ids past 64 bits.
static constexpr uint32_t kRgfxContextNumberLimit = uint32_t{1}
                                                    << (64 - RGFX_CONTEXT_OBJ_ID_SHIFT);
static_assert(kRgfxContextNumberLimit ==
                  uint32_t{1} << (32 - RGFX_DOORBELL_PAGE_BIND_CONTEXT_SHIFT),
              "a doorbell page's bind carries every number");

// The most numbers held at once: one for each unit of GPU addresses, and as many again for
// clients closed and not yet freed.
static constexpr uint32_t kRgfxContextNumbersMax = 2 * kRgfxContextUnits;
static_assert(kRgfxContextNumbersMax < kRgfxContextNumberLimit - 1,
              "a number is always free while fewer than kRgfxContextNumbersMax are held");

// The holds a number is taken with: its close's and its client's.
static constexpr uint32_t kRgfxContextNumberHolds = 2;

// A number held, and its holds left; a number of 0 is an entry free.
struct RgfxContextNumberHeld {
	uint32_t number;
	uint32_t holds;
};

// The numbers held, and the number the next search starts at.
struct RgfxContextNumbers {
	RgfxContextNumberHeld held[kRgfxContextNumbersMax];
	uint32_t next;
};

// No number held: the first open takes 1.
static constexpr RgfxContextNumbers kRgfxContextNumbersEmpty = {{}, 1};

// The entry of `number`, or kRgfxContextNumbersMax where it is not held; of 0, a free entry.
inline uint32_t rgfxContextNumberAt(const RgfxContextNumbers &n, uint32_t number)
{
	for (uint32_t i = 0; i < kRgfxContextNumbersMax; i++)
		if (n.held[i].number == number)
			return i;
	return kRgfxContextNumbersMax;
}

// Whether `number` is held.
inline bool rgfxContextNumberHeld(const RgfxContextNumbers &n, uint32_t number)
{
	return number != 0 && rgfxContextNumberAt(n, number) < kRgfxContextNumbersMax;
}

// Takes the first number not held from where the last was taken, below `limit` (at most
// kRgfxContextNumberLimit; a test's may be less), wrapping past the last to 1, with its
// kRgfxContextNumberHolds holds, and answers it in `*number`. False, taking none, where every
// number below `limit` is held, or kRgfxContextNumbersMax are.
inline bool rgfxContextNumberTake(RgfxContextNumbers &n, uint32_t limit, uint32_t *number)
{
	if (limit < 2 || limit > kRgfxContextNumberLimit)
		return false;
	const uint32_t entry = rgfxContextNumberAt(n, 0);
	if (entry == kRgfxContextNumbersMax)
		return false;
	uint32_t candidate = n.next >= 1 && n.next < limit ? n.next : 1;
	// Fewer than kRgfxContextNumbersMax are held, so one of that many and one more is free where
	// `limit` leaves room for them; else every number below it is tried.
	const uint32_t tries =
	    limit - 1 < kRgfxContextNumbersMax + 1 ? limit - 1 : kRgfxContextNumbersMax + 1;
	for (uint32_t i = 0; i < tries; i++) {
		if (!rgfxContextNumberHeld(n, candidate)) {
			n.held[entry] = {candidate, kRgfxContextNumberHolds};
			n.next = candidate + 1 < limit ? candidate + 1 : 1;
			*number = candidate;
			return true;
		}
		candidate = candidate + 1 < limit ? candidate + 1 : 1;
	}
	return false;
}

// Drops one hold of `number`: the number is free once its last goes. A number not held is left
// as it is.
inline void rgfxContextNumberDrop(RgfxContextNumbers &n, uint32_t number)
{
	if (number == 0)
		return;
	const uint32_t entry = rgfxContextNumberAt(n, number);
	if (entry == kRgfxContextNumbersMax)
		return;
	if (--n.held[entry].holds == 0)
		n.held[entry] = {0, 0};
}

#endif // RGFX_CONTEXT_NUMBERS_HPP_
