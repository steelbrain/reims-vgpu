/*
 * The two ends of a ring of the reims-wlan device (reims_wlan_wire.h), as the guest works them:
 * RwlnProducer fills slots, RwlnConsumer takes them. The device writes its own index and may
 * write anything there, so each end checks it before it goes by it, and says `broken` for one no
 * ring can hold; the kext then stops the device.
 *
 * Neither end locks: the kext calls both under its work queue's gate. Nothing here needs the
 * kernel, so the native tests run it (tests/ring_test.cpp).
 */

#pragma once

#include <stdint.h>

#include "reims_wlan_wire.h"

// The other side's store, seen before what it covers is read; and ours, after what it covers.
inline uint32_t rwlnLoad(const uint32_t *index)
{
	return __atomic_load_n(index, __ATOMIC_ACQUIRE);
}
inline void rwlnStore(uint32_t *index, uint32_t value)
{
	__atomic_store_n(index, value, __ATOMIC_RELEASE);
}
// Between a store of ours and a load of the other side's, which neither of the two above orders:
// without it, each side could miss what the other wrote and both would wait.
inline void rwlnBarrier() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

struct RwlnProducer {
	RwlRingState *state = nullptr;
	RwlSlot *slots = nullptr;
	uint32_t count = 0;
	uint32_t next = 0; // the slot to fill next
	uint32_t told = 0; // the producer index the consumer was last told
	bool broken = false;

	void begin(RwlRingState *ringState, RwlSlot *ringSlots, uint32_t slotCount)
	{
		*this = {};
		state = ringState;
		slots = ringSlots;
		count = slotCount;
	}

	// How many slots are free.
	uint32_t room()
	{
		const uint32_t used = next - rwlnLoad(&state->consumer);
		if (used > count) {
			broken = true;
			return 0;
		}
		return count - used;
	}

	// Not 0: `count`, as begin() is given a ring's.
	// The slot to fill, where room() says there is one; filled() then passes it on, not yet seen
	// by the device.
	uint32_t slot() const { return next % count; }
	void filled(uint32_t length)
	{
		slots[slot()].length = length;
		slots[slot()].flags = 0;
		next++;
	}

	// Shows the device the slots filled so far. True: it asked to be woken for them.
	bool publish()
	{
		if (next == told)
			return false;
		rwlnStore(&state->producer, next);
		rwlnBarrier();
		const bool wake = rwl_passed(rwlnLoad(&state->wake_at), next, told) != 0;
		told = next;
		return wake;
	}

	// Asks for a wake-up once the device is done with the slot filled as the `index`th, whose
	// secret the guest then clears. True: it is already.
	bool waitUntilPast(uint32_t index)
	{
		rwlnStore(&state->space_at, index);
		rwlnBarrier();
		return isPast(index);
	}
	bool isPast(uint32_t index) const
	{
		return rwlnLoad(&state->consumer) - index - 1 < next - index;
	}

	// Asks for a wake-up once a slot more is free. True: one is free already.
	bool waitForRoom()
	{
		const uint32_t consumer = rwlnLoad(&state->consumer);
		rwlnStore(&state->space_at, consumer);
		rwlnBarrier();
		return room() != 0 || broken;
	}
};

struct RwlnConsumer {
	RwlRingState *state = nullptr;
	const RwlSlot *slots = nullptr;
	uint32_t count = 0;
	uint32_t slotSize = 0;
	uint32_t next = 0; // the slot to take next
	uint32_t told = 0; // the consumer index the producer was last told
	bool broken = false;

	void begin(RwlRingState *ringState, const RwlSlot *ringSlots, uint32_t slotCount,
	           uint32_t bufferSize)
	{
		*this = {};
		state = ringState;
		slots = ringSlots;
		count = slotCount;
		slotSize = bufferSize;
	}

	// How many slots are filled and not taken.
	uint32_t ready()
	{
		const uint32_t filled = rwlnLoad(&state->producer) - next;
		if (filled > count) {
			broken = true;
			return 0;
		}
		return filled;
	}

	// Not 0: `count`, as begin() is given a ring's.
	// The next filled slot and its length, read once and no longer than the buffer.
	uint32_t slot() const { return next % count; }
	uint32_t length() const
	{
		const uint32_t stated = __atomic_load_n(&slots[slot()].length, __ATOMIC_RELAXED);
		return stated < slotSize ? stated : slotSize;
	}
	void taken() { next++; }

	// Gives the slots taken so far back. True: the device waits for them.
	bool giveBack()
	{
		if (next == told)
			return false;
		rwlnStore(&state->consumer, next);
		rwlnBarrier();
		const bool wake = rwl_passed(rwlnLoad(&state->space_at), next, told) != 0;
		told = next;
		return wake;
	}

	// Asks for a wake-up at the next slot filled. True: one is filled already.
	bool waitForMore()
	{
		rwlnStore(&state->wake_at, next);
		rwlnBarrier();
		return ready() != 0 || broken;
	}
};
