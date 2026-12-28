// RgfxCursorSlot: the region's one cursor slot (design.md, "One cursor slot"), whose image no
// caller waits for (ReimsGraphics::sendCursorImage). Header-only and free of the kernel's headers,
// so its native test (tests/cursor_slot_test.cpp) builds it as the kext does.
//
// A SET_CURSOR names an image in the slot, and the host has copied it out once it answers. The slot
// is every display's, so it's taken from the image's copy to that answer. The one who sets an image
// holds the display class's gate, which every swap needs and macOS's input may (RgfxPointerDevice.hpp),
// so it doesn't wait for the answer: an image that finds the slot taken, or ring 0 full, is kept, the
// newest of each display, and the work loop sends it once the answer frees the slot or the ring has
// room. A display's images reach the host in the order set, but for those a newer one replaced.
//
// An answer that never comes would keep the slot for good. After `patience` a new image takes the
// slot all the same, as the wait before ended at a deadline: at worst the host reads a mix of the two.
//
// The caller holds one lock around every call, across the copy and the post, but for `answers`,
// which the work loop asks of each COMPLETE.
//
// Our own code.
#ifndef RGFX_CURSOR_SLOT_HPP_
#define RGFX_CURSOR_SLOT_HPP_

#include <stdint.h>

template <class Message, uint32_t Displays>
struct RgfxCursorSlot {
	// The SET_CURSOR whose image is in the slot, by its seqno: 0 where the slot is free. The post
	// writes it before the host can answer.
	uint64_t taken;
	// Its display, and when it was posted.
	uint32_t display;
	uint64_t since;
	// Each display's image that waits for the slot, its pixels in the display's own buffer.
	Message kept[Displays];
	bool waits[Displays];
	// The display after the one served last: they take turns.
	uint32_t next;

	void reset() { *this = {}; }

	// Whether the COMPLETE of `seqno` is the slot's. Without the lock.
	bool answers(uint64_t seqno) const
	{
		return seqno != 0 && __atomic_load_n(&taken, __ATOMIC_ACQUIRE) == seqno;
	}
	bool busy(uint64_t now, uint64_t patience) const
	{
		return __atomic_load_n(&taken, __ATOMIC_RELAXED) != 0 && now - since < patience;
	}
	bool waiting() const
	{
		for (bool w : waits)
			if (w)
				return true;
		return false;
	}
	// Display `d`'s new image, its pixels in its buffer, in the place of one that waited.
	void keep(uint32_t d, const Message &message)
	{
		kept[d] = message;
		waits[d] = true;
	}
	// Display `d` stops: nothing of it is sent any more.
	void drop(uint32_t d) { waits[d] = false; }
};

// What a try to send did.
enum class RgfxCursorSent : uint32_t {
	// No image waits, or the slot is taken: its answer has the next one sent.
	Nothing,
	Posted,
	// The ring has no room: the image waits on.
	NoRoom,
};

// Sends the next image that waits, if the slot is free: `copy(display)` puts its pixels into the
// slot, and `post(message, &taken)` puts the message on the ring, writing its seqno into `taken`
// before the host sees it: false where the ring has no room, `taken` as it was or not.
template <class Message, uint32_t Displays, class Copy, class Post>
inline RgfxCursorSent rgfxCursorSend(RgfxCursorSlot<Message, Displays> &s, uint64_t now,
                                     uint64_t patience, Copy copy, Post post)
{
	if (s.busy(now, patience))
		return RgfxCursorSent::Nothing;
	for (uint32_t i = 0; i < Displays; i++) {
		const uint32_t d = (s.next + i) % Displays;
		if (!s.waits[d])
			continue;
		copy(d);
		s.display = d;
		s.since = now;
		if (!post(s.kept[d], &s.taken)) {
			__atomic_store_n(&s.taken, uint64_t(0), __ATOMIC_RELEASE);
			return RgfxCursorSent::NoRoom;
		}
		s.waits[d] = false;
		s.next = (d + 1) % Displays;
		return RgfxCursorSent::Posted;
	}
	return RgfxCursorSent::Nothing;
}

// The slot's answer came (`answers`): the slot is free. The display it was of.
template <class Message, uint32_t Displays>
inline uint32_t rgfxCursorAnswered(RgfxCursorSlot<Message, Displays> &s)
{
	__atomic_store_n(&s.taken, uint64_t(0), __ATOMIC_RELEASE);
	return s.display;
}

#endif // RGFX_CURSOR_SLOT_HPP_
