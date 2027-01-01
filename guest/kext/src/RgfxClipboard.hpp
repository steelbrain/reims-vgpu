// The clipboard's mailbox, under the framebuffer's stateLock. No clipboard bytes in
// the mailbox. A SET stays in the host's staging area until its ACK or cancellation.
#pragma once

#include "RgfxClipboardABI.h"

static_assert(RGFX_VT_RING_OFFSET + RGFX_RING_HEADER_SIZE + RGFX_VT_RING_DATA_SIZE <=
              RGFX_CLIPBOARD_SEQUENCE_OFFSET);
static_assert(RGFX_CLIPBOARD_SEQUENCE_OFFSET % sizeof(uint64_t) == 0);
static_assert(RGFX_CLIPBOARD_SEQUENCE_OFFSET + sizeof(uint64_t) <= RGFX_CLIPBOARD_SET_OFFSET);
static_assert(RGFX_CLIPBOARD_SET_OFFSET + RGFX_CLIPBOARD_CHUNK <= RGFX_CLIPBOARD_PUSH_OFFSET);
static_assert(RGFX_CLIPBOARD_PUSH_OFFSET + RGFX_CLIPBOARD_CHUNK <= RGFX_ALLOCATIONS_OFFSET);

// The host first invalidates the sequence, then writes the bytes, and publishes
// the next sequence last. Keep both sequence loads on their side of the copy.
template <typename Copy>
inline bool rgfxClipboardCopy(const volatile uint64_t *sequence, uint64_t expected, Copy copy)
{
	if (!expected || __atomic_load_n(sequence, __ATOMIC_ACQUIRE) != expected)
		return false;
	copy();
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	return __atomic_load_n(sequence, __ATOMIC_ACQUIRE) == expected;
}

inline bool rgfxClipboardRecord(const RgfxClipboard &c)
{
	return !c.header.type && !c.header.size && !c.header.seqno &&
	       c.version == RGFX_CLIPBOARD_VERSION;
}

inline bool rgfxClipboardChunk(const RgfxClipboard &c)
{
	return c.transfer != 0 && c.total >= 4 && c.total <= RGFX_CLIPBOARD_ITEM_MAX &&
	       c.offset < c.total && c.length != 0 && c.length <= RGFX_CLIPBOARD_CHUNK &&
	       c.length <= c.total - c.offset;
}

inline bool rgfxClipboardSend(const RgfxClipboard &c, uint64_t bytes)
{
	if (!rgfxClipboardRecord(c) || c.active || c.sequence || bytes != sizeof(c) + c.length)
		return false;
	if (c.operation == RGFX_CLIPBOARD_ACK)
		return c.transfer && c.offset && c.offset <= RGFX_CLIPBOARD_ITEM_MAX && !c.total &&
		       !c.length;
	return c.operation == RGFX_CLIPBOARD_PUSH && rgfxClipboardChunk(c);
}

class RgfxClipboardMailbox {
public:
	void clear() { *this = {}; }

	bool receive(const RgfxClipboard &event)
	{
		if (!rgfxClipboardRecord(event) || event.session < state.session ||
		    (event.session == state.session && event.set_epoch < state.set_epoch))
			return false;
		if (event.operation == RGFX_CLIPBOARD_ACTIVE && event.active <= 1 && !event.sequence &&
		    !event.transfer && !event.total && !event.length && !event.offset) {
			// Focus loss permits a final check in the same session. A new session
			// (including disabling sharing) cancels that permission.
			finalPush = state.active && !event.active && state.session == event.session;
			state = event;
			statePending = true;
			chunk = {};
			delivery = Delivery::None;
		} else if (event.operation == RGFX_CLIPBOARD_SET && state.active && !event.active &&
		           event.sequence && event.set_epoch >= chunk.set_epoch &&
		           state.session == event.session && rgfxClipboardChunk(event)) {
			chunk = event;
			delivery = Delivery::Pending;
		} else {
			return false;
		}
		return true;
	}

	bool take(RgfxClipboard &event)
	{
		if (statePending) {
			event = state;
			statePending = false;
		} else if (delivery == Delivery::Pending) {
			event = chunk;
			delivery = Delivery::Delivered;
		} else {
			return false;
		}
		return true;
	}

	bool readable(const RgfxClipboard &c) const
	{
		return delivery == Delivery::Delivered && c.sequence == chunk.sequence &&
		       c.operation == RGFX_CLIPBOARD_SET && rgfxClipboardRecord(c) && !c.active &&
		       c.session == chunk.session && c.set_epoch == chunk.set_epoch &&
		       c.transfer == chunk.transfer && c.offset == chunk.offset &&
		       c.length == chunk.length && c.total == chunk.total;
	}

	bool accepts(const RgfxClipboard &c) const
	{
		if (c.operation == RGFX_CLIPBOARD_ACK)
			return delivery == Delivery::Delivered && c.session == chunk.session &&
			       c.set_epoch == chunk.set_epoch && c.transfer == chunk.transfer &&
			       c.offset == chunk.offset + chunk.length;
		return c.operation == RGFX_CLIPBOARD_PUSH && (state.active || finalPush) &&
		       c.session == state.session && c.set_epoch == state.set_epoch && !chunk.sequence;
	}

	// The next SET or ACTIVE may already have arrived before the command's COMPLETE.
	void sent(const RgfxClipboard &c)
	{
		if (c.operation != RGFX_CLIPBOARD_ACK || !accepts(c))
			return;
		delivery = Delivery::None;
		if (c.offset == chunk.total) {
			state.set_epoch = c.set_epoch;
			chunk = {};
		}
	}

private:
	enum class Delivery { None, Pending, Delivered };
	RgfxClipboard state = {};
	RgfxClipboard chunk = {};
	bool statePending = false;
	Delivery delivery = Delivery::None;
	bool finalPush = false;
};
