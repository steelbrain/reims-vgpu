// RgfxDeferredAnswers: the device's answers to the pipeline creates and the pipelines' awaits a
// process posts without waiting (kRgfxAccelMethodSubmit with kRgfxSubmitDeferred), kept until the
// process takes them (kRgfxAccelMethodTakeAnswers).
//
// The bundle posts a create that way only where the device accepted an equal one of its process
// before: the create returns at once, its state taking that one's reflection, and only what the
// device assigns this create alone (its gpuResourceID) waits, at its first read, for the create's
// own answer. A slot is reserved before the create is posted and its seqno stamped before the
// device can see the message (ReimsGraphics::tryPost's `waiterSeqno`), so an answer always finds
// its slot. The table holds at most N slots, PerContext of them for one context: where none is free,
// the kext posts the create as it posts any other, and waits for its answer. A context's slots are
// dropped at its close, and the answers in them with them.
//
// A create posted so because the kext keeps an equal create's answer by its pipeline key
// (kRgfxSubmitShared, RgfxSharedPipelines.hpp) holds that key in its slot: where the device does
// not make its pipeline, answer hands the key back, for the kext to forget its kept answer.
//
// A PIPELINE_AWAIT is posted so too, and answered with a COMPLETE once the device has compiled its
// pipeline, which may take a minute. Its slot is all it holds, no waiter and no thread, however
// long that is: a thread of the process sleeps until the device has answered any of the context's
// (any), one for all of them. Where no slot is free it is not posted, and the process asks again
// once it has taken an answer.
//
// The caller holds the framebuffer's state lock around every call; a slot's seqno is read and
// written atomically, as the post stamps it outside the lock. Header-only and free of the
// kernel's headers, so its native test (tests/deferred_answers_test.cpp) builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_DEFERRED_ANSWERS_HPP_
#define RGFX_DEFERRED_ANSWERS_HPP_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "reims_graphics_wire.h"

template <uint32_t N, uint32_t PerContext, uint32_t ReplyMax>
class RgfxDeferredAnswers {
public:
	// Where a create's answer stands.
	enum State {
		// No slot of the context's waits for or holds it: never deferred, taken, or dropped.
		kAbsent,
		// Posted, not yet answered.
		kWaiting,
		// Answered, not yet taken.
		kAnswered,
	};

	// A free slot for a create of context `context` (never 0), posted for the kept answer of
	// pipeline key `key` (kKeyBytes) where `key` is not null, or -1 where every slot is held or
	// the context holds PerContext of them. Its answer is an event of `type`: a create's
	// PIPELINE_REFLECTION, or an await's COMPLETE.
	int reserve(uint32_t context, const uint8_t *key = nullptr,
	            uint32_t type = RGFX_EVT_PIPELINE_REFLECTION)
	{
		if (context == 0 || held(context) >= PerContext)
			return -1;
		for (uint32_t i = 0; i < N; i++) {
			Slot &s = m_slots[i];
			if (s.context != 0)
				continue;
			s.context = context;
			s.type = type;
			__atomic_store_n(&s.seqno, uint64_t{0}, __ATOMIC_RELEASE);
			s.answered = false;
			s.length = 0;
			s.keyed = key != nullptr;
			if (key != nullptr)
				memcpy(s.key, key, kKeyBytes);
			return static_cast<int>(i);
		}
		return -1;
	}

	// Where the post of slot `slot`'s create stamps its seqno before the device sees it.
	uint64_t *seqnoOf(int slot) { return &m_slots[slot].seqno; }

	// Frees slot `slot`, whose create was not posted.
	void cancel(int slot) { m_slots[slot].context = 0; }

	// Takes the answer to the create or await at `seqno`: its `header` (type, size and seqno) and the
	// `size` payload bytes at `payload` (the ring's; read once each), kept whole up to ReplyMax
	// bytes. True where a slot waits for it. Where the slot holds a pipeline key and the answer
	// is not a made pipeline's (its status not RGFX_PIPELINE_OK, or too short to say), the key
	// into `refusedKey` (kKeyBytes) and *refused true, where they are not null.
	bool answer(const RgfxMsgHeader &header, const volatile uint8_t *payload, uint32_t size,
	            bool *refused = nullptr, uint8_t *refusedKey = nullptr)
	{
		if (refused != nullptr)
			*refused = false;
		if (header.seqno == 0)
			return false;
		for (uint32_t i = 0; i < N; i++) {
			Slot &s = m_slots[i];
			if (s.context == 0 || s.answered || s.type != header.type ||
			    __atomic_load_n(&s.seqno, __ATOMIC_ACQUIRE) != header.seqno)
				continue;
			const uint32_t head = static_cast<uint32_t>(sizeof(RgfxMsgHeader));
			uint32_t n = head + size < ReplyMax ? head + size : ReplyMax;
			RgfxMsgHeader whole = header;
			whole.size = n;
			memcpy(s.reply, &whole, head);
			for (uint32_t b = head; b < n; b++)
				s.reply[b] = payload[b - head];
			s.length = n;
			s.answered = true;
			if (s.keyed && refused != nullptr && refusedKey != nullptr &&
			    !made(payload, size)) {
				*refused = true;
				memcpy(refusedKey, s.key, kKeyBytes);
			}
			return true;
		}
		return false;
	}

	// Where context `context`'s create at `seqno` stands.
	State state(uint32_t context, uint64_t seqno) const
	{
		for (uint32_t i = 0; i < N; i++) {
			const Slot &s = m_slots[i];
			if (s.context == context && context != 0 &&
			    __atomic_load_n(&s.seqno, __ATOMIC_ACQUIRE) == seqno)
				return s.answered ? kAnswered : kWaiting;
		}
		return kAbsent;
	}

	// Where context `context`'s posted ones stand together: kAnswered where any is answered and
	// not yet taken, else kWaiting where any waits, else kAbsent. One whose post has not stamped
	// its seqno counts as neither.
	State any(uint32_t context) const
	{
		State state = kAbsent;
		for (uint32_t i = 0; i < N && context != 0; i++) {
			const Slot &s = m_slots[i];
			if (s.context != context)
				continue;
			if (s.answered)
				return kAnswered;
			if (__atomic_load_n(&s.seqno, __ATOMIC_ACQUIRE) != 0)
				state = kWaiting;
		}
		return state;
	}

	// Copies context `context`'s answers, each whole, into the `capacity` bytes at `out`, in
	// their seqnos' order, while they fit, freeing each slot copied: the bytes written, and in
	// `*count` the answers. The rest stay for a later take.
	uint32_t take(uint32_t context, uint8_t *out, uint32_t capacity, uint32_t *count)
	{
		static_assert(ReplyMax >= sizeof(RgfxMsgHeader), "an answer holds its header");
		*count = 0;
		if (context == 0 || capacity < sizeof(RgfxMsgHeader))
			return 0;

		// reserve bounds the caller's share. Collect its answered slots in one walk.
		uint32_t ready[PerContext ? PerContext : 1];
		uint32_t n = 0, shortest = ReplyMax;
		for (uint32_t i = 0; i < N; i++) {
			const Slot &s = m_slots[i];
			if (s.context != context || !s.answered)
				continue;
			ready[n++] = i;
			if (s.length < shortest)
				shortest = s.length;
		}
		if (n == 0 || shortest > capacity)
			return 0;

		// A reused low slot may hold a later reply. Keep the earliest replies in
		// order, at most as many as would fit at the shortest reply's length.
		// Not 0: `shortest`, as each answer holds its header (answer).
		const uint32_t limit = capacity / shortest;
		auto seq = [&](uint32_t i) {
			return __atomic_load_n(&m_slots[i].seqno, __ATOMIC_ACQUIRE);
		};
		for (uint32_t i = 1; i < n; i++) {
			const uint32_t slot = ready[i];
			const uint64_t seqno = seq(slot);
			uint32_t j = i < limit ? i : limit;
			while (j != 0 && seqno < seq(ready[j - 1])) {
				ready[j] = ready[j - 1];
				j--;
			}
			ready[j] = slot;
		}
		if (n > limit)
			n = limit;

		uint32_t used = 0, taken = 0;
		for (; taken < n; taken++) {
			Slot &s = m_slots[ready[taken]];
			if (capacity - used < s.length)
				break;
			memcpy(out + used, s.reply, s.length);
			used += s.length;
			s.context = 0;
		}
		*count = taken;
		return used;
	}

	// Frees the slot of the create at `seqno`, answered or not, whichever context holds it: a
	// create posted after its context's close dropped the context's slots. Seqnos are the
	// device's, one a message, so no other create's slot goes with it.
	void forget(uint64_t seqno)
	{
		for (uint32_t i = 0; i < N; i++) {
			Slot &s = m_slots[i];
			if (s.context != 0 && seqno != 0 && __atomic_load_n(&s.seqno, __ATOMIC_ACQUIRE) == seqno)
				s.context = 0;
		}
	}

	// Frees every slot of context `context`, answered or not: its close. One whose post has not
	// stamped its seqno stays its thread's, which stamps it with no lock held: free, it could be
	// another context's by then. The thread frees it, by cancel or, once it finds its context
	// closed, by forget.
	void drop(uint32_t context)
	{
		for (uint32_t i = 0; i < N; i++) {
			Slot &s = m_slots[i];
			if (s.context == context && __atomic_load_n(&s.seqno, __ATOMIC_ACQUIRE) != 0)
				s.context = 0;
		}
	}

	// The slots context `context` holds.
	uint32_t held(uint32_t context) const
	{
		uint32_t n = 0;
		for (uint32_t i = 0; i < N; i++)
			n += m_slots[i].context == context ? 1 : 0;
		return n;
	}

	// A pipeline key's bytes.
	static constexpr uint32_t kKeyBytes = 32;

private:
	// Whether the `size` payload bytes at `payload` answer a made pipeline.
	static bool made(const volatile uint8_t *payload, uint32_t size)
	{
		const uint32_t at = static_cast<uint32_t>(offsetof(RgfxPipelineReflection, status) -
		                                          sizeof(RgfxMsgHeader));
		if (size < at + sizeof(uint32_t))
			return false;
		uint32_t status = 0;
		for (uint32_t b = 0; b < sizeof(status); b++)
			status |= static_cast<uint32_t>(payload[at + b]) << (8 * b);
		return status == RGFX_PIPELINE_OK;
	}

	struct Slot {
		// The context the slot is held for; 0 while it is free.
		uint32_t context;
		uint32_t length;
		// The event that answers it (reserve's).
		uint32_t type;
		// The create's seqno, 0 until its post stamps it.
		uint64_t seqno;
		bool answered;
		// Posted for the kept answer of `key` (reserve's).
		bool keyed;
		uint8_t key[kKeyBytes];
		uint8_t reply[ReplyMax];
	};
	Slot m_slots[N] = {};
};

#endif // RGFX_DEFERRED_ANSWERS_HPP_
