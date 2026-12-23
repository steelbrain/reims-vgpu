// The native test of RgfxDeferredAnswers.hpp: a deferred pipeline create's answer is kept in the
// slot reserved for it, whatever order answers come in, until its context takes it; a context
// holds at most its share of the slots, the table at most its size; a cancelled or dropped slot is
// free again, and an answer no slot waits for is not kept. A slot posted for a kept answer's key
// hands the key back where the device did not make the pipeline. A pipeline's await is answered with
// a COMPLETE, and a thread that waits for any answer of a context's learns of each kind.
#include "RgfxDeferredAnswers.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>

namespace {
constexpr uint32_t kReplyMax = 128;
typedef RgfxDeferredAnswers<8, 4, kReplyMax> Answers;

// Stamps slot `slot`'s seqno, as the post does.
void stamp(Answers &a, int slot, uint64_t seqno)
{
	__atomic_store_n(a.seqnoOf(slot), seqno, __ATOMIC_RELEASE);
}

// The reflection answering the create at `seqno` with resource id `id`, given to `a`, of status
// `status`: where the slot names a key the answer hands back, *refused and `key`.
bool answer(Answers &a, uint64_t seqno, uint64_t id, uint32_t type = RGFX_EVT_PIPELINE_REFLECTION,
            uint32_t status = RGFX_PIPELINE_OK, bool *refused = nullptr, uint8_t *key = nullptr)
{
	RgfxPipelineReflection r = {};
	r.header.type = type;
	r.header.size = sizeof(r);
	r.header.seqno = seqno;
	r.gpu_resource_id = id;
	r.status = status;
	const auto *bytes = reinterpret_cast<const uint8_t *>(&r);
	return a.answer(r.header, bytes + sizeof(RgfxMsgHeader),
	                static_cast<uint32_t>(sizeof(r) - sizeof(RgfxMsgHeader)), refused, key);
}

// The answers `out` holds, `length` bytes of whole reflections: their seqnos and ids.
void read(const uint8_t *out, uint32_t length, uint64_t *seqnos, uint64_t *ids, uint32_t *n)
{
	*n = 0;
	for (uint32_t at = 0; at < length;) {
		RgfxPipelineReflection r;
		std::memcpy(&r, out + at, sizeof(r));
		check(r.header.size == sizeof(r), "each answer is whole, its size its own");
		seqnos[*n] = r.header.seqno;
		ids[*n] = r.gpu_resource_id;
		(*n)++;
		at += r.header.size;
	}
}
} // namespace

int main()
{
	static Answers a;
	// A context's slots: its share, then none. Context 0 is no context.
	int s[4];
	for (int i = 0; i < 4; i++) {
		s[i] = a.reserve(7);
		check(s[i] >= 0, "a context takes its share");
	}
	check(a.reserve(7) < 0, "and no more");
	check(a.reserve(0) < 0, "context 0 takes none");
	check(a.held(7) == 4, "the context holds four");

	// Answers in any order find their slots by seqno; a slot not yet stamped finds none.
	stamp(a, s[0], 10);
	stamp(a, s[1], 11);
	stamp(a, s[2], 12);
	check(a.state(7, 11) == Answers::kWaiting, "posted, not answered");
	check(answer(a, 12, 0x112), "the third's answer is kept");
	check(answer(a, 10, 0x110), "the first's");
	check(!answer(a, 13, 0x113), "no slot waits for seqno 13");
	check(!answer(a, 0, 0x100), "nor for seqno 0, an unstamped slot's");
	check(!answer(a, 11, 0x111, RGFX_EVT_COMPLETE), "an answer of another type is no slot's");
	check(!answer(a, 10, 0x999), "a second answer to one create is not kept");
	check(a.state(7, 10) == Answers::kAnswered && a.state(7, 11) == Answers::kWaiting,
	      "the first answered, the second waiting");
	check(a.state(8, 10) == Answers::kAbsent, "another context's create is none of these");

	// A take copies the answers, in seqno order, and frees their slots.
	uint8_t out[512];
	uint32_t count = 0;
	uint32_t length = a.take(7, out, sizeof(out), &count);
	uint64_t seqnos[8], ids[8];
	uint32_t n = 0;
	read(out, length, seqnos, ids, &n);
	check(count == 2 && n == 2, "two answers taken");
	check(seqnos[0] == 10 && ids[0] == 0x110 && seqnos[1] == 12 && ids[1] == 0x112,
	      "in seqno order, each its own");
	check(a.state(7, 10) == Answers::kAbsent && a.held(7) == 2, "their slots are free");
	check(a.take(7, out, sizeof(out), &count) == 0 && count == 0, "nothing more to take");

	// A take of what does not fit leaves it for the next.
	check(answer(a, 11, 0x111), "the second's answer");
	length = a.take(7, out, sizeof(RgfxPipelineReflection) - 8, &count);
	check(length == 0 && count == 0 && a.state(7, 11) == Answers::kAnswered, "kept for later");
	length = a.take(7, out, sizeof(out), &count);
	check(count == 1 && length == sizeof(RgfxPipelineReflection), "taken then");

	// A freed low slot can be reused ahead of older replies. A short take must still
	// return the oldest whole answers, leaving the rest for the next call.
	{
		Answers b;
		int low = b.reserve(7);
		int mid = b.reserve(7);
		int high = b.reserve(7);
		check(low >= 0 && mid >= 0 && high >= 0, "three slots reserved");
		stamp(b, low, 20);
		stamp(b, mid, 21);
		stamp(b, high, 22);
		check(answer(b, 20, 120) && answer(b, 22, 122), "two replies with a gap");
		check(b.take(7, out, sizeof(RgfxPipelineReflection), &count) ==
		          sizeof(RgfxPipelineReflection) && count == 1, "first slot freed");
		int reused = b.reserve(7);
		check(reused == low, "low slot reused");
		stamp(b, reused, 23);
		check(answer(b, 23, 123) && answer(b, 21, 121), "new reply then older reply");
		length = b.take(7, out, 3 * sizeof(RgfxPipelineReflection) - 1, &count);
		read(out, length, seqnos, ids, &n);
		check(count == 2 && n == 2 && seqnos[0] == 21 && seqnos[1] == 22 &&
		      ids[0] == 121 && ids[1] == 122, "oldest two despite slot reuse");
		length = b.take(7, out, sizeof(out), &count);
		read(out, length, seqnos, ids, &n);
		check(count == 1 && n == 1 && seqnos[0] == 23 && ids[0] == 123, "newest kept whole");
	}

	// The later answer fits on its own. The take cannot skip the older, longer one.
	{
		Answers b;
		int later = b.reserve(7);
		int earlier = b.reserve(7);
		check(later >= 0 && earlier >= 0, "two slots for mixed lengths");
		stamp(b, later, 25);
		stamp(b, earlier, 24);
		RgfxMsgHeader h = {};
		h.type = RGFX_EVT_PIPELINE_REFLECTION;
		h.seqno = 25;
		check(b.answer(h, nullptr, 0) && answer(b, 24, 124), "short and long answers");
		check(b.take(7, out, sizeof(h), &count) == 0 && count == 0 && b.held(7) == 2,
		      "a short answer never passes an earlier one");
		length = b.take(7, out, sizeof(RgfxPipelineReflection), &count);
		read(out, length, seqnos, ids, &n);
		check(count == 1 && n == 1 && seqnos[0] == 24, "the longer first");
		length = b.take(7, out, sizeof(h), &count);
		std::memcpy(&h, out, sizeof(h));
		check(length == sizeof(h) && count == 1 && h.seqno == 25, "the shorter next");
	}

	// A cancelled slot (its create not posted) is free; a dropped context's are all free, its
	// answers with them; other contexts keep theirs.
	a.cancel(s[3]);
	check(a.held(7) == 0, "every slot of the context free");
	int other = a.reserve(9);
	stamp(a, other, 40);
	int mine = a.reserve(7);
	stamp(a, mine, 41);
	check(answer(a, 41, 0x141), "answered");
	a.drop(7);
	check(a.state(7, 41) == Answers::kAbsent && a.held(7) == 0, "dropped with its answer");
	check(!answer(a, 41, 0x141), "a dropped create's answer is not kept");
	check(a.state(9, 40) == Answers::kWaiting, "another context's stays");

	// A create posted after its context's close: its own slot goes, whichever context holds the
	// number now, and no other.
	int late = a.reserve(7);
	stamp(a, late, 42);
	int next = a.reserve(7);
	stamp(a, next, 43);
	a.forget(42);
	check(a.state(7, 42) == Answers::kAbsent && a.state(7, 43) == Answers::kWaiting,
	      "the late create's slot alone is free");
	a.forget(0);
	check(a.held(7) == 1 && a.state(9, 40) == Answers::kWaiting, "seqno 0 frees none");
	a.drop(7);

	// A close between a create's reserve and its stamp: the slot stays the create's, so what it
	// stamps, or cancels, is no other context's.
	for (const bool posted : {true, false}) {
		const int between = a.reserve(7);
		a.drop(7);
		const int next = a.reserve(8);
		check(between >= 0 && next >= 0 && next != between, "another context gets another slot");
		stamp(a, next, 51);
		if (posted) {
			stamp(a, between, 50);
			a.forget(50);
		} else {
			a.cancel(between);
		}
		check(a.held(7) == 0 && a.state(8, 51) == Answers::kWaiting && answer(a, 51, 0x151),
		      "its own thread frees it, and the other's answer finds its slot");
		a.drop(8);
	}

	// The table's size bounds every context together.
	int held = 1; // context 9's
	for (uint32_t c = 20; c < 24; c++)
		for (int i = 0; i < 4; i++)
			held += a.reserve(c) >= 0 ? 1 : 0;
	check(held == 8, "the table holds its 8 slots and no more");

	// An answer longer than a slot keeps its first ReplyMax bytes, its size saying so.
	static RgfxDeferredAnswers<1, 1, 24> small;
	int one = small.reserve(3);
	__atomic_store_n(small.seqnoOf(one), uint64_t{5}, __ATOMIC_RELEASE);
	RgfxPipelineReflection r = {};
	r.header.type = RGFX_EVT_PIPELINE_REFLECTION;
	r.header.seqno = 5;
	r.obj_id = 0x77;
	check(small.answer(r.header, reinterpret_cast<const uint8_t *>(&r) + sizeof(RgfxMsgHeader),
	                   static_cast<uint32_t>(sizeof(r) - sizeof(RgfxMsgHeader))),
	      "a long answer is kept");
	length = small.take(3, out, sizeof(out), &count);
	RgfxMsgHeader h;
	std::memcpy(&h, out, sizeof(h));
	uint64_t obj = 0;
	std::memcpy(&obj, out + sizeof(h), sizeof(obj));
	check(length == 24 && h.size == 24 && obj == 0x77, "cut to the slot, its size the cut");

	// A slot posted for a kept answer's key: a refusal hands the key back, a made pipeline does
	// not, and a slot of no key hands none back.
	static Answers k;
	uint8_t kept[Answers::kKeyBytes], back[Answers::kKeyBytes];
	std::memset(kept, 0x5a, sizeof(kept));
	bool refused = true;
	int keyed = k.reserve(4, kept);
	stamp(k, keyed, 40);
	check(answer(k, 40, 0, RGFX_EVT_PIPELINE_REFLECTION, RGFX_PIPELINE_OK, &refused, back) &&
	          !refused,
	      "a made pipeline's answer hands no key back");
	keyed = k.reserve(4, kept);
	stamp(k, keyed, 41);
	std::memset(back, 0, sizeof(back));
	check(answer(k, 41, 0, RGFX_EVT_PIPELINE_REFLECTION, RGFX_PIPELINE_REFUSED, &refused, back) &&
	          refused && std::memcmp(back, kept, sizeof(kept)) == 0,
	      "a refusal hands the slot's key back");
	check(k.state(4, 41) == Answers::kAnswered, "the refusal is kept for its process as any");
	const int plain = k.reserve(4);
	stamp(k, plain, 42);
	check(answer(k, 42, 0, RGFX_EVT_PIPELINE_REFLECTION, RGFX_PIPELINE_REFUSED, &refused, back) &&
	          !refused,
	      "a slot of no key hands none back");
	keyed = k.reserve(4, kept);
	stamp(k, keyed, 43);
	RgfxPipelineReflection shortOne = {};
	shortOne.header.type = RGFX_EVT_PIPELINE_REFLECTION;
	shortOne.header.seqno = 43;
	check(k.answer(shortOne.header,
	               reinterpret_cast<const uint8_t *>(&shortOne) + sizeof(RgfxMsgHeader), 8,
	               &refused, back) &&
	          refused,
	      "an answer too short to say it made the pipeline hands the key back");

	// An await's slot takes a COMPLETE alone, a create's a reflection alone, and the two are taken
	// together, each whole.
	{
		Answers b;
		const auto complete = [&b](uint64_t seqno) {
			RgfxComplete c = {};
			c.header = {RGFX_EVT_COMPLETE, sizeof(c), seqno};
			c.status = RGFX_STATUS_OK;
			const auto *bytes = reinterpret_cast<const uint8_t *>(&c);
			return b.answer(c.header, bytes + sizeof(RgfxMsgHeader),
			                static_cast<uint32_t>(sizeof(c) - sizeof(RgfxMsgHeader)));
		};
		check(b.any(7) == Answers::kAbsent, "nothing posted, nothing to wait for");
		const int create = b.reserve(7);
		const int await = b.reserve(7, nullptr, RGFX_EVT_COMPLETE);
		check(create >= 0 && await >= 0, "two slots");
		check(b.any(7) == Answers::kAbsent, "neither is posted yet");
		stamp(b, create, 40);
		stamp(b, await, 41);
		check(b.any(7) == Answers::kWaiting && b.any(8) == Answers::kAbsent &&
		          b.any(0) == Answers::kAbsent,
		      "both wait, and no other context's");
		check(!complete(40) && !answer(b, 41, 0x141), "neither takes the other's event");
		check(complete(41) && b.any(7) == Answers::kAnswered, "the await is answered first");
		length = b.take(7, out, sizeof(out), &count);
		RgfxComplete got = {};
		check(count == 1 && length == sizeof(got), "its COMPLETE is taken whole");
		std::memcpy(&got, out, sizeof(got));
		check(got.header.type == RGFX_EVT_COMPLETE && got.header.size == sizeof(got) &&
		          got.header.seqno == 41 && got.status == RGFX_STATUS_OK,
		      "with its seqno and status");
		check(b.any(7) == Answers::kWaiting, "the create still waits");
		// The context's close: a thread that waits for any has none left.
		b.drop(7);
		check(b.any(7) == Answers::kAbsent && !answer(b, 40, 0x140), "its close drops it");
	}

	std::printf("deferred_answers_test: %d checks passed\n", checks);
	return 0;
}
