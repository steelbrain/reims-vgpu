// The two ends of a ring (RwlnRing.hpp) against each other: what one fills the other takes, in
// order and across the index's wrap; a side that waits is woken once, by the move it waits for,
// and one that finds something there is told so in place of waiting; an index no ring can hold is
// refused.
#include <vector>

#include "RwlnRing.hpp"
#include "check.hpp"

namespace {

constexpr uint32_t kSlots = 16;

struct Pair {
	RwlRingState state = {};
	RwlSlot slots[kSlots] = {};
	RwlnProducer producer;
	RwlnConsumer consumer;

	explicit Pair(uint32_t from = 0)
	{
		producer.begin(&state, slots, kSlots);
		consumer.begin(&state, slots, kSlots, 64);
		state.producer = state.consumer = from;
		state.space_at = state.wake_at = from - 1;
		producer.next = producer.told = consumer.next = consumer.told = from;
	}
};

void passes(uint32_t from)
{
	Pair p(from);
	uint32_t sent = 0, got = 0;
	for (int round = 0; round < 40; round++) {
		while (p.producer.room() != 0)
			p.producer.filled(sent++ % 60);
		check(p.producer.next - p.state.consumer == kSlots, "a full ring holds every slot");
		p.producer.publish();
		for (int n = 0; n < 11 && p.consumer.ready() != 0; n++) {
			check(p.consumer.length() == got++ % 60, "a slot is taken in its turn");
			p.consumer.taken();
		}
		p.consumer.giveBack();
	}
	check(got == 40 * 11 && !p.producer.broken && !p.consumer.broken, "every slot went over");
}

} // namespace

int main()
{
	passes(0);
	passes(0xfffffff0);

	{
		Pair p;
		check(!p.producer.publish(), "nothing filled wakes no one");
		p.producer.filled(1);
		check(!p.producer.publish(), "a consumer that does not wait is not woken");
		check(p.consumer.waitForMore(), "one that would wait is told what is there");
		p.consumer.taken();
		p.consumer.giveBack();
		check(!p.consumer.waitForMore(), "an empty ring is waited on");
		p.producer.filled(1);
		check(p.producer.publish(), "the next slot wakes it");
		p.producer.filled(1);
		check(!p.producer.publish(), "the one after does not");
	}
	{
		Pair p;
		while (p.producer.room() != 0)
			p.producer.filled(1);
		p.producer.publish();
		check(!p.producer.waitForRoom(), "a full ring is waited on");
		check(p.consumer.ready() == kSlots, "all of it is there to take");
		p.consumer.taken();
		check(p.consumer.giveBack(), "the first slot given back wakes the producer");
		p.consumer.taken();
		check(!p.consumer.giveBack(), "the next does not");
		check(p.producer.waitForRoom(), "room that is there is not waited for");
	}
	{
		Pair p;
		p.producer.filled(1);
		const uint32_t secret = p.producer.next;
		p.producer.filled(2);
		p.producer.filled(3);
		p.producer.publish();
		check(!p.producer.waitUntilPast(secret), "a slot not taken yet is waited for");
		p.consumer.taken();
		check(!p.consumer.giveBack() && !p.producer.isPast(secret), "the slot before it wakes no one");
		p.consumer.taken();
		check(p.consumer.giveBack() && p.producer.isPast(secret), "its own does");
	}
	{
		Pair p;
		p.state.consumer = 1; // more taken than was filled
		check(p.producer.room() == 0 && p.producer.broken, "a consumer index past the producer's");
		check(p.producer.waitForRoom(), "a broken ring is not waited on");
		p.state.producer = kSlots + 1;
		check(p.consumer.ready() == 0 && p.consumer.broken, "more filled than there are slots");
		check(p.consumer.waitForMore(), "nor its other end");
	}
	{
		Pair p;
		p.producer.filled(0xffffffff);
		p.producer.publish();
		check(p.consumer.length() == 64, "a length is no longer than the slot's buffer");
	}
	std::printf("ring_test: OK (%d checks)\n", checks);
	return 0;
}
