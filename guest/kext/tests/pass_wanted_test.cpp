// The native test of RgfxPassWanted.hpp: why an interrupt of the device's vector wants the
// framebuffer's work-loop pass. Each reason reads as its bit; the filter's look counts the
// interrupt in the room's passes before it reads the posts waiting; the pass's mark clears
// `retry`, and a retry after an interrupt's look since the mark asks for one more pass.
//
// The waiter's take (rgfxTakeKicks): every interleaving of the host's posts on the control
// completion ring (its publish, then its look at `armed`, as crates/reims-vgpu-graphics's ring.rs
// makes it with rearm_or_raise), a waiter's take of the ring outside a pass, the filter at each
// interrupt raised and the work loop's pass ends with every record taken and every record the
// waiter took that is not its own answer followed by a pass. Without the kick, a record the waiter
// took before the host's look at `armed` raises no interrupt and has no pass.
#include "RgfxPassWanted.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "pass_wanted_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

// The filter's look, the control ring's producer and the locks waiting given.
uint32_t look(RgfxRingRoom &room, const RgfxPassWords &w, uint64_t producer, uint32_t locks)
{
	return rgfxPassWants(room, w, [producer] { return producer; }, [locks] { return locks; });
}

// Each reason alone, and none.
void testReasons()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	check(look(room, w, 0, 0) == 0, "nothing wants a pass where nothing is owed");
	check(look(room, w, 32, 0) == kRgfxPassControl,
	      "a control record no pass has followed wants one");
	rgfxPassTook(w, 32);
	check(look(room, w, 32, 0) == 0, "once a pass took it, it wants none");
	rgfxRingRoomWait(room);
	check(look(room, w, 32, 0) == kRgfxPassRoom, "a post waiting for room wants one");
	rgfxRingRoomDone(room);
	check(look(room, w, 32, 1) == kRgfxPassLocks, "a lock waiting wants one");
	uint32_t waiting = 0;
	rgfxPassWaitBegin(waiting);
	check(waiting == 1, "a lock counts itself waiting");
	rgfxPassWaitEnd(waiting);
	check(waiting == 0, "and no longer");
	const uint64_t mark = rgfxPassMark(w, room);
	rgfxPassRetry(w, room, mark);
	check(look(room, w, 32, 0) == kRgfxPassRetry, "a post of the pass left undone wants one");
	rgfxPassMark(w, room);
	check(look(room, w, 32, 0) == 0, "the next pass's mark clears it");
}

// The filter's look counts the interrupt in the room's passes, as a pass does.
void testLookCountsPasses()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	const uint64_t mark = rgfxRingRoomMark(room);
	look(room, w, 0, 0);
	check(rgfxRingRoomMark(room) == mark + 1, "the filter's look moves the passes on");
	rgfxRingRoomWait(room);
	check(!rgfxRingRoomSleeps(room, mark),
	      "a post whose mark an interrupt passed looks again, as after a pass");
	rgfxRingRoomDone(room);
}

// The pass's retry: where no interrupt was looked at since its mark, nothing more; where one was,
// one more pass.
void testRetry()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	uint64_t mark = rgfxPassMark(w, room);
	check(!rgfxPassRetry(w, room, mark), "no interrupt since the mark: the retry waits for one");
	mark = rgfxPassMark(w, room);
	check(w.retry == 0, "the mark clears the retry");
	look(room, w, 0, 0);
	check(rgfxPassRetry(w, room, mark),
	      "an interrupt looked at during the pass: one more pass for the retry");
}

// The control completion ring, a waiter's take of it and the work loop's, as the kext keeps them.
// The host posts `records` records, the first the waiter's own answer where `ownFirst`. Its post
// publishes, then looks at `armed`: where 1 it clears it, and where the guest has taken every
// record it sets it again and raises nothing, else it raises the vector. A take takes every record
// published and arms the ring (RgfxCompletionArm.hpp, which completion_arm_test checks).
struct ControlModel {
	uint64_t producer = 0;
	uint64_t consumed = 0;
	uint32_t armed = 1;
	int records = 1;
	bool ownFirst = false;
	int published = 0;
	// The host has published and not yet looked at `armed`.
	bool looking = false;
	// The vector raised, its filter not yet run; the work loop signalled, its pass not yet run.
	bool raised = false;
	bool owed = false;
	// The waiter looks once, where the ring holds a record.
	bool waiterTook = false;
	// Records the waiter took, not its own answer, that no pass has followed since.
	int unfollowed = 0;
	// Whether the waiter's take applies rgfxTakeKicks (the rule), or never kicks (the control).
	bool kicks = true;

	bool canPublish() const { return !looking && published < records; }
	void publish()
	{
		producer++;
		published++;
		looking = true;
	}
	void lookAtArmed()
	{
		looking = false;
		if (armed != 1)
			return;
		armed = 0;
		if (consumed == producer)
			armed = 1;
		else
			raised = true;
	}
	// The filter: today every interrupt signals the work loop.
	void filter()
	{
		raised = false;
		owed = true;
	}
	bool canTake() const { return !waiterTook && producer != consumed; }
	void take()
	{
		waiterTook = true;
		const uint64_t taken = producer - consumed;
		const bool own = ownFirst && consumed == 0;
		consumed = producer;
		armed = 1;
		unfollowed += static_cast<int>(taken) - (own ? 1 : 0);
		if (kicks && rgfxTakeKicks(taken, own))
			owed = true;
	}
	void pass()
	{
		owed = false;
		consumed = producer;
		armed = 1;
		unfollowed = 0;
	}
};

long controlRuns = 0;
long controlLost = 0;

// Every interleaving from `m`: at its end nothing can run; every record is taken, the ring armed,
// and, where the waiter's take kicks, every record it took followed by a pass.
void exploreControl(const ControlModel &m)
{
	bool any = false;
	if (m.canPublish()) {
		ControlModel n = m;
		n.publish();
		exploreControl(n);
		any = true;
	}
	if (m.looking) {
		ControlModel n = m;
		n.lookAtArmed();
		exploreControl(n);
		any = true;
	}
	if (m.raised) {
		ControlModel n = m;
		n.filter();
		exploreControl(n);
		any = true;
	}
	if (m.canTake()) {
		ControlModel n = m;
		n.take();
		exploreControl(n);
		any = true;
	}
	if (m.owed) {
		ControlModel n = m;
		n.pass();
		exploreControl(n);
		any = true;
	}
	if (any)
		return;
	controlRuns++;
	check(m.consumed == m.producer && m.armed == 1,
	      "every record is taken and the ring armed at the end");
	if (m.unfollowed != 0) {
		controlLost++;
		check(!m.kicks, "a record the waiter took is left with no pass to follow it");
	}
}

// A record a waiter took before the host's look at `armed` gets its pass without another
// interrupt: the host finds it taken and raises nothing, and the waiter's take kicks.
void testTakeBeforeTheLookKicks()
{
	ControlModel m;
	m.publish();
	m.take();
	m.lookAtArmed();
	check(!m.raised, "the host raises nothing for a record taken before its look");
	check(m.owed, "a record a waiter took before the host's armed check gets its pass without "
	              "another interrupt");
	m.pass();
	check(m.unfollowed == 0, "and the pass follows it");
}

// The waiter's own answer alone needs no pass; with another record, it kicks.
void testOwnAnswer()
{
	check(!rgfxTakeKicks(0, false), "a take of nothing kicks nothing");
	check(!rgfxTakeKicks(1, true), "the waiter's own answer alone kicks nothing");
	check(rgfxTakeKicks(1, false), "another's record kicks");
	check(rgfxTakeKicks(2, true), "its own answer and another record kick");
}
} // namespace

int main()
{
	testReasons();
	testLookCountsPasses();
	testRetry();
	testTakeBeforeTheLookKicks();
	testOwnAnswer();
	for (int records = 1; records <= 3; records++) {
		for (int own = 0; own < 2; own++) {
			ControlModel m;
			m.records = records;
			m.ownFirst = own != 0;
			exploreControl(m);
		}
	}
	check(controlLost == 0, "the waiter's take loses no pass");
	const long ruled = controlRuns;
	ControlModel control;
	control.kicks = false;
	exploreControl(control);
	check(controlLost > 0, "without the kick, a record the waiter took is left with no pass");
	std::printf("pass_wanted_test: %d checks passed (%ld + %ld interleavings)\n", checks, ruled,
	            controlRuns - ruled);
	return 0;
}
