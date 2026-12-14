// The native test of RgfxPassWanted.hpp: why an interrupt of the device's vector wants the
// framebuffer's work-loop pass. Each reason reads as its bit; the filter's look counts the
// interrupt in the room's passes before it reads the posts waiting; the pass's mark, after its own
// count and before its posts, clears `retry`, and a retry after an interrupt counted since the mark
// asks for one more pass.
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
#include <string>
#include <unordered_set>
#include <vector>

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

// The pass's retry: where no interrupt was counted since its mark, nothing more; where one was,
// one more pass.
void testPassRetryWord()
{
	RgfxRingRoom room = {};
	RgfxPassWords w = {};
	rgfxRingRoomPass(room);
	uint64_t mark = rgfxPassMark(w, room);
	check(!rgfxPassRetry(w, room, mark), "no interrupt since the mark: the retry waits for one");
	rgfxRingRoomPass(room);
	mark = rgfxPassMark(w, room);
	check(w.retry == 0, "the mark clears the retry");
	look(room, w, 0, 0);
	check(rgfxPassRetry(w, room, mark),
	      "an interrupt counted since the mark: one more pass for the retry");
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

// The filter's answer (rgfxFilterAnswer) against the three waiters a pass wakes: a post waiting
// for the control ring's room, a lock waiting on the GPU's writes, and a record on the control ring
// a waiter took; and the pass's own post retried. The host's steps are its own: a record's post
// (publish, then the look at `armed`), the room it frees and, where the guest took SUBMIT_ROOM,
// its read of producer_waiting and its SUBMIT_ROOM record, and a queue's completion (its completed
// seqno written, then the vector raised). The filter counts the interrupt (rgfxPassInterrupt),
// then reads (rgfxPassReasons: its loads are one step here, each after the count). A wait under
// a lock (the post's check before it sleeps, the lock's) is one step against the pass's wake
// under the same lock. Each step is one access, sequentially consistent.
//
// The Dekker pairs, each a store then a load on each side:
// - the room: the post counts itself waiting (rgfxRingRoomWait), then reads the passes against its
//   mark (rgfxRingRoomSleeps); the filter counts the interrupt in the passes, then reads the posts
//   waiting;
// - the locks: the lock counts itself waiting (rgfxPassWaitBegin), then reads the completion; the
//   host writes the completion before it raises the vector, and the filter reads the count after;
// - the retry: the pass sets `retry`, then reads the passes against the mark it took after its own
//   count and before its post (rgfxPassRetry); the filter counts the interrupt, then reads `retry`.
// At every end nothing can run, and no waiter sleeps through what it waits for: a post asleep with
// the room free (where the host posts SUBMIT_ROOM, or an interrupt came after the room freed), a
// lock asleep with its completion written, a record a waiter took with no pass after it, a post of
// the pass's that found no room left undone with an interrupt counted after it found none.
struct PassModel {
	// What runs: the waiters, the host's queue completion, SUBMIT_ROOM, and the rule (the filter
	// answers rgfxFilterAnswer; else true at every interrupt, as before it). The controls each
	// leave one store of a Dekker pair out, or take the pass's mark after its post, and must lose
	// a wake.
	bool post = false;
	bool lock = false;
	bool record = false;
	bool retry = false;
	bool queue = true;
	bool submitRoom = true;
	bool rule = true;
	bool countLocks = true;
	bool countInterrupts = true;
	bool kickRetry = true;
	bool markLate = false;

	// The kext's words.
	RgfxRingRoom room = {};
	RgfxPassWords words = {};
	uint32_t lockWaiters = 0;
	uint64_t lockWakes = 0;
	// The control ring, and whether a post is between its publish and its look (one at a time).
	uint64_t producer = 0;
	uint64_t consumed = 0;
	uint32_t armed = 1;
	bool posting = false;
	// The vector raised and not looked at; the filter counted and its reads next; the work loop
	// signalled; the interrupts the filter counted.
	bool raised = false;
	bool counted = false;
	bool owed = false;
	int delivered = 0;
	// The host's steps (0 first) and what they wrote.
	int hostRecord = 0;
	int hostRoom = 0;
	int hostQueue = 0;
	bool roomFree = false;
	bool producerWaiting = false;
	bool completed = false;
	int deliveredAtFree = -1;
	// The waiter's take, and the records it took that no pass has followed since.
	bool waiterTook = false;
	int unfollowed = 0;
	// The pass: its step (0 idle), mark, failure, the interrupts counted as the last post of its
	// own found no room; that post, due.
	int passAt = 0;
	uint64_t mark = 0;
	bool failed = false;
	int failAt = -1;
	bool postDue = false;
	// The post waiting for room (kPost*), its mark; the lock (kLock*), the wakes it read.
	int r = 0;
	uint64_t rMark = 0;
	int l = 0;
	uint64_t lWoken = 0;

	static constexpr int kPostSleeps = 6, kPostDone = 9;
	static constexpr int kLockSleeps = 3, kLockDone = 5;

	std::string key() const
	{
		const uint64_t v[] = {room.passes, room.waiters, words.passConsumed, words.retry,
		                      lockWaiters, lockWakes, producer, consumed, armed, posting, raised,
		                      counted, owed, static_cast<uint64_t>(delivered),
		                      static_cast<uint64_t>(hostRecord), static_cast<uint64_t>(hostRoom),
		                      static_cast<uint64_t>(hostQueue), roomFree, producerWaiting,
		                      completed, static_cast<uint64_t>(deliveredAtFree + 1), waiterTook,
		                      static_cast<uint64_t>(unfollowed), static_cast<uint64_t>(passAt), mark,
		                      failed, static_cast<uint64_t>(failAt + 1), postDue,
		                      static_cast<uint64_t>(r), rMark, static_cast<uint64_t>(l), lWoken};
		std::string k;
		for (uint64_t x : v)
			k.push_back(static_cast<char>(x < 255 ? x : 255));
		return k;
	}

	void lookAtArmed()
	{
		posting = false;
		if (armed != 1)
			return;
		armed = 0;
		if (consumed == producer)
			armed = 1;
		else
			raised = true;
	}
	void take()
	{
		consumed = producer;
		armed = 1;
	}
	bool lockPending() const { return lock && l < kLockDone; }

	// Each step that can run from here, by number; step(i) runs it.
	static constexpr int kSteps = 23;
	bool can(int i) const
	{
		switch (i) {
		case 0: return record && hostRecord == 0 && !posting;
		case 1: return hostRecord == 1;
		case 2: return (post || retry) && hostRoom == 0;
		case 3: return hostRoom == 1;
		case 4: return hostRoom == 2 && !posting;
		case 5: return hostRoom == 3;
		case 6: return queue && hostQueue == 0;
		case 7: return hostQueue == 1;
		case 8: return record && !waiterTook && passAt == 0 && producer != consumed;
		case 9: return raised && !counted;
		case 10: return counted;
		case 11: return owed && passAt == 0;
		case 12: return passAt >= 1 && passAt <= 5;
		case 13: return post && r == 0;
		case 14: return post && r == 1;
		case 15: return post && r == 2;
		case 16: return post && r == 3;
		case 17: return post && r == 4;
		case 18: return post && r == 5;
		case 19: return post && r == 7;
		case 20: return lock && l == 0;
		case 21: return lock && (l == 1 || l == 2);
		case 22: return lock && l == 4;
		}
		return false;
	}
	void step(int i)
	{
		switch (i) {
		case 0: // the host publishes the record
			producer++;
			posting = true;
			hostRecord = 1;
			break;
		case 1:
			lookAtArmed();
			hostRecord = 2;
			break;
		case 2: // the host frees the control ring's room
			roomFree = true;
			deliveredAtFree = delivered;
			hostRoom = submitRoom ? 1 : 4;
			break;
		case 3: // after its fence, the host reads producer_waiting
			if (producerWaiting) {
				producerWaiting = false;
				hostRoom = 2;
			} else {
				hostRoom = 4;
			}
			break;
		case 4: // SUBMIT_ROOM, published
			producer++;
			posting = true;
			hostRoom = 3;
			break;
		case 5:
			lookAtArmed();
			hostRoom = 4;
			break;
		case 6: // the queue's completed seqno
			completed = true;
			hostQueue = 1;
			break;
		case 7: // its vector
			raised = true;
			hostQueue = 2;
			break;
		case 8: { // a waiter's take, outside a pass (rgfxTakeKicks)
			const uint64_t taken = producer - consumed;
			take();
			unfollowed += static_cast<int>(taken);
			waiterTook = true;
			if (rgfxTakeKicks(taken, false))
				owed = true;
			break;
		}
		case 9: // the filter counts the interrupt
			raised = false;
			if (countInterrupts)
				rgfxPassInterrupt(room);
			delivered++;
			counted = true;
			break;
		case 10: { // then reads why the pass is wanted, and answers
			counted = false;
			const uint32_t wants = rgfxPassReasons(
			    room, words, [this] { return producer; }, [this] { return lockWaiters; });
			if (!rule || rgfxFilterAnswer(wants))
				owed = true;
			break;
		}
		case 11: // the pass begins: its take
			owed = false;
			take();
			unfollowed = 0;
			rgfxPassTook(words, consumed);
			passAt = 1;
			break;
		case 12:
			passStep();
			break;
		case 13: // the post's mark, before its look
			rMark = rgfxRingRoomMark(room);
			r = 1;
			break;
		case 14:
			r = roomFree ? kPostDone : submitRoom ? 2 : 4;
			break;
		case 15: // askForRoom: producer_waiting, then a fence
			producerWaiting = true;
			r = 3;
			break;
		case 16:
			r = roomFree ? kPostDone : 4;
			break;
		case 17:
			rgfxRingRoomWait(room);
			r = 5;
			break;
		case 18: // under the lock the pass wakes it under
			r = rgfxRingRoomSleeps(room, rMark) ? kPostSleeps : 7;
			break;
		case 19:
			rgfxRingRoomDone(room);
			r = 0;
			break;
		case 20: // the lock counts itself waiting
			if (countLocks)
				rgfxPassWaitBegin(lockWaiters);
			l = 1;
			break;
		case 21:
			if (l == 1) { // the wakes so far, then the completion
				lWoken = lockWakes;
				l = completed ? 4 : 2;
			} else { // under the lock: sleep where no wake came since
				l = lockWakes != lWoken ? 1 : kLockSleeps;
			}
			break;
		case 22:
			if (countLocks)
				rgfxPassWaitEnd(lockWaiters);
			l = kLockDone;
			break;
		}
	}
	void passStep()
	{
		switch (passAt) {
		case 1: // the room's pass: wakes the post asleep, under the lock; then the pass's mark
			if (rgfxRingRoomPass(room) && r == kPostSleeps)
				r = 7;
			if (!markLate)
				mark = rgfxPassMark(words, room);
			passAt = 2;
			break;
		case 2: // the locks' wake (rgfxSurfaceLocksWake), under their lock
			if (lockPending()) {
				lockWakes++;
				if (l == kLockSleeps)
					l = 1;
			}
			passAt = 3;
			break;
		case 3: // the pass's own post
			if (postDue) {
				if (roomFree) {
					postDue = false;
				} else {
					failed = true;
					failAt = delivered;
				}
			}
			passAt = 4;
			break;
		case 4: // the control's mark, after the post
			if (markLate)
				mark = rgfxPassMark(words, room);
			passAt = 5;
			break;
		case 5:
			if (failed) {
				failed = false;
				if (rgfxPassRetry(words, room, mark) && kickRetry)
					owed = true;
			}
			passAt = 0;
			break;
		}
	}
	// A wake lost at an end state.
	const char *lost() const
	{
		if (consumed != producer || armed != 1)
			return "a control record is left untaken, or the ring unarmed";
		if (unfollowed != 0)
			return "a record a waiter took has no pass after it";
		if (post && r == kPostSleeps && roomFree && (submitRoom || delivered > deliveredAtFree))
			return "a post sleeps for room with the room free";
		if (lock && l == kLockSleeps && completed)
			return "a lock sleeps with its completion written";
		if (postDue && failAt >= 0 && delivered > failAt)
			return "a post of the pass is left undone with an interrupt counted after it found no "
			       "room";
		return nullptr;
	}
};

long passRuns = 0;
long passLost = 0;
const char *passFirstLost = nullptr;

// Every state reachable from `start`, each once; at each end, whether a wake was lost.
void explorePass(const PassModel &start)
{
	std::unordered_set<std::string> seen;
	std::vector<PassModel> stack = {start};
	seen.insert(start.key());
	while (!stack.empty()) {
		const PassModel m = stack.back();
		stack.pop_back();
		bool any = false;
		for (int i = 0; i < PassModel::kSteps; i++) {
			if (!m.can(i))
				continue;
			any = true;
			PassModel n = m;
			n.step(i);
			if (seen.insert(n.key()).second)
				stack.push_back(n);
		}
		if (any)
			continue;
		passRuns++;
		if (const char *why = m.lost()) {
			passLost++;
			if (!passFirstLost)
				passFirstLost = why;
		}
	}
}

// Every interleaving of `m` loses nothing, under the rule and under the filter that answers true.
void checkPass(PassModel m, const char *what)
{
	for (int rule = 1; rule >= 0; rule--) {
		m.rule = rule != 0;
		passLost = 0;
		passFirstLost = nullptr;
		explorePass(m);
		if (passLost != 0)
			std::fprintf(stderr, "pass_wanted_test: %s (%s): %s\n", what,
			             rule ? "the rule" : "true at every interrupt", passFirstLost);
		check(passLost == 0, "no interleaving of the waiters against the filter loses a pass");
	}
}

// A control: leaving one store of a Dekker pair out loses a wake somewhere.
void checkControl(PassModel m, const char *what)
{
	passLost = 0;
	explorePass(m);
	check(passLost > 0, what);
}

// A queue's completion and nothing else owed: the filter wakes the client, and no pass runs.
void testQueueOnlyRunsNoPass()
{
	PassModel m;
	m.step(6);
	m.step(7);
	m.step(9);
	m.step(10);
	check(!m.owed, "a queue-only interrupt with no waiter runs no pass");
}

// Each waiter counted has the next interrupt run the pass.
void testWaitersGetTheirPass()
{
	PassModel post;
	post.post = true;
	for (int i : {13, 14, 15, 16, 17, 6, 7, 9, 10})
		post.step(i);
	check(post.owed, "a post counted waiting for room has the next interrupt run the pass");
	PassModel lock;
	lock.lock = true;
	for (int i : {20, 21, 21, 6, 7, 9, 10})
		lock.step(i);
	check(lock.l == PassModel::kLockSleeps && lock.owed,
	      "a lock counted waiting has the next interrupt run the pass");
	PassModel record;
	record.record = true;
	record.queue = false;
	for (int i : {0, 1})
		record.step(i);
	check(record.raised, "the record's post raises the vector");
	const uint64_t was = record.producer;
	record.take();
	check(rgfxPassReasons(record.room, record.words, [was] { return was; },
	                      [] { return 0u; }) == kRgfxPassControl,
	      "a record a waiter took after its vector was raised still wants the pass");
}

// The pass's own post that found no room: the next interrupt runs the pass, an interrupt counted
// since the pass's mark has the work loop pass again at once, and one counted before the mark came
// before the post and asks for nothing more. Taken after the post, the mark loses an interrupt
// counted between them.
void testRetry()
{
	PassModel m;
	m.retry = true;
	m.postDue = true;
	m.owed = true;
	m.step(11);
	for (int i = 0; i < 5; i++)
		m.step(12);
	check(!m.owed && m.postDue, "with no interrupt since its mark, the pass's retry waits for one");
	for (int i : {6, 7, 9, 10})
		m.step(i);
	check(m.owed, "the next interrupt runs the pass for the retry");
	PassModel d;
	d.retry = true;
	d.postDue = true;
	d.owed = true;
	d.step(11);
	d.step(12);
	for (int i : {6, 7, 9, 10})
		d.step(i);
	check(!d.owed, "an interrupt looked at before the pass's failure finds no retry");
	for (int i = 0; i < 4; i++)
		d.step(12);
	check(d.owed, "the pass that found no room after an interrupt counted since its mark passes "
	              "again at once");
	PassModel e;
	e.retry = true;
	e.postDue = true;
	e.owed = true;
	e.step(11);
	for (int i : {6, 7, 9, 10})
		e.step(i);
	for (int i = 0; i < 5; i++)
		e.step(12);
	check(!e.owed && e.postDue && e.lost() == nullptr,
	      "an interrupt counted before the pass's mark came before its post: nothing more");
	PassModel late;
	late.retry = true;
	late.postDue = true;
	late.owed = true;
	late.markLate = true;
	late.step(11);
	for (int i = 0; i < 3; i++)
		late.step(12);
	for (int i : {6, 7, 9, 10})
		late.step(i);
	for (int i = 0; i < 2; i++)
		late.step(12);
	check(!late.owed && late.lost() != nullptr,
	      "a mark taken after the post loses the interrupt counted between them");
}
} // namespace

int main()
{
	testQueueOnlyRunsNoPass();
	testReasons();
	testLookCountsPasses();
	testPassRetryWord();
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

	testWaitersGetTheirPass();
	testRetry();
	for (int submitRoom = 1; submitRoom >= 0; submitRoom--) {
		PassModel m;
		m.post = true;
		m.submitRoom = submitRoom != 0;
		checkPass(m, "a post waiting for room");
		m.lock = true;
		m.record = true;
		checkPass(m, "the three waiters");
		PassModel retry;
		retry.retry = true;
		retry.postDue = true;
		retry.owed = true;
		retry.submitRoom = submitRoom != 0;
		checkPass(retry, "the pass's own post");
		retry.post = true;
		checkPass(retry, "the pass's own post and a post waiting for room");
	}
	PassModel lock;
	lock.lock = true;
	checkPass(lock, "a lock");
	PassModel record;
	record.record = true;
	checkPass(record, "a record");
	const long pass = passRuns;
	PassModel noLockCount;
	noLockCount.lock = true;
	noLockCount.countLocks = false;
	checkControl(noLockCount, "a lock not counted waiting sleeps through its completion");
	PassModel noInterruptCount;
	noInterruptCount.post = true;
	noInterruptCount.submitRoom = false;
	noInterruptCount.countInterrupts = false;
	checkControl(noInterruptCount, "a filter that does not count the interrupt leaves a post "
	                               "asleep after it");
	PassModel noRetryKick;
	noRetryKick.retry = true;
	noRetryKick.postDue = true;
	noRetryKick.owed = true;
	noRetryKick.kickRetry = false;
	checkControl(noRetryKick, "a pass that does not pass again after an interrupt since its mark "
	                          "leaves its post undone");
	PassModel markLate;
	markLate.retry = true;
	markLate.postDue = true;
	markLate.owed = true;
	markLate.markLate = true;
	checkControl(markLate, "a pass whose mark comes after its post leaves the post undone after an "
	                       "interrupt between them");
	std::printf("pass_wanted_test: %d checks passed (%ld + %ld interleavings; %ld ends of the "
	            "filter's rule, %ld of the controls)\n",
	            checks, ruled, controlRuns - ruled, pass, passRuns - pass);
	return 0;
}
