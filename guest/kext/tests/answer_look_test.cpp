// The native test of RgfxAnswerLook.hpp: a waiter's look for its answer takes the ring only where
// a record waits and the work loop's gate is free, pauses otherwise, ends as the answer comes,
// and ends at its deadline without one.
#include "RgfxAnswerLook.hpp"
#include "check.hpp"

#include <cstdio>

namespace {
// A look's world: a clock that moves one tick a call, a record that lands after `landsAfter`
// pauses, an answer that comes with the take of the record where `answers`, and a gate another
// thread holds for the first `gateHeldFor` takes.
struct World {
	uint64_t clock = 0;
	int pauses = 0;
	int takes = 0;
	int landsAfter = 0;
	int gateHeldFor = 0;
	int refused = 0;
	bool answers = true;
	bool answered = false;
	bool pendingRecord = false;

	bool look(uint64_t deadline)
	{
		return rgfxLookForAnswer(
		    deadline, [this] { return clock++; }, [this] { return answered; },
		    [this] { return pendingRecord; },
		    [this] {
			    if (refused < gateHeldFor) {
				    refused++;
				    return false;
			    }
			    takes++;
			    pendingRecord = false;
			    answered = answers;
			    return true;
		    },
		    [this] {
			    if (++pauses == landsAfter)
				    pendingRecord = true;
		    });
	}
};
} // namespace

int main()
{
	// Answered before the look: nothing taken, no pause.
	{
		World w;
		w.answered = true;
		check(w.look(100), "an answer already there ends the look");
		check(w.takes == 0 && w.pauses == 0, "and takes nothing, pausing never");
	}
	// The record lands after three pauses: one take, which answers.
	{
		World w;
		w.landsAfter = 3;
		check(w.look(100), "a record that lands answers the look");
		check(w.takes == 1 && w.pauses == 3, "with one take, after the pauses before it");
	}
	// No record within the deadline: the look ends unanswered, having taken nothing.
	{
		World w;
		check(!w.look(10), "no answer by the deadline ends the look unanswered");
		check(w.takes == 0 && w.pauses == 10, "having paused until it");
	}
	// A record that answers another waiter: taken, and the look goes on to its deadline.
	{
		World w;
		w.landsAfter = 2;
		w.answers = false;
		check(!w.look(10), "another's answer does not end the look");
		check(w.takes == 1, "but its record is taken");
	}
	// A gate another thread holds: the take does not run, the look pauses and takes the record
	// once the gate is free, never waiting for it.
	{
		World w;
		w.landsAfter = 1;
		w.gateHeldFor = 3;
		check(w.look(100), "a record behind a held gate answers the look once it is free");
		check(w.takes == 1 && w.refused == 3 && w.pauses == 4,
		      "after a pause for each take the held gate refused");
	}
	// A gate held to the deadline: the look ends unanswered, the record left to the work loop.
	{
		World w;
		w.landsAfter = 1;
		w.gateHeldFor = 1000;
		check(!w.look(20), "a gate held to the deadline ends the look unanswered");
		check(w.takes == 0 && w.pendingRecord, "leaving the record for the work loop");
	}
	// A waiter trims only its downloads' looks, only after two slow answers and for seven at a
	// time. An answer within the whole look's time restores it, its thread asleep by then or not.
	{
		uint8_t misses = 0;
		for (unsigned i = 0; i < 26; ++i) {
			const bool full = i == 0 || i % 8 == 1;
			check(rgfxAnswerLookNs(true, misses) ==
			          (full ? kRgfxAnswerLookNs : kRgfxDownloadShortNs),
			      "two full looks, then one full probe per eight downloads");
			check(rgfxAnswerLookNs(false, misses) == kRgfxAnswerLookNs,
			      "pages and other commands retain the full look");
			check(rgfxDownloadMisses(misses, kRgfxDownloadShortNs + 50000) == 0,
			      "an answer past the short look and within the whole restores it");
			check(rgfxDownloadMisses(misses, kRgfxAnswerLookNs) == 0, "as does one at its end");
			misses = rgfxDownloadMisses(misses, kRgfxAnswerLookNs + 1);
		}
		check(kRgfxDownloadShortNs == 10000, "a short look is 10 us");
		World w;
		w.landsAfter = 4;
		check(w.look(rgfxAnswerLookNs(true, misses)), "a short look takes an early record");
		check(rgfxAnswerLookNs(true, rgfxDownloadMisses(misses, w.clock)) == kRgfxAnswerLookNs,
		      "the next download takes a full look");
	}
	// The short look gives up no record. A waiter that cannot enter the gate
	// still leaves a pending answer for the work loop.
	{
		World w;
		w.landsAfter = 1;
		w.gateHeldFor = 20000;
		check(!w.look(rgfxAnswerLookNs(true, 2)), "a held gate ends a short look");
		check(w.pendingRecord && w.takes == 0, "the waiting answer is still there");
		w.gateHeldFor = 0;
		check(w.look(w.clock + 1) && w.takes == 1, "the next take answers exactly once");
	}
	// The bound a pipeline create's thread spends looking is the constant's.
	check(kRgfxAnswerLookNs == 150 * 1000, "a waiter looks 150 us at most");
	std::printf("answer_look_test: OK (%d checks)\n", checks);
	return 0;
}
