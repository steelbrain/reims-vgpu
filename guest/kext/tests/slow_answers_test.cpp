// The native test of RgfxSlowAnswers.hpp: an answer within 100 ms says nothing, the first slow one of
// each command is named at once, and the later ones are counted into a line at most once a minute.
// Also, from the kext's source, that command() times every wait, the ones that end unanswered among
// them.
#include "RgfxSlowAnswers.hpp"
#include "check.hpp"
#include "kext_source.hpp"

#include <cstdio>

int main()
{
	constexpr uint64_t ms = 1000000, s = 1000 * ms;
	RgfxSlowAnswers a = {};
	check(a.waited(3, 99 * ms, 1 * s) == RgfxSlowLine::None, "a quick answer says nothing");
	check(a.waited(3, 100 * ms, 2 * s) == RgfxSlowLine::First, "the first slow one is named");
	check(a.waited(3, 5000 * ms, 8 * s) == RgfxSlowLine::None, "a second of its kind is counted");
	check(a.waited(1, 200 * ms, 9 * s) == RgfxSlowLine::First, "another command is named at once");
	check(a.waited(1, 300 * ms, 68 * s) == RgfxSlowLine::None, "no line within the minute");
	check(a.waited(3, 150 * ms, 69 * s) == RgfxSlowLine::Count, "one once it's over");
	check(a.told.commands == 3 && a.told.mostNs == 5000 * ms && a.told.mostType == 3,
	      "which counts all since and names the longest");
	check(a.waited(3, 150 * ms, 200 * s) == RgfxSlowLine::Count && a.told.commands == 1 &&
	          a.told.mostNs == 150 * ms,
	      "and the next starts anew");
	check(a.waited(70, 150 * ms, 201 * s) == RgfxSlowLine::None && a.counts.commands == 1,
	      "a type past the bits is counted alone");

	const std::string command = body(source("ReimsGraphics.cpp"), "IOReturn ReimsGraphics::command(");
	const size_t wait = command.find("IOLockSleepDeadline(stateLock, &w->done");
	const size_t timed = command.find("slowAnswers.waited(");
	check(wait != std::string::npos && timed != std::string::npos && wait < timed &&
	          timed < command.find("kIOReturnTimeout)", timed),
	      "command() times its wait before it returns, answered or not");
	std::printf("slow_answers_test: OK (%d checks)\n", checks);
	return 0;
}
