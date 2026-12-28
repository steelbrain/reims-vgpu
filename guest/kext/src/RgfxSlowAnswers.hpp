// RgfxSlowAnswers: the display-control commands whose answer came late or never, for the log
// (ReimsGraphics::command). Header-only and free of the kernel's headers, so its native test
// (tests/slow_answers_test.cpp) builds it as the kext does.
//
// The callers of a command hold the display class's gate, so a wait stops the display and every
// input that needs that gate. An answer takes well under a millisecond, and one that takes more
// than 100 ms names a freeze: the first of each command at once, by its type and its wait, the later
// ones counted into a line at most once a minute (docs/conventions.md).
//
// Our own code.
#ifndef RGFX_SLOW_ANSWERS_HPP_
#define RGFX_SLOW_ANSWERS_HPP_

#include <stdint.h>

constexpr uint64_t kRgfxSlowAnswerNs = 100000000ull;
constexpr uint64_t kRgfxSlowAnswersLogNs = 60000000000ull;

enum class RgfxSlowLine : uint32_t {
	None,
	// The first slow one of its command's type.
	First,
	// The count since the last line, in RgfxSlowAnswers::told.
	Count,
};

struct RgfxSlowAnswers {
	struct Counts {
		uint32_t commands;
		uint32_t mostType;
		uint64_t mostNs;
	};
	// The types a line has named, a bit each: the display's commands are below 64, and one past
	// them is counted alone.
	uint64_t named;
	// Since the last line, and what the last Count line says.
	Counts counts;
	Counts told;
	uint64_t loggedAt;

	// A command of `type` waited `ns`, now `now`, both in nanoseconds: the line due.
	RgfxSlowLine waited(uint32_t type, uint64_t ns, uint64_t now)
	{
		if (ns < kRgfxSlowAnswerNs)
			return RgfxSlowLine::None;
		const uint64_t bit = type < 64 ? uint64_t(1) << type : 0;
		if (bit != 0 && (named & bit) == 0) {
			named |= bit;
			loggedAt = now;
			return RgfxSlowLine::First;
		}
		counts.commands++;
		if (ns > counts.mostNs) {
			counts.mostNs = ns;
			counts.mostType = type;
		}
		if (now - loggedAt < kRgfxSlowAnswersLogNs)
			return RgfxSlowLine::None;
		told = counts;
		counts = {};
		loggedAt = now;
		return RgfxSlowLine::Count;
	}
};

#endif // RGFX_SLOW_ANSWERS_HPP_
