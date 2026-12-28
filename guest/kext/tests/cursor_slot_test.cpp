// The native test of RgfxCursorSlot.hpp: the region's one cursor slot takes one display's image at a
// time and is free again at the answer, an image that finds it taken or ring 0 full is kept, the
// newest of its display alone, the displays take turns, and an answer that never comes holds the slot
// no longer than the patience. Also, from the kext's sources, that the functions that set the cursor's
// image in a display class's gate wait for no answer and for no room.
#include "RgfxCursorSlot.hpp"
#include "check.hpp"
#include "kext_source.hpp"

#include <cstdio>
#include <regex>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kDisplays = 4;
constexpr uint64_t kPatience = 5000;

struct Message {
	uint32_t display;
	int image;
};

// Ring 0 with `room` places, the slot, and what the host was posted: each message with the slot's
// image as it was at the post.
struct Device {
	RgfxCursorSlot<Message, kDisplays> slot = {};
	int buffers[kDisplays] = {};
	int inSlot = 0;
	uint32_t room = 100;
	uint64_t seqno = 0;
	std::vector<Message> posted;

	RgfxCursorSent send(uint64_t now)
	{
		return rgfxCursorSend(
		    slot, now, kPatience, [this](uint32_t d) { inSlot = buffers[d]; },
		    [this](const Message &m, uint64_t *taken) {
			    if (room == 0)
				    return false;
			    room--;
			    *taken = ++seqno;
			    check(inSlot == m.image, "the slot holds the image its message names");
			    posted.push_back(m);
			    return true;
		    });
	}
	RgfxCursorSent set(uint32_t d, int image, uint64_t now)
	{
		buffers[d] = image;
		slot.keep(d, {d, image});
		return send(now);
	}
	bool answer(uint64_t s)
	{
		if (!slot.answers(s))
			return false;
		rgfxCursorAnswered(slot);
		return true;
	}
	bool last(uint32_t d, int image) const
	{
		return !posted.empty() && posted.back().display == d && posted.back().image == image;
	}
};

void oneAtATimeAndTheNewest()
{
	Device v;
	check(!v.slot.answers(0) && v.send(0) == RgfxCursorSent::Nothing, "nothing is there to send");
	check(v.set(0, 10, 0) == RgfxCursorSent::Posted && v.last(0, 10), "a free slot takes an image");
	check(v.set(0, 11, 1) == RgfxCursorSent::Nothing && v.set(0, 12, 2) == RgfxCursorSent::Nothing,
	      "a taken slot keeps the next");
	check(v.inSlot == 10, "the slot's image stays until its answer");
	check(!v.answer(7) && v.send(3) == RgfxCursorSent::Nothing, "another answer frees nothing");
	check(v.answer(1), "its answer frees the slot");
	check(!v.answer(1), "and is no other's");
	check(v.send(4) == RgfxCursorSent::Posted && v.last(0, 12) && v.posted.size() == 2,
	      "the newest kept goes, and the one it replaced never");
	check(v.answer(2) && v.send(5) == RgfxCursorSent::Nothing, "nothing is left");
}

void displaysTakeTurns()
{
	Device v;
	v.set(1, 10, 0);
	v.set(0, 20, 0);
	v.set(1, 11, 0);
	v.set(3, 30, 0);
	const uint32_t order[] = {3, 0, 1};
	for (uint32_t i = 0; i < 3; i++) {
		check(v.answer(i + 1) && v.send(1) == RgfxCursorSent::Posted, "the next goes at an answer");
		check(v.posted.back().display == order[i], "each display in its turn");
	}
	// A display that stops is sent no more, and the slot it had is freed by its answer.
	v.set(2, 40, 2);
	v.slot.drop(2);
	check(v.answer(4) && v.send(3) == RgfxCursorSent::Nothing && !v.slot.waiting(),
	      "a stopped display's image is not sent");
}

void aFullRingKeeps()
{
	Device v;
	v.room = 0;
	check(v.set(0, 10, 0) == RgfxCursorSent::NoRoom && v.slot.waiting(), "no room: kept");
	check(!v.slot.busy(0, kPatience), "and the slot stays free");
	check(v.send(1) == RgfxCursorSent::NoRoom, "a pass that finds none keeps it on");
	v.room = 1;
	check(v.send(2) == RgfxCursorSent::Posted && v.last(0, 10), "sent once there is room");
}

void aLostAnswerEnds()
{
	Device v;
	v.set(0, 10, 100);
	check(v.set(0, 11, 100 + kPatience - 1) == RgfxCursorSent::Nothing, "the slot waits");
	check(v.send(100 + kPatience) == RgfxCursorSent::Posted && v.last(0, 11),
	      "and not past the patience");
	check(!v.answer(1), "the late answer frees no other's slot");
	check(v.answer(2), "which its own does");
}

// What a function holding the display class's gate must not call: a wait for an answer, for room or
// for anything else.
void theGateWaitsForNoAnswer()
{
	const std::regex waits(
	    R"(\b(command|post|postLifecycle|waitForRoom|IOLockSleep\w*|IOSleep|commandSleep)\s*\()");
	const struct {
		const char *file;
		const char *head;
	} gated[] = {
	    {"ReimsGraphicsMobile.cpp", "IOReturn ReimsGraphics::setMobileCursorImage("},
	    {"ReimsGraphicsMobile.cpp", "bool ReimsGraphics::showMobileCursor("},
	    {"ReimsGraphicsMobile.cpp", "void ReimsGraphics::beginMobileSwaps()"},
	    {"ReimsGraphics.cpp", "IOReturn ReimsGraphics::setCursorImage("},
	    {"ReimsGraphics.cpp", "IOReturn ReimsGraphics::setCursorState("},
	    {"ReimsGraphics.cpp", "UInt8 *ReimsGraphics::beginCursorImage()"},
	    {"ReimsGraphics.cpp", "void ReimsGraphics::endCursorImage("},
	    {"ReimsGraphics.cpp", "UInt32 ReimsGraphics::sendCursorImagesLocked()"},
	    {"ReimsGraphics.cpp", "void ReimsGraphics::cursorAnswered("},
	};
	for (const auto &g : gated) {
		const std::string text = body(source(g.file), g.head);
		std::smatch wait;
		check(!std::regex_search(text, wait, waits),
		      std::string(g.head) + " waits in the gate (" +
		          (wait.empty() ? std::string() : wait[1].str()) + ")");
	}
	const std::string events = body(source("ReimsGraphics.cpp"), "void ReimsGraphics::handleEvent(");
	check(events.find("cursorSlot.answers(seqno)") < events.find("answer(seqno, status)"),
	      "the slot's answer is taken before any waiter's");
}
} // namespace

int main()
{
	oneAtATimeAndTheNewest();
	displaysTakeTurns();
	aFullRingKeeps();
	aLostAnswerEnds();
	theGateWaitsForNoAnswer();
	std::printf("cursor_slot_test: OK (%d checks)\n", checks);
	return 0;
}
