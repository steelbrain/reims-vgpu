// The native test of RgfxModesChange.hpp: a change of a display's modes is published once, at the
// next refresh's answer or as the display class's start returns, whichever answer listed it; and the
// whole list follows a short one only once WindowServer sets no mode any more.
#include "RgfxModesChange.hpp"
#include "check.hpp"

#include <cstdio>
#include <initializer_list>

int main()
{
	// A display that is up: a change is published at the refresh's answer, once.
	{
		RgfxModesChange c = {true, true, true, true};
		c.reset();
		check(!c.started(), "a start with no change since it published owes nothing");
		check(!c.refreshed(), "a refresh that changed nothing publishes nothing");
		c.listed(true);
		check(c.refreshed(), "a refresh that changed the modes publishes them");
		check(!c.refreshed(), "once");
	}

	// A head's own ask lists the change first; the refresh's answer then finds nothing new.
	{
		RgfxModesChange c = {};
		c.started();
		c.listed(true);
		c.listed(false);
		check(c.refreshed(), "a change another answer listed first is still published");
	}

	// A change while the class starts: its refresh publishes nothing, as the class has no gate
	// yet, and the start's end does.
	{
		RgfxModesChange c = {};
		c.reset();
		c.listed(true);
		check(!c.refreshed(), "no display is published again before its class started");
		check(c.started(), "the change is published once it has");
		check(!c.refreshed(), "and not again at the next refresh");
	}

	// The publish: of a change where one was taken since the last, and else of the whole list
	// after a short one, which leaves nothing out.
	{
		RgfxModesChange c = {};
		c.reset();
		c.started();
		check(!c.publishing(), "no change was taken");
		c.listed(true);
		check(!c.publishing(), "nor is one while it is owed");
		c.refreshed();
		check(c.publishing(), "the change taken is published as one");
		check(!c.publishing(), "and the publish after it is not");
	}

	// WindowServer sets two modes for a change told by a short list, 5 ms apart: the whole list, with
	// the mode the display had shown, comes after both, or the display could go back to that mode.
	{
		RgfxModesChange c = {true, true, true, true};
		c.reset();
		check(c.modeSet() == 0, "a set of a mode with no short list out publishes nothing");
		c.published(true);
		// The kext's one timer, which each time given sets anew.
		uint32_t due = 0;
		for (const uint32_t now : {100u, 105u}) {
			const uint32_t after = c.modeSet();
			check(after != 0, "a set of a mode after a short list has the whole one follow");
			due = now + after;
		}
		check(due >= 105 + 500, "no sooner than WindowServer has settled on a mode");
		c.published(false);
		check(c.modeSet() == 0, "once the whole list is out none follows");
	}

	// The stop: nothing after it.
	{
		RgfxModesChange c = {};
		c.started();
		c.listed(true);
		c.published(true);
		c.stopped();
		check(!c.refreshed(), "a stopping display is published again no more");
		check(c.modeSet() == 0, "nor is a whole list");
	}

	std::printf("modes_change_test: OK (%d checks)\n", checks);
	return 0;
}
