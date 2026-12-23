// The native test of RgfxModesChange.hpp: a change of a display's modes is published once, at the
// next refresh's answer or as the display class's start returns, whichever answer listed it.
#include "RgfxModesChange.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "modes_change_test: FAILED: %s\n", what);
		std::exit(1);
	}
}
} // namespace

int main()
{
	// A display that is up: a change is published at the refresh's answer, once.
	{
		RgfxModesChange c = {true, true};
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

	// The stop: nothing after it.
	{
		RgfxModesChange c = {};
		c.started();
		c.listed(true);
		c.stopped();
		check(!c.refreshed(), "a stopping display is published again no more");
	}

	std::printf("modes_change_test: OK (%d checks)\n", checks);
	return 0;
}
