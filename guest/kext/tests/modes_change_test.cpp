// The native test of RgfxModesChange.hpp: a change of a display's modes is published once, at the
// next refresh's answer or as the display class's start returns, whichever answer listed it; and the
// whole list follows a short one only once WindowServer sets no mode any more. And of when an only
// display tells its hot-plug notices (RgfxPlugNotices), against a WindowServer that takes them as
// macOS's does.
#include "RgfxModesChange.hpp"
#include "check.hpp"

#include <cstdio>
#include <initializer_list>

namespace {

// A display and its WindowServer, a millisecond at a time. WindowServer is at work for a while
// after each notice it takes and each mode an app sets, and then finds of the notices that came
// meanwhile only the last. A notice sent while its queue is full is dropped. A display whose mode
// the device no longer lists as it is set stays out. One taken out comes in with the mode that fits;
// one plugged in while it is in keeps the mode an app has set, and WindowServer does not read it.
struct Display {
	RgfxModesChange change = {};
	RgfxPlugNotices plug = {};
	bool plugged = true;
	uint64_t now = 1, timer = 0;
	uint32_t size = 0, listed = 0;
	// WindowServer's: whether it runs, until when it is at work, the notice it is yet to take, the
	// display in or out, the size it shows, and how many notices the queue drops from now on.
	bool runs = true, in = true, pending = false, pendingIn = false, app = false;
	uint64_t busy = 0;
	uint32_t shows = 0, drops = 0;
	uint32_t unplugs = 0, plugIns = 0;
	bool again = false;

	Display()
	{
		change.reset();
		plug.reset(25);
		change.started();
		plug.read(true, 0);
	}
	void tell(bool isIn)
	{
		(isIn ? plugIns : unplugs)++;
		if (!runs)
			return;
		if (drops) {
			drops--;
			return;
		}
		pending = true;
		pendingIn = isIn;
	}
	void publish()
	{
		uint32_t wait = 0;
		const auto step = plug.next(change.changed(), plugged, now, &wait);
		timer = wait ? now + wait : 0;
		if (step == RgfxPlugNotices::kUnplug) {
			plugged = false;
			tell(false);
		} else if (step == RgfxPlugNotices::kPlugIn) {
			if (change.publishing() || !plugged)
				listed = size;
			plugged = true;
			tell(true);
		}
	}
	void resize(uint32_t to)
	{
		size = to;
		change.listed(true);
		if (change.refreshed())
			publish();
	}
	void run(uint64_t milliseconds)
	{
		for (const uint64_t end = now + milliseconds; now < end; now++) {
			if (runs && pending && now >= busy) {
				pending = false;
				if (in == pendingIn) {
					if (in && !app)
						shows = listed;
					continue;
				}
				again |= plug.read(pendingIn, now);
				if (pendingIn && listed != size) {
					again |= plug.modeSet(true, now);
					in = false;
					continue;
				}
				if (pendingIn) {
					shows = listed;
					again |= plug.modeSet(false, now);
				} else {
					app = false;
				}
				busy = now + 250;
				in = pendingIn;
			}
			if (again || (timer && now >= timer)) {
				again = false;
				publish();
			}
		}
	}
};

void plugNotices()
{
	// An ordinary resize: the unplug is taken at once, and the plug-in right behind it.
	{
		Display d;
		d.resize(1);
		d.run(300);
		check(d.in && d.shows == 1, "a resize shows its size");
		d.run(5000);
		check(d.unplugs == 1 && d.plugIns == 1, "by one unplug and one plug-in");
		check(d.plug.resting() && !d.timer, "after which nothing is asked again");
		check(d.plug.toldAgain == 0 && d.plug.untaken == 0, "nor was anything lost");
	}

	// An app's mode, and WindowServer at work as the window gets its size.
	for (const uint64_t busy : {10u, 300u, 1500u, 6000u, 15000u}) {
		Display d;
		d.app = true;
		d.busy = d.now + busy;
		d.resize(1);
		d.run(busy + 300);
		check(d.in && d.shows == 1, "a busy WindowServer takes the display out first");
	}

	// One at work for longer than an unplug is told keeps the display: the next size takes it out.
	{
		Display d;
		d.app = true;
		d.busy = d.now + 20000;
		d.resize(1);
		d.run(25000);
		check(d.in && d.shows == 0 && d.plug.untaken == 1, "the plug-in came first");
		d.resize(2);
		d.run(300);
		check(d.in && d.shows == 2, "the next size takes the display out again");
		check(d.unplugs == RgfxPlugNotices::kUnplugTells + 1, "by one unplug");
	}

	// A drag: the newest size, no wait on a wait, and the sizes between dropped.
	for (const uint32_t spacing : {7u, 17u, 25u, 50u, 120u}) {
		Display d;
		d.app = true;
		for (uint32_t i = 1; i <= 40; i++) {
			d.resize(i);
			d.run(spacing);
		}
		d.run(800);
		check(d.in && d.shows == 40, "a drag ends at its last size");
		check(d.plugIns <= 2 + 40 * spacing / 250, "the sizes out of date are not told");
		d.run(5000);
		check(d.plug.resting() && !d.timer && d.plug.untaken == 0, "and nothing is left");
	}

	// Lost notices. The unplug's is told again within the time it has, the plug-in's until it came.
	for (const uint32_t drops : {1u, 2u, 3u, 4u}) {
		Display d;
		d.app = true;
		d.drops = drops;
		d.resize(1);
		d.run((500u << drops) - 500 + 300);
		check(d.in && d.shows == 1, "a lost unplug is told again");
		check(d.plug.toldAgain == drops, "once for each lost");
	}
	for (const uint32_t drops : {1u, 3u, 5u}) {
		Display d;
		d.resize(1);
		d.drops = drops;
		d.run(63000);
		check(d.in && d.shows == 1, "a lost plug-in is told again");
		check(d.plugIns == drops + 1, "once for each lost");
	}

	// WindowServer hears nothing for longer than a plug-in is told again: the display comes back
	// once WindowServer asks for it, or with its next size.
	for (const bool resized : {false, true}) {
		Display d;
		d.resize(1);
		d.drops = 1000;
		d.run(130000);
		check(!d.in && d.plugIns == RgfxPlugNotices::kTells && !d.timer, "the repeats end");
		check(d.plug.untaken == 1, "and are counted");
		d.drops = 0;
		if (resized)
			d.resize(2);
		else if (d.plug.read(true, d.now))
			d.publish();
		d.run(1000);
		check(d.in && d.shows == (resized ? 2u : 1u), "the display is plugged in again");
	}

	// A size that comes while a plug-in is told again does not wait for the longest of its waits.
	{
		Display d;
		d.resize(1);
		d.drops = 4;
		d.run(20000);
		check(!d.in, "the plug-in is not taken yet");
		d.drops = 0;
		d.resize(2);
		d.run(RgfxPlugNotices::kTakenMs + 300);
		check(d.in && d.shows == 2, "a new size is told within 2 s");
	}

	// macOS 14 and 15, where WindowServer reads nothing: both at once, each once.
	{
		Display d;
		d.plug.reset(24);
		d.resize(1);
		d.run(300);
		check(d.in && d.shows == 1, "a resize shows its size");
		d.run(5000);
		check(d.unplugs == 1 && d.plugIns == 1 && d.plug.resting(), "by one unplug and one plug-in");
		check(!d.timer, "and nothing is told again");
	}

	// No WindowServer, as before it starts: the display is plugged in all the same, and its modes
	// are the newest for the one that comes.
	{
		Display d;
		d.runs = false;
		d.plug.reset(25);
		d.resize(1);
		d.run(RgfxPlugNotices::kTakenMs + 1);
		check(d.plugged && d.listed == 1, "an unplug no one takes ends");
		d.resize(2);
		d.run(RgfxPlugNotices::kTakenMs + 1);
		check(d.plugged && d.listed == 2, "and the next size is listed within 2 s");
		d.run(200000);
		check(!d.timer, "the repeats end");
	}
}

} // namespace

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

	plugNotices();

	std::printf("modes_change_test: OK (%d checks)\n", checks);
	return 0;
}
