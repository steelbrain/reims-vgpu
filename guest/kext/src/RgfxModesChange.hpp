// RgfxModesChange: when the arm64e kext publishes a display again after a change of its modes
// (ReimsGraphics::republishMobileDisplay). Header-only and free of the kernel's headers, so its
// native test (tests/modes_change_test.cpp) builds it as the kext does.
//
// Every DISPLAYS answer lists every display: a refresh's, which a DISPLAY_CHANGED asked for, and
// those of a head's own start. A change any of them brings is owed to the processes until the
// display is published again, whichever answer brought it, and however many bring none after it.
// The display is published again at a refresh's answer, but not before the display class's start
// has returned: that start makes the gate the class tells its clients in. A change that comes
// before then stays owed, and the start's end takes it.
//
// The refresh's answer runs on the device's work loop and the start on a thread of its own, so
// each writes its word before it reads the other's (sequentially consistent): one of them takes a
// change that comes as the start ends, and never both.
//
// A list published short (rgfxMobileWithheldTiming) is followed by the whole one, but not before
// WindowServer has settled on a mode. It sets several for one change: QuartzCore the start timing's
// as it reads the list, and SkyLight its own pick some milliseconds later, the mode the display
// showed among them where the list has it again by then (measured on macOS 27.3: a display went back
// to the withheld mode and stayed at it). So each set puts the whole list off anew.
//
// Our own code.
#ifndef RGFX_MODES_CHANGE_HPP_
#define RGFX_MODES_CHANGE_HPP_

#include <stdint.h>

// How long after WindowServer's last set of a mode the whole list follows a short one, in
// milliseconds.
constexpr uint32_t kRgfxWholeListMs = 1000;

// Atomic.
struct RgfxModesChange {
	// A list changed the display's modes or scale, and it was not published since.
	bool owed;
	// The class's start returned, and the display's stop has not begun.
	bool up;
	// The publish the caller makes next is of a change, and not of the whole list after one
	// published short (rgfxMobileWithheldTiming).
	bool fresh;
	// The list last published was short, and the whole one is still to follow.
	bool cut;

	// The display's start, before it publishes the modes it has: nothing owed.
	void reset()
	{
		__atomic_store_n(&owed, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&up, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&fresh, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&cut, false, __ATOMIC_SEQ_CST);
	}
	// A list was taken, which changed the display's modes or scale where `changed`.
	void listed(bool changed)
	{
		if (changed)
			__atomic_store_n(&owed, true, __ATOMIC_SEQ_CST);
	}
	// A refresh's answer was taken: whether the caller publishes the display again now.
	bool refreshed()
	{
		return __atomic_load_n(&up, __ATOMIC_SEQ_CST) && take();
	}
	// The class's start returned: whether the caller publishes the display again now.
	bool started()
	{
		__atomic_store_n(&up, true, __ATOMIC_SEQ_CST);
		return take();
	}
	// The display is published again: whether for a change, once for each that `refreshed` or
	// `started` answered, and one for those that came together.
	bool publishing() { return __atomic_exchange_n(&fresh, false, __ATOMIC_SEQ_CST); }
	// Whether the next publish is of a change.
	bool changed() const { return __atomic_load_n(&fresh, __ATOMIC_SEQ_CST); }
	// A list was published, short of a mode or whole.
	void published(bool isShort) { __atomic_store_n(&cut, isShort, __ATOMIC_SEQ_CST); }
	// WindowServer set a mode: how long from now the whole list is to be published, in
	// milliseconds, in place of any time an earlier set gave it. 0: none is to follow.
	uint32_t modeSet() const
	{
		return __atomic_load_n(&cut, __ATOMIC_SEQ_CST) ? kRgfxWholeListMs : 0;
	}
	// The display's stop begins: it is published again no more.
	void stopped()
	{
		__atomic_store_n(&up, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&cut, false, __ATOMIC_SEQ_CST);
	}

  private:
	bool take()
	{
		if (!__atomic_exchange_n(&owed, false, __ATOMIC_SEQ_CST))
			return false;
		__atomic_store_n(&fresh, true, __ATOMIC_SEQ_CST);
		return true;
	}
};

// The two hot-plug notices that tell a change of an only display's modes, unplugged and plugged in
// again, and when each is told (ReimsGraphics::republishMobileDisplay).
//
// WindowServer has to take the one before it is told the other, or a busy WindowServer, as it is
// for some 0.3 s after each mode set, puts the plug-in in the unplug's place and never takes the
// display out. A mode an app had set, a game leaving full screen among them, then stayed: a window
// enlarged from 1280 x 720 to 1920 x 1080 left the guest at 1280 x 720 or at 960 x 540 HiDPI
// (measured on macOS 26.6.2 and 27.3). WindowServer reads whether the display is plugged in
// (get_digital_out_state) as it takes the display out or in, and not where a notice finds it that
// way already (measured on both). After a plug-in it then sets a mode, and is at work on the display for some 0.25 s more: an unplug told as it takes the
// plug-in leaves the display neither in nor out.
//
// Where the device no longer lists the mode it sets, as in a drag, whose next size is there by
// then, the set fails and WindowServer gives the display up: it takes no unplug of it any more, and
// takes it again at the next plug-in (measured on macOS 27.3). That one is told without waiting for
// the unplug before it to be taken.
//
// The class sends its notices so that one is dropped where WindowServer's queue has no room for it
// (kIOUserNotifyOptionCanDrop, read from the class on macOS 27.0), and a display whose plug-in was
// dropped stayed away from WindowServer for good, its picture standing still. So a notice that is
// not taken is told again; one told twice is taken once. An unplug is told again after
// kUnplugAgainMs and then after twice as long each time, kUnplugTells times in all, as a guest's
// WindowServer was at work for 2.8 s at once 75 s after its start (measured on macOS 26.6.2). Then
// the display is plugged in all the same, and the next change takes it out first again. Where no
// one has read the state yet, as before WindowServer runs, kUnreadTells do. A plug-in is told again after kTakenMs and then after twice as long each time, kTells times in all, and from
// then on once more where WindowServer reads the state or the display's modes change.
//
// The WindowServer of macOS 14 and 15 reads the state at no notice (measured on 14.6.1 and 15.6.1).
// There the plug-in follows the unplug a millisecond later and neither is told again, as a plug-in
// told twice is a display plugged in twice to it.
//
// Changes that come during a wait are told together after it, with the modes the device lists by
// then: a size of a drag that is out of date by then is never published, and no wait follows
// another for it.
//
// The caller holds a lock around each call.
struct RgfxPlugNotices {
	enum Step : uint8_t { kNone, kUnplug, kPlugIn };

	// How long an unplug not taken waits before it is told again.
	static constexpr uint32_t kUnplugAgainMs = 500;
	// How often an unplug is told at most: for 15.5 s, and where no one reads the state for 1.5 s.
	static constexpr uint32_t kUnplugTells = 5, kUnreadTells = 2;
	// How long a plug-in waits before it is told again.
	static constexpr uint32_t kTakenMs = 2000;
	// How long it is at work on the display after the plug-in's last mode set.
	static constexpr uint32_t kSettledMs = 250;
	// How often a plug-in is told at most: for some 62 s.
	static constexpr uint32_t kTells = 6;

	enum State : uint8_t { kRest, kOut, kIn, kLost };
	State state;
	// WindowServer took the notice, and is done with a plug-in at doneAt.
	bool taken;
	// The mode WindowServer set after the plug-in was refused: it gave the display up.
	bool givenUp;
	// The display was taken out before it was plugged in again, and not plugged in untaken.
	bool out;
	// This release's WindowServer reads the state as it takes a notice.
	bool reads;
	// Someone read whether the display is plugged in since its start.
	bool isRead;
	uint32_t tells;
	uint64_t toldAt;
	uint64_t againAt;
	uint64_t doneAt;
	// Since the display's start: the notices told again, and those never taken.
	uint32_t toldAgain;
	uint32_t untaken;

	// The display's start, on a kernel of major version `kernelMajor`: 25 is macOS 26's.
	void reset(int kernelMajor)
	{
		*this = RgfxPlugNotices{};
		reads = kernelMajor >= 25;
	}
	bool resting() const { return state == kRest; }

	// WindowServer read whether the display is plugged in, and was answered `in`; and it set a mode
	// of the display, or was `refused` it: whether `next` is to be asked now.
	bool read(bool in, uint64_t now)
	{
		isRead = true;
		if (state == kRest || (state != kLost && in != (state == kIn)) || taken)
			return false;
		taken = true;
		doneAt = now + kTakenMs;
		return true;
	}
	bool modeSet(bool refused, uint64_t now)
	{
		if (state != kIn || !taken)
			return false;
		givenUp = refused;
		doneAt = now + kSettledMs;
		return true;
	}

	// The notice to tell at `now`, as the display is `plugged` in and its modes `changed` since
	// they were last published, and in how many milliseconds to ask again (`wait`; 0: not before
	// the next change, read or mode set).
	Step next(bool changed, bool plugged, uint64_t now, uint32_t *wait)
	{
		*wait = 0;
		switch (state) {
		case kOut: {
			out = taken;
			if (taken)
				return plugIn(now, wait);
			if (now < againAt)
				return until(againAt, now, wait, kNone);
			if (tells == (isRead ? kUnplugTells : kUnreadTells)) {
				untaken++;
				return plugIn(now, wait);
			}
			toldAgain++;
			return tell(kOut, static_cast<uint64_t>(kUnplugAgainMs) << tells, now, wait);
		}
		case kIn: {
			if (taken) {
				if (now < doneAt)
					return until(doneAt, now, wait, kNone);
				if (givenUp)
					return unplugUntaken(now, wait);
				state = kRest;
				break;
			}
			if (changed && !out)
				break;
			// Told again no later than kTakenMs after the last one where the modes changed since.
			const uint64_t due = changed && toldAt + kTakenMs < againAt ? toldAt + kTakenMs : againAt;
			if (now < due)
				return until(due, now, wait, kNone);
			if (tells == kTells) {
				untaken++;
				state = kLost;
				return kNone;
			}
			toldAgain++;
			return tell(kIn, static_cast<uint64_t>(kTakenMs) << tells, now, wait);
		}
		case kLost:
			if (changed && !out)
				break;
			return changed || taken ? plugIn(now, wait) : kNone;
		case kRest:
			break;
		}
		if (!plugged) {
			out = true;
			return plugIn(now, wait);
		}
		if (!changed)
			return kNone;
		if (!reads)
			return unplugUntaken(now, wait);
		tells = 0;
		return tell(kOut, kUnplugAgainMs, now, wait);
	}

  private:
	static Step until(uint64_t at, uint64_t now, uint32_t *wait, Step step)
	{
		*wait = static_cast<uint32_t>(at - now);
		return step;
	}
	Step tell(State told, uint64_t again, uint64_t now, uint32_t *wait)
	{
		state = told;
		taken = false;
		givenUp = false;
		tells++;
		toldAt = now;
		againAt = now + again;
		return until(againAt, now, wait, told == kOut ? kUnplug : kPlugIn);
	}
	// An unplug no one will read, and the plug-in right behind it.
	Step unplugUntaken(uint64_t now, uint32_t *wait)
	{
		tells = 0;
		const Step unplug = tell(kOut, 1, now, wait);
		taken = true;
		return unplug;
	}
	Step plugIn(uint64_t now, uint32_t *wait)
	{
		if (!reads) {
			state = kRest;
			return kPlugIn;
		}
		tells = 0;
		return tell(kIn, kTakenMs, now, wait);
	}
};

#endif // RGFX_MODES_CHANGE_HPP_
