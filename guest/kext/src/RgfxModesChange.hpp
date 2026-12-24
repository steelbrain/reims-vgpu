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
// Our own code.
#ifndef RGFX_MODES_CHANGE_HPP_
#define RGFX_MODES_CHANGE_HPP_

// Atomic.
struct RgfxModesChange {
	// A list changed the display's modes or scale, and it was not published since.
	bool owed;
	// The class's start returned, and the display's stop has not begun.
	bool up;
	// The publish the caller makes next is of a change, and not of the whole list after one
	// published short (rgfxMobileWithheldTiming).
	bool fresh;

	// The display's start, before it publishes the modes it has: nothing owed.
	void reset()
	{
		__atomic_store_n(&owed, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&up, false, __ATOMIC_SEQ_CST);
		__atomic_store_n(&fresh, false, __ATOMIC_SEQ_CST);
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
	// The display's stop begins: it is published again no more.
	void stopped() { __atomic_store_n(&up, false, __ATOMIC_SEQ_CST); }

  private:
	bool take()
	{
		if (!__atomic_exchange_n(&owed, false, __ATOMIC_SEQ_CST))
			return false;
		__atomic_store_n(&fresh, true, __ATOMIC_SEQ_CST);
		return true;
	}
};

#endif // RGFX_MODES_CHANGE_HPP_
