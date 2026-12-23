/*
 * What macOS is told of the host's link, and when. Nothing here needs the kernel, so the native
 * tests run it (tests/link_test.cpp).
 *
 * The family by itself leaves a link that came up without a join of its own, within a millisecond.
 * So a link that macOS left is not told again by itself, or the two would go round for good: only
 * a new one from the device is. And the family panics on a link that comes up between its leave
 * and that link's end, so the end is told first, and at once.
 */

#pragma once

struct RwlnLink {
	bool up;       // the host has a link that macOS has or is to be told of
	bool told;     // macOS was told of it, and not of its end
	bool fromHost; // it is the host's own, not the answer to a join
	bool shown;    // macOS took it, by its own account
	bool leaving;  // macOS left it, and is owed its end

	// The device has a link, the answer to a join or not. One told again is as it was.
	void came(bool joined)
	{
		up = true;
		if (!told)
			fromHost = !joined;
	}
	// Whether macOS is to be told of it.
	bool due() const { return up && !told; }
	// macOS was told of its end.
	void ended() { told = shown = leaving = false; }

	// macOS leaves, with or without a join under way. Whether that is anybody's wish, which the
	// host's station is to hear: it would keep the host's connection from the guest for a leave of
	// the family's own.
	bool leave(bool joining)
	{
		leaving = told;
		return joining || (told && (shown || !fromHost));
	}
	// The driver's next pass: whether macOS is owed the end of what it left.
	bool ends()
	{
		if (!leaving)
			return false;
		leaving = up = false;
		return told;
	}

	// macOS says that it has a link: true the first time for one of the host's own.
	bool taken()
	{
		if (!told || shown)
			return false;
		shown = true;
		return fromHost;
	}
};
