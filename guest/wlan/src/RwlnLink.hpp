/*
 * What macOS is told of the host's link, and when. Nothing here needs the kernel, so the native
 * tests run it (tests/link_test.cpp).
 *
 * The family by itself leaves a link that came up without a join of its own, within a millisecond.
 * So one of the host's own is told only once macOS has asked to join it, which the driver has it
 * do: a few times for each link and never more, or the two would go round for good. And the family
 * panics on a link that comes up between its leave and that link's end, so the end is told first,
 * and at once.
 *
 * macOS leaves by itself again as a user logs in, more than once, in the words and with the reason
 * of a person's own disconnect, and as the machine wakes. So while the machine sleeps, and for a
 * while after a login or a wake, no leave of a link of the host's own is taken for a person's: it
 * ends in the driver, which offers the link again. The first after a login is waited for longer:
 * airportd leaves as the user's Wi-Fi agent gets to it, which every login has, and a machine that is
 * busy takes minutes to start the agent.
 */

#pragma once

#include <stdint.h>

struct RwlnLink {
	// How often macOS is made to ask for one link.
	static constexpr uint32_t kAsks = 8;
	// How long after a login, a wake or a leave of its own macOS may leave by itself, in ms, and how
	// long after the login or the wake at the most. At a login airportd looks at the link anew as the
	// user's Wi-Fi agent starts and at events of the sharing service. Two and three leaves were seen,
	// the last 6 s after the login on a fast machine and 24 s after it on a slow one, each at most
	// 13 s after the one before. Nothing bounds how many there are; the limit is so that a macOS that
	// will not have the link is not offered it for good.
	static constexpr uint64_t kSettleMs = 30000;
	static constexpr uint64_t kSettledMs = 120000;
	// How long the first leave after a login is waited for, from which the times above then count. It
	// came 2 to 12 s after the login in 25 logins, and 43 and 65 s after it on a machine short of
	// memory. A person who disconnects before it has come gets the link back once.
	static constexpr uint64_t kFirstMs = 600000;

	bool up;       // the host has a link that macOS has, or is to be told of
	bool told;     // macOS was told of it, and not of its end
	bool fromHost; // it is the host's own, not the answer to a join
	bool shown;    // macOS took it, by its own account
	bool leaving;  // macOS left it, and is owed its end
	bool wished;   // by somebody's wish, so the device's link is over for the guest
	uint32_t asked;   // how often macOS was made to ask for this link
	uint32_t session; // the login session at the console, 0 for none
	uint64_t settles; // until when a leave is taken for macOS's own
	uint64_t settled; // and what no leave puts that past
	uint64_t owed;    // until when macOS's first leave since the login is waited for; 0 once it came
	bool asleep;      // the machine sleeps or runs in the dark, where nobody clicks
	uint32_t spared;  // how many were

	// The device has a link, the answer to a join or not. One told again is as it was.
	void came(bool joined)
	{
		up = true;
		asked = 0;
		if (!told)
			fromHost = !joined;
	}
	// Whether macOS keeps the link it has as the device tells of one: the host moved to another access
	// point of the same network by itself. Told of an end, macOS would not wait for the other: within
	// half a second it joins any other network it has saved, and takes the host there.
	bool stays(bool joined, bool sameNetwork) const
	{
		return told && !leaving && !joined && sameNetwork;
	}
	// Whether macOS is to be told of it.
	bool due() const { return up && !told; }
	// Whether macOS is to be made to ask for it once more, which this counts.
	bool ask()
	{
		if (!due() || asked == kAsks)
			return false;
		asked++;
		return true;
	}
	// macOS was told of its end.
	void ended() { told = shown = leaving = false; }

	// The login session at the console now, a number that also changes as its login is done: another
	// one is a login, a step of one, or a switch of users. True where it is another.
	bool consoleIs(uint32_t id, uint64_t now)
	{
		if (id == session)
			return false;
		session = id;
		settle(now);
		owed = id != 0 ? now + kFirstMs : 0;
		if (id == 0)
			settles = 0;
		return true;
	}
	// The machine is on its way to sleep. macOS may leave before the word of the wake is here.
	void slept() { asleep = true; }
	// The machine woke at `at`.
	void woke(uint64_t at)
	{
		asleep = false;
		settle(at);
	}
	void settle(uint64_t at)
	{
		settles = at + kSettleMs;
		settled = at + kSettledMs;
	}

	// macOS leaves, with or without a join under way. Whether that is anybody's wish, which the
	// host's station is to hear: it would keep the host's connection from the guest for a leave of
	// the family's own, or macOS's at a login.
	bool leave(bool joining, uint64_t now)
	{
		leaving = told;
		wished = joining || (told && (shown || !fromHost));
		if (wished && !joining && fromHost && (asleep || now < settles || now < owed)) {
			if (now < owed)
				settled = now + kSettledMs;
			owed = 0;
			asked = 0; // a link that came up again, to macOS
			settles = now + kSettleMs < settled ? now + kSettleMs : settled;
			spared++;
			wished = false;
		}
		return wished;
	}
	// The driver's next pass: whether macOS is owed the end of what it left.
	bool ends()
	{
		if (!leaving)
			return false;
		leaving = false;
		if (wished)
			up = false; // else the host has it still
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
