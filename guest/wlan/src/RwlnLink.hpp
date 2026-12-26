/*
 * What macOS is told of the host's link, and when. Nothing here needs the kernel, so the native
 * tests run it (tests/link_test.cpp).
 *
 * The family by itself leaves a link that came up without a join of its own, within a millisecond.
 * So one of the host's own is told only once macOS has asked to join it, which the driver has it
 * do. And the family panics on a link that comes up between its leave and that link's end, so the
 * end is told first, and at once.
 *
 * No leave of a link of the host's own takes it out of the guest: it ends in the driver, which
 * offers the link again. macOS leaves such a link by itself, in the words and with the reason of a
 * person's own disconnect, before any automatic join it starts: as a user logs in, as the machine
 * wakes, as a network is saved, and as a sound was played on a Bluetooth headset. Nothing tells
 * those from a person's leave. Wi-Fi turned off is how a person has the guest stay off the host's
 * network, and a join of another network how they have it go elsewhere. A link the guest joined is
 * the guest's: any leave ends it.
 */

#pragma once

#include <stdint.h>

#include "abi/Release.h"

struct RwlnLink {
	// How long after a link of the host's is due macOS is made to ask for it, in ms: the first time,
	// and longer after each leave that came before the last link had stood for kStoodMs. A leave
	// starts an automatic join in macOS, which leaves again where the link is back while it runs. That
	// is over within 0.5 s on a fast machine, and took up to 7 s on one short of CPUs, which left 23
	// times in a row where each leave was answered after 0.5 s. A leave ahead of a join of another
	// network has that join behind it within 0.11 s, before the first of these is over. The last one
	// goes on for good: a link macOS keeps leaving is offered twice a minute.
	static constexpr uint32_t kBackAfter[] = {500, 1000, 2000, 4000, 8000, 16000, 30000};
	// How long a link stands before a leave of it is no part of the ones before, in ms. At a login the
	// leaves came at most 29 s after the link was back.
	static constexpr uint64_t kStoodMs = 30000;
	// How long after each try for one link the next one comes, in ms, and the last one time and again.
	static constexpr uint32_t kAskAfter[] = {500, 1500, 3000, 6000, 12000, 20000, 30000, 60000};

	bool up;       // the host has a link that macOS has, or is to be told of
	bool told;     // macOS was told of it, and not of its end
	bool fromHost; // it is the host's own, not the answer to a join
	bool shown;    // macOS took it, by its own account
	bool leaving;  // macOS left it, and is owed its end
	uint32_t asked;  // how often macOS was made to ask for this link
	uint32_t inARow; // how many leaves in a row were answered with the link
	uint32_t spared; // and how many in all
	uint64_t since;  // when macOS was told of the link
	uint8_t host[6]; // the access point the host was on last, where macOS has the one it joined
#if RWLN_MACOS < 15
	// macOS left the link it was last told of, for whatever cause, so its end is no surprise to it.
	bool parted;
#endif
#if RWLN_SAYS_CHANNEL
	// AWDL was told of the link's channel, is to be told that the link is gone, and of the channel of
	// the one there is (channelMoved).
	bool channelSaid, channelGone, channelDue;
#endif

	// The device has a link, the answer to a join or not. One told again is as it was.
	void came(bool joined)
	{
		if (!up)
			inARow = 0; // the host's Wi-Fi was away, or off for the guest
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
	// The device tells where the host is: whether that is not where it was last. A way back to where
	// the guest joined is a move too.
	bool movesTo(const uint8_t bssid[6])
	{
		bool moves = false;
		for (int i = 0; i < 6; i++) {
			moves |= host[i] != bssid[i];
			host[i] = bssid[i];
		}
		return moves;
	}
	// Whether macOS is to be told of it.
	bool due() const { return up && !told; }
	// macOS is to be made to ask for it, which this counts: in how many ms, 0 where it is not due.
	// No try is made while Wi-Fi is off or a join runs, which is the interface's to see to.
	uint32_t ask()
	{
		if (!due())
			return 0;
		const uint32_t n = asked++;
		if (n == 0)
			return at(kBackAfter, inARow == 0 ? 0 : inARow - 1);
		return at(kAskAfter, n);
	}
	template <uint32_t N> static constexpr uint32_t at(const uint32_t (&waits)[N], uint32_t n)
	{
		return waits[n < N ? n : N - 1];
	}
	// macOS is told of it.
	void tells(uint64_t now)
	{
		told = true;
		since = now;
#if RWLN_MACOS < 15
		parted = false;
#endif
#if RWLN_SAYS_CHANNEL
		channelDue = true;
#endif
	}
	// macOS was told of its end.
	void ended()
	{
		told = shown = leaving = false;
#if RWLN_SAYS_CHANNEL
		channelGone |= channelSaid;
		channelSaid = channelDue = false;
#endif
	}
#if RWLN_SAYS_CHANNEL
	// AWDL on macOS 14.8.9 and 13.7.8 reads the network's channel as it starts and as a link ends, and
	// not as one comes up. Wi-Fi turned on starts it 0.5 s ahead of the link, so that it went by no
	// network from then on. So the family is told the channel of each link, and that of the network
	// the host moved to. It passes on only a number that is not the last one, so it is told 0 for a
	// link that ended. The driver's next pass says both, in this order, where no call of macOS's is
	// under way; each of these is true once.
	void channelMoved() { channelDue = told; }
	bool saysNoChannel()
	{
		const bool says = channelGone;
		channelGone = false;
		return says;
	}
	bool saysChannel()
	{
		const bool says = channelDue;
		channelSaid |= says;
		channelDue = false;
		return says;
	}
#endif

	// macOS leaves, with or without a join under way. Whether the host's station is to hear of it: a
	// join under way ends, and so does a link the guest joined. The host's own is macOS's again after
	// a while.
	bool leave(bool joining, uint64_t now)
	{
		leaving = told;
#if RWLN_MACOS < 15
		parted = true;
#endif
		if (told && fromHost) {
			if (now - since >= kStoodMs)
				inARow = 0;
			inARow++;
			spared++;
			asked = 0; // a link that came up again, to macOS
		}
		return joining || (told && !fromHost);
	}
	// The driver's next pass: whether macOS is owed the end of what it left.
	bool ends()
	{
		if (!leaving)
			return false;
		leaving = false;
		if (!fromHost)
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
