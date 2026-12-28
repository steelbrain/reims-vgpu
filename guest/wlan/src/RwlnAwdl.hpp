// Parts follow mt7925-macos-wifi. Copyright (c) 2026 thanhnndev and contributors. abi/NOTICE says
// which parts, and has the licence text.
/*
 * AWDL, the link between nearby Apple devices that AirDrop uses, as macOS and the device's wire
 * (reims_wlan_wire.h) have it. macOS runs the protocol: it takes in what is heard of others, holds
 * the election and makes the contents of its own frames. An adapter keeps the clock of the windows,
 * sends the frames in them and hears.
 *
 * Here are the blocks of macOS's requests and messages, and the clock as the guest follows it.
 * Offsets are of macOS 26.7 and 15.8 on x86-64, and 26.6 on arm64. A window is 65536 microseconds long and 16 are a
 * round; macOS numbers quarters of one, in 16 bits.
 *
 * Nothing here needs the kernel, so the native tests run it (tests/awdl_test.cpp).
 */

#pragma once

#include "RwlnPayloads.hpp"

// --- The requests -------------------------------------------------------------------------------

// How much of each block is read and written.
static constexpr size_t kRwlnAwdlEnabledSize = 0x0c, kRwlnAwdlMasterChannelSize = 0x08,
                        kRwlnAwdlSyncStateSize = 0x18, kRwlnAwdlElectionSize = 0x24,
                        kRwlnAwdlSequenceSize = 0x190;
static constexpr size_t kRwlnAwdlSequenceEntries = 0x0c, kRwlnAwdlEntrySize = 0x0c;
static_assert(kRwlnAwdlSequenceEntries + RWL_AWDL_WINDOWS * kRwlnAwdlEntrySize <=
                  kRwlnAwdlSequenceSize,
              "a round's channels do not fit their block");

// How long after the host could not have AWDL on, or the device refused its side, it is asked again,
// in ms: longer after each time in a row before.
inline uint32_t rwlnAwdlAgainMs(uint32_t before) { return 5000u << (before < 4 ? before : 4); }

inline bool rwlnAwdlEnabled(const void *data) { return rwlnGet<uint32_t>(data, 8) != 0; }
inline void rwlnPutAwdlEnabled(void *data, bool on)
{
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, 0);
	rwlnPut<uint32_t>(data, 8, on);
}

// A channel by macOS's number and flags (rwlnChannelFlags).
inline RwlAwdlChannel rwlnAwdlChannel(uint32_t channel, uint32_t flags)
{
	RwlAwdlChannel made = {};
	if (channel == 0 || channel > 0xff)
		return made;
	made.channel = static_cast<uint8_t>(channel);
	made.band = flags & 0x2000 ? RWL_BAND_6 : flags & 0x10 ? RWL_BAND_5 : RWL_BAND_2;
	if (!(flags & 0x2018) && channel > 14)
		made.band = RWL_BAND_5;
	made.width = flags & 0x400 ? 80 : flags & 0x4 ? 40 : 20;
	return made;
}

// Those flags of a channel whose width counts for nothing: a frame is heard on 20 MHz.
inline uint32_t rwlnAwdlFlags(const RwlAwdlChannel &at)
{
	return at.channel == 0       ? 0
	       : at.band == RWL_BAND_6 ? 0x2002
	       : at.band == RWL_BAND_5 ? 0x12
	                               : 0x0a;
}

// The channel sequence, one entry a window: a round takes the first 16, and fewer come
// round sooner. The master's channel, which the request after this one names, stays as it is.
inline bool rwlnReadAwdlSequence(const void *data, RwlAwdlSequence &sequence)
{
	const uint32_t entries = rwlnGet<uint8_t>(data, 5);
	if (entries == 0 ||
	    kRwlnAwdlSequenceEntries + entries * kRwlnAwdlEntrySize > kRwlnAwdlSequenceSize)
		return false;
	// Not 0: `entries`, asked above.
	for (uint32_t i = 0; i < RWL_AWDL_WINDOWS; i++) {
		const size_t at = kRwlnAwdlSequenceEntries + i % entries * kRwlnAwdlEntrySize;
		sequence.windows[i] =
		    rwlnAwdlChannel(rwlnGet<uint32_t>(data, at + 4), rwlnGet<uint32_t>(data, at + 8));
	}
	return true;
}

// Whose clock the guest follows. macOS gives the state of a master for one it has elected too, so
// that a master of another address makes the guest its slave.
inline bool rwlnReadAwdlState(const void *data, const uint8_t self[6], RwlAwdlRole &role)
{
	static const uint8_t kNone[6] = {};
	const auto *master = static_cast<const uint8_t *>(data) + 8;
	const uint32_t state = rwlnGet<uint32_t>(data, 4);
	if (state < 1 || state > 3)
		return false;
	const bool other = memcmp(master, kNone, 6) != 0 && memcmp(master, self, 6) != 0;
	role.role = other ? RWL_AWDL_SLAVE : RWL_AWDL_MASTER;
	memcpy(role.master, other ? master : self, 6);
	return true;
}
// The election as it stands: the master at the top of the tree, and both metrics.
inline void rwlnReadAwdlElection(const void *data, RwlAwdlRole &role)
{
	role.flags = rwlnGet<uint8_t>(data, 0x10);
	role.election = rwlnGet<uint16_t>(data, 0x12);
	role.depth = rwlnGet<uint8_t>(data, 0x14);
	memcpy(role.top, static_cast<const uint8_t *>(data) + 0x16, 6);
	role.top_metric = rwlnGet<uint32_t>(data, 0x1c);
	role.metric = rwlnGet<uint32_t>(data, 0x20);
}

// The records of a frame a request points to. An action header ahead of them, which the host writes,
// is left out.
struct RwlnAwdlRecords {
	const uint8_t *bytes;
	uint32_t length; // 0: none
	bool good;
};
inline RwlnAwdlRecords rwlnAwdlRecords(const uint8_t *bytes, uint32_t length, uint32_t most)
{
	static constexpr uint32_t kHeader = 16;
	static const uint8_t kAction[] = {0x7f, 0x00, 0x17, 0xf2, 0x08};
	if (!bytes || length == 0)
		return {nullptr, 0, true};
#ifdef KERNEL
	// The family's own memory, never a program's.
	if (!(reinterpret_cast<uint64_t>(bytes) >> 63))
		return {nullptr, 0, false};
#endif
	if (length > kHeader && length <= most + kHeader && memcmp(bytes, kAction, sizeof(kAction)) == 0) {
		bytes += kHeader;
		length -= kHeader;
	}
	if (length > most)
		return {nullptr, 0, false};
	return {bytes, length, true};
}
inline RwlnAwdlRecords rwlnAwdlTemplate(const void *data)
{
	return rwlnAwdlRecords(rwlnGet<const uint8_t *>(data, 8), rwlnGet<uint32_t>(data, 4),
	                       RWL_AWDL_TEMPLATE_MAX);
}
// Those of a master indication frame, which it asks for once or repeated.
inline RwlnAwdlRecords rwlnAwdlIndication(const void *data)
{
	return rwlnAwdlRecords(rwlnGet<const uint8_t *>(data, 0x30), rwlnGet<uint16_t>(data, 0x28),
	                       RWL_AWDL_RECORDS_MAX);
}
static constexpr uint8_t kRwlnAwdlIndication = 3; // that frame's subtype
static constexpr uint32_t kRwlnAwdlPeriod = 448;  // the synchronisation frame's, in TU: 7 windows
inline uint32_t rwlnAwdlOffset(const void *data) { return rwlnGet<uint32_t>(data, 0x0c); }
inline uint32_t rwlnAwdlWindows(const void *data) { return rwlnGet<uint32_t>(data, 0x10); }
// Whom it is for, where it is for one.
inline const uint8_t *rwlnAwdlPeer(const void *data, const uint8_t self[6])
{
	static const uint8_t kNone[6] = {};
	const uint8_t *const peer = static_cast<const uint8_t *>(data) + 0x04;
	const bool one = !(peer[0] & 1) && memcmp(peer, kNone, 6) != 0 && memcmp(peer, self, 6) != 0;
	return one ? peer : nullptr;
}

// --- The messages -------------------------------------------------------------------------------

static constexpr uint32_t kRwlnAwdlWindowStart = 0x29, kRwlnAwdlWindowEnd = 0x2b,
                          kRwlnAwdlAddress = 0x3b, // the interface's new one, 6 bytes
                          kRwlnAwdlSent = 0x45;
static constexpr size_t kRwlnAwdlWindowStartSize = 0x24, kRwlnAwdlWindowEndSize = 0x28,
                        kRwlnAwdlSentSize = 0x40;

inline uint32_t rwlnBigEndian(uint32_t value) { return __builtin_bswap32(value); }

inline void rwlnPutAwdlWindowStart(void *data, uint32_t window, uint32_t start,
                                   const RwlAwdlRole &role, const RwlAwdlChannel &at)
{
	memset(data, 0, kRwlnAwdlWindowStartSize);
	auto *bytes = static_cast<uint8_t *>(data);
	rwlnPut<uint32_t>(data, 0x00, window * 4 & 0xffff);
	rwlnPut<uint32_t>(data, 0x04, role.role);
	memcpy(bytes + 0x08, role.master, 6);
	memcpy(bytes + 0x0e, role.top, 6);
	rwlnPut<uint32_t>(data, 0x14, rwlnBigEndian(start));
	rwlnPut<uint32_t>(data, 0x18, 1);
	rwlnPut<uint32_t>(data, 0x1c, at.channel);
	rwlnPut<uint32_t>(data, 0x20, rwlnAwdlFlags(at));
}
inline void rwlnPutAwdlWindowEnd(void *data, uint32_t end)
{
	memset(data, 0, kRwlnAwdlWindowEndSize);
	rwlnPut<uint32_t>(data, 0x04, rwlnBigEndian(end));
}
inline void rwlnPutAwdlSent(void *data, const uint8_t peer[6], bool heard)
{
	memset(data, 0, kRwlnAwdlSentSize);
	memcpy(data, peer, 6);
	rwlnPut<uint8_t>(data, 6, !heard);
}

#if RWLN_AWDL_TELLS_PEERS
// A peer that macOS wants in the adapter's list of them, or out of it: a request names one. macOS 13,
// 12 and 11 send the peer nothing until a message says that it is there, and do not ask for it again
// until one says that it is gone. macOS 26 waits for the message only where it is to send its screen
// to the peer: for 3 seconds, and without it asks nothing of the peer and gives up.
struct RwlnAwdlPeer {
	uint32_t done; // what the message says: added or removed, 0 for neither
	uint8_t address[6];
};
static constexpr uint32_t kRwlnAwdlPeerDone = 0x33;
static constexpr size_t kRwlnAwdlPeerDoneSize = 0x1d0;
// As the request has them. macOS 13 asks with the first number until one was taken, and with the
// second from then on; the others with the second alone.
static constexpr uint32_t kRwlnAwdlPeerFirst = 0, kRwlnAwdlPeerAdd = 6, kRwlnAwdlPeerRemove = 2;
static constexpr uint32_t kRwlnAwdlPeerAdded = 1, kRwlnAwdlPeerRemoved = 3;
inline RwlnAwdlPeer rwlnReadAwdlPeer(const void *data)
{
	const uint32_t what = rwlnGet<uint32_t>(data, 0x04);
	RwlnAwdlPeer peer = {};
	const bool add = what == kRwlnAwdlPeerFirst || what == kRwlnAwdlPeerAdd;
	peer.done = add ? kRwlnAwdlPeerAdded : what == kRwlnAwdlPeerRemove ? kRwlnAwdlPeerRemoved : 0;
	memcpy(peer.address, static_cast<const uint8_t *>(data) + 0x08, 6);
	return peer;
}
// It reads no more of the message than these.
inline void rwlnPutAwdlPeerDone(void *data, const RwlnAwdlPeer &peer)
{
	memset(data, 0, kRwlnAwdlPeerDoneSize);
	rwlnPut<uint32_t>(data, 0x00, 1);
	rwlnPut<uint32_t>(data, 0x04, peer.done);
	memcpy(static_cast<uint8_t *>(data) + 0x08, peer.address, 6);
}

// Those asked for and not told of yet, in their order. macOS notes only once its request has
// returned that it waits for the message, so none is told of inside one.
struct RwlnAwdlPeers {
	static constexpr uint32_t kMost = 32;
	uint32_t asked, added, removed; // in all; the last two are of those told of

	uint32_t waiting() const { return asked - added - removed; }
	bool ask(const RwlnAwdlPeer &peer) // false: no room for it
	{
		if (waiting() == kMost)
			return false;
		waits[asked++ % kMost] = peer;
		return true;
	}
	bool next(RwlnAwdlPeer &peer)
	{
		if (waiting() == 0)
			return false;
		peer = waits[(added + removed) % kMost];
		(peer.done == kRwlnAwdlPeerAdded ? added : removed)++;
		return true;
	}

private:
	RwlnAwdlPeer waits[kMost];
};
#endif

#if !RWLN_SKYWALK
// A frame that macOS 13, 12 and 11 give the adapter has AWDL's own header already: a length in the
// type's place, a SNAP header of Apple's, six bytes, and only then the type. The device takes a
// frame of Ethernet's, as later releases give it, and the host puts AWDL's header on. So this much
// is left out behind the two addresses: nothing of a frame without that header.
static constexpr uint32_t kRwlnAwdlHead = 30; // as much of a frame as this reads
inline uint32_t rwlnAwdlHeader(const uint8_t *head, size_t length)
{
	static const uint8_t kSnap[] = {0xaa, 0xaa, 0x03, 0x00, 0x17, 0xf2, 0x08, 0x00};
	return length >= kRwlnAwdlHead && memcmp(head + 14, kSnap, sizeof(kSnap)) == 0 ? 16 : 0;
}

// When to look again whether awdl0's link may come up, which nothing tells. An interface just enabled
// is ready within some milliseconds. One that macOS leaves enabled and down may stay so for hours, and
// is to cost an idle guest next to nothing.
struct RwlnAwdlLinkWait {
	static constexpr uint32_t kSoonMs = 10, kLaterMs = 1000;
	static constexpr uint64_t kSoonForUs = 1000000;
	uint32_t looks; // in all

	// `state` is what the link waits for as it stands: a change of it is a new wait.
	uint32_t againMs(uint32_t state, uint64_t nowUs)
	{
		looks++;
		if (!waits || state != last) {
			waits = true;
			last = state;
			since = nowUs;
		}
		return nowUs - since < kSoonForUs ? kSoonMs : kLaterMs;
	}
	void over() { waits = false; }

private:
	bool waits;
	uint32_t last;
	uint64_t since;
};
#endif

// Where and when an action frame was heard, which goes with its body. macOS makes a peer of its
// sender from about -70 dBm on, and takes 0 for one that cannot be reached: a radio that does not
// say how strong a signal was did receive the frame.
static constexpr size_t kRwlnAwdlHeardSize = 0x48;
static constexpr uint32_t kRwlnActionFrame = 12; // its kind
static constexpr int16_t kRwlnAwdlSignal = -70;
inline void rwlnPutAwdlHeard(void *data, const RwlAwdlFrame &frame)
{
	memset(data, 0, kRwlnAwdlHeardSize);
	memcpy(data, frame.from, 6);
	rwlnPut<uint32_t>(data, 0x0c, 1);
	rwlnPut<uint32_t>(data, 0x10, frame.channel.channel);
	rwlnPut<uint32_t>(data, 0x14, rwlnAwdlFlags(frame.channel));
	rwlnPut<int32_t>(data, 0x2c, frame.signal < 0 ? frame.signal : kRwlnAwdlSignal);
	rwlnPut<uint32_t>(data, 0x30, static_cast<uint32_t>(frame.time));
}

// Whether a body is an AWDL frame's, whose header macOS's reader needs there.
inline bool rwlnAwdlBody(const uint8_t *body, uint32_t length)
{
	static const uint8_t kAction[] = {0x7f, 0x00, 0x17, 0xf2, 0x08};
	return length >= 16 && length <= RWL_AWDL_BODY_MAX && memcmp(body, kAction, sizeof(kAction)) == 0;
}

// --- The windows' clock -------------------------------------------------------------------------

// What the host last said of its windows (RwlAwdlClock), on the guest's clock. Times are in
// microseconds.
struct RwlnAwdlClock {
	static constexpr uint32_t kWindow = 65536;
	bool known = false;
	uint64_t start = 0; // of window `window`, on the host's clock
	uint32_t window = 0;
	RwlAwdlChannel windows[RWL_AWDL_WINDOWS] = {};

	// The host's word, read at `now`. How late it was read is not known, so the least late of the last
	// few says how the two clocks lie.
	void take(const RwlAwdlClock &said, uint64_t now)
	{
		if (!known)
			heard = 0;
		lags[heard++ % kLags] = static_cast<int64_t>(now - said.now);
		start = said.start;
		window = said.window;
		memcpy(windows, said.windows, sizeof(windows));
		known = true;
	}
	void forget() { known = false; }

	// The host's clock at the guest's `now`.
	uint64_t at(uint64_t now) const
	{
		int64_t least = lags[0];
		for (uint32_t i = 1; i < kLags && i < heard; i++)
			least = lags[i] < least ? lags[i] : least;
		return now - static_cast<uint64_t>(least);
	}
	// The window that `time` on the host's clock is in, and when that one starts.
	uint32_t windowAt(uint64_t time) const { return window + static_cast<uint32_t>(since(time)); }
	uint64_t startAt(uint64_t time) const
	{
		return start + static_cast<uint64_t>(since(time) * static_cast<int64_t>(kWindow));
	}
	const RwlAwdlChannel &channel(uint32_t of) const { return windows[of % RWL_AWDL_WINDOWS]; }
	// What macOS is told of a window: its start on the channel the plan has there, where the host is on
	// that one. A radio that stays on one channel is on it in windows too that the plan leaves empty or
	// has on another. Told of one of those, macOS takes the plan for lost and sets its idle one.
	//
	// Some of its regular checks run only as the first, fifth, ninth or thirteenth window of a round
	// starts. Where the host serves the plan in none of the four, those that the plan leaves empty are
	// told of with no channel.
	//
	// That is for macOS 14 and newer, on x86-64. Else macOS is told of each window the host is somewhere
	// in: the other way has not run there.
	enum Told { kNothing, kServed, kEmpty };
	Told told(uint32_t of, const RwlAwdlSequence &plan) const
	{
		if constexpr (!RWLN_AWDL_KEEPS_PLAN)
			return channel(of).channel != 0 ? kServed : kNothing;
		if (serves(of, plan))
			return kServed;
		if (of % kChecks != 0 || plan.windows[of % RWL_AWDL_WINDOWS].channel != 0)
			return kNothing;
		bool planned = false;
		for (uint32_t i = 0; i < RWL_AWDL_WINDOWS; i++) {
			if (i % kChecks == 0 && serves(i, plan))
				return kNothing;
			planned = planned || plan.windows[i].channel != 0;
		}
		return planned ? kEmpty : kNothing;
	}

private:
	static constexpr uint32_t kChecks = 4;
	bool serves(uint32_t of, const RwlAwdlSequence &plan) const
	{
		const RwlAwdlChannel &at = channel(of), &planned = plan.windows[of % RWL_AWDL_WINDOWS];
		return at.channel != 0 && at.channel == planned.channel && at.band == planned.band;
	}
	int64_t since(uint64_t time) const
	{
		const auto away = static_cast<int64_t>(time - start);
		return away >= 0 ? away / kWindow : -((-away + kWindow - 1) / kWindow);
	}
	static constexpr uint32_t kLags = 8;
	int64_t lags[kLags] = {};
	uint32_t heard = 0;
};
