/*
 * What macOS 14's Wi-Fi family and the reims-wlan device say to each other where the later
 * releases' core stands between them (RwlnPayloads.hpp, which includes this file and holds what is
 * the same): what a scan heard and what the station is connected to, a join, and the messages one
 * ends with. The offsets and values are macOS 14.8.9's; the code is ours. Nothing here
 * needs the kernel, so the native tests run it (tests/payloads14_test.cpp).
 */

#pragma once

// How long a scan's result is, and where its elements lie: in it, or on macOS 11 behind the address
// it has of them, which here are the bytes after the 0x98 of the result itself.
static constexpr size_t kRwlnResultElements = RWLN_MACOS >= 12 ? 0x8c : 0x98;
static constexpr size_t kRwlnScanResultSize = RWLN_MACOS >= 14 ? 0x4cc : kRwlnResultElements + 0x400;

// The name of the network joined (SSID).
static constexpr size_t kRwlnNameSize = 0x28;
inline void rwlnPutName(void *data, const RwlNetwork &network)
{
	memset(data, 0, kRwlnNameSize);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, network.ssid_length);
	memcpy(static_cast<uint8_t *>(data) + 8, network.ssid, network.ssid_length);
}

// Where a scan's result has its rates, and how much room for elements it has.
static constexpr size_t kRwlnResultRates = 0x24, kRwlnResultRatesMax = 15;
static constexpr size_t kRwlnResultElementsMax = kRwlnScanResultSize - kRwlnResultElements;

// A network as a scan's result, or as the one joined (SCAN_RESULT, CURRENT_NETWORK).
inline void rwlnPutScanResult(void *data, const RwlNetwork &network, const uint8_t *elements)
{
	auto *bytes = static_cast<uint8_t *>(data);
	memset(data, 0, kRwlnScanResultSize);
	rwlnPut<uint32_t>(data, 0x00, 1);
	rwlnPut<uint32_t>(data, 0x04, 1);
	rwlnPut<uint32_t>(data, 0x08, network.channel);
	rwlnPut<uint32_t>(data, 0x0c, rwlnChannelFlags(network.band, network.channel, network.center,
	                                               network.width));
	if (rwlnNoiseGiven(network.signal, network.noise)) {
		rwlnPut<int16_t>(data, 0x10, 1); // the noise is given, and the signal's distance to it
		rwlnPut<int16_t>(data, 0x12, network.noise);
		rwlnPut<int16_t>(data, 0x14, static_cast<int16_t>(network.signal - network.noise));
	}
	rwlnPut<int16_t>(data, 0x16, network.signal);
	rwlnPut<uint16_t>(data, 0x18, network.beacon_interval);
	rwlnPut<uint16_t>(data, 0x1a, network.capability);
	memcpy(bytes + 0x1c, network.bssid, 6);
	bytes[0x60] = network.ssid_length;
	memcpy(bytes + 0x61, network.ssid, network.ssid_length);
	// Whole elements alone, as many as there is room for.
	uint32_t rates = 0, used = 0;
	rwlnElements(elements, network.elements_length, [&](uint8_t id, const uint8_t *body,
	                                                     uint8_t length) {
		if (id == 1 || id == 50) // the rates, in half megabits
			for (uint8_t i = 0; i < length && rates < kRwlnResultRatesMax; i++, rates++)
				rwlnPut<uint32_t>(data, kRwlnResultRates + 4 * rates, (body[i] & 0x7fu) / 2);
		if (used + 2u + length <= kRwlnResultElementsMax) {
			memcpy(bytes + kRwlnResultElements + used, body - 2, length + 2u);
			used += 2u + length;
		}
	});
	bytes[0x22] = static_cast<uint8_t>(rates);
	rwlnPut<uint16_t>(data, 0x8a, static_cast<uint16_t>(used));
#if RWLN_MACOS < 12
	rwlnPut<const uint8_t *>(data, 0x90, bytes + kRwlnResultElements);
#endif
}

// 802.11's reason for a change of the link, as setLinkState() has it: 8 where macOS left, "the
// station leaves", and for one that broke 4, that nothing was heard any more. The family of macOS 13
// and 11 makes the event airportd gets of it, and calls every end but 8 involuntary. With 0 at the
// leave a join begins with, airportd left the new network at once and went back to the one before.
inline uint32_t rwlnLinkReason(bool up, bool parted) { return up ? 0 : parted ? 8 : 4; }
// What the change was, which the family asks for in the middle of it, and macOS 14's passes on to
// airportd (LINK_CHANGED_EVENT_DATA): whether the link is DOWN, the signal where it is not, whether
// it ended without macOS having left, and the reason, in the family's numbers and in 802.11's.
static constexpr size_t kRwlnLinkChangeSize = 0x20;
inline void rwlnPutLinkChange(void *data, bool up, int32_t signal, bool parted)
{
	memset(data, 0, kRwlnLinkChangeSize);
	rwlnPut<uint8_t>(data, 0x00, up ? 0 : 1);
	rwlnPut<int32_t>(data, 0x04, up ? signal : 0);
	rwlnPut<uint8_t>(data, 0x10, up || parted ? 0 : 1);
	rwlnPut<uint32_t>(data, 0x14, up ? 0 : parted ? 7 : 1);
	rwlnPut<uint32_t>(data, 0x18, up ? 0 : parted ? 1 : rwlnLinkReason(false, false));
}

// The security element of the network joined, whole (RSN_IE); false where it has none.
static constexpr size_t kRwlnSecuritySize = 0x108;
inline bool rwlnPutSecurity(void *data, const RwlNetwork &network, const uint8_t *elements)
{
	bool there = false;
	memset(data, 0, kRwlnSecuritySize);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnElements(elements, network.elements_length, [&](uint8_t id, const uint8_t *body,
	                                                     uint8_t length) {
		if (id != 48 || there || length + 2u > kRwlnSecuritySize - 6)
			return;
		rwlnPut<uint16_t>(data, 4, static_cast<uint16_t>(length + 2u));
		memcpy(static_cast<uint8_t *>(data) + 6, body - 2, length + 2u);
		there = true;
	});
	return there;
}

// All of its elements (AP_IE_LIST), as many as there is room for. macOS 13 and 14 have the room in
// the block itself; macOS 12 and 11 give a buffer of their own, by its length and its address.
static constexpr size_t kRwlnElementsRoom = 0x400;
static constexpr size_t kRwlnElementsSize = RWLN_MACOS >= 13 ? 8 + kRwlnElementsRoom : 0x10;
inline bool rwlnPutElements(void *data, const RwlNetwork &network, const uint8_t *elements)
{
#if RWLN_MACOS >= 13
	memset(data, 0, kRwlnElementsSize);
	auto *const to = static_cast<uint8_t *>(data) + 8;
	const uint32_t room = kRwlnElementsRoom;
#else
	auto *const to = rwlnGet<uint8_t *>(data, 8);
	const uint32_t given = rwlnGet<uint32_t>(data, 4);
	const uint32_t room = given < kRwlnElementsRoom ? given : kRwlnElementsRoom;
	if (!to)
		return false;
#endif
	uint32_t used = 0;
	rwlnElements(elements, network.elements_length, [&](uint8_t, const uint8_t *body,
	                                                     uint8_t length) {
		if (used + 2u + length > room)
			return;
		memcpy(to + used, body - 2, length + 2u);
		used += 2u + length;
	});
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, used);
	return true;
}

// --- What the station does ----------------------------------------------------------------------

// The station's state (STATE).
static constexpr uint32_t kRwlnStateIdle = 0, kRwlnStateScans = 1, kRwlnStateRuns = 4;

// The 802.11 standards of a link (PHY_MODE), a bit each, and those the adapter offers: any, a, b,
// g, n, ac and ax.
static constexpr uint32_t kRwlnPhysAll = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x80 | 0x100;
inline uint32_t rwlnPhyMode(uint8_t phy, uint8_t band)
{
	switch (phy) {
	case RWL_PHY_LEGACY:
		return band == RWL_BAND_5 ? 0x2 : 0x8;
	case RWL_PHY_HT:
		return 0x10;
	case RWL_PHY_VHT:
		return 0x80;
	default:
		return 0x100;
	}
}

// The kinds of security of a network as a request to join names them, a bit each.
inline uint32_t rwlnUpperOf(uint8_t security)
{
	return security == RWL_SECURITY_OPEN ? 0 : security == RWL_SECURITY_WPA3 ? 1u << 12 : 1u << 3;
}

// --- A join's end --------------------------------------------------------------------------------

static constexpr size_t kRwlnAuthenticatedSize = 0x68, kRwlnJoinEndSize = 0x98;

// The join's end: a header of its own with the length of the rest, the status, the reason and the
// access point.
inline void rwlnPutJoinEnd(void *data, const uint8_t bssid[6], const RwlnOutcome &outcome)
{
	memset(data, 0, kRwlnJoinEndSize);
	rwlnPut<uint32_t>(data, 0x04, 0x8c);
	rwlnPut<uint32_t>(data, 0x08, outcome.status);
	rwlnPut<uint32_t>(data, 0x0c, outcome.reason);
	memcpy(static_cast<uint8_t *>(data) + 0x18, bssid, 6);
}

// How a join stands, as macOS 14 and older ask for it (ASSOCIATION_STATUS): an end's status, 0 where
// it worked, or that there is none yet. macOS 13 asks every 20 ms from the start of a join, and took
// the status of the join before for the new one's.
static constexpr uint32_t kRwlnJoinRuns = 0xffff;
inline uint32_t rwlnJoinStands(bool runs, uint32_t ended) { return runs ? kRwlnJoinRuns : ended; }

// The status of a join that failed, by the device's reason. It is 802.11's own, and macOS makes its
// error of it: 15 is a wrong password, which it asks for again without trying a second time, 16 a
// join out of time, and 1 any other failure, tried once more. It has none for a network that is not
// found, which without an answer would run out of time. macOS 14 is told 16 of any other failure,
// as 15 and 26 are (rwlnJoinFailure): of a 1, 14.8.9 makes -3906, the error at which 26.7.2's System
// Settings asks for the password again.
inline uint32_t rwlnJoinStatus(uint32_t reason)
{
	switch (reason) {
	case RWL_JOIN_FAILED_KEY:
		return 15;
	case RWL_JOIN_FAILED_TIMEOUT:
	case RWL_JOIN_FAILED_NOT_FOUND:
		return 16;
	default:
		return RWLN_MACOS < 14 ? 1 : 16;
	}
}

// What a join that worked is told by, beside the link itself (ReimsWlanInterface::announce).
template <typename Tell>
inline void rwlnTellJoined(void *, const RwlNetwork &network, const void *, Tell tell)
{
#if RWLN_MACOS < 14
	// Its end alone, with no word of how: macOS asks for that (ASSOCIATION_STATUS).
	tell(kRwlnJoinEnd, nullptr, 0);
	return;
#endif
	uint8_t data[kRwlnJoinEndSize] = {};
	tell(kRwlnAuthenticated, data, kRwlnAuthenticatedSize);
	uint32_t associated[2] = {0, 0};
	tell(kRwlnAssociated, associated, sizeof(associated));
	rwlnPutJoinEnd(data, network.bssid, kRwlnJoined);
	tell(kRwlnJoinEnd, data, kRwlnJoinEndSize);
}

// And one that failed.
template <typename Tell>
inline void rwlnTellJoinFailed(const uint8_t bssid[6], uint32_t reason, Tell tell)
{
#if RWLN_MACOS < 14
	tell(kRwlnJoinEnd, nullptr, 0);
	return;
#endif
	const RwlnOutcome outcome = rwlnJoinFailure(reason);
	uint32_t associated[2] = {1, 0};
	tell(kRwlnAssociated, associated, sizeof(associated));
	uint8_t data[kRwlnJoinEndSize];
	rwlnPutJoinEnd(data, bssid, outcome);
	tell(kRwlnJoinEnd, data, kRwlnJoinEndSize);
}
