// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in abi/NOTICE.
/*
 * What macOS's Wi-Fi family and the reims-wlan device say to each other, in the family's
 * layouts: each request's and event's fields by their offsets, written from and read into the
 * device's records (reims_wlan_wire.h). The releases from macOS 15 on have the same ones but where
 * RWLN_MACOS chooses between them, and macOS 14 more of its own (RwlnPayloads14.hpp). Only offsets,
 * sizes and values are the family's; the code is ours. Nothing here needs the kernel, so the native
 * tests run it (tests/payloads_test.cpp).
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "abi/Release.h"
#include "reims_wlan_wire.h"

template <typename T> inline void rwlnPut(void *block, size_t at, T value)
{
	memcpy(static_cast<uint8_t *>(block) + at, &value, sizeof(value));
}
template <typename T> inline T rwlnGet(const void *block, size_t at)
{
	T value;
	memcpy(&value, static_cast<const uint8_t *>(block) + at, sizeof(value));
	return value;
}

// Clears a secret, where a compiler could tell that nothing reads the memory again.
inline void rwlnClear(void *secret, size_t size)
{
	auto *bytes = static_cast<volatile uint8_t *>(secret);
	for (size_t i = 0; i < size; i++)
		bytes[i] = 0;
}

// --- The events the kext posts ------------------------------------------------------------------

enum RwlnMessage : uint32_t {
	kRwlnInterfacesReady = 0x31,  // u32, 1
	kRwlnDriverAvailable = 0x37,  // kRwlnAvailableSize
	kRwlnLinkQuality = 0x27,      // kRwlnLinkQualitySize
	kRwlnAssociated = 0x4e,       // u32 status, u32 0
	kRwlnChannelMoved = 0x52,     // kRwlnChannelSize
	kRwlnBeacons = 0xaf,          // kRwlnBeaconsSize
	kRwlnScanResult = 0xc9,       // a beacon message
#if RWLN_MACOS < 26
	kRwlnHeard = 0xcd, // the same, of a network heard outside a scan
#endif
	kRwlnJoinDone = 0xd3,         // kRwlnJoinDoneSize
	kRwlnFirstBeacon = 0xd4,      // kRwlnFirstBeaconSize
	kRwlnConnected = 0xd5,        // kRwlnConnectedSize
	kRwlnJoinAborted = 0xd6,      // nothing
	kRwlnLinkStatus = 0xd8,       // kRwlnLinkStatusSize
#if RWLN_MACOS >= 15
	kRwlnScanDone = 0xed,         // u32 status
#else
	kRwlnScanDone = 0x0a,
	kRwlnJoinEnd = 0x09,       // kRwlnJoinEndSize
	kRwlnAuthenticated = 0x4a, // kRwlnAuthenticatedSize, the status first
#endif
};

// The family takes each of these at exactly this size.
static constexpr size_t kRwlnAvailableSize = RWLN_MACOS >= 15 ? 0xf8 : 0xb8;
static constexpr size_t kRwlnLinkQualitySize = RWLN_MACOS >= 27 ? 0x250 : 0x1dc;
static constexpr size_t kRwlnBeaconsSize = 0x58;
static constexpr size_t kRwlnJoinDoneSize = 0x1c;
static constexpr size_t kRwlnFirstBeaconSize = 0x14;
static constexpr size_t kRwlnConnectedSize = 0xa4;
static constexpr size_t kRwlnLinkStatusSize = 0x10;

// A beacon message: a scan's result, and the answer about the network joined. macOS 26 has a word
// more ahead of the flags, which end the header.
static constexpr size_t kRwlnBeaconFlags = RWLN_MACOS >= 26 ? 0x40 : 0x3c;
static constexpr size_t kRwlnBeaconHeader = kRwlnBeaconFlags + 4;
static constexpr size_t kRwlnBeaconMax = kRwlnBeaconHeader + RWL_ELEMENTS_MAX;

// --- Channels -----------------------------------------------------------------------------------

// Whether macOS is told of the 6 GHz band, and the device so (postPower): macOS 26 is. macOS 15 has
// the band too, but no guest has shown it, so there the host tells such a network on 5 GHz.
static constexpr bool kRwlnSixGhz = RWLN_MACOS >= 26;

// Whether macOS is told of a network on this band. One that it is not told of is left out: marked
// as another band's, its number would name another channel.
inline bool rwlnBandKnown(uint8_t band)
{
	return band == RWL_BAND_2 || band == RWL_BAND_5 || (kRwlnSixGhz && band == RWL_BAND_6);
}

// The channel in a beacon message: the middle of the whole width in the low byte, the primary's
// place among the 20 MHz channels, lowest first, from bit 8, the width from bit 11 and the band.
inline uint16_t rwlnChannelSpec(uint8_t band, uint8_t channel, uint8_t center, uint16_t width)
{
	const uint16_t on = band == RWL_BAND_6 ? 0x4000 : band == RWL_BAND_5 ? 0xc000 : 0;
	const unsigned parts = width >= 160 ? 8 : width >= 80 ? 4 : width >= 40 ? 2 : 1;
	const uint16_t wide = parts == 8 ? 0x2800 : parts == 4 ? 0x2000 : parts == 2 ? 0x1800 : 0x1000;
	const int lowest = center - 2 * static_cast<int>(parts - 1);
	const int place = channel - lowest;
	// A width the numbers do not bear out is told as the primary channel alone.
	if (parts == 1 || place < 0 || place % 4 != 0 || place / 4 >= static_cast<int>(parts))
		return static_cast<uint16_t>(channel | 0x1000 | on);
	return static_cast<uint16_t>(center | (place / 4) << 8 | wide | on);
}

static constexpr uint32_t kRwlnRadar = 0x100; // a channel's flag: it is shared with radar

// A channel's flags in the requests about channels: the band and the width. On 5 GHz 160 MHz is
// told as 80. The family takes few sums of these, and on 6 GHz a band and a width alone.
inline uint32_t rwlnChannelFlags(uint8_t band, uint8_t channel, uint8_t center, uint16_t width)
{
	if (band == RWL_BAND_6)
		return 0x2000 | (width >= 160 ? 0x800 : width >= 80 ? 0x400 : width >= 40 ? 0x4 : 0x2);
	uint32_t flags = band == RWL_BAND_5 ? 0x10 : 0x8;
	if (band == RWL_BAND_5 && channel >= 52 && channel <= 144)
		flags |= kRwlnRadar;
	if (width >= 80)
		flags |= 0x400;
	else if (width == 40)
		flags |= 0x4 | (center > channel ? 0x200 : 0);
	else
		flags |= 0x2;
	return flags;
}

// Whether the interface tells macOS that its network is on another channel (kRwlnChannelMoved). On
// macOS 14 and older the family's interface has no case for that message. arm64's takes it as
// x86-64's does; only the kext with AWDL, which plans by the channel, tells it there.
#if RWLN_MACOS >= 15 && (defined(__x86_64__) || RWLN_AWDL)
#define RWLN_TELLS_MOVES 1
#else
#define RWLN_TELLS_MOVES 0
#endif

// Whether the interface tells the family the access point it is joined to (setCurrentApAddress). The
// family counts it as joined from then on, and so gives AWDL the network's channel: without it, AWDL
// on macOS 15 and 26 plans as on a Mac that is on no network. macOS 14 has no such call and goes by
// the link's state (RWLN_SAYS_CHANNEL).
#define RWLN_TELLS_ACCESS_POINT RWLN_TELLS_MOVES

// A network's channel as macOS has one: a version, the number and those flags.
static constexpr size_t kRwlnChannelSize = 0x0c;
inline void rwlnPutChannel(void *data, const RwlNetwork &network)
{
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, network.channel);
	rwlnPut<uint32_t>(data, 8,
	                  rwlnChannelFlags(network.band, network.channel, network.center, network.width));
}

// The channels the adapter offers, 20 MHz each, to `put(band, channel)`, and how many: the host's
// radio decides what it really uses, so these are what macOS may show and ask for. Both blocks
// below have room for kRwlnChannelsMax.
static constexpr uint32_t kRwlnChannelsMax = 400;
template <typename Put> inline uint32_t rwlnEachChannel(Put put)
{
	uint32_t n = 0;
	auto each = [&](uint8_t band, uint8_t first, uint8_t last, uint8_t step) {
		for (uint32_t c = first; c <= last; c += step)
			put(band, static_cast<uint8_t>(c), n++);
	};
	each(RWL_BAND_2, 1, 13, 1);
	each(RWL_BAND_5, 36, 64, 4);
	each(RWL_BAND_5, 100, 144, 4);
	each(RWL_BAND_5, 149, 165, 4);
	if (kRwlnSixGhz)
		each(RWL_BAND_6, 1, 233, 4);
	return n;
}

// Them as macOS shows them and scans for them.
inline uint32_t rwlnPutChannels(void *data)
{
	const uint32_t n = rwlnEachChannel([&](uint8_t band, uint8_t channel, uint32_t at) {
		const uint32_t on = band == RWL_BAND_6 ? 0x2000 : band == RWL_BAND_5 ? 0x10 : 0x8;
		rwlnPut<uint32_t>(data, 8 + 12 * at, 1);
		rwlnPut<uint32_t>(data, 12 + 12 * at, channel);
		rwlnPut<uint32_t>(data, 16 + 12 * at, on | 0x2 | 0x80); // 20 MHz, scanned actively
	});
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint32_t>(data, 4, n);
	return n;
}

// Them as macOS 26's Wi-Fi core keeps them, to choose a band by and to know where radar goes first:
// each as in a beacon, its number and a byte of bits, of which the core reads the radar's alone.
static constexpr size_t kRwlnCoreChannelsSize = 0xc86;
inline uint32_t rwlnPutCoreChannels(void *data)
{
	memset(data, 0, kRwlnCoreChannelsSize);
	const uint32_t n = rwlnEachChannel([&](uint8_t band, uint8_t channel, uint32_t at) {
		const bool radar = (rwlnChannelFlags(band, channel, channel, 20) & kRwlnRadar) != 0;
		rwlnPut<uint16_t>(data, 8 * at, rwlnChannelSpec(band, channel, channel, 20));
		rwlnPut<uint8_t>(data, 8 * at + 6, channel);
		rwlnPut<uint8_t>(data, 8 * at + 7, radar ? 0x2 : 0);
	});
	rwlnPut<uint16_t>(data, 8 * kRwlnChannelsMax, static_cast<uint16_t>(n));
	return n;
}

// Whether AWDL may use 5 GHz beside channel 6, by the channels the device names.
inline bool rwlnAwdlTwoBands(uint32_t awdl)
{
	return (awdl & (RWL_AWDL_CHANNEL_44 | RWL_AWDL_CHANNEL_149)) != 0;
}

// Them as macOS 26 asks for them where that is so, to plan AWDL by. The meeting channels the device
// does not name are left out, and so is 6 GHz, where there is no AWDL. A channel is one place in
// each of the block's arrays, and the caller has cleared the block: what is not written says no.
// After the head come the channels as the radio has them, two bytes each, then their numbers, and
// more arrays of a byte a channel. macOS 13 and older ask for them of awdl0.
static constexpr size_t kRwlnChannelsInfoSize = RWLN_MACOS >= 14   ? 0x2720
                                                : RWLN_MACOS >= 13 ? 0x1a9c
                                                                   : 0x80c;
static constexpr uint32_t kRwlnChannelsInfoRoom = RWLN_MACOS >= 13 ? 400 : 128;
static constexpr uint32_t kRwlnChannelsInfoHead = RWLN_MACOS >= 14 ? 0x0e : 0x0a;
static constexpr uint32_t kRwlnChannelsInfoNumbers = kRwlnChannelsInfoHead + 2 * kRwlnChannelsInfoRoom;
static constexpr uint32_t kRwlnChannelsInfoRadar = kRwlnChannelsInfoNumbers + 2 * kRwlnChannelsInfoRoom;
static constexpr uint32_t kRwlnChannelsInfoTwo = kRwlnChannelsInfoNumbers + 4 * kRwlnChannelsInfoRoom;
static constexpr uint32_t kRwlnChannelsInfoFive = kRwlnChannelsInfoNumbers + 5 * kRwlnChannelsInfoRoom;
inline uint32_t rwlnPutChannelsInfo(void *data, uint32_t awdl)
{
	uint32_t n = 0;
	rwlnEachChannel([&](uint8_t band, uint8_t channel, uint32_t) {
		if ((band != RWL_BAND_2 && band != RWL_BAND_5) ||
		    (channel == 44 && !(awdl & RWL_AWDL_CHANNEL_44)) ||
		    (channel == 149 && !(awdl & RWL_AWDL_CHANNEL_149)))
			return;
		rwlnPut<uint16_t>(data, kRwlnChannelsInfoHead + 2 * n,
		                  rwlnChannelSpec(band, channel, channel, 20));
		rwlnPut<uint8_t>(data, kRwlnChannelsInfoNumbers + n, channel);
		if (rwlnChannelFlags(band, channel, channel, 20) & kRwlnRadar)
			rwlnPut<uint8_t>(data, kRwlnChannelsInfoRadar + n, 1);
		rwlnPut<uint8_t>(data, (band == RWL_BAND_2 ? kRwlnChannelsInfoTwo : kRwlnChannelsInfoFive) + n, 1);
		n++;
	});
	rwlnPut<uint16_t>(data, kRwlnChannelsInfoHead - 2, static_cast<uint16_t>(n));
	if (RWLN_MACOS < 14)
		rwlnPut<uint32_t>(data, 0, 1); // the block is made anew, its version with it
	return n;
}

// What the device tells of AWDL's link, each register's four bytes as they stand in the element.
static constexpr uint32_t kRwlnHtWords = 7, kRwlnVhtWords = 3;
static constexpr uint32_t kRwlnHtBody = 26, kRwlnVhtBody = 12;
struct RwlnAbilities {
	uint32_t words[kRwlnHtWords + kRwlnVhtWords];

	const uint8_t *htBody() const { return reinterpret_cast<const uint8_t *>(words); }
	const uint8_t *vhtBody() const { return reinterpret_cast<const uint8_t *>(words + kRwlnHtWords); }
	// Whether the host names them. macOS wants no HT element with its last two bytes in use.
	bool ht() const { return any(htBody(), kRwlnHtBody - 2); }
	bool vht() const { return any(vhtBody(), kRwlnVhtBody); }

private:
	static bool any(const uint8_t *body, uint32_t size)
	{
		uint8_t all = 0;
		for (uint32_t i = 0; i < size; i++)
			all |= body[i];
		return all != 0;
	}
};

// The two elements as macOS 26 asks for them: a version, then the element, its number, its length
// and its body.
static constexpr size_t kRwlnHtCapabilitySize = 0x20, kRwlnVhtCapabilitySize = 0x14;
inline void rwlnPutHtCapability(void *data, const RwlnAbilities &can)
{
	memset(data, 0, kRwlnHtCapabilitySize);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint8_t>(data, 4, 45);
	rwlnPut<uint8_t>(data, 5, kRwlnHtBody);
	memcpy(static_cast<uint8_t *>(data) + 6, can.htBody(), kRwlnHtBody - 2);
}
inline void rwlnPutVhtCapability(void *data, const RwlnAbilities &can)
{
	memset(data, 0, kRwlnVhtCapabilitySize);
	rwlnPut<uint32_t>(data, 0, 1);
	rwlnPut<uint8_t>(data, 4, 191);
	rwlnPut<uint8_t>(data, 5, kRwlnVhtBody);
	memcpy(static_cast<uint8_t *>(data) + 6, can.vhtBody(), kRwlnVhtBody);
}

// --- Networks -----------------------------------------------------------------------------------

// Why the kext cannot go by a network the device names, null where it can: a name and elements no
// longer than their fields, a station's address, a channel and a band macOS is told of. `behind`
// is how many bytes follow the record's struct.
inline const char *rwlnNetworkFault(const RwlNetwork &network, uint32_t behind)
{
	if (network.ssid_length > RWL_SSID_MAX)
		return "name";
	if (network.elements_length > RWL_ELEMENTS_MAX || network.elements_length > behind)
		return "elements";
	// macOS takes an answer about the network joined that has no address for none, and ends the link.
	uint8_t address = 0;
	for (const uint8_t byte : network.bssid)
		address |= byte;
	if ((network.bssid[0] & 1) || address == 0)
		return "address";
	if (network.channel == 0)
		return "channel";
	return rwlnBandKnown(network.band) ? nullptr : "band";
}
inline bool rwlnNetworkGood(const RwlNetwork &network, uint32_t behind)
{
	return !rwlnNetworkFault(network, behind);
}

// Whether macOS is told a noise and the signal's distance to it: only where the host knows one and
// the signal is above it. macOS would take a distance of 0 for a measured one.
inline bool rwlnNoiseGiven(int16_t signal, int16_t noise)
{
	return noise != 0 && signal > noise;
}

// The beacon message of a good network; its length.
inline size_t rwlnPutBeacon(void *message, const RwlNetwork &network, const void *elements)
{
	memset(message, 0, kRwlnBeaconHeader);
	rwlnPut<uint32_t>(message, 0x00, network.elements_length);
	rwlnPut<uint16_t>(message, 0x04, rwlnChannelSpec(network.band, network.channel, network.center,
	                                                 network.width));
	memcpy(static_cast<uint8_t *>(message) + 0x06, network.ssid, network.ssid_length);
	rwlnPut<uint8_t>(message, 0x26, network.ssid_length);
	rwlnPut<uint8_t>(message, 0x27, network.channel);
	memcpy(static_cast<uint8_t *>(message) + 0x29, network.bssid, 6);
	rwlnPut<int32_t>(message, 0x30, network.signal);
	// macOS takes the noise and the signal's distance to it only where both are marked as given.
	const bool noise = rwlnNoiseGiven(network.signal, network.noise);
	if (noise) {
		rwlnPut<int16_t>(message, 0x34, network.noise);
		rwlnPut<int16_t>(message, 0x36, static_cast<int16_t>(network.signal - network.noise));
	}
	rwlnPut<uint16_t>(message, 0x38, network.beacon_interval);
	rwlnPut<uint16_t>(message, 0x3a, network.capability);
	// 0x80: heard in a beacon; 0x4000: the signal is given; 0x1000: the noise is; 0x2000: the
	// distance is; 2: the name is.
	rwlnPut<uint32_t>(message, kRwlnBeaconFlags,
	                  0x4080u | (noise ? 0x3000u : 0u) | (network.ssid_length ? 2u : 0u));
	memcpy(static_cast<uint8_t *>(message) + kRwlnBeaconHeader, elements, network.elements_length);
	return kRwlnBeaconHeader + network.elements_length;
}

// Calls `each(id, body, length)` for every whole information element.
template <typename Each>
inline void rwlnElements(const uint8_t *elements, uint32_t length, Each each)
{
	for (uint32_t at = 0; at + 2 <= length && at + 2 + elements[at + 1] <= length;
	     at += 2 + elements[at + 1])
		each(elements[at], elements + at + 2, elements[at + 1]);
}

// The last beacon of the network joined, whole (BEACON_INFO): its length, then the frame from its
// 802.11 header on. After a join macOS asks for it until it has one, 50 times in 5.7 s, to tell a
// network that says its name from a hidden one, and saves it as hidden where it gets none. The
// frame is made of what the device told: the header and the fixed fields a beacon has, the
// network's name and every other element that fits whole.
static constexpr size_t kRwlnFrameSize = 0x808;
static constexpr size_t kRwlnFrameMax = 0x800;
inline void rwlnPutFrame(void *data, const RwlNetwork &network, const uint8_t *elements)
{
	static constexpr size_t kFrame = 0x04, kTo = 4, kFrom = 10, kNetwork = 16, kInterval = 32,
	                        kCapability = 34, kElements = 36;
	auto *frame = static_cast<uint8_t *>(data) + kFrame;
	memset(data, 0, kRwlnFrameSize);
	frame[0] = 0x80; // a beacon
	memset(frame + kTo, 0xff, 6);
	memcpy(frame + kFrom, network.bssid, 6);
	memcpy(frame + kNetwork, network.bssid, 6);
	rwlnPut<uint16_t>(frame, kInterval, network.beacon_interval);
	rwlnPut<uint16_t>(frame, kCapability, network.capability);
	size_t at = kElements;
	auto put = [&](uint8_t id, const uint8_t *body, uint8_t length) {
		if (at + 2 + length > kRwlnFrameMax)
			return;
		frame[at] = id;
		frame[at + 1] = length;
		memcpy(frame + at + 2, body, length);
		at += 2u + length;
	};
	put(0, network.ssid, network.ssid_length);
	rwlnElements(elements, network.elements_length,
	             [&](uint8_t id, const uint8_t *body, uint8_t length) {
		             if (id != 0)
			             put(id, body, length);
	             });
	rwlnPut<uint32_t>(data, 0x00, static_cast<uint32_t>(at));
}

// How much of macOS 26's request to leave a network (WCL_LEAVE_NETWORK, 0x1c bytes) is codes: an
// access point's address follows.
static constexpr size_t kRwlnLeaveSaid = 0x13;

// What the family asks about the network joined once the link is up (WCL_EXTENDED_BSS_INFO): its
// rates, its HT and VHT coding sets and its security element, whole. The four versions the caller
// wrote stay.
static constexpr size_t kRwlnExtendedSize = RWLN_MACOS >= 27 ? 0x224 : RWLN_MACOS >= 26 ? 0x214 : 0x1e0;
inline void rwlnPutExtended(void *data, const RwlNetwork *network, const uint8_t *elements)
{
	static constexpr size_t kRates = 0x00, kHt = 0xbc, kVht = 0xcc, kHe = 0xd4;
	static constexpr size_t kSecurity = RWLN_MACOS >= 27 ? 0x120 : RWLN_MACOS >= 26 ? 0x113 : 0xdd;
	static constexpr size_t kSecuritySize = RWLN_MACOS >= 26 ? 0x101 : kRwlnExtendedSize - kSecurity;
	static constexpr uint32_t kRatesMax = 15;
	uint32_t versions[4];
	const size_t at[4] = {kRates, kHt, kVht, kHe};
	for (int i = 0; i < 4; i++)
		versions[i] = rwlnGet<uint32_t>(data, at[i]);
	memset(data, 0, kRwlnExtendedSize);
	for (int i = 0; i < 4; i++)
		rwlnPut<uint32_t>(data, at[i], versions[i]);
	rwlnPut<uint16_t>(data, kVht + 4, 0xffff); // no stream takes any
	rwlnPut<uint16_t>(data, kHe + 4, 0xffff);
	if (!network)
		return;
	uint32_t rates = 0;
	bool rsn = false;
	auto *bytes = static_cast<uint8_t *>(data);
	rwlnElements(elements, network->elements_length, [&](uint8_t id, const uint8_t *body,
	                                                     uint8_t length) {
		if (id == 1 || id == 50) { // the rates, in half megabits
			for (uint8_t i = 0; i < length && rates < kRatesMax; i++, rates++) {
				rwlnPut<uint32_t>(data, 8 + 12 * rates + 4, (body[i] & 0x7fu) / 2);
				rwlnPut<uint32_t>(data, 8 + 12 * rates + 8, body[i] >> 7);
			}
		} else if (id == 45 && length >= 13) { // HT capabilities
			memcpy(bytes + kHt + 4, body + 3, 10);
		} else if (id == 191 && length >= 12) { // VHT capabilities
			rwlnPut<uint16_t>(data, kVht + 4, rwlnGet<uint16_t>(body, 4));
		} else if (id == 48 && !rsn && length + 2u <= kSecuritySize) { // RSN
			memcpy(bytes + kSecurity, body - 2, length + 2u);
			rsn = true;
		}
	});
	rwlnPut<uint16_t>(data, kRates + 4, static_cast<uint16_t>(rates));
}

// --- Requests -----------------------------------------------------------------------------------

// How the network joins a station by its security element: with a shared key, or, where it takes no
// other, with WPA3's password; open where it has none.
inline uint8_t rwlnSecurityOf(const uint8_t *elements, uint32_t length)
{
	uint8_t security = RWL_SECURITY_OPEN;
	rwlnElements(elements, length, [&](uint8_t id, const uint8_t *body, uint32_t size) {
		if (id != 48 || security != RWL_SECURITY_OPEN)
			return;
		security = RWL_SECURITY_WPA2;
		// A version and the group's cipher, then the ciphers and the ways to prove the key, each a
		// count of four bytes each.
		if (size < 8)
			return;
		const uint32_t ways = 8 + 4u * rwlnGet<uint16_t>(body, 6);
		if (size < ways + 2)
			return;
		const uint32_t count = rwlnGet<uint16_t>(body, ways);
		bool password = false, shared = false;
		for (uint32_t i = 0; i < count && size >= ways + 2 + 4 * (i + 1); i++) {
			const uint8_t kind = body[ways + 2 + 4 * i + 3];
			password = password || kind == 8;
			shared = shared || kind == 2 || kind == 6;
		}
		if (password && !shared)
			security = RWL_SECURITY_WPA3;
	});
	return security;
}

// The driver's own request that macOS join a network (apple80211_assoc_data), as for one a person
// picks. Its key is no key: the host is on the network already, and the driver answers this join by
// itself. `exact`: only through this access point.
static constexpr size_t kRwlnAssociateSize = RWLN_MACOS >= 27 ? 0x290 : RWLN_MACOS >= 26 ? 0x38c : 0x384;
static constexpr uint8_t kRwlnNoKey = '0';
static constexpr uint32_t kRwlnNoKeyLength = 32;
inline void rwlnPutAssociate(void *data, const RwlNetwork &network, const uint8_t *elements,
                             const uint8_t station[6], bool exact)
{
	static constexpr uint32_t kSae = 1u << 12, kSharedKey = 1u << 3, kMasterKey = 6, kPassword = 10;
	static constexpr size_t kSecurityMax = 257;
	const uint8_t security = rwlnSecurityOf(elements, network.elements_length);
	const uint32_t upper = security == RWL_SECURITY_OPEN   ? 0
	                       : security == RWL_SECURITY_WPA3 ? kSae
	                                                       : kSharedKey;
	auto *bytes = static_cast<uint8_t *>(data);
	memset(data, 0, kRwlnAssociateSize);
	rwlnPut<uint32_t>(data, 0x00, 1);
	rwlnPut<uint16_t>(data, 0x04, 2); // an access point's network
	rwlnPut<uint32_t>(data, 0x08, 1); // open authentication, as all but WEP's
	rwlnPut<uint32_t>(data, 0x0c, upper);
	rwlnPut<uint32_t>(data, 0x10, network.ssid_length);
	memcpy(bytes + 0x14, network.ssid, network.ssid_length);
	memcpy(bytes + 0x34, network.bssid, 6);
	rwlnPut<uint32_t>(data, 0x3c, 1);
	if (security != RWL_SECURITY_OPEN) {
		rwlnPut<uint32_t>(data, 0x40, kRwlnNoKeyLength);
		rwlnPut<uint32_t>(data, 0x44, security == RWL_SECURITY_WPA3 ? kPassword : kMasterKey);
		memset(bytes + 0x4c, kRwlnNoKey, kRwlnNoKeyLength);
	}
	rwlnElements(elements, network.elements_length,
	             [&](uint8_t id, const uint8_t *body, uint32_t size) {
		             if (id != 48 || size + 2 > kSecurityMax)
			             return;
		             rwlnPut<uint16_t>(data, 0xd0, static_cast<uint16_t>(size + 2));
		             memcpy(bytes + 0xd2, body - 2, size + 2);
	             });
	bytes[0x1d3] = exact ? 0x20 : 0;
	// macOS 27 has the kinds of security once, and a word for newer ones than these at 0x26c.
	if (RWLN_MACOS < 27)
		rwlnPut<uint32_t>(data, 0x1fc, upper);
	memcpy(bytes + (RWLN_MACOS >= 27 ? 0x1fc : 0x200), station, 6);
}

// Where a scan's request has the name it is for, and its length ahead of it.
static constexpr size_t kRwlnScanName = RWLN_MACOS >= 15 ? 0x1c : 0x10;

// Where a request to join has its fields: from the family's core with its candidates, and on macOS
// 14 from macOS itself (apple80211_assoc_data), whose kinds of security are half as wide.
#if RWLN_MACOS >= 15
using RwlnUpper = uint32_t;
static constexpr size_t kRwlnJoinUpper = 0x14, kRwlnJoinName = 0x1c, kRwlnJoinKey = 0x44;
static constexpr size_t kRwlnJoinAddress = 0x21c; // the first candidate's
#else
using RwlnUpper = uint16_t;
static constexpr size_t kRwlnJoinUpper = 0x08, kRwlnJoinName = 0x0c, kRwlnJoinKey = 0x3c;
static constexpr size_t kRwlnJoinAddress = 0x30;
#endif

// Of a request to join, the kinds of security and the key's cipher: numbers of the family's, for
// the registry's counters.
inline void rwlnJoinKind(const void *candidates, uint32_t &security, uint32_t &cipher)
{
	security = rwlnGet<RwlnUpper>(candidates, kRwlnJoinUpper);
	cipher = rwlnGet<uint32_t>(candidates, kRwlnJoinKey + 4);
}

// What the family asks to join (apple80211AssocCandidates), as the device's record; false for
// what the device has no word for. The family names one access point at a time, the first
// candidate.
inline bool rwlnReadJoin(const void *candidates, RwlJoin &join)
{
	const uint32_t nameLength = rwlnGet<uint32_t>(candidates, kRwlnJoinName);
	// The kinds of security, a bit each.
	const uint32_t upper = rwlnGet<RwlnUpper>(candidates, kRwlnJoinUpper);
	const uint32_t keyLength = rwlnGet<uint32_t>(candidates, kRwlnJoinKey);
	const uint32_t cipher = rwlnGet<uint32_t>(candidates, kRwlnJoinKey + 4);
#if RWLN_MACOS >= 15
	const uint32_t count = rwlnGet<uint32_t>(candidates, 0x214);
#else
	constexpr uint32_t count = 1; // the one it has room for
#endif
	const auto *bytes = static_cast<const uint8_t *>(candidates);
	// WPA3's password alone, and WPA's and WPA2's shared keys.
	static constexpr uint32_t kSae = 1u << 12, kShared = 1u << 1 | 1u << 3 | 1u << 10;
	static constexpr uint32_t kPassword = 10; // the cipher of a password's own bytes
	memset(&join, 0, sizeof(join));
	if (nameLength == 0 || nameLength > RWL_SSID_MAX || keyLength > RWL_KEY_MAX)
		return false;
	memcpy(join.ssid, bytes + kRwlnJoinName + 4, nameLength);
	join.ssid_length = static_cast<uint8_t>(nameLength);
	if (count != 0 && !(bytes[kRwlnJoinAddress] & 1))
		memcpy(join.bssid, bytes + kRwlnJoinAddress, 6);
	if (keyLength == 0) {
		if (upper != 0)
			return false;
		join.security = RWL_SECURITY_OPEN;
		join.key_kind = RWL_KEY_NONE;
		return true;
	}
	if (cipher == kPassword && (upper & (kSae | kShared)) != 0) {
		join.security = (upper & kSae) != 0 ? RWL_SECURITY_WPA3 : RWL_SECURITY_WPA2;
		join.key_kind = RWL_KEY_PASSWORD;
	} else if (cipher >= 6 && cipher <= 9 && keyLength == 32 && (upper & ~kShared) == 0) {
		join.security = RWL_SECURITY_WPA2;
		join.key_kind = RWL_KEY_PMK;
	} else {
		return false;
	}
	join.key_length = static_cast<uint8_t>(keyLength);
	memcpy(join.key, bytes + kRwlnJoinKey + 0xc, keyLength);
	return true;
}

// Whether a join came of rwlnPutAssociate(), by its key that is none: no such join may reach the
// device, which would try that key on a network the host has just left.
inline bool rwlnKeyIsNone(const RwlJoin &join)
{
	if (join.key_length != kRwlnNoKeyLength)
		return false;
	for (uint32_t i = 0; i < kRwlnNoKeyLength; i++)
		if (join.key[i] != kRwlnNoKey)
			return false;
	return true;
}

inline bool rwlnSameName(const uint8_t *a, uint32_t aLength, const uint8_t *b, uint32_t bLength)
{
	return aLength == bLength && aLength <= RWL_SSID_MAX && memcmp(a, b, aLength) == 0;
}

// --- The link -----------------------------------------------------------------------------------

// Whether the link is up, by macOS's own account of it (WCL_LINK_STATE_UPDATE): macOS 27 has a byte
// more ahead of the word.
inline bool rwlnReadLinkUp(const void *data)
{
	return rwlnGet<uint8_t>(data, RWLN_MACOS >= 27 ? 7 : 6) != 0;
}

inline void rwlnPutLinkStatus(void *data, const uint8_t bssid[6], bool up)
{
	memset(data, 0, kRwlnLinkStatusSize);
	memcpy(data, bssid, 6);
	rwlnPut<uint8_t>(data, 6, up ? 1 : 0);
	rwlnPut<uint32_t>(data, 8, up ? 0 : 1);
}

// How a join ended. `status` is an access point's, 0 where the join worked; `reason` is 802.11's for
// a link that ended, and `driver` the driver's own word.
struct RwlnOutcome {
	uint16_t status;
	uint16_t reason;
	uint32_t driver;
};
static constexpr RwlnOutcome kRwlnJoined = {0, 0, 0};

// The device's reason, as the family is told of it: a refused key as the key handshake a network
// lets run out, everything else with 802.11's status for a join out of time. Of a status of 1
// macOS 26.7.2 makes the same error whatever the reason beside it, and System Settings asks for the
// password again: right for a refused key alone.
inline RwlnOutcome rwlnJoinFailure(uint32_t reason)
{
	static constexpr uint32_t kError = 0xe00002bc, kTimeout = 0xe00002d6; // kIOReturnError, -Timeout
	switch (reason) {
	case RWL_JOIN_FAILED_KEY:
		return {1, 15, kError};
	case RWL_JOIN_FAILED_TIMEOUT:
	case RWL_JOIN_FAILED_NOT_FOUND:
		return {16, 0, kTimeout};
	default:
		return {16, 0, kError};
	}
}

inline void rwlnPutJoinDone(void *data, const uint8_t bssid[6], const RwlnOutcome &outcome)
{
	memset(data, 0, kRwlnJoinDoneSize);
	rwlnPut<uint16_t>(data, 0, outcome.status);
	memcpy(static_cast<uint8_t *>(data) + 5, bssid, 6);
	rwlnPut<uint32_t>(data, 0x14, outcome.driver);
}
inline void rwlnPutFirstBeacon(void *data, const uint8_t bssid[6])
{
	memset(data, 0, kRwlnFirstBeaconSize);
	memcpy(static_cast<uint8_t *>(data) + 4, bssid, 6);
}
// The join's last word, which the family waits for after a join that failed as well: without it,
// the join runs into macOS's own limit of 10 s, and the family refuses the joins after it.
inline void rwlnPutConnected(void *data, const uint8_t bssid[6], const RwlnOutcome &outcome)
{
	memset(data, 0, kRwlnConnectedSize);
	rwlnPut<uint16_t>(data, 0, outcome.status);
	rwlnPut<uint16_t>(data, 2, outcome.reason);
	memcpy(static_cast<uint8_t *>(data) + 4, bssid, 6);
	rwlnPut<uint32_t>(data, 0xc, outcome.driver);
}

#if RWLN_MACOS >= 15
// All that a join which worked is told by: the network as a scan finds it, then, in WTLWireless's
// order, the link up, which macOS leaves at once where it comes after the join's last word, and the
// join's steps. `room` holds kRwlnBeaconMax bytes.
template <typename Tell>
inline void rwlnTellJoined(void *room, const RwlNetwork &network, const void *elements, Tell tell)
{
	tell(kRwlnScanResult, room, rwlnPutBeacon(room, network, elements));
	uint8_t data[kRwlnConnectedSize];
	rwlnPutLinkStatus(data, network.bssid, true);
	tell(kRwlnLinkStatus, data, kRwlnLinkStatusSize);
	uint32_t associated[2] = {0, 0};
	tell(kRwlnAssociated, associated, sizeof(associated));
	rwlnPutJoinDone(data, network.bssid, kRwlnJoined);
	tell(kRwlnJoinDone, data, kRwlnJoinDoneSize);
	rwlnPutFirstBeacon(data, network.bssid);
	tell(kRwlnFirstBeacon, data, kRwlnFirstBeaconSize);
	rwlnPutConnected(data, network.bssid, kRwlnJoined);
	tell(kRwlnConnected, data, kRwlnConnectedSize);
}

// And one that failed, at the access point it asked for: no link, and the join's last word all the
// same.
template <typename Tell>
inline void rwlnTellJoinFailed(const uint8_t bssid[6], uint32_t reason, Tell tell)
{
	const RwlnOutcome outcome = rwlnJoinFailure(reason);
	uint32_t associated[2] = {1, 0};
	tell(kRwlnAssociated, associated, sizeof(associated));
	uint8_t data[kRwlnConnectedSize];
	rwlnPutJoinDone(data, bssid, outcome);
	tell(kRwlnJoinDone, data, kRwlnJoinDoneSize);
	rwlnPutConnected(data, bssid, outcome);
	tell(kRwlnConnected, data, kRwlnConnectedSize);
}

#else
#include "RwlnPayloads14.hpp"
#endif

// The link's quality, in macOS 26's layout and 27's, whose fields past the noise lie further on: 15
// has another, and is not told (ReimsWlanInterface::onQuality). The family ends a link whose beacons and traffic have both been silent for
// 60 s by this message's account: `beacons` counts those since the last one, `count` the messages
// so far, so that the second of its two counters is past the first, and `frames` those received.
// macOS answers a program's question for the noise from here (rwlnNoiseGiven).
inline void rwlnPutLinkQuality(void *data, int16_t signal, int16_t noise, uint32_t beacons,
                               uint32_t count, uint32_t frames)
{
	static constexpr size_t kLater = RWLN_MACOS >= 27 ? 0x50 : 0, kLast = RWLN_MACOS >= 27 ? 0x58 : 0;
	memset(data, 0, kRwlnLinkQualitySize);
	rwlnPut<uint8_t>(data, 0x00, 1); // the signal is given
	rwlnPut<int32_t>(data, 0x04, signal);
	if (rwlnNoiseGiven(signal, noise)) {
		rwlnPut<uint8_t>(data, 0x0b, 1);
		rwlnPut<int16_t>(data, 0x0c, static_cast<int16_t>(signal - noise));
		rwlnPut<uint8_t>(data, 0x0e, 1);
		rwlnPut<int16_t>(data, 0x10, noise);
	}
	rwlnPut<uint32_t>(data, kLater + 0x14, count);
	rwlnPut<uint32_t>(data, kLater + 0x1c, count + 1);
	rwlnPut<uint32_t>(data, kLater + 0x24, frames);
	rwlnPut<uint32_t>(data, kLater + 0x28, beacons);
	rwlnPut<uint32_t>(data, kLater + 0x2c, beacons);
	rwlnPut<uint8_t>(data, kLater + 0x30, 1);
	rwlnPut<uint8_t>(data, kLater + 0x54, 1);
	rwlnPut<uint8_t>(data, kLast + 0x1d8, 1);
	rwlnPut<uint8_t>(data, kLast + 0x1d9, 1);
}
inline void rwlnPutBeacons(void *data, uint32_t beacons)
{
	memset(data, 0, kRwlnBeaconsSize);
	rwlnPut<uint32_t>(data, 0x54, beacons);
}

// How many beacons a network sends in `ms` milliseconds, at least one.
inline uint32_t rwlnBeaconsIn(uint64_t ms, uint16_t interval)
{
	// Not 0: `1024ull * (interval ? interval : 100)`.
	const uint64_t beacons = ms * 1000 / (1024ull * (interval ? interval : 100));
	return beacons == 0 ? 1 : beacons > 10000 ? 10000 : static_cast<uint32_t>(beacons);
}

// The capability bits WTLWireless reports (abi/NOTICE), which hold for any adapter: those that come
// of a chip's or its firmware's features stay clear, but on macOS 26 for the three named here.
// Without the first two, macOS finds no way into a network of WPA3 alone and says so to its user
// before it asks the driver; the host's adapter does what they promise. The third says that there
// may be networks on 6 GHz. The block is 0x18 bytes on macOS 15, four fewer on 14 and four more on
// 26, which stay as the caller has them. `awdl` says that the host's radio can do AWDL, which macOS
// asks for an interface of its own only then. With a channel of 5 GHz in `channels`, it says that
// AWDL may use both bands, and macOS asks for the channels (rwlnPutChannelsInfo); without, macOS
// keeps AWDL to channel 6. With RWL_AWDL_SOLO there, macOS 26 on x86-64 is told that AWDL may have
// the radio on one channel alone, and that it can receive AirPlay there.
static constexpr uint32_t kRwlnProtectedFrames = 52; // protected management frames
static constexpr uint32_t kRwlnPasswordKey = 75;     // WPA3's way to prove a password
static constexpr uint32_t kRwlnSixGhzBand = 94;      // the 6 GHz band
static constexpr uint32_t kRwlnAwdl = 32;
static constexpr uint32_t kRwlnAwdlTwoBands = 29;
// One channel for as long as two devices need it, which macOS 26 wants for AirPlay over AWDL.
static constexpr uint32_t kRwlnAwdlSolo = 51;
// AirPlay's receiver over AWDL: with it, macOS 26 marks its own AWDL frames as a receiver's while its
// AirPlay Receiver is on, and another Mac sends its screen over AWDL to no peer without that mark.
static constexpr uint32_t kRwlnAwdlSink = 89;
static constexpr size_t kRwlnCapabilitiesTold = 4 + (RWLN_MACOS >= 15 ? 0x14 : RWLN_MACOS >= 14 ? 0x10 : 0x0a);
inline void rwlnPutCapabilities(void *data, bool awdl = false, uint32_t channels = 0)
{
	static constexpr uint8_t kBits[kRwlnCapabilitiesTold - 4] = {0x6f, 0xe6, 0x73, 0x04, 0,
	                                                                  0x41, 0x04, 0,    0x01, 0x02};
	auto *bits = static_cast<uint8_t *>(data) + 4;
	rwlnPut<uint32_t>(data, 0, 1);
	memcpy(bits, kBits, sizeof(kBits));
	if (RWLN_MACOS >= 26) {
		bits[kRwlnProtectedFrames / 8] |= 1u << kRwlnProtectedFrames % 8;
		bits[kRwlnPasswordKey / 8] |= 1u << kRwlnPasswordKey % 8;
		bits[kRwlnSixGhzBand / 8] |= 1u << kRwlnSixGhzBand % 8;
	}
	if (awdl)
		bits[kRwlnAwdl / 8] |= 1u << kRwlnAwdl % 8;
	if (awdl && RWLN_AWDL_AIRPLAY && (channels & RWL_AWDL_SOLO)) {
		bits[kRwlnAwdlSolo / 8] |= 1u << kRwlnAwdlSolo % 8;
		bits[kRwlnAwdlSink / 8] |= 1u << kRwlnAwdlSink % 8;
	}
	if (awdl && rwlnAwdlTwoBands(channels))
		bits[kRwlnAwdlTwoBands / 8] |= 1u << kRwlnAwdlTwoBands % 8;
}

// The adapter is there and on.
inline void rwlnPutAvailable(void *data)
{
	memset(data, 0, kRwlnAvailableSize);
	rwlnPut<uint32_t>(data, 0x00, 3);
#if RWLN_MACOS < 15
	rwlnPut<uint32_t>(data, 0x04, 0x7f);
#endif
	rwlnPut<uint32_t>(data, 0x08, 1);
	rwlnPut<uint32_t>(data, 0x10, 0xe0821803);
}

// The network stack's own measure of a link: 100 good, 50 poor, 20 barely there.
inline int rwlnLinkMeasure(int16_t signal) { return signal >= -75 ? 100 : signal >= -85 ? 50 : 20; }
