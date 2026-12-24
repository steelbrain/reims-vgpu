/*
 * How much of a caller's block the kext reads or writes for each request it takes on macOS 13,
 * 12 and 11, by the request's number. It is never more than the smallest block any caller hands over,
 * some of them on their own stack, and a request with no block here is refused, whatever the
 * layouts of a later release hold. Nothing here needs the kernel, so the native tests run it
 * (tests/blocks_test.cpp).
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "abi/Release.h"
#if !RWLN_SKYWALK
#include "abi/RequestsAwdl13.h"
#endif

struct RwlnBlock {
	uint16_t number;
	uint16_t get, set; // 0 where the kext does not take the request that way
	bool bare;         // it sets something with no data to read, and may come with no block
};

// A Wi-Fi driver of these releases keeps a scan's result itself: its block has room for the
// result's address. For the elements of the network joined, macOS 12 and 11 give the address of
// a buffer. macOS 12's request for that network itself comes with the asking program's own memory,
// which a driver cannot write as it stands, so there it is refused; macOS 11 has no such request.
static constexpr RwlnBlock kRwlnBlocks[] = {
    {0x01, 0x28, 0, false},    // SSID
    {0x02, 0x0c, 0, false},    // AUTH_TYPE
    {0x04, 0x10, 0, false},    // CHANNEL
    {0x05, 0x08, 0, false},    // POWERSAVE
    {0x08, 0x0c, 0, false},    // RATE
    {0x09, 0x0c, 0, false},    // BSSID
    {0x0a, 0, 0x50, false},    // SCAN_REQ, as far as its first channel
    {0x0b, 0x08, 0, false},    // SCAN_RESULT
    {0x0c, 0x10, 0, false},    // CARD_CAPABILITIES
    {0x0d, 0x08, 0, false},    // STATE
    {0x0e, 0x0c, 0, false},    // PHY_MODE
    {0x0f, 0x08, 0, false},    // OP_MODE
    {0x10, 0x34, 0, false},    // RSSI
    {0x11, 0x34, 0, false},    // NOISE
    {0x13, 0x0c, 0x0c, false}, // POWER
    {0x14, 0, 0xcc, false},    // ASSOCIATE
    {0x16, 0, 0x08, true},     // DISASSOCIATE, whose reason alone is read
    {0x1b, 0x1d0, 0, false},   // SUPPORTED_CHANNELS
    {0x2b, 0x40, 0, false},    // DRIVER_VERSION
    {0x2c, 0x40, 0, false},    // HARDWARE_VERSION
    {0x2e, 0x108, 0, false},   // RSN_IE
    {0x30, RWLN_MACOS >= 13 ? 0x408 : 0x10, 0, false}, // AP_IE_LIST
    {0x32, 0x08, 0, false},    // ASSOCIATION_STATUS
    {0x33, 0x08, 0x08, false}, // COUNTRY_CODE
    {0x37, 0x08, 0, false},    // GUARD_INTERVAL
    {0x39, 0x08, 0, false},    // MCS
    {0x5a, 0, 0, true},        // SCANCACHE_CLEAR
#if RWLN_MACOS >= 13
    {0x67, 0x48c, 0, false}, // CURRENT_NETWORK
#endif
#if RWLN_AWDL
    {0x5e, 0, 0x20, false}, // VIRTUAL_IF_CREATE, which gets the new interface's name
#endif
    {0x9c, 0x20, 0, false},  // LINK_CHANGED_EVENT_DATA
    {0xc3, 0x14, 0, false},  // MCS_VHT
    {0xfe, 0x1d0, 0, false}, // HW_SUPPORTED_CHANNELS
    {0x167, 0x0c, 0, false}, // HW_ADDR
    {0x16b, 0, 0, true},     // USB_HOST_NOTIFICATION
    {0x170, 0, 0x0a, false}, // SET_MAC_ADDRESS
    {0x17e, 0, 0, true},     // ABORT_SCAN
    {0x1d5, 0, 0, true},     // OS_FEATURE_FLAGS
};

// The room an answer is made in: more than any request here reads or writes.
static constexpr size_t kRwlnBlockMax = RWLN_AWDL ? 0x1c00 : 0x800;

// The request's entry, null where the kext does not take it.
inline const RwlnBlock *rwlnBlock(int number, bool set)
{
	for (const RwlnBlock &block : kRwlnBlocks)
		if (block.number == number)
			return (set ? block.set != 0 || block.bare : block.get != 0) ? &block : nullptr;
	return nullptr;
}

#if !RWLN_SKYWALK
// Those of awdl0, which has the numbers to itself: some are the station's too, with another block.
static constexpr RwlnBlock kRwlnAwdlBlocks[] = {
#define RWLN_BLOCK(kind, method, argument, number, size)                                           \
	{number, #method[0] == 's' ? 0 : size, #method[0] == 's' ? size : 0, size == 0},
    RWLN_AWDL_NUMBERED(RWLN_BLOCK)
#undef RWLN_BLOCK
};
// What the adapter itself is asked by way of awdl0, and answers as for the station: what it can do,
// and the versions. macOS 11's airportd leaves an interface down whose driver has no version.
inline bool rwlnAwdlAsksAdapter(int number, bool set)
{
	return !set && (number == 0x0c || number == 0x2b || number == 0x2c);
}
inline const RwlnBlock *rwlnAwdlBlock(int number, bool set)
{
	for (const RwlnBlock &block : kRwlnAwdlBlocks)
		if (block.number == number && (set ? block.set != 0 || block.bare : block.get != 0))
			return &block;
	return nullptr;
}
#endif

// Whether an address is the kernel's own: on x86-64 all of them, and no program's, have the top bit.
inline bool rwlnInKernel(const void *address)
{
	return static_cast<int64_t>(reinterpret_cast<uintptr_t>(address)) < 0;
}

// Has `take` answer in `room`, kRwlnBlockMax bytes that are clear, in place of the caller's block:
// what the caller gave is there, as far as `size` goes, and what it asked for goes back that far.
template <typename Take>
inline auto rwlnInBlock(void *data, size_t size, bool set, void *room, Take take)
{
	if (data)
		memcpy(room, data, size);
	const auto result = take(room);
	if (data && !set && result == 0)
		memcpy(data, room, size);
	return result;
}
