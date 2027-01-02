/*
 * The address macOS 27 is given for the station. An arm64 guest's device tree names one for a Wi-Fi
 * card, /chosen's mac-address-wifi0, which a Mac's firmware writes there and RgfxGate in a VM, with or
 * without our card, as macOS signs the requests of an Apple Account with it
 * (../../rgfxgate/src/rgfx_wifi_address.h). The card takes the same one, so that macOS is told of one
 * address alone; where the tree has none yet, the one RgfxGate is to write, which both make of the
 * VM's ECID. On the older releases the card keeps the address the host gives it: macOS keeps a
 * card's settings by its address, and VMs have them already.
 *
 * Nothing here needs the kernel, so the native tests run it (tests/address_test.cpp).
 */

#pragma once

#include <string.h>

#include "rgfx_wifi_address.h"

inline bool rwlnStationAddress(const uint8_t address[6])
{
	uint8_t any = 0;
	for (int i = 0; i < 6; i++)
		any |= address[i];
	return any && !(address[0] & 1);
}

// The station's address into `station`, which holds the host's: by the two properties of /chosen, each
// null where it is not there, with its length in bytes.
inline void rwlnPickAddress(const void *named, size_t namedLength, const void *ecid, size_t ecidLength,
                            uint8_t station[6])
{
	uint8_t address[kRgfxAddressBytes] = {};
	if (named && namedLength == sizeof(address))
		memcpy(address, named, sizeof(address));
	if (!rwlnStationAddress(address) && ecid && ecidLength == kRgfxEcidBytes)
		rgfx_wifi_address(static_cast<const uint8_t *>(ecid), address);
	if (rwlnStationAddress(address))
		memcpy(station, address, sizeof(address));
}
