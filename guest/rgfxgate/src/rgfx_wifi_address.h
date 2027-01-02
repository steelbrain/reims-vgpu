// The address of a Wi-Fi card that an arm64 guest's device tree names. A Mac's firmware writes its own
// there, and a VM's has none. What signs the requests of an Apple Account in macOS looks for it:
// without one each signature ends with the error -44006, so a sign-in ended after the password
// (**measured**, macOS 27.3, with no account: docs/qemu.md, "arm64 guests: signing in to an Apple
// Account"). That this property is what it lacks was found by others who run macOS 27 on tablets. No
// kernel or Graft dependency: tests/wifi_address_test.cpp runs the code the kext runs.
#pragma once
#include <stddef.h>
#include <stdint.h>

// The property, in the device tree's /chosen, and the one there that the address is made from: the
// VM's ECID, which reims-ctl makes at random for each VM and macOS is bound to for good.
#define RGFX_WIFI_ADDRESS_PROPERTY "mac-address-wifi0"
#define RGFX_ECID_PROPERTY "unique-chip-id"
enum { kRgfxAddressBytes = 6, kRgfxEcidBytes = 8 };

// The address of the VM with the ECID `ecid`: always the same one, and another for another VM. It is a
// locally administered address (bit 1 of its first byte), which no maker gives a card, so it is no
// real Mac's, and of one station, not of a group (bit 0). The ECID is mixed first (the last step of
// the splitmix64 generator), so the address doesn't show it.
static inline void rgfx_wifi_address(const uint8_t ecid[kRgfxEcidBytes],
                                     uint8_t address[kRgfxAddressBytes]) {
	uint64_t x = 0;
	for (int i = 0; i < kRgfxEcidBytes; i++)
		x |= (uint64_t)ecid[i] << (8 * i);
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	x ^= x >> 31;
	for (int i = 0; i < kRgfxAddressBytes; i++)
		address[i] = (uint8_t)(x >> (8 * i));
	address[0] = (uint8_t)((address[0] & ~1u) | 2u);
}
