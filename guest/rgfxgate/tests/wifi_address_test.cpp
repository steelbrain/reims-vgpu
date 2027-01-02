// The Wi-Fi address RgfxGate names in an arm64 guest's device tree (src/rgfx_wifi_address.h), and
// that the kext names it before the guest's first service starts.
#include "rgfx_wifi_address.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>

static int gFailed;
static void check(bool ok, const char *what) {
	if (!ok) {
		printf("FAIL: %s\n", what);
		gFailed++;
	}
}

static std::string addressOf(uint64_t id) {
	uint8_t ecid[kRgfxEcidBytes], address[kRgfxAddressBytes];
	for (int i = 0; i < kRgfxEcidBytes; i++)
		ecid[i] = (uint8_t)(id >> (8 * i));
	rgfx_wifi_address(ecid, address);
	return std::string(reinterpret_cast<const char *>(address), sizeof(address));
}

int main() {
	// What macOS looks for, by its exact name, and what the address is made from.
	check(strcmp(RGFX_WIFI_ADDRESS_PROPERTY, "mac-address-wifi0") == 0, "the property's name");
	check(strcmp(RGFX_ECID_PROPERTY, "unique-chip-id") == 0, "the ECID's name");

	// A VM keeps its address: these two don't change with a later RgfxGate.
	check(addressOf(0x0123456789abcdefULL) == std::string("\x9e\xaa\x8f\xa4\x07\x38", 6), "an ECID's address");
	check(addressOf(0) == std::string("\xae\xcd\x1d\x7b\x39\xa8", 6), "the address of an ECID of zeros");

	std::set<std::string> seen;
	for (uint64_t id = 0; id < 4096; id++) {
		const std::string address = addressOf(id);
		check((address[0] & 2) != 0, "a locally administered address, no maker's");
		check((address[0] & 1) == 0, "one station's, not a group's");
		seen.insert(address);
	}
	check(seen.size() == 4096, "VMs whose ECIDs are close have addresses of their own");

	// The kext names it as it starts, ahead of the hooks and whether or not they can be placed.
	std::ifstream in(RGFX_GATE_SRC "/RgfxGate.cpp");
	const std::string source{std::istreambuf_iterator<char>(in), {}};
	const size_t named = source.find("rgfxgate::installWifiAddress();");
	const size_t hooks = source.find("if (!rgfxgate::installHooks())");
	check(named != std::string::npos && hooks != std::string::npos && named < hooks,
	      "the kext names the address before it places its hooks");

	if (gFailed == 0)
		printf("wifi_address_test: ok\n");
	return gFailed != 0;
}
