// The wire of the reims-wlan device as the kext compiles it: each record's size and each field's
// place are those reims_wlan_wire_sizes.h gives the wire's version, and the Info.plist matches the
// device the wire names. The Makefile compiles it for the guest's target too.
#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>

#include "check.hpp"
#include "reims_wlan_wire.h"

#define RWL_WIRE_SIZE(T, n) static_assert(sizeof(T) == n, #T " changed size without RWL_VERSION");
#define RWL_WIRE_FIELD(T, f, at) static_assert(offsetof(T, f) == at, #T "." #f " moved");
#include "reims_wlan_wire_sizes.h"
#undef RWL_WIRE_SIZE
#undef RWL_WIRE_FIELD
static_assert(RWL_WIRE_SIZES_VERSION == RWL_VERSION, "the sizes are another version's");

int main()
{
#define RWL_WIRE_SIZE(T, n) checks++;
#define RWL_WIRE_FIELD(T, f, at) checks++;
#include "reims_wlan_wire_sizes.h"
	std::ifstream file(RWLN_SRC "/Info.plist");
	std::stringstream text;
	text << file.rdbuf();
	char match[64];
	std::snprintf(match, sizeof(match), "<string>0x%04x%04x</string>", RWL_PCI_DEVICE_ID,
	              RWL_PCI_VENDOR_ID);
	check(text.str().find(match) != std::string::npos, "Info.plist matches the wire's device");

	// A side that waits past an index is woken as the other passes it, once, and also where the
	// index wraps.
	check(!rwl_passed(5, 5, 5), "nothing moved");
	check(!rwl_passed(5, 5, 3), "an index reached is not passed");
	check(rwl_passed(5, 6, 5) && rwl_passed(5, 9, 2), "an index passed");
	check(!rwl_passed(5, 9, 6), "one passed before is not passed again");
	check(rwl_passed(0xffffffff, 0, 0xffffffff), "across the wrap");
	check(!rwl_passed(0xffffffff, 40, 0), "one left behind stays behind");
	std::printf("wire_test: OK (%d checks)\n", checks);
	return 0;
}
