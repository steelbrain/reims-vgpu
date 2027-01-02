// The address macOS 27 is given for the station (RwlnAddress.hpp): the one the device tree names, the
// one RgfxGate is to write there, or the host's.
#include "RwlnAddress.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>

namespace {

const uint8_t kHost[6] = {0x52, 0x54, 0, 0x7b, 0x0f, 0x9b};
// A macOS 27.3 VM's ECID, and the address RgfxGate named in its device tree.
const uint8_t kEcid[8] = {0xca, 0xdc, 0xf9, 0x0e, 0xd5, 0xe4, 0xfd, 0x29};
const uint8_t kOfEcid[6] = {0x02, 0xa2, 0xfb, 0x62, 0xd5, 0x97};
const uint8_t kNamed[6] = {0xa4, 0x77, 0xf3, 1, 2, 3};

bool picks(const void *named, size_t namedLength, const void *ecid, size_t ecidLength, const uint8_t want[6])
{
	uint8_t station[6];
	std::memcpy(station, kHost, 6);
	rwlnPickAddress(named, namedLength, ecid, ecidLength, station);
	return std::memcmp(station, want, 6) == 0;
}

} // namespace

int main()
{
	const uint8_t none[6] = {}, group[6] = {1, 2, 3, 4, 5, 6};
	check(picks(kNamed, 6, kEcid, 8, kNamed), "the one the device tree names");
	check(picks(nullptr, 0, kEcid, 8, kOfEcid), "the one RgfxGate is to write, before it has");
	check(picks(none, 6, kEcid, 8, kOfEcid) && picks(group, 6, kEcid, 8, kOfEcid) && picks(kNamed, 5, kEcid, 8, kOfEcid),
	      "a property that names no station is none");
	check(picks(nullptr, 0, nullptr, 0, kHost) && picks(nullptr, 0, kEcid, 4, kHost),
	      "the host's where the tree says nothing");
	std::printf("address_test: OK (%d checks)\n", checks);
	return 0;
}
