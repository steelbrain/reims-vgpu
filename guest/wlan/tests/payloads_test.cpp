// What the kext writes for macOS's Wi-Fi family and reads from it (RwlnPayloads.hpp), at the
// offsets the family of the release it is built for has them.
#include <cstring>
#include <vector>

#include "RwlnPayloads.hpp"
#include "check.hpp"

namespace {

// Where the releases' layouts part, in numbers of the test's own.
struct Expected {
	size_t beaconFlags, elements, beaconMax, extended, security, associate, capabilities;
	bool sixGhz;
	size_t linkUp, quality, later, last, station; // macOS 27 has the quality's later fields further on
};
constexpr Expected k26 = {0x40, 0x44, 0x844, 0x214, 0x113, 0x38c, 0x1c, true, 6, 0x1dc, 0, 0, 0x200};
constexpr Expected k27 = {0x40, 0x44, 0x844, 0x224, 0x120, 0x290, 0x1c, true, 7, 0x250, 0x50, 0x58, 0x1fc};
constexpr Expected k15 = {0x3c, 0x40, 0x840, 0x1e0, 0xdd, 0x384, 0x18, false, 6, 0x1dc, 0, 0, 0x200};
constexpr Expected k14 = {0x3c, 0x40, 0x840, 0x1e0, 0xdd, 0x384, 0x14, false, 6, 0x1dc, 0, 0, 0x200}; // 15's, but one
constexpr Expected k13 = {0x3c, 0x40, 0x840, 0x1e0, 0xdd, 0x384, 0x0e, false, 6, 0x1dc, 0, 0, 0x200}; // and 12's
constexpr Expected kIs = RWLN_MACOS == 27   ? k27
                         : RWLN_MACOS == 26 ? k26
                         : RWLN_MACOS == 15 ? k15
                         : RWLN_MACOS == 14 ? k14
                                            : k13;

RwlNetwork network(uint8_t band, uint8_t channel, uint8_t center, uint16_t width)
{
	RwlNetwork n = {};
	std::memcpy(n.ssid, "made up", 7);
	n.ssid_length = 7;
	const uint8_t bssid[6] = {2, 0, 0, 0, 0, 9};
	std::memcpy(n.bssid, bssid, 6);
	n.band = band;
	n.channel = channel;
	n.center = center;
	n.width = width;
	n.signal = -52;
	n.noise = -95;
	n.beacon_interval = 100;
	n.capability = 0x0411;
	return n;
}

void channels()
{
	check(rwlnChannelSpec(RWL_BAND_2, 6, 6, 20) == 0x1006, "channel 6");
	check(rwlnChannelSpec(RWL_BAND_5, 36, 36, 20) == 0xd024, "channel 36");
	check(rwlnChannelSpec(RWL_BAND_5, 36, 38, 40) == 0xd826, "36 below, 40 MHz");
	check(rwlnChannelSpec(RWL_BAND_5, 40, 38, 40) == 0xd926, "40 above, 40 MHz");
	check(rwlnChannelSpec(RWL_BAND_5, 44, 42, 80) == 0xe22a, "44, 80 MHz, the third of four");
	check(rwlnChannelSpec(RWL_BAND_5, 64, 50, 160) == 0xef32, "64, 160 MHz, the last of eight");
	check(rwlnChannelSpec(RWL_BAND_5, 100, 42, 80) == 0xd064, "a width the numbers do not bear out");
	check(rwlnChannelSpec(RWL_BAND_6, 5, 5, 20) == 0x5005, "6 GHz's channel 5");
	check(rwlnChannelSpec(RWL_BAND_6, 37, 39, 80) == 0x6127, "its 37, 80 MHz, the second of four");
	check(rwlnChannelSpec(RWL_BAND_6, 233, 233, 20) == 0x50e9, "its last");
	check(rwlnChannelSpec(RWL_BAND_6, 5, 15, 160) == 0x690f, "its 5, 160 MHz, the second of eight");
	check(rwlnChannelFlags(RWL_BAND_2, 1, 3, 40) == (0x8 | 0x4 | 0x200), "1, 40 MHz upwards");
	check(rwlnChannelFlags(RWL_BAND_5, 52, 58, 80) == (0x10 | 0x100 | 0x400), "52, radar, 80 MHz");
	check(rwlnChannelFlags(RWL_BAND_5, 149, 149, 20) == (0x10 | 0x2), "149");
	check(rwlnChannelFlags(RWL_BAND_6, 5, 5, 20) == 0x2002 &&
	          rwlnChannelFlags(RWL_BAND_6, 5, 3, 40) == 0x2004 &&
	          rwlnChannelFlags(RWL_BAND_6, 101, 103, 80) == 0x2400 &&
	          rwlnChannelFlags(RWL_BAND_6, 5, 15, 160) == 0x2800,
	      "6 GHz, its widths, and no radar there");
	RwlNetwork at = {};
	at.band = RWL_BAND_5;
	at.channel = 100;
	at.center = 106;
	at.width = 80;
	uint32_t moved[kRwlnChannelSize / 4 + 1] = {0, 0, 0, 7};
	rwlnPutChannel(moved, at);
	check(moved[0] == 1 && moved[1] == 100 && moved[2] == (0x10 | 0x100 | 0x400) && moved[3] == 7,
	      "a network's channel, in 12 bytes");
	std::vector<uint8_t> list(8 + 12 * kRwlnChannelsMax);
	const uint32_t n = rwlnPutChannels(list.data());
	check(n == (kIs.sixGhz ? 97 : 38) && n <= kRwlnChannelsMax &&
	          rwlnGet<uint32_t>(list.data(), 4) == n,
	      "the channels offered");
	const size_t last = 8 + 12 * (n - 1);
	check(rwlnGet<uint32_t>(list.data(), last + 4) == (kIs.sixGhz ? 233 : 165) &&
	          rwlnGet<uint32_t>(list.data(), last + 8) == (kIs.sixGhz ? 0x2082 : 0x92),
	      "the last of them");
	check(rwlnGet<uint32_t>(list.data(), 8 + 12 * 13 + 4) == 36 &&
	          rwlnGet<uint32_t>(list.data(), 8 + 12 * 13 + 8) == 0x92,
	      "36 follows 13");
	std::vector<uint8_t> core(kRwlnCoreChannelsSize + 1, 0xa5);
	check(rwlnPutCoreChannels(core.data()) == n && rwlnGet<uint16_t>(core.data(), 0xc80) == n &&
	          core[0xc85] == 0 && core[0xc86] == 0xa5,
	      "the same channels for macOS's core, in a block of its size");
	auto entry = [&](size_t at) { return rwlnGet<uint64_t>(core.data(), 8 * at); };
	check(entry(0) == 0x0001000000001001 && entry(13) == 0x002400000000d024 &&
	          entry(17) == 0x023400000000d034,
	      "1, 36 and 52, the last shared with radar");
	check(entry(n - 1) == (kIs.sixGhz ? 0x00e90000000050e9 : 0x00a500000000d0a5) && entry(n) == 0,
	      "the last of them, and none after it");
	std::vector<uint8_t> info(kRwlnChannelsInfoSize);
	check(rwlnPutChannelsInfo(info.data(), RWL_AWDL_CHANNEL_44 | RWL_AWDL_CHANNEL_149) == 38 &&
	          rwlnGet<uint16_t>(info.data(), kRwlnChannelsInfoHead - 2) == 38,
	      "AWDL's channels, on two bands");
	auto is = [&](size_t at, uint16_t spec, uint8_t channel, uint8_t radar, uint8_t two, uint8_t five) {
		static constexpr size_t kAt[][5] = {{0x0a, 0x10a, 0x20a, 0x30a, 0x38a},
		                                    {0x0a, 0x32a, 0x64a, 0x96a, 0xafa},
		                                    {0x0e, 0x32e, 0x64e, 0x96e, 0xafe}};
		const auto &where = kAt[RWLN_MACOS >= 14 ? 2 : RWLN_MACOS >= 13 ? 1 : 0];
		return rwlnGet<uint16_t>(info.data(), where[0] + 2 * at) == spec && info[where[1] + at] == channel &&
		       info[where[2] + at] == radar && info[where[3] + at] == two && info[where[4] + at] == five;
	};
	check(is(5, 0x1006, 6, 0, 1, 0) && is(15, 0xd02c, 44, 0, 0, 1) && is(17, 0xd034, 52, 1, 0, 1) &&
	          is(33, 0xd095, 149, 0, 0, 1) && is(38, 0, 0, 0, 0, 0),
	      "6, 44, 52 with radar and 149, and none after the last");
	info.assign(info.size(), 0);
	check(rwlnPutChannelsInfo(info.data(), RWL_AWDL_CHANNEL_44) == 37 && is(15, 0xd02c, 44, 0, 0, 1) &&
	          is(33, 0xd099, 153, 0, 0, 1),
	      "and no 149 where the host does not go there");
}

// What AWDL's link does, from the device's registers to the elements macOS asks for.
void abilities()
{
	RwlnAbilities can = {};
	check(!can.ht() && !can.vht(), "a host that names neither");
	can.words[0] = 0xff03006f; // 20 and 40 MHz, the first eight rates
	can.words[6] = 0x0000ffff; // the body's last two bytes, which macOS takes no element with
	can.words[7] = 0x03800032;
	can.words[9] = 0xeeddccbb;
	check(can.ht() && can.vht(), "a host that names both");
	std::vector<uint8_t> ht(kRwlnHtCapabilitySize + 1, 0xa5), vht(kRwlnVhtCapabilitySize + 1, 0xa5);
	rwlnPutHtCapability(ht.data(), can);
	const uint8_t htStart[] = {1, 0, 0, 0, 45, 26, 0x6f, 0x00, 0x03, 0xff, 0};
	check(std::memcmp(ht.data(), htStart, sizeof(htStart)) == 0 && ht[0x1e] == 0 &&
	          ht[0x1f] == 0 && ht[0x20] == 0xa5,
	      "the HT element");
	rwlnPutVhtCapability(vht.data(), can);
	const uint8_t vhtStart[] = {1, 0, 0, 0, 191, 12, 0x32, 0x00, 0x80, 0x03, 0, 0, 0, 0};
	const uint8_t vhtEnd[] = {0xbb, 0xcc, 0xdd, 0xee, 0, 0, 0xa5};
	check(std::memcmp(vht.data(), vhtStart, sizeof(vhtStart)) == 0 &&
	          std::memcmp(vht.data() + 14, vhtEnd, sizeof(vhtEnd)) == 0,
	      "the VHT element, with nothing after its body");
	can = {};
	can.words[6] = 0x00000100;
	check(!can.ht(), "nor one that says a thing in those two bytes alone");
}

// Whether `fault` is there and names `what`.
bool says(const char *fault, const char *what) { return fault && std::strcmp(fault, what) == 0; }

void networks()
{
	RwlNetwork n = network(RWL_BAND_5, 44, 42, 80);
	n.elements_length = 4;
	check(rwlnNetworkGood(n, 4), "a network");
	check(says(rwlnNetworkFault(n, 3), "elements"), "elements past the record's end");
	n.elements_length = RWL_ELEMENTS_MAX + 1;
	check(says(rwlnNetworkFault(n, 1u << 20), "elements"), "elements past their most");
	n = network(RWL_BAND_6, 5, 7, 80);
	check(kIs.sixGhz ? rwlnNetworkGood(n, 0) : says(rwlnNetworkFault(n, 0), "band"),
	      "a 6 GHz network, on macOS 26");
	n = network(RWL_BAND_6 + 1, 5, 7, 80);
	check(says(rwlnNetworkFault(n, 0), "band"), "a band there is not");
	n = network(RWL_BAND_2, 1, 1, 20);
	n.ssid_length = 33;
	check(says(rwlnNetworkFault(n, 0), "name"), "a name too long");
	n = network(RWL_BAND_2, 1, 1, 20);
	n.bssid[0] = 1;
	check(says(rwlnNetworkFault(n, 0), "address"), "a group's address");
	n.bssid[0] = n.bssid[5] = 0;
	check(says(rwlnNetworkFault(n, 0), "address"), "no address");
	n = network(RWL_BAND_2, 0, 0, 20);
	check(says(rwlnNetworkFault(n, 0), "channel"), "no channel");

	n = network(RWL_BAND_5, 44, 42, 80);
	const uint8_t elements[] = {0, 1, 'x'};
	n.elements_length = sizeof(elements);
	std::vector<uint8_t> m(kRwlnBeaconMax, 0xee);
	check(rwlnPutBeacon(m.data(), n, elements) == kIs.elements + 3, "a beacon's length");
	check(rwlnGet<uint32_t>(m.data(), 0) == 3 && rwlnGet<uint16_t>(m.data(), 4) == 0xe22a &&
	          std::memcmp(&m[6], "made up\0", 8) == 0 && m[0x26] == 7 && m[0x27] == 44 &&
	          std::memcmp(&m[0x29], n.bssid, 6) == 0,
	      "its network");
	check(rwlnGet<int32_t>(m.data(), 0x30) == -52 && rwlnGet<int16_t>(m.data(), 0x34) == -95 &&
	          rwlnGet<int16_t>(m.data(), 0x36) == 43 &&
	          rwlnGet<uint16_t>(m.data(), 0x38) == 100 && rwlnGet<uint16_t>(m.data(), 0x3a) == 0x411 &&
	          rwlnGet<uint32_t>(m.data(), kIs.beaconFlags) == 0x7082,
	      "its signal and noise, and that both are given");
	n.noise = 0;
	rwlnPutBeacon(m.data(), n, elements);
	check(rwlnGet<uint32_t>(m.data(), 0x34) == 0 &&
	          rwlnGet<uint32_t>(m.data(), kIs.beaconFlags) == 0x4082,
	      "and no noise where the host knows none");
	RwlNetwork weak = n;
	for (const int16_t signal : {int16_t(-95), int16_t(-96)}) {
		weak.signal = signal;
		weak.noise = -95;
		rwlnPutBeacon(m.data(), weak, elements);
		check(rwlnGet<int32_t>(m.data(), 0x30) == signal && rwlnGet<uint32_t>(m.data(), 0x34) == 0 &&
		          rwlnGet<uint32_t>(m.data(), kIs.beaconFlags) == 0x4082,
		      "nor one the signal is not above");
	}
	check(m[kIs.elements] == 0 && m[kIs.elements + 2] == 'x' && m[kIs.elements + 3] == 0xee,
	      "its elements, and nothing past them");

	// The family's buffer for the network joined holds the longest beacon and no more.
	const std::vector<uint8_t> most(RWL_ELEMENTS_MAX, 0x5a);
	n.elements_length = RWL_ELEMENTS_MAX;
	std::vector<uint8_t> longest(kIs.beaconMax + 1, 0xee);
	check(kRwlnBeaconMax == kIs.beaconMax &&
	          rwlnPutBeacon(longest.data(), n, most.data()) == kIs.beaconMax,
	      "the longest beacon's length");
	check(longest[kIs.beaconMax - 1] == 0x5a && longest[kIs.beaconMax] == 0xee,
	      "the longest beacon ends with the buffer");
}

// The joined network's beacon as a frame, which macOS tells a hidden network by.
void frame()
{
	std::vector<uint8_t> d(kRwlnFrameSize + 1, 0xee);
	RwlNetwork n = network(RWL_BAND_5, 44, 42, 80);
	const size_t name = n.ssid_length;
	// The name as the device has it in its elements gives way to the network's own; the last is cut.
	const std::vector<uint8_t> e = {0, 0, 1, 2, 0x8c, 0x12, 61, 1, 44, 48, 20, 1};
	n.elements_length = static_cast<uint32_t>(e.size());
	rwlnPutFrame(d.data(), n, e.data());
	const uint8_t *f = d.data() + 4;
	check(rwlnGet<uint32_t>(d.data(), 0) == 36 + 2 + name + 4 + 3, "the frame's length");
	check(f[0] == 0x80 && f[1] == 0 && f[4] == 0xff && f[9] == 0xff, "a beacon, to every station");
	check(std::memcmp(f + 10, n.bssid, 6) == 0 && std::memcmp(f + 16, n.bssid, 6) == 0,
	      "from the network's access point");
	check(rwlnGet<uint16_t>(f, 32) == n.beacon_interval && rwlnGet<uint16_t>(f, 34) == n.capability,
	      "its fixed fields");
	check(name > 0 && f[36] == 0 && f[37] == name && std::memcmp(f + 38, n.ssid, name) == 0,
	      "the network's name comes first");
	check(std::memcmp(f + 38 + name, e.data() + 2, 7) == 0 && f[38 + name + 7] == 0,
	      "the other elements, whole, and nothing past them");
	check(d[0x804] == 0 && d[kRwlnFrameSize] == 0xee, "the block ends where macOS's does");

	std::vector<uint8_t> most(RWL_ELEMENTS_MAX, 0x5a);
	for (size_t at = 0; at + 2 <= most.size(); at += 256) {
		most[at] = 221;
		most[at + 1] = 254;
	}
	n.elements_length = RWL_ELEMENTS_MAX;
	rwlnPutFrame(d.data(), n, most.data());
	check(rwlnGet<uint32_t>(d.data(), 0) == 38 + name + 7 * 256 && d[0x804] == 0 &&
	          d[kRwlnFrameSize] == 0xee,
	      "of more than there is room for, those that fit whole");
}

void extended()
{
	std::vector<uint8_t> d(kIs.extended + 1, 0xee);
	for (size_t at : {0x00, 0xbc, 0xcc, 0xd4})
		rwlnPut<uint32_t>(d.data(), at, static_cast<uint32_t>(at + 1));
	RwlNetwork n = network(RWL_BAND_5, 44, 42, 80);
	std::vector<uint8_t> e = {1, 3, 0x8c, 0x12, 0xe0};
	e.insert(e.end(), {45, 26, 0, 0, 0, 0xff, 0xff});
	e.resize(e.size() + 21);
	e.insert(e.end(), {191, 12, 0, 0, 0, 0, 0xfa, 0xff, 0, 0, 0, 0, 0, 0});
	const std::vector<uint8_t> rsn = {48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0,
	                                  0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 2, 0, 0};
	e.insert(e.end(), rsn.begin(), rsn.end());
	e.push_back(7); // an element cut short
	n.elements_length = static_cast<uint32_t>(e.size());
	rwlnPutExtended(d.data(), &n, e.data());
	check(rwlnGet<uint32_t>(d.data(), 0) == 1 && rwlnGet<uint32_t>(d.data(), 0xd4) == 0xd5,
	      "the versions stay");
	check(rwlnGet<uint16_t>(d.data(), 4) == 3 && rwlnGet<uint32_t>(d.data(), 12) == 6 &&
	          rwlnGet<uint32_t>(d.data(), 16) == 1 && rwlnGet<uint32_t>(d.data(), 24) == 9 &&
	          rwlnGet<uint32_t>(d.data(), 28) == 0 && rwlnGet<uint32_t>(d.data(), 36) == 48,
	      "the rates");
	check(d[0xc0] == 0xff && d[0xc1] == 0xff && d[0xc2] == 0, "802.11n's sets");
	check(rwlnGet<uint16_t>(d.data(), 0xd0) == 0xfffa && rwlnGet<uint16_t>(d.data(), 0xd8) == 0xffff,
	      "802.11ac's, and none of 802.11ax's");
	check(std::memcmp(&d[kIs.security], rsn.data(), rsn.size()) == 0, "the security element, whole");
	check(d[kIs.extended - 1] == 0 && d[kIs.extended] == 0xee, "the block, and nothing past it");
	rwlnPutExtended(d.data(), nullptr, nullptr);
	check(rwlnGet<uint16_t>(d.data(), 4) == 0 && rwlnGet<uint16_t>(d.data(), 0xd0) == 0xffff,
	      "no network, no rates");
}

// Where a request to join has the kinds of security, the name's length and the key's, each length
// ahead of what it is of, and the access point's address.
constexpr size_t kUpper = RWLN_MACOS >= 15 ? 0x14 : 0x08, kName = RWLN_MACOS >= 15 ? 0x1c : 0x0c,
                 kKey = RWLN_MACOS >= 15 ? 0x44 : 0x3c, kAddress = RWLN_MACOS >= 15 ? 0x21c : 0x30;

struct Request {
	std::vector<uint8_t> bytes = std::vector<uint8_t>(0x2d8);

	Request(uint32_t upper, uint32_t cipher, uint32_t keyLength)
	{
		rwlnPut<uint16_t>(bytes.data(), kUpper, static_cast<uint16_t>(upper));
		rwlnPut<uint32_t>(bytes.data(), kName, 7);
		std::memcpy(&bytes[kName + 4], "made up", 7);
		rwlnPut<uint32_t>(bytes.data(), kKey, keyLength);
		rwlnPut<uint32_t>(bytes.data(), kKey + 4, cipher);
		std::memset(&bytes[kKey + 12], 0x5a, keyLength < 0x80 ? keyLength : 0x80);
		if (RWLN_MACOS >= 15)
			rwlnPut<uint32_t>(bytes.data(), 0x214, 1); // the candidates
		bytes[kAddress] = 2;
		bytes[kAddress + 5] = 9;
	}
	bool read(RwlJoin &join) const { return rwlnReadJoin(bytes.data(), join); }
};

void joins()
{
	RwlJoin j;
	check(Request(0, 0, 0).read(j) && j.security == RWL_SECURITY_OPEN && j.key_kind == RWL_KEY_NONE &&
	          j.ssid_length == 7 && std::memcmp(j.ssid, "made up", 7) == 0 && j.bssid[0] == 2 &&
	          j.bssid[5] == 9,
	      "an open network");
	check(Request(1u << 3, 8, 32).read(j) && j.security == RWL_SECURITY_WPA2 &&
	          j.key_kind == RWL_KEY_PMK && j.key_length == 32 && j.key[31] == 0x5a && j.key[32] == 0,
	      "WPA2's key");
	check(Request(1u << 12, 10, 9).read(j) && j.security == RWL_SECURITY_WPA3 &&
	          j.key_kind == RWL_KEY_PASSWORD && j.key_length == 9,
	      "WPA3's password");
	check(Request(1u << 12 | 1u << 3, 10, 13).read(j) && j.security == RWL_SECURITY_WPA3 &&
	          j.key_kind == RWL_KEY_PASSWORD && j.key_length == 13,
	      "a network of WPA2 and WPA3 by its password");
	check(!Request(1u << 0, 8, 32).read(j), "a company's login");
	check(!Request(1u << 3, 8, 16).read(j), "a key of another length");
	check(!Request(1u << 3, 1, 5).read(j), "WEP");
	check(!Request(1u << 12, 10, 65).read(j), "a key longer than the record's");
	check(!Request(1u << 3, 0, 0).read(j), "a secured network without a key");
	check(Request(1u << 3, 6, 32).read(j) && !rwlnKeyIsNone(j), "a key that is one");
	std::memset(j.key, '0', 32);
	check(rwlnKeyIsNone(j), "the key that is none");
	check(rwlnSameName(j.ssid, 7, reinterpret_cast<const uint8_t *>("made up"), 7) &&
	          !rwlnSameName(j.ssid, 7, reinterpret_cast<const uint8_t *>("made us"), 7) &&
	          !rwlnSameName(j.ssid, 7, reinterpret_cast<const uint8_t *>("made up"), 6),
	      "names");
	uint32_t security = 0, cipher = 0;
	rwlnJoinKind(Request(1u << 0, 8, 32).bytes.data(), security, cipher);
	check(security == 1u << 0 && cipher == 8, "what kind of join it was");
	Request named(0, 0, 0);
	rwlnPut<uint32_t>(named.bytes.data(), kName, 33);
	check(!named.read(j), "a name too long");
	rwlnPut<uint32_t>(named.bytes.data(), kName, 0);
	check(!named.read(j), "no name");
	rwlnPut<uint32_t>(named.bytes.data(), kName, 7);
	if (RWLN_MACOS >= 15)
		rwlnPut<uint32_t>(named.bytes.data(), 0x214, 0);
	else
		std::memset(&named.bytes[kAddress], 0, 6);
	check(named.read(j) && j.bssid[0] == 0 && j.bssid[5] == 0, "no access point named");
	rwlnClear(&j, sizeof(j));
	check(j.ssid_length == 0 && j.ssid[0] == 0, "a secret is cleared");
}

void association()
{
	const uint8_t station[6] = {2, 9, 8, 7, 6, 5};
	RwlNetwork n = network(RWL_BAND_5, 44, 42, 80);
	std::memcpy(n.ssid, "made up", 7);
	n.ssid_length = 7;
	std::vector<uint8_t> d(kIs.associate + 1, 0xee);
	const auto put = [&](const std::vector<uint8_t> &e) {
		n.elements_length = static_cast<uint32_t>(e.size());
		rwlnPutAssociate(d.data(), n, e.data(), station, true);
	};
	put({0, 7, 'm', 'a', 'd', 'e', ' ', 'u', 'p'});
	check(rwlnGet<uint16_t>(d.data(), 4) == 2 && rwlnGet<uint32_t>(d.data(), 0xc) == 0 &&
	          rwlnGet<uint32_t>(d.data(), 0x10) == 7 && std::memcmp(&d[0x14], "made up", 7) == 0 &&
	          std::memcmp(&d[0x34], n.bssid, 6) == 0 && rwlnGet<uint32_t>(d.data(), 0x40) == 0 &&
	          rwlnGet<uint16_t>(d.data(), 0xd0) == 0 &&
	          d[kIs.station] == 2 && d[kIs.station + 5] == 5,
	      "asking for an open network");
	std::vector<uint8_t> rsn = {48, 24, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac,
	                            4,  2,  0, 0, 0x0f, 0xac, 2, 0, 0x0f, 0xac, 8, 0, 0};
	put(rsn);
	check(rwlnGet<uint32_t>(d.data(), 0xc) == 1u << 3 && rwlnGet<uint32_t>(d.data(), 0x40) == 32 &&
	          rwlnGet<uint32_t>(d.data(), 0x44) == 6 && d[0x4c] != 0 && d[0x4c + 32] == 0 &&
	          rwlnGet<uint16_t>(d.data(), 0xd0) == 26 &&
	          std::memcmp(&d[0xd2], rsn.data(), rsn.size()) == 0 && d[0xd2 + 26] == 0,
	      "asking for a network of WPA2 and WPA3");
	rsn[19] = 8;
	put(rsn);
	check(rwlnGet<uint32_t>(d.data(), 0xc) == 1u << 12 && rwlnGet<uint32_t>(d.data(), 0x44) == 10,
	      "asking for one of WPA3 alone");
	check(d[0x1d3] == 0x20, "through this access point alone");
	rwlnPutAssociate(d.data(), n, rsn.data(), station, false);
	check(d[0x1d3] == 0, "through any of the network's");
	check(d[kIs.associate - 1] == 0 && d[kIs.associate] == 0xee, "the request, and nothing past it");
	rsn[8] = 0xff; // more ciphers than the element holds
	check(rwlnSecurityOf(rsn.data(), static_cast<uint32_t>(rsn.size())) == RWL_SECURITY_WPA2,
	      "a security element that says too much");
}

#if RWLN_MACOS >= 15 // macOS 14's is in payloads14_test.cpp
void order()
{
	const RwlNetwork n = network(RWL_BAND_5, 44, 42, 80);
	std::vector<uint8_t> room(kRwlnBeaconMax);
	std::vector<uint32_t> codes;
	std::vector<size_t> sizes;
	const auto tell = [&](uint32_t code, void *, size_t length) {
		codes.push_back(code);
		sizes.push_back(length);
	};
	rwlnTellJoined(room.data(), n, nullptr, tell);
	check(codes == std::vector<uint32_t>({0xc9, 0xd8, 0x4e, 0xd3, 0xd4, 0xd5}),
	      "the link comes up before its join's last word");
	check(sizes == std::vector<size_t>({kIs.elements, 0x10, 8, 0x1c, 0x14, 0xa4}),
	      "each at the size the family takes");
	codes.clear();
	rwlnTellJoinFailed(n.bssid, RWL_JOIN_FAILED_KEY, tell);
	check(codes == std::vector<uint32_t>({0x4e, 0xd3, 0xd5}),
	      "a join that failed has its last word, and no link");
}
#endif

void link()
{
	const uint8_t bssid[6] = {2, 3, 4, 5, 6, 7};
	uint8_t d[kRwlnLinkQualitySize];
	rwlnPutLinkStatus(d, bssid, true);
	check(std::memcmp(d, bssid, 6) == 0 && d[6] == 1 && rwlnGet<uint32_t>(d, 8) == 0, "a link up");
	rwlnPutLinkStatus(d, bssid, false);
	check(d[6] == 0 && rwlnGet<uint32_t>(d, 8) == 1, "a link down");
	uint8_t told[0x14] = {};
	check(!rwlnReadLinkUp(told), "macOS has the link down");
	told[kIs.linkUp] = 1;
	check(rwlnReadLinkUp(told), "macOS has the link up");
	rwlnPutJoinDone(d, bssid, rwlnJoinFailure(RWL_JOIN_FAILED_OTHER));
	check(rwlnGet<uint16_t>(d, 0) == 16 && d[5] == 2 && d[10] == 7 &&
	          rwlnGet<uint32_t>(d, 0x14) == 0xe00002bc,
	      "a join that failed");
	rwlnPutConnected(d, bssid, rwlnJoinFailure(RWL_JOIN_FAILED_KEY));
	check(rwlnGet<uint16_t>(d, 0) == 1 && rwlnGet<uint16_t>(d, 2) == 15 && d[4] == 2 && d[9] == 7 &&
	          rwlnGet<uint32_t>(d, 0xc) == 0xe00002bc,
	      "a refused key ends the join");
	check(rwlnJoinFailure(RWL_JOIN_FAILED_TIMEOUT).driver == 0xe00002d6 &&
	          rwlnJoinFailure(~0u).status == 16,
	      "every reason is a failure");
	check(rwlnJoinFailure(RWL_JOIN_FAILED_TIMEOUT).status == 16 &&
	          rwlnJoinFailure(RWL_JOIN_FAILED_NOT_FOUND).status == 16,
	      "macOS asks for the password again after a refused key alone");
	rwlnPutFirstBeacon(d, bssid);
	check(d[4] == 2 && d[9] == 7, "a first beacon");
	rwlnPutConnected(d, bssid, kRwlnJoined);
	check(rwlnGet<uint16_t>(d, 0) == 0 && d[4] == 2 && d[9] == 7, "a finished join");
	rwlnPutLinkQuality(d, -60, 0, 48, 7, 1000);
	const uint8_t *q = d + kIs.later;
	check(d[0] == 1 && rwlnGet<int32_t>(d, 4) == -60 && rwlnGet<uint32_t>(q, 0x14) == 7 &&
	          rwlnGet<uint32_t>(q, 0x1c) == 8 && rwlnGet<uint32_t>(q, 0x24) == 1000 &&
	          rwlnGet<uint32_t>(q, 0x28) == 48 && q[0x30] == 1 && q[0x54] == 1 &&
	          d[kIs.last + 0x1d8] == 1 && d[kIs.last + 0x1d9] == 1 &&
	          kRwlnLinkQualitySize == kIs.quality,
	      "the link's quality");
	check(d[0x0b] == 0 && rwlnGet<uint16_t>(d, 0x0c) == 0 && d[0x0e] == 0 &&
	          rwlnGet<uint16_t>(d, 0x10) == 0,
	      "with no noise where the host knows none");
	rwlnPutLinkQuality(d, -60, -95, 48, 7, 1000);
	check(d[0x0b] == 1 && rwlnGet<int16_t>(d, 0x0c) == 35 && d[0x0e] == 1 &&
	          rwlnGet<int16_t>(d, 0x10) == -95 && rwlnGet<int32_t>(d, 4) == -60,
	      "and with it and the distance to it where it does");
	rwlnPutLinkQuality(d, -95, -95, 48, 7, 1000);
	check(d[0] == 1 && rwlnGet<int32_t>(d, 4) == -95 && d[0x0b] == 0 && d[0x0e] == 0 &&
	          rwlnGet<uint16_t>(d, 0x0c) == 0 && rwlnGet<uint16_t>(d, 0x10) == 0,
	      "but not where the signal is not above it");
	rwlnPutBeacons(d, 48);
	check(rwlnGet<uint32_t>(d, 0x54) == 48, "the beacons");
	check(rwlnBeaconsIn(5000, 100) == 48 && rwlnBeaconsIn(5000, 0) == 48 && rwlnBeaconsIn(0, 100) == 1,
	      "beacons in a time");
	uint8_t a[kRwlnAvailableSize];
	rwlnPutAvailable(a);
	check(a[0] == 3 && a[8] == 1 && rwlnGet<uint32_t>(a, 0x10) == 0xe0821803, "the adapter is there");
	std::vector<uint8_t> can(kIs.capabilities + 1, 0xee);
	rwlnPutCapabilities(can.data());
	const size_t end = RWLN_MACOS >= 15 ? 0x18 : kIs.capabilities;
	check(can[0] == 1 && can[4] == 0x6f && can[0xd] == (RWLN_MACOS >= 26 ? 0x0a : 0x02) &&
	          can[end - 1] == (end == 0x0e ? 0x02 : 0),
	      "what the adapter can do");
	check(can[end] == 0xee && can[kIs.capabilities] == 0xee, "and nothing past the smallest block");
	const auto does = [&](uint32_t bit) { return (can[4 + bit / 8] >> bit % 8 & 1) != 0; };
	check(does(14) && !does(7) && !does(33), "WPA2, but no hotspot and none of WPA3's fast roaming");
	check(does(52) == (RWLN_MACOS >= 26) && does(75) == (RWLN_MACOS >= 26),
	      "WPA3's protected management frames and its password, on macOS 26");
	// The block is shorter on macOS 13, 12 and 11, and ends before that bit.
	check((kIs.capabilities > 4 + 94 / 8 && does(94)) == kIs.sixGhz, "the 6 GHz band, on macOS 26");
	check(!does(32) && !does(29) && !does(51), "AWDL only where the host has it");
	rwlnPutCapabilities(can.data(), true);
	check(does(32) && !does(29) && !does(51) && can[end] == 0xee, "where the host has it");
	rwlnPutCapabilities(can.data(), true, RWL_AWDL_CHANNEL_149);
	check(does(29) && !does(51), "and on two bands where the host may use the second");
	rwlnPutCapabilities(can.data(), true, RWL_AWDL_SOLO);
	check(!does(29) && does(51) == !!RWLN_AWDL_AIRPLAY &&
	          (kIs.capabilities <= 4 + 89 / 8 || does(89) == !!RWLN_AWDL_AIRPLAY) && can[end] == 0xee,
	      "on one channel alone, and AirPlay's receiver, where the radio has the time, on macOS 26");
	rwlnPutCapabilities(can.data(), false, RWL_AWDL_SOLO);
	check(!does(32) && !does(51), "and never without AWDL");
	check(rwlnLinkMeasure(-60) == 100 && rwlnLinkMeasure(-80) == 50 && rwlnLinkMeasure(-90) == 20,
	      "the network stack's measure");
}

} // namespace

int main()
{
	channels();
	abilities();
	networks();
	frame();
	extended();
	joins();
#if RWLN_MACOS >= 15
	order();
#endif
	association();
	link();
	std::printf("payloads_test: OK (%d checks)\n", checks);
	return 0;
}
