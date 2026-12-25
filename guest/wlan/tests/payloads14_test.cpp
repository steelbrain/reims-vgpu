// What the kext writes for macOS 14 to 11 alone (RwlnPayloads14.hpp), at their offsets.
#include "RwlnPayloads.hpp"
#include "check.hpp"

#if RWLN_MACOS < 15
#include <cstring>
#include <vector>

namespace {

// How long a scan's result is, and where its elements are.
constexpr size_t kResult = RWLN_MACOS >= 14 ? 0x4cc : RWLN_MACOS >= 12 ? 0x48c : 0x498;
constexpr size_t kAt = RWLN_MACOS >= 12 ? 0x8c : 0x98;

RwlNetwork network(uint32_t elements)
{
	RwlNetwork n = {};
	std::memcpy(n.ssid, "made up", 7);
	n.ssid_length = 7;
	const uint8_t bssid[6] = {2, 0, 0, 0, 0, 9};
	std::memcpy(n.bssid, bssid, 6);
	n.band = RWL_BAND_5;
	n.channel = 44;
	n.center = 42;
	n.width = 80;
	n.signal = -52;
	n.noise = -95;
	n.beacon_interval = 100;
	n.capability = 0x0411;
	n.elements_length = elements;
	return n;
}

const uint8_t kElements[] = {0,  7,  'm', 'a', 'd', 'e', ' ', 'u', 'p',  1,    3, 0x8c, 0x12, 0xe0,
                             48, 20, 1,   0,   0,   0x0f, 0xac, 4, 1,    0,    0, 0x0f, 0xac, 4,
                             1,  0,  0,   0x0f, 0xac, 2,  0,   0,  7 /* an element cut short */};
constexpr uint32_t kWhole = sizeof(kElements) - 1;

void results()
{
	std::vector<uint8_t> d(kResult + 1, 0xee);
	rwlnPutScanResult(d.data(), network(sizeof(kElements)), kElements);
	check(rwlnGet<uint32_t>(d.data(), 0) == 1 && rwlnGet<uint32_t>(d.data(), 4) == 1 &&
	          rwlnGet<uint32_t>(d.data(), 8) == 44 && rwlnGet<uint32_t>(d.data(), 0xc) == 0x410,
	      "a result's channel");
	check(rwlnGet<int16_t>(d.data(), 0x10) == 1 && rwlnGet<int16_t>(d.data(), 0x12) == -95 &&
	          rwlnGet<int16_t>(d.data(), 0x14) == 43 && rwlnGet<int16_t>(d.data(), 0x16) == -52 &&
	          rwlnGet<uint16_t>(d.data(), 0x18) == 100 && rwlnGet<uint16_t>(d.data(), 0x1a) == 0x411,
	      "its signal, its noise and beacon");
	check(d[0x1c] == 2 && d[0x21] == 9 && d[0x60] == 7 && std::memcmp(&d[0x61], "made up", 7) == 0,
	      "its address and name");
	check(d[0x22] == 3 && rwlnGet<uint32_t>(d.data(), 0x24) == 6 &&
	          rwlnGet<uint32_t>(d.data(), 0x28) == 9 && rwlnGet<uint32_t>(d.data(), 0x2c) == 48,
	      "its rates");
	check(rwlnGet<uint16_t>(d.data(), 0x8a) == kWhole &&
	          std::memcmp(&d[kAt], kElements, kWhole) == 0 && d[kAt + kWhole] == 0,
	      "its whole elements");
#if RWLN_MACOS < 12
	check(rwlnGet<uint8_t *>(d.data(), 0x90) == &d[kAt], "by their address");
#endif
	check(d[kResult - 1] == 0 && d[kResult] == 0xee, "the result, and nothing past it");

	RwlNetwork quiet = network(0);
	quiet.noise = 0;
	rwlnPutScanResult(d.data(), quiet, nullptr);
	check(rwlnGet<uint32_t>(d.data(), 0x10) == 0 && rwlnGet<int16_t>(d.data(), 0x14) == 0,
	      "no noise where the host knows none");
	for (const int16_t signal : {int16_t(-95), int16_t(-96)}) {
		quiet.signal = signal;
		quiet.noise = -95;
		rwlnPutScanResult(d.data(), quiet, nullptr);
		check(rwlnGet<uint32_t>(d.data(), 0x10) == 0 && rwlnGet<int16_t>(d.data(), 0x14) == 0 &&
		          rwlnGet<int16_t>(d.data(), 0x16) == signal,
		      "nor one the signal is not above");
	}

	// More elements than there is room for, and more rates.
	std::vector<uint8_t> many;
	for (int i = 0; i < 5; i++) {
		many.insert(many.end(), {1, 8, 2, 4, 6, 8, 10, 12, 14, 16, 221, 250});
		many.resize(many.size() + 250, 0x5a);
	}
	rwlnPutScanResult(d.data(), network(static_cast<uint32_t>(many.size())), many.data());
	check(d[0x22] == 15 && d[0x24 + 4 * 15] == 7, "15 rates, and then the name");
	const uint16_t all = rwlnGet<uint16_t>(d.data(), 0x8a);
	check(all <= kResult - kAt && all == (RWLN_MACOS >= 14 ? 4 * 262 + 10 : 3 * 262 + 20) &&
	          d[kResult] == 0xee,
	      "as many elements as there is room for");
}

void joined()
{
	std::vector<uint8_t> d(0x408 + 1, 0xee);
	rwlnPutName(d.data(), network(0));
	check(rwlnGet<uint32_t>(d.data(), 4) == 7 && std::memcmp(&d[8], "made up", 7) == 0 &&
	          d[0x27] == 0 && d[0x28] == 0xee,
	      "the name");
	check(rwlnPutSecurity(d.data(), network(sizeof(kElements)), kElements) &&
	          rwlnGet<uint16_t>(d.data(), 4) == 22 && d[6] == 48 && d[7] == 20 && d[0x107] == 0 &&
	          d[0x108] == 0xee,
	      "the security element");
	check(!rwlnPutSecurity(d.data(), network(14), kElements), "an open network has none");
#if RWLN_MACOS >= 13
	check(rwlnPutElements(d.data(), network(sizeof(kElements)), kElements) &&
	          rwlnGet<uint32_t>(d.data(), 4) == kWhole &&
	          std::memcmp(&d[8], kElements, kWhole) == 0 && d[0x408] == 0xee,
	      "all of the elements");
#else
	std::vector<uint8_t> list(0x401, 0xee);
	rwlnPut<uint32_t>(d.data(), 4, 0x400);
	rwlnPut<uint8_t *>(d.data(), 8, list.data());
	d[0x10] = 0xee;
	check(rwlnPutElements(d.data(), network(sizeof(kElements)), kElements) &&
	          rwlnGet<uint32_t>(d.data(), 4) == kWhole &&
	          rwlnGet<uint8_t *>(d.data(), 8) == list.data() && d[0x10] == 0xee &&
	          std::memcmp(list.data(), kElements, kWhole) == 0 && list[kWhole] == 0xee,
	      "all of the elements, in the caller's buffer");
	rwlnPut<uint32_t>(d.data(), 4, 1);
	list[0] = 0xee;
	check(rwlnPutElements(d.data(), network(sizeof(kElements)), kElements) &&
	          rwlnGet<uint32_t>(d.data(), 4) == 0 && list[0] == 0xee,
	      "no more of them than the buffer holds");
	rwlnPut<uint8_t *>(d.data(), 8, nullptr);
	check(!rwlnPutElements(d.data(), network(sizeof(kElements)), kElements), "and none with no buffer");
#endif
	check(rwlnUpperOf(RWL_SECURITY_OPEN) == 0 && rwlnUpperOf(RWL_SECURITY_WPA2) == 8 &&
	          rwlnUpperOf(RWL_SECURITY_WPA3) == 0x1000,
	      "the kinds of security");
	check(rwlnPhyMode(RWL_PHY_LEGACY, RWL_BAND_2) == 8 && rwlnPhyMode(RWL_PHY_LEGACY, RWL_BAND_5) == 2 &&
	          rwlnPhyMode(RWL_PHY_HT, RWL_BAND_5) == 0x10 && rwlnPhyMode(RWL_PHY_VHT, RWL_BAND_5) == 0x80,
	      "the standard of the link");
}

void ends()
{
	std::vector<uint32_t> codes;
	std::vector<std::vector<uint8_t>> told;
	const auto tell = [&](uint32_t code, void *data, size_t length) {
		codes.push_back(code);
		const auto *bytes = static_cast<const uint8_t *>(data);
		told.emplace_back(bytes, bytes + length);
	};
	const RwlNetwork n = network(0);
#if RWLN_MACOS < 14
	rwlnTellJoined(nullptr, n, nullptr, tell);
	rwlnTellJoinFailed(n.bssid, RWL_JOIN_FAILED_KEY, tell);
	check(codes == std::vector<uint32_t>({9, 9}) && told[0].empty() && told[1].empty(),
	      "a join's end alone, with no word of how");
#else
	rwlnTellJoined(nullptr, n, nullptr, tell);
	check(codes == std::vector<uint32_t>({0x4a, 0x4e, 9}), "a join's steps, and its end");
	check(told[0] == std::vector<uint8_t>(0x68) && told[1] == std::vector<uint8_t>(8), "that worked");
	check(told[2].size() == 0x98 && told[2][4] == 0x8c && told[2][8] == 0 && told[2][0xc] == 0 &&
	          std::memcmp(&told[2][0x18], n.bssid, 6) == 0,
	      "at the access point");
	codes.clear();
	told.clear();
	rwlnTellJoinFailed(n.bssid, RWL_JOIN_FAILED_KEY, tell);
	check(codes == std::vector<uint32_t>({0x4e, 9}) && told[0][0] == 1 && told[1][8] == 1 &&
	          told[1][0xc] == 15,
	      "a refused key ends the join");
#endif
	uint8_t a[0xb8];
	check(kRwlnAvailableSize == sizeof(a) && kRwlnScanDone == 0xa, "macOS 14's own sizes and numbers");
	rwlnPutAvailable(a);
	check(a[4] == 0x7f, "the adapter is there");
}

// A right password straight after a wrong one: macOS 13.7.8 asked before the join had an end, was
// given the first one's, and left.
void a_join_that_runs_has_no_end_yet()
{
	const uint32_t refused = rwlnJoinStatus(RWL_JOIN_FAILED_KEY);
	check(refused != 0 && rwlnJoinStands(false, refused) == refused, "a join that was refused");
	check(rwlnJoinStands(true, refused) == 0xffff, "the next one is not, while it runs");
	check(rwlnJoinStands(true, 0) == 0xffff, "nor has it worked yet");
	check(rwlnJoinStands(false, 0) == 0, "until it has");
}

// macOS 13 and 11 make "incorrect password" of 15 alone, and give up at once; at 1 they try again.
// macOS 14 makes -3906 of 1, which newer ones ask for the password at.
void a_failed_join_says_how()
{
	check(rwlnJoinStatus(RWL_JOIN_FAILED_KEY) == 15, "a wrong password");
	check(rwlnJoinStatus(RWL_JOIN_FAILED_TIMEOUT) == 16, "a join out of time");
	check(rwlnJoinStatus(RWL_JOIN_FAILED_NOT_FOUND) == 16, "a network that is not there");
	const uint32_t other = RWLN_MACOS < 14 ? 1 : 16;
	check(rwlnJoinStatus(RWL_JOIN_FAILED_SECURITY) == other && rwlnJoinStatus(~0u) == other,
	      "every other failure, and never a wrong password");
}

// What a change of the link is told by: its first byte says "down", and any reason but 8 is an end
// nobody asked for, after which airportd leaves whatever network it is on by then.
void a_link_macos_left_ends_as_asked()
{
	const struct {
		bool up, parted;
		uint32_t reason;
		uint8_t block[kRwlnLinkChangeSize];
	} changes[] = {
	    {true, false, 0, {0, 0, 0, 0, 0xce, 0xff, 0xff, 0xff}},
	    {false, true, 8, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 1}},
	    {false, false, 4, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 4}},
	};
	for (const auto &change : changes) {
		uint8_t data[kRwlnLinkChangeSize];
		memset(data, 0xaa, sizeof(data));
		rwlnPutLinkChange(data, change.up, -50, change.parted);
		check(memcmp(data, change.block, sizeof(data)) == 0, "the whole block");
		check(rwlnLinkReason(change.up, change.parted) == change.reason, "and the reason");
	}
}

} // namespace
#endif

int main()
{
#if RWLN_MACOS < 15
	results();
	joined();
	ends();
	a_join_that_runs_has_no_end_yet();
	a_failed_join_says_how();
	a_link_macos_left_ends_as_asked();
#else
	check(kRwlnScanDone == 0xed, "the later releases have their own");
#endif
	std::printf("payloads14_test: OK (%d checks)\n", checks);
	return 0;
}
