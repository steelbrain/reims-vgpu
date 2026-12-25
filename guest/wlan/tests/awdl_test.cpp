// What macOS and the host say to each other of AWDL (RwlnAwdl.hpp): the requests' blocks as the wire
// has them, the messages' layouts, and the windows' clock as the guest follows the host's.
#include <cstring>
#include <vector>

#include "RwlnAwdl.hpp"
#include "check.hpp"

namespace {

const uint8_t kSelf[6] = {2, 0, 0, 0, 0, 1}, kOther[6] = {2, 0, 0, 0, 0, 2}, kNone[6] = {};

void sequences()
{
	uint8_t d[kRwlnAwdlSequenceSize] = {};
	RwlAwdlSequence s = {};
	d[0] = 1;
	d[9] = 0xff;
	check(!rwlnReadAwdlSequence(d, s), "a sequence of no channel");
	d[5] = 33;
	check(!rwlnReadAwdlSequence(d, s), "one longer than its block");
	d[5] = 20;
	check(rwlnReadAwdlSequence(d, s) && s.windows[15].channel == 0, "one longer than a round");
	d[5] = 4;
	const uint32_t channels[4][2] = {{6, 0x0a}, {0, 0}, {44, 0x410}, {5, 0x2002}};
	for (int i = 0; i < 4; i++) {
		rwlnPut<uint32_t>(d, 0x0c + 12 * i, 1);
		rwlnPut<uint32_t>(d, 0x10 + 12 * i, channels[i][0]);
		rwlnPut<uint32_t>(d, 0x14 + 12 * i, channels[i][1]);
	}
	check(rwlnReadAwdlSequence(d, s), "one of four");
	for (int i = 0; i < 16; i += 4)
		check(s.windows[i].channel == 6 && s.windows[i].band == RWL_BAND_2 && s.windows[i].width == 20 &&
		          s.windows[i + 1].channel == 0 && s.windows[i + 1].width == 0 &&
		          s.windows[i + 2].channel == 44 && s.windows[i + 2].band == RWL_BAND_5 &&
		          s.windows[i + 2].width == 80 && s.windows[i + 3].channel == 5 &&
		          s.windows[i + 3].band == RWL_BAND_6,
		      "comes round four times");
	check(s.master.channel == 0, "with no master's channel");
	d[9] = 44;
	s.master = rwlnAwdlChannel(149, 0);
	check(rwlnReadAwdlSequence(d, s) && s.master.channel == 149 && s.master.band == RWL_BAND_5,
	      "nor does the channel that fills it up become one");
	check(rwlnAwdlChannel(300, 0).channel == 0, "a number no channel has");
	check(rwlnAwdlFlags({6, RWL_BAND_2, 20}) == 0x0a && rwlnAwdlFlags({44, RWL_BAND_5, 80}) == 0x12 &&
	          rwlnAwdlFlags({0, 0, 0}) == 0,
	      "a channel as a message has it");
}

void roles()
{
	uint8_t d[kRwlnAwdlElectionSize] = {};
	RwlAwdlRole role = {};
	check(!rwlnReadAwdlState(d, kSelf, role), "a state there is not");
	rwlnPut<uint32_t>(d, 4, 1);
	check(rwlnReadAwdlState(d, kSelf, role) && role.role == RWL_AWDL_MASTER &&
	          std::memcmp(role.master, kSelf, 6) == 0,
	      "its own master");
	std::memcpy(d + 8, kOther, 6);
	check(rwlnReadAwdlState(d, kSelf, role) && role.role == RWL_AWDL_SLAVE &&
	          std::memcmp(role.master, kOther, 6) == 0,
	      "another's, whatever the state");
	std::memcpy(d + 0x16, kOther, 6);
	rwlnPut<uint8_t>(d, 0x10, 1);
	rwlnPut<uint16_t>(d, 0x12, 0x0203);
	rwlnPut<uint8_t>(d, 0x14, 2);
	rwlnPut<uint32_t>(d, 0x1c, 500);
	rwlnPut<uint32_t>(d, 0x20, 60);
	rwlnReadAwdlElection(d, role);
	check(std::memcmp(role.top, kOther, 6) == 0 && role.flags == 1 && role.election == 0x0203 &&
	          role.depth == 2 && role.top_metric == 500 && role.metric == 60,
	      "the election as it stands");
	uint8_t e[kRwlnAwdlEnabledSize];
	rwlnPutAwdlEnabled(e, true);
	check(rwlnAwdlEnabled(e) && e[0] == 1 && e[8] == 1, "on");
	rwlnPutAwdlEnabled(e, false);
	check(!rwlnAwdlEnabled(e), "off");
}

void records()
{
	std::vector<uint8_t> tlvs(RWL_AWDL_TEMPLATE_MAX + 17, 0x11);
	uint8_t d[0x38] = {};
	rwlnPut<const uint8_t *>(d, 8, tlvs.data());
	check(rwlnAwdlTemplate(d).good && rwlnAwdlTemplate(d).length == 0, "a template of nothing");
	rwlnPut<uint32_t>(d, 4, RWL_AWDL_TEMPLATE_MAX);
	check(rwlnAwdlTemplate(d).length == RWL_AWDL_TEMPLATE_MAX && rwlnAwdlTemplate(d).bytes == tlvs.data(),
	      "the longest");
	rwlnPut<uint32_t>(d, 4, RWL_AWDL_TEMPLATE_MAX + 1);
	check(!rwlnAwdlTemplate(d).good, "one longer");
	rwlnPut<uint32_t>(d, 4, 0xffffffff);
	check(!rwlnAwdlTemplate(d).good, "the length no buffer has");

	std::memset(d, 0, sizeof(d));
	const uint8_t action[] = {0x7f, 0, 0x17, 0xf2, 8, 0x10, 3};
	std::memcpy(tlvs.data(), action, sizeof(action));
	rwlnPut<const uint8_t *>(d, 0x30, tlvs.data());
	rwlnPut<uint16_t>(d, 0x28, 116);
	rwlnPut<uint32_t>(d, 0x0c, 3000);
	rwlnPut<uint32_t>(d, 0x10, 0x8001);
	check(rwlnAwdlPeer(d, kSelf) == nullptr, "a frame for all");
	std::memcpy(d + 4, kSelf, 6);
	check(rwlnAwdlPeer(d, kSelf) == nullptr, "nor for itself");
	std::memcpy(d + 0x16, kOther, 6);
	std::memcpy(d + 4, kOther, 6);
	const RwlnAwdlRecords r = rwlnAwdlIndication(d);
	check(r.good && r.length == 100 && r.bytes == tlvs.data() + 16, "the records behind a header");
	check(rwlnAwdlOffset(d) == 3000 && rwlnAwdlWindows(d) == 0x8001 &&
	          rwlnAwdlPeer(d, kSelf) == d + 4,
	      "when they go out, and to whom, by the first of its two addresses");
	rwlnPut<uint16_t>(d, 0x28, RWL_AWDL_RECORDS_MAX + 16);
	check(rwlnAwdlIndication(d).length == RWL_AWDL_RECORDS_MAX, "the most behind one");
	rwlnPut<uint16_t>(d, 0x28, RWL_AWDL_RECORDS_MAX + 17);
	check(!rwlnAwdlIndication(d).good, "one more");
	check(!rwlnAwdlBody(tlvs.data(), 15) && rwlnAwdlBody(tlvs.data(), 16) &&
	          !rwlnAwdlBody(tlvs.data() + 16, 100),
	      "a body of AWDL's");
}

void messages()
{
	std::vector<uint8_t> d(0x100, 0xee);
	RwlAwdlRole role = {};
	role.role = RWL_AWDL_SLAVE;
	std::memcpy(role.master, kOther, 6);
	std::memcpy(role.top, kSelf, 6);
	rwlnPutAwdlWindowStart(d.data(), 16383 + 16384, 0x01020304, role, {44, RWL_BAND_5, 80});
	check(rwlnGet<uint32_t>(d.data(), 0) == 0xfffc && rwlnGet<uint32_t>(d.data(), 4) == 2 &&
	          std::memcmp(&d[8], kOther, 6) == 0 && std::memcmp(&d[0xe], kSelf, 6) == 0,
	      "a window's start: its number, which wraps, and its masters");
	check(d[0x14] == 1 && d[0x17] == 4 && d[0x18] == 1 && d[0x1c] == 44 && d[0x20] == 0x12 &&
	          d[0x24] == 0xee,
	      "its time and channel");
	rwlnPutAwdlWindowEnd(d.data(), 0x01020304);
	check(d[0] == 0 && d[4] == 1 && d[7] == 4 && d[0x27] == 0 && d[0x28] == 0xee, "a window's end");
	rwlnPutAwdlSent(d.data(), kOther, false);
	check(std::memcmp(d.data(), kOther, 6) == 0 && d[6] == 1 && d[0x3f] == 0 && d[0x40] == 0xee,
	      "a frame nobody heard");
	rwlnPutAwdlSent(d.data(), kOther, true);
	check(d[6] == 0, "and one that was");

	RwlAwdlFrame f = {};
	f.time = 0x1122334455ull;
	f.channel = {6, RWL_BAND_2, 20};
	f.signal = -48;
	std::memcpy(f.from, kOther, 6);
	std::memset(d.data(), 0xee, d.size());
	rwlnPutAwdlHeard(d.data(), f);
	check(std::memcmp(d.data(), kOther, 6) == 0 && d[0xc] == 1 && d[0x10] == 6 && d[0x14] == 0x0a &&
	          rwlnGet<int32_t>(d.data(), 0x2c) == -48 &&
	          rwlnGet<uint32_t>(d.data(), 0x30) == 0x22334455 && d[0x47] == 0 && d[0x48] == 0xee,
	      "where a frame was heard");
	f.signal = 0;
	rwlnPutAwdlHeard(d.data(), f);
	check(rwlnGet<int32_t>(d.data(), 0x2c) == -70, "no signal told is one that reaches");
}

#if RWLN_AWDL_TELLS_PEERS
void peers()
{
	uint8_t d[0x10] = {1};
	rwlnPut<uint32_t>(d, 4, 6);
	std::memcpy(d + 8, kOther, 6);
	std::vector<uint8_t> said(kRwlnAwdlPeerDoneSize + 1, 0xee);
	rwlnPutAwdlPeerDone(said.data(), rwlnReadAwdlPeer(d));
	check(said[0] == 1 && rwlnGet<uint32_t>(said.data(), 4) == 1 &&
	          std::memcmp(said.data() + 8, kOther, 6) == 0 && said[0x0e] == 0 && said[0x1cf] == 0 &&
	          said[0x1d0] == 0xee,
	      "a peer is there");
	rwlnPut<uint32_t>(d, 4, 0);
	check(rwlnReadAwdlPeer(d).done == kRwlnAwdlPeerAdded, "as macOS 13 asks for one first");
	rwlnPut<uint32_t>(d, 4, 2);
	rwlnPutAwdlPeerDone(said.data(), rwlnReadAwdlPeer(d));
	check(rwlnGet<uint32_t>(said.data(), 4) == 3 && std::memcmp(said.data() + 8, kOther, 6) == 0,
	      "a peer is gone");
	rwlnPut<uint32_t>(d, 4, 1);
	check(rwlnReadAwdlPeer(d).done == 0, "what else a request may ask for");

	// A request asks, and what macOS hears later has the order of the requests.
	RwlnAwdlPeers peers = {};
	RwlnAwdlPeer told = {};
	check(!peers.next(told), "nobody asked for");
	check(peers.ask({kRwlnAwdlPeerAdded, {2, 0, 0, 0, 0, 7}}) &&
	          peers.ask({kRwlnAwdlPeerRemoved, {2, 0, 0, 0, 0, 7}}) && peers.waiting() == 2 &&
	          peers.added == 0,
	      "two requests, and no word yet");
	check(peers.next(told) && told.done == kRwlnAwdlPeerAdded && told.address[5] == 7 &&
	          peers.next(told) && told.done == kRwlnAwdlPeerRemoved && !peers.next(told),
	      "each told of once, the first one first");
	for (uint32_t i = 0; i < RwlnAwdlPeers::kMost; i++)
		check(peers.ask({kRwlnAwdlPeerAdded, {2, 0, 0, 0, 0, static_cast<uint8_t>(i)}}), "a whole list");
	check(!peers.ask({kRwlnAwdlPeerAdded, {}}), "and no more than that");
	for (uint32_t i = 0; i < RwlnAwdlPeers::kMost; i++)
		check(peers.next(told) && told.address[5] == i, "all of it told, round the end");
	check(peers.waiting() == 0 && peers.asked == 34 && peers.added == 33 && peers.removed == 1,
	      "as the counts say");
}
#endif

#if !RWLN_SKYWALK
void headers()
{
	// What a frame of theirs has between the addresses and the type.
	uint8_t frame[80] = {};
	const uint8_t header[] = {0, 66, 0xaa, 0xaa, 3, 0, 0x17, 0xf2, 8, 0, 3, 4, 9, 9, 0, 0, 0x86, 0xdd, 0x60};
	std::memcpy(frame + 12, header, sizeof(header));
	const uint32_t left = rwlnAwdlHeader(frame, sizeof(frame));
	check(left == 16 && frame[12 + left] == 0x86 && frame[14 + left] == 0x60, "AWDL's header is left out");
	check(rwlnAwdlHeader(frame, 29) == 0, "but not of a frame that ends in it");
	frame[21] = 6;
	check(rwlnAwdlHeader(frame, sizeof(frame)) == 0, "another protocol of Apple's stays as it is");
}
#endif

void clocks()
{
	RwlAwdlClock said = {};
	said.now = 1000000;
	said.start = 990000;
	said.window = 40;
	for (int i = 0; i < 16; i++)
		said.windows[i].channel = static_cast<uint8_t>(i);
	RwlnAwdlClock clock;
	check(!clock.known, "no clock yet");
	clock.take(said, 5000300); // read 300 us late
	check(clock.known && clock.at(5000300) == 1000000, "the host's time");
	check(clock.windowAt(1000000) == 40 && clock.startAt(1000000) == 990000, "a window that runs");
	check(clock.windowAt(990000 + 65536) == 41 && clock.startAt(990000 + 65536) == 990000 + 65536,
	      "the next, from its first microsecond");
	check(clock.windowAt(989999) == 39 && clock.startAt(989999) == 990000 - 65536, "the one before");
	check(clock.channel(41).channel == 9 && clock.channel(48).channel == 0, "a window's channel");
	said.now += 1000000;
	clock.take(said, 6000050); // sooner than the first
	check(clock.at(6000050) == 2000000, "the least late word counts");
	said.now += 1000000;
	clock.take(said, 7004000);
	check(clock.at(7004000) == 3003950, "and a late one does not move it");
	for (int i = 0; i < 8; i++) {
		said.now += 1000000;
		clock.take(said, 8000500 + 1000000ull * static_cast<unsigned>(i));
	}
	check(clock.at(15000500) == 11000000, "until it is long past");
	clock.forget();
	said.now = 500;
	said.start = 100000; // a window still to come
	said.window = 0;
	clock.take(said, 20000000);
	check(clock.at(20000000) == 500 && clock.windowAt(500) == 0xfffffffe &&
	          clock.channel(clock.windowAt(500)).channel == 14,
	      "a clock begun anew, before its first window");
	check(std::memcmp(kNone, said.master, 6) == 0, "no master named");
}

#if RWLN_MACOS >= 26
// macOS 26 counts a window told of at another channel than its plan has there, and sets its idle plan
// for each second with one.
void windowsOfThePlan()
{
	const RwlAwdlChannel k149 = {149, RWL_BAND_5, 20}, k6 = {6, RWL_BAND_2, 20};
	RwlAwdlClock said = {};
	RwlnAwdlClock clock;
	RwlAwdlSequence plan = {};
	auto on = [&](const RwlAwdlChannel &at) { // a radio that stays on one channel
		for (auto &window : said.windows)
			window = at;
		clock.take(said, 1000);
	};
	auto told = [&](RwlnAwdlClock::Told what) {
		uint32_t windows = 0;
		for (uint32_t i = 0; i < RWL_AWDL_WINDOWS; i++)
			windows |= static_cast<uint32_t>(clock.told(i + 32, plan) == what) << i;
		return windows;
	};
	on(k149);
	check(told(RwlnAwdlClock::kNothing) == 0xffff, "nothing before macOS has a plan");

	// macOS's idle plan, then the one it saves power with.
	plan.windows[0] = plan.windows[1] = plan.windows[2] = plan.windows[9] = plan.windows[10] = k149;
	plan.windows[8] = k6;
	check(told(RwlnAwdlClock::kServed) == 0x0607 && told(RwlnAwdlClock::kEmpty) == 0,
	      "the windows in which the radio is as planned");
	plan = {};
	plan.windows[0] = plan.windows[8] = k6;
	plan.windows[2] = plan.windows[10] = k149;
	check(told(RwlnAwdlClock::kServed) == 0x0404 && told(RwlnAwdlClock::kEmpty) == 0x1010,
	      "none of these is one that macOS checks at: empty ones that are");
	on(k6);
	check(told(RwlnAwdlClock::kServed) == 0x0101 && told(RwlnAwdlClock::kEmpty) == 0,
	      "both are, on the other channel");
	on({44, RWL_BAND_5, 20});
	check(told(RwlnAwdlClock::kServed) == 0 && told(RwlnAwdlClock::kEmpty) == 0x1010,
	      "a radio on no channel of the plan");

	for (auto &window : plan.windows)
		window = k149;
	on(k149);
	check(told(RwlnAwdlClock::kServed) == 0xffff, "a plan of its channel alone: each window");
	said.windows[3] = {};
	clock.take(said, 1000);
	check(told(RwlnAwdlClock::kServed) == 0xfff7, "but not one in which the host is nowhere");
	on({149, RWL_BAND_6, 20});
	check(told(RwlnAwdlClock::kNothing) == 0xffff, "nor of another band's channel of that number");
}
#else
// An earlier macOS is told of each window the host is somewhere in, whatever its plan has there.
void windowsOfThePlan()
{
	RwlAwdlClock said = {};
	RwlnAwdlClock clock;
	for (auto &window : said.windows)
		window = {149, RWL_BAND_5, 20};
	said.windows[3] = {};
	clock.take(said, 1000);
	for (uint32_t i = 0; i < RWL_AWDL_WINDOWS; i++)
		check(clock.told(i + 32, {}) == (i == 3 ? RwlnAwdlClock::kNothing : RwlnAwdlClock::kServed),
		      "the windows the host is somewhere in");
}
#endif

#if !RWLN_SKYWALK
// Whether awdl0's link may come up is looked for closely at first, and then so seldom that an
// interface left enabled and down does not keep a guest awake.
void linkWaits()
{
	RwlnAwdlLinkWait wait{};
	uint64_t now = 7000000;
	uint32_t looks = 0;
	for (const uint64_t end = now + 60000000; now < end; looks++)
		now += wait.againMs(0, now) * 1000ull;
	check(looks <= 160 && wait.looks == looks,
	      "a minute down is a second of close looks and then one a second");
	check(wait.againMs(0, now) == 1000, "however long it lasts");
	check(wait.againMs(1, now) == 10, "a change is looked at closely again");
	check(wait.againMs(1, now + 999999) == 10 && wait.againMs(1, now + 1000000) == 1000, "for a second");
	wait.over();
	check(wait.againMs(1, now + 1000001) == 10, "and so is what is enabled anew");
}
#endif

// What the waits come to where a device goes on refusing its side.
void refusals()
{
	check(rwlnAwdlAgainMs(0) == 5000 && rwlnAwdlAgainMs(1) == 10000 && rwlnAwdlAgainMs(3) == 40000,
	      "a refused side is asked for later each time");
	check(rwlnAwdlAgainMs(4) == 80000 && rwlnAwdlAgainMs(5) == 80000 &&
	          rwlnAwdlAgainMs(0xffffffff) == 80000,
	      "but never later than this");
}

} // namespace

int main()
{
	sequences();
	roles();
	records();
	messages();
#if RWLN_AWDL_TELLS_PEERS
	peers();
#endif
#if !RWLN_SKYWALK
	headers();
	linkWaits();
#endif
	clocks();
	windowsOfThePlan();
	refusals();
	std::printf("awdl_test: OK (%d checks)\n", checks);
	return 0;
}
