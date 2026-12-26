// What macOS is told of the host's link (RwlnLink.hpp).
#include "RwlnLink.hpp"
#include "source.hpp"

#include <initializer_list>

namespace {

template <typename T, uint32_t N> constexpr uint32_t count(const T (&)[N]) { return N; }
constexpr uint64_t kLastWait = RwlnLink::at(RwlnLink::kBackAfter, ~0u);

// The driver's part, as ReimsWlanInterface has it: a pass ends what macOS left, takes the device's
// links, tells of the answer to a join, and sets the time of the next try for one that is due. A
// try that finds Wi-Fi off or a join under way comes to nothing.
struct Driver {
	RwlnLink link = {};
	int ups = 0, downs = 0, leaves = 0, asks = 0;
	bool takes = false; // whether macOS asks, where it is made to
	bool on = true, joining = false;
	uint64_t now = 1000, tryAt = 0; // ms

	void withdraw()
	{
		link.ended();
		downs++;
	}
	void tell()
	{
		link.tells(now);
		tryAt = 0;
		ups++;
		link.taken();
	}
	void pass()
	{
		if (link.ends())
			withdraw();
		if (on && !joining && tryAt == 0)
			if (const uint32_t ms = link.ask())
				tryAt = now + ms;
	}
	// So much time goes by.
	void wait(uint64_t ms)
	{
		for (const uint64_t end = now + ms; now < end; now++) {
			if (tryAt == 0 || now < tryAt)
				continue;
			tryAt = 0;
			if (on && !joining && link.due()) {
				asks++;
				if (takes)
					tell();
			}
			pass();
		}
	}
	// A new link from the device, of the network macOS has or another, in answer to a join or not.
	void comes(bool joined, bool sameNetwork = false)
	{
		if (!link.stays(joined, sameNetwork) && link.told)
			withdraw();
		link.came(joined);
		tryAt = 0;
		if (joined) {
			joining = false;
			if (link.due())
				tell();
		}
		pass();
	}
	void goes()
	{
		link.up = false;
		if (link.told)
			withdraw();
	}
	void leave()
	{
		if (link.leave(joining, now))
			leaves++; // goes to the device
		joining = false;
		tryAt = 0;
		pass();
	}
	void joins() { joining = true; }
	void fails()
	{
		joining = false;
		pass();
	}
	// Wi-Fi off or on in the guest: the device ends its link, and tells of it anew.
	void power(bool now_on)
	{
		on = now_on;
		if (on)
			comes(false);
		else
			goes();
	}
	bool there() const { return link.told; }
	// How long until macOS has the link again, 0 for not within `most`.
	uint64_t back(uint64_t most = 200000)
	{
		const uint64_t from = now;
		while (!there() && now < from + most)
			wait(1);
		return there() ? now - from : 0;
	}
};

Driver on_the_hosts()
{
	Driver d;
	d.takes = true;
	d.comes(false);
	d.wait(1000);
	return d;
}

void macos_is_made_to_ask_for_good()
{
	Driver d;
	d.comes(false);
	uint64_t all = RwlnLink::kBackAfter[0];
	for (uint32_t n = 1; n < count(RwlnLink::kAskAfter); n++)
		all += RwlnLink::kAskAfter[n];
	d.wait(all + 10);
	check(d.ups == 0 && d.asks == int(count(RwlnLink::kAskAfter)), "one try after each wait");
	constexpr uint32_t kLast = RwlnLink::at(RwlnLink::kAskAfter, ~0u);
	d.wait(10 * kLast);
	check(d.asks == int(count(RwlnLink::kAskAfter)) + 10, "and then one a minute");
	d.takes = true;
	check(d.back() > 0, "so a macOS that takes it late has it, with nobody's help");
	const int asks = d.asks;
	d.wait(1000000);
	check(d.asks == asks && d.ups == 1, "and is not made to ask again");
	d.goes();
	d.comes(false);
	check(d.back() <= RwlnLink::kBackAfter[0] + 1, "a new link is offered at once");
}

void a_leave_of_the_hosts_own_link_is_given_back()
{
	// Whether it is macOS's own or a person's, and however long after a login or a wake.
	for (const uint64_t stood : {uint64_t(0), uint64_t(1000), uint64_t(720000), uint64_t(864000000)}) {
		Driver d = on_the_hosts();
		d.now += stood;
		d.leave();
		check(d.leaves == 0, "the station does not hear of it");
		check(!d.there() && d.downs == 1, "macOS is told of the end");
		const uint64_t away = d.back();
		check(away >= RwlnLink::kBackAfter[0] && away <= RwlnLink::kBackAfter[0] + 1,
		      "and has the link again after half a second");
		check(d.link.spared == 1, "which is counted");
	}
	Driver d;
	d.takes = true;
	d.comes(false);
	d.link.tells(d.now);
	d.leave();
	check(d.leaves == 0 && d.back() > 0, "one before macOS says that it has the link too");
}

void leaves_in_a_row_are_answered_later_each_time()
{
	Driver d = on_the_hosts();
	uint64_t before = 0;
	for (uint32_t n = 0; n < 100; n++) {
		d.leave();
		const uint64_t away = d.back();
		const uint64_t due = RwlnLink::at(RwlnLink::kBackAfter, n);
		check(away >= due && away <= due + 1, "the wait of its place in the row");
		check(away >= before, "none shorter than the one before");
		before = away;
		d.wait(n % 2 ? 100 : RwlnLink::kStoodMs - 2000);
	}
	check(before <= kLastWait + 1 && d.leaves == 0, "it always comes back, and within half a minute");
	d.wait(RwlnLink::kStoodMs);
	d.leave();
	check(d.back() <= RwlnLink::kBackAfter[0] + 1, "after a link that stood the row starts anew");
	d.leave();
	d.back();
	d.leave();
	check(d.back() >= RwlnLink::kBackAfter[2], "a row again");
	d.goes();
	d.wait(5000);
	d.comes(false);
	check(d.back() <= RwlnLink::kBackAfter[0] + 1, "and so it does with a new link of the host's");

	// The leaves of a login on a fast machine, in ms after the link was there: 7.5 s away in all.
	Driver login = on_the_hosts();
	uint64_t away = 0;
	for (const uint64_t ms : {3820, 180, 4210, 1240}) {
		login.wait(ms);
		login.leave();
		away += login.back();
	}
	check(login.there() && away < 7600, "a login's four leaves");
}

void wifi_turned_off_stays_off()
{
	for (const uint64_t pending : {uint64_t(0), uint64_t(100), uint64_t(3600000)}) {
		Driver d = on_the_hosts();
		if (pending != 3600000)
			d.leave(); // a give-back waits
		d.wait(pending);
		const int asks = d.asks;
		d.power(false);
		d.wait(600000);
		d.leave(); // macOS leaves what it no longer has, as a sound starts
		d.wait(600000);
		check(!d.there() && d.asks == asks, "no link comes while Wi-Fi is off, and none is asked for");
		check(d.leaves == 0, "nor does the station hear of a leave");
		d.power(true);
		check(d.back() <= RwlnLink::kBackAfter[0] + 1, "turned on, the host's is there at once");
	}
	Driver d = on_the_hosts();
	for (int n = 0; n < 5; n++) {
		d.leave();
		d.back();
	}
	d.leave();
	d.power(false);
	d.power(true);
	check(d.back() <= RwlnLink::kBackAfter[0] + 1, "and it is no part of a row of leaves before it");
}

void another_network_that_is_picked_is_the_guests()
{
	// Picked while the link stands: macOS leaves it, and joins the other 1 to 110 ms later. And
	// picked while a give-back waits, the first in a row or a later one.
	for (const int before : {0, 3})
		for (const uint64_t after : {1, 110, 400}) {
			Driver d = on_the_hosts();
			for (int n = 0; n < before; n++) {
				d.leave();
				d.back();
			}
			const int asks = d.asks;
			d.leave();
			d.wait(after);
			d.joins();
			d.wait(10000);
			check(!d.there() && d.asks == asks, "nothing comes between while the join runs");
			d.comes(true);
			check(d.there() && !d.link.fromHost, "the guest is on the one it picked");
			const int ups = d.ups;
			d.wait(600000);
			check(d.there() && d.ups == ups && d.asks == asks, "and stays there");
			check(d.leaves == 0, "the leave ahead of it went to no station");
		}
	Driver d = on_the_hosts();
	d.leave();
	d.joins();
	d.wait(5000);
	d.fails();
	check(d.back() > 0 && d.link.fromHost, "a join that fails gives the host's back");
	d.leave();
	d.joins();
	d.wait(100);
	d.leave();
	check(d.leaves == 1, "a leave while a join runs ends the join");
	check(d.back() > 0 && d.link.fromHost, "and the host's comes back after it");
}

void a_leave_of_a_network_the_guest_joined_is_obeyed()
{
	Driver d = on_the_hosts();
	d.leave();
	d.joins();
	d.comes(true);
	d.now += 5000;
	const int asks = d.asks;
	d.leave();
	check(d.leaves == 1 && !d.there(), "it goes to the device, soon after the join too");
	d.wait(600000);
	check(!d.there() && d.asks == asks && d.link.spared == 1, "and no link is offered in its place");
	d.leave();
	check(d.leaves == 1, "a leave of no link is none");
	d.comes(false);
	check(d.back() > 0 && d.link.fromHost, "until the host has one of its own");

	Driver joining;
	joining.joins();
	joining.leave();
	check(joining.leaves == 1 && joining.downs == 0, "a leave while a first join runs ends no link");
}

void the_host_moves_between_access_points()
{
	Driver d;
	d.takes = true;
	check(!d.link.stays(false, true), "no link, none to keep");
	d = on_the_hosts();
	d.comes(false, true);
	d.comes(false, true);
	d.wait(1000);
	check(d.ups == 1 && d.downs == 0 && d.asks == 1, "macOS keeps its link and is asked for nothing");
	d.link.leave(false, d.now); // before the next pass
	d.comes(false, true);
	check(d.downs == 1 && !d.there(), "a move before the end that is owed: the end");
	check(d.back() > 0 && d.ups == 2, "then the link");
	d.comes(false, false);
	check(d.downs == 2 && d.back() > 0 && d.ups == 3, "another network's link is a new one");
	d.comes(true, true);
	check(d.downs == 3 && d.ups == 4, "and so is the answer to a join of the same network");
	d.comes(false, true);
	d.leave();
	check(d.downs == 4 && d.leaves == 1, "one the guest joined is kept too, and is still the guest's");

	// A move while a give-back waits ends no row.
	d = on_the_hosts();
	for (int n = 0; n < 4; n++) {
		d.leave();
		d.back();
	}
	d.leave();
	d.comes(false, true);
	check(d.back() >= RwlnLink::kBackAfter[4], "the wait is the row's");
}

#if RWLN_MACOS < 15
void macos_knows_the_end_of_what_it_left()
{
	Driver d = on_the_hosts();
	d.goes();
	check(!d.link.parted, "a link of the host's that broke was not left");
	d.comes(false);
	d.back();
	d.leave();
	check(!d.there() && d.link.parted, "one that macOS left was");
	d.joins();
	d.comes(true); // as macOS moves to another network: a leave, a join, its answer
	check(d.there() && !d.link.parted, "and the network joined after it is not");
	d.goes();
	check(!d.link.parted, "nor is that one as it breaks");
}
#endif

// The registry counts each move of the host's, the one back to where the guest joined too.
void each_move_of_the_hosts_counts()
{
	const uint8_t one[6] = {2, 0, 0, 0, 0, 1}, other[6] = {2, 0, 0, 0, 0, 2};
	RwlnLink link = {};
	link.movesTo(one);
	link.came(true);
	link.tells(1000);
	check(!link.movesTo(one), "the same place told again is no move");
	check(link.movesTo(other), "another access point is one");
	check(!link.movesTo(other), "which counts once");
	check(link.movesTo(one), "and so is the way back to where the guest joined");
	const std::string on = functionOf(sourceOf("ReimsWlanInterface.cpp"), "void ReimsWlanInterface::onLink(");
	check(before(on, "elsewhere = hostLink.movesTo(now.bssid)", "hostLink.stays(") &&
	          has(on, "if (elsewhere)\n\t\t\tcounters.moves++"),
	      "which a link that macOS keeps goes by");
}

#if RWLN_SAYS_CHANNEL
// AWDL is told the channel once for each link and each move, and 0 between two links.
void awdl_is_told_the_channel_of_each_link()
{
	Driver d;
	auto says = [&d](bool none, bool channel) {
		const bool gone = d.link.saysNoChannel(); // the pass's order
		return gone == none && d.link.saysChannel() == channel;
	};
	check(says(false, false), "no link yet");
	d.takes = true;
	d.comes(false);
	d.back();
	check(d.there() && says(false, true), "a link that came up");
	check(says(false, false), "once");
	d.link.channelMoved();
	check(says(false, true) && says(false, false), "another channel, once");
	d.leave();
	d.link.channelMoved();
	check(!d.there() && says(true, false) && says(false, false), "none after a leave, once");
	d.back();
	check(d.there() && says(false, true), "and the same network, back after it");
	d.leave();
	d.back();
	check(says(true, true), "a link that went and came between two passes");
	d.leave();
	d.back();
	check(says(true, true), "and again");
	d.leave();
	says(true, false);
	d.back();
	d.leave();
	check(says(false, false), "nothing of one that was gone before the pass");
}
#endif

} // namespace

int main()
{
	macos_is_made_to_ask_for_good();
	a_leave_of_the_hosts_own_link_is_given_back();
	leaves_in_a_row_are_answered_later_each_time();
	wifi_turned_off_stays_off();
	another_network_that_is_picked_is_the_guests();
	a_leave_of_a_network_the_guest_joined_is_obeyed();
	the_host_moves_between_access_points();
	each_move_of_the_hosts_counts();
#if RWLN_MACOS < 15
	macos_knows_the_end_of_what_it_left();
#endif
#if RWLN_SAYS_CHANNEL
	awdl_is_told_the_channel_of_each_link();
#endif
	std::printf("link_test: OK (%d checks)\n", checks);
	return 0;
}
