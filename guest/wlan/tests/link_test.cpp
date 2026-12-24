// What macOS is told of the host's link (RwlnLink.hpp).
#include "RwlnLink.hpp"
#include "check.hpp"

namespace {

// The driver's part, as ReimsWlanInterface has it: a pass ends what macOS left, takes the
// device's links, tells of the answer to a join and has macOS ask for another that is due.
struct Driver {
	RwlnLink link = {};
	int ups = 0, downs = 0, leaves = 0, asks = 0;
	bool takes = false; // whether macOS asks, where it is made to
	uint64_t now = 1000; // ms

	void withdraw()
	{
		link.ended();
		downs++;
	}
	void tell()
	{
		link.told = true;
		ups++;
	}
	void pass()
	{
		if (link.ends())
			withdraw();
		if (link.due() && link.ask()) {
			asks++;
			if (takes)
				tell();
		}
	}
	// A new link from the device, of the network macOS has or another.
	void comes(bool joined, bool sameNetwork = false)
	{
		if (!link.stays(joined, sameNetwork) && link.told)
			withdraw();
		link.came(joined);
		if (joined && link.due())
			tell();
		pass();
	}
	void leave(bool joining = false)
	{
		if (link.leave(joining, now))
			leaves++; // goes to the device
	}
};

void macos_is_made_to_ask_a_few_times()
{
	Driver d;
	d.comes(false);
	for (int i = 0; i < 1000; i++)
		d.pass();
	check(d.ups == 0 && d.asks == RwlnLink::kAsks, "a link that macOS never asks for is not told");
	d.comes(false);
	for (int i = 0; i < 1000; i++)
		d.pass();
	check(d.asks == 2 * RwlnLink::kAsks, "a new link is asked for anew");
	d.takes = true;
	d.comes(false);
	check(d.ups == 1 && d.link.told && d.link.taken(), "one it asks for is told, and taken");
	d.pass();
	check(d.asks == 2 * RwlnLink::kAsks + 1, "and not asked for again");
}

void the_familys_own_leave_ends_in_the_driver()
{
	Driver d;
	d.takes = true;
	d.comes(false);
	for (int i = 0; i < 1000; i++) {
		d.leave(); // each time before macOS says that it has the link
		d.pass();
	}
	check(d.leaves == 0, "the station does not hear of a leave nobody wished for");
	check(d.ups == RwlnLink::kAsks && d.downs == d.ups, "up, leave and up again come to an end");
	d.comes(false);
	check(d.ups == RwlnLink::kAsks + 1, "a new link of the host's is told");
	d.leave();
	d.comes(false);
	check(d.ups == d.downs + 1 && !d.link.leaving, "one that comes with the end still owed too, after it");
}

void a_persons_leave_goes_to_the_device()
{
	Driver d;
	d.takes = true;
	d.comes(false);
	check(d.link.taken() && !d.link.taken(), "macOS took the host's link, counted once");
	d.leave();
	check(d.leaves == 1, "a leave of a link macOS shows");
	d.pass();
	check(d.downs == 1 && !d.link.shown, "which ends");
	d.pass();
	check(d.ups == 1, "and is not asked for again");
	d.comes(true);
	d.leave();
	check(d.leaves == 2, "a leave of a link the guest joined, shown or not");
	d.pass();
	d.comes(true);
	check(!d.link.taken(), "that one is not the host's own");
	d.pass();
	Driver joining;
	joining.leave(true);
	check(joining.leaves == 1 && !joining.link.leaving, "a leave while a join runs");
	joining.pass();
	check(joining.downs == 0, "which ends no link");
}

void macos_leaves_by_itself_at_a_login_and_a_wake()
{
	Driver d;
	d.takes = true;
	auto comes = [&d](bool joined) {
		d.comes(joined);
		d.link.taken();
	};
	auto leaves = [&d](bool joining = false) {
		d.leave(joining);
		d.pass();
		d.link.taken();
	};
	comes(false); // at the login window
	check(!d.link.consoleIs(0, d.now), "nobody at the console, as before");
	d.now += 3600000;
	check(d.link.consoleIs(2 * 257, d.now), "a user's session has the console");
	constexpr uint32_t kMany = 20;
	for (uint32_t i = 0; i < kMany; i++) {
		d.now += 1000;
		check(!d.link.consoleIs(2 * 257, d.now), "the same session");
		leaves();
		check(d.leaves == 0 && d.link.told, "a leave at a login ends in the driver, which offers the link again");
	}
	d.now += RwlnLink::kSettleMs;
	leaves();
	check(d.leaves == 1 && !d.link.told, "a later one is a person's, and the link stays away");

	comes(false);
	d.link.consoleIs(2 * 257 + 1, d.now); // the login is done
	leaves();
	check(d.leaves == 1 && d.link.told, "a further step of the login starts it afresh");
	d.link.consoleIs(2 * 257 + 1, d.now += RwlnLink::kSettleMs - 1);
	leaves();
	check(d.leaves == 1 && d.link.told, "and so does a leave");
	d.now += RwlnLink::kSettleMs;
	leaves();
	check(d.leaves == 2 && !d.link.told, "one after that time is a person's, who waited");
	comes(false);
	d.link.consoleIs(2 * 258 + 1, d.now);
	leaves();
	check(d.leaves == 2 && d.link.told, "a switch of users is a login");
	d.link.consoleIs(0, d.now);
	leaves();
	check(d.leaves == 3, "a leave after a user logs out is not one of a login");
	comes(false);
	d.link.consoleIs(2 * 257 + 1, d.now);
	leaves(true);
	check(d.leaves == 4, "nor is one with a join under way");
	comes(true);
	leaves();
	check(d.leaves == 5, "nor one of a link the guest joined");
	comes(false);
	d.now += 3600000;
	d.link.woke(d.now);
	leaves();
	check(d.leaves == 5 && d.link.told, "one as the machine wakes is macOS's own");
	d.now += RwlnLink::kSettleMs;
	leaves();
	check(d.leaves == 6 && !d.link.told, "one long after is not");

	comes(false);
	d.link.slept();
	d.now += 3600000;
	leaves();
	check(d.leaves == 6 && d.link.told, "one before the word of a wake is macOS's own");
	d.link.woke(d.now);
	d.now += 3000;
	leaves();
	check(d.leaves == 6 && d.link.told, "and so is another 3 s after the wake");
	d.now += RwlnLink::kSettleMs;
	leaves();
	check(d.leaves == 7 && !d.link.told, "a sleep that is over spares no more");
	check(d.link.spared == kMany + 6, "each one spared is counted");
}

void a_slow_machine_gets_the_time_it_needs()
{
	Driver d;
	d.takes = true;
	auto leaves_after = [&d](uint64_t ms) {
		d.now += ms;
		d.leave();
		d.pass();
		d.link.taken();
	};
	d.comes(false);
	d.link.taken();
	// The leaves of a slow machine's login, as a guest had them, and twice as slow.
	constexpr uint64_t kSlow[] = {9025, 12576, 1993};
	for (uint32_t slower = 1; slower <= 2; slower++) {
		d.link.consoleIs(2 * (256 + slower) + 1, d.now += 3600000);
		for (const uint64_t ms : kSlow)
			leaves_after(slower * ms);
		check(d.leaves == 0 && d.link.told, "each leave of macOS's own gives the next one its time");
	}

	// The first leave of a login on a machine short of memory, as guests had it, and later still.
	uint32_t user = 260;
	constexpr uint64_t kLate[] = {43388, 64764, RwlnLink::kFirstMs - 1};
	for (const uint64_t late : kLate) {
		d.link.consoleIs(2 * user++ + 1, d.now += 3600000);
		leaves_after(late);
		check(d.leaves == 0 && d.link.told, "the first leave after a login is macOS's own, however late");
		for (const uint64_t ms : kSlow)
			leaves_after(ms);
		check(d.leaves == 0 && d.link.told, "and those after it have their time from there");
	}
	leaves_after(RwlnLink::kSettleMs);
	check(d.leaves == 1 && !d.link.told, "one long after them is a person's");
	d.comes(false);
	d.link.taken();
	d.link.consoleIs(2 * user + 1, d.now += 3600000);
	leaves_after(RwlnLink::kFirstMs);
	check(d.leaves == 2 && !d.link.told, "and so is a first one that comes long after the login");
	d.leaves = 0;
	d.comes(false);
	d.link.taken();

	d.link.consoleIs(2 * 259 + 1, d.now += 3600000);
	leaves_after(20000); // the first, from which the time counts
	for (uint64_t at = 20000; at < RwlnLink::kSettledMs; at += 20000) {
		leaves_after(20000);
		check(d.leaves == 0 && d.link.told, "a macOS that leaves time and again is offered the link");
	}
	leaves_after(20000);
	check(d.leaves == 1 && !d.link.told, "but not for good");
}

} // namespace

void the_host_moves_between_access_points()
{
	Driver d;
	d.takes = true;
	check(!d.link.stays(false, true), "no link, none to keep");
	d.comes(false);
	d.link.taken();
	d.comes(false, true);
	d.comes(false, true);
	check(d.ups == 1 && d.downs == 0 && d.asks == 1, "macOS keeps its link and is asked for nothing");
	d.leave();
	check(d.leaves == 1, "a person's leave after it is one");
	d.comes(false, true);
	check(d.downs == 1 && d.ups == 2, "a move before the end that is owed: the end, then the link");
	d.comes(false, false);
	check(d.downs == 2 && d.ups == 3, "another network's link is a new one");
	d.comes(true, true);
	check(d.downs == 3 && d.ups == 4, "and so is the answer to a join of the same network");
	d.comes(false, true);
	d.leave();
	check(d.downs == 3 && d.leaves == 2, "one the guest joined is kept too, and is still the guest's");
}

int main()
{
	macos_is_made_to_ask_a_few_times();
	the_familys_own_leave_ends_in_the_driver();
	a_persons_leave_goes_to_the_device();
	macos_leaves_by_itself_at_a_login_and_a_wake();
	a_slow_machine_gets_the_time_it_needs();
	the_host_moves_between_access_points();
	std::printf("link_test: OK (%d checks)\n", checks);
	return 0;
}
