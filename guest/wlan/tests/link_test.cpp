// What macOS is told of the host's link (RwlnLink.hpp).
#include "RwlnLink.hpp"
#include "check.hpp"

namespace {

// The driver's part, as ReimsWlanInterface has it: a pass ends what macOS left, takes the
// device's links and tells of the one that is due.
struct Driver {
	RwlnLink link = {};
	int ups = 0, downs = 0, leaves = 0;

	void withdraw()
	{
		link.ended();
		downs++;
	}
	void pass()
	{
		if (link.ends())
			withdraw();
		if (link.due()) {
			link.told = true;
			ups++;
		}
	}
	// A new link from the device.
	void comes(bool joined)
	{
		if (link.told)
			withdraw();
		link.came(joined);
		pass();
	}
	void leave(bool joining = false)
	{
		if (link.leave(joining))
			leaves++; // goes to the device
	}
};

void the_familys_own_leave_ends_in_the_driver()
{
	Driver d;
	d.comes(false);
	check(d.ups == 1 && d.link.told, "a link of the host's is told");
	d.leave();
	check(d.leaves == 0, "the station does not hear of a leave nobody wished for");
	check(d.link.told, "the end is the next pass's");
	for (int i = 0; i < 1000; i++)
		d.pass();
	check(d.ups == 1 && d.downs == 1, "the link left is ended once, and never told again by itself");
	d.leave();
	d.pass();
	check(d.ups == 1 && d.downs == 1 && d.leaves == 0, "nor after a leave of nothing");
	d.comes(false);
	check(d.ups == 2, "a new link of the host's is told");
	d.leave();
	d.comes(false);
	check(d.ups == 3 && d.downs == 2 && !d.link.leaving, "one that comes with the end still owed too, after it");
}

void a_persons_leave_goes_to_the_device()
{
	Driver d;
	d.comes(false);
	check(d.link.taken() && !d.link.taken(), "macOS took the host's link, counted once");
	d.leave();
	check(d.leaves == 1, "a leave of a link macOS shows");
	d.pass();
	check(d.downs == 1 && !d.link.shown, "which ends");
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

} // namespace

int main()
{
	the_familys_own_leave_ends_in_the_driver();
	a_persons_leave_goes_to_the_device();
	std::printf("link_test: OK (%d checks)\n", checks);
	return 0;
}
