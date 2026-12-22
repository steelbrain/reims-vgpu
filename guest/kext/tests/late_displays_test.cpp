// The native test of RgfxLateDisplays.hpp: which WindowServer the arm64e kext ends, once its wait
// for the displays must be over.
#include "RgfxLateDisplays.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "late_displays_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

using Step = RgfxLateDisplays::Step;

RgfxLateDisplays noted(int pid)
{
	RgfxLateDisplays late;
	late.noted = pid;
	return late;
}
} // namespace

int main()
{
	check(kRgfxLateDisplaysMs > 30000, "the first look comes after WindowServer's 30 seconds");
	check(noted(0).look(true, false, 150) == Step::Done,
	      "a WindowServer that started after the registrations is never ended");
	check(noted(150).look(true, true, 150) == Step::Done, "one display open: nothing is ended");
	check(noted(150).look(true, true, 0) == Step::Done,
	      "a display open and no accelerator client: nothing is ended");
	check(noted(150).look(false, false, 150) == Step::Done, "the process has exited");
	check(noted(150).look(true, false, 150) == Step::End,
	      "the noted WindowServer has the accelerator and no display: it gave up on them");
	check(noted(150).look(true, false, 400) == Step::Done,
	      "another WindowServer has the accelerator: the noted one is left alone");

	RgfxLateDisplays late = noted(150);
	check(late.look(true, false, 0) == Step::Again, "neither opened yet: look again");
	check(late.look(true, false, 150) == Step::End, "and end it once it has the accelerator");

	late = noted(150);
	for (uint32_t i = 1; i < kRgfxLateDisplaysLooks; i++)
		check(late.look(true, false, 0) == Step::Again, "the looks go on");
	check(late.look(true, false, 0) == Step::Done, "and end");

	std::printf("late_displays_test: %d checks\n", checks);
	return 0;
}
