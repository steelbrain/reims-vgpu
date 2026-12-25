// The captures of faults start whatever became of the log's (RwlnCapture.hpp).
#include "RwlnCapture.hpp"
#include "source.hpp"

// What starts where `refused` does not, and in `asked` what was asked to.
static uint32_t startsBut(uint32_t refused, uint32_t &asked)
{
	asked = 0;
	return rwlnStartCaptures([&](RwlnCapture which) {
		asked |= which;
		return !(refused & which);
	});
}

int main()
{
	uint32_t asked = 0;
	check(startsBut(0, asked) == kRwlnCaptures, "all three start");
	check(startsBut(kRwlnLogPipe, asked) == (kRwlnFaultPipe | kRwlnFaultStream),
	      "without a log the faults are captured all the same");
	check(startsBut(kRwlnFaultPipe, asked) == kRwlnLogPipe && !(asked & kRwlnFaultStream),
	      "a stream is not started without its pipe");
	check(startsBut(kRwlnFaultStream, asked) == (kRwlnLogPipe | kRwlnFaultPipe),
	      "a stream that does not start says so");
	check(startsBut(~0u, asked) == 0, "and none does where none can");
	const std::string make = functionOf(sourceOf("ReimsWlan.cpp"), "bool ReimsWlan::makeInterface()");
	const size_t published = make.find("publish()"), start = make.find("rwlnStartCaptures(");
	check(published < start && start != std::string::npos, "they start once the interface is registered");
	check(!has(make, "|| !startCapture("), "and none of them waits for another here");
	std::printf("capture_test: OK (%d checks)\n", checks);
	return 0;
}
