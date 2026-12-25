// When macOS is told of the end of a scan it stopped (RwlnScan.hpp).
#include "RwlnScan.hpp"
#include "check.hpp"

#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

// The driver's part, as ReimsWlanInterface has it: requests of macOS's, inside which nothing may be
// told, and passes.
struct Driver {
	RwlnScanEnd end = {};
	bool runs = false;
	int told = 0;

	void scans()
	{
		runs = true;
		end.begins();
	}
	void stop()
	{
		if (!runs)
			return;
		runs = false;
		end.stops();
	}
	void pass()
	{
		if (end.tells())
			told++;
	}
};

void a_stopped_scan_ends_in_the_next_pass()
{
	Driver d;
	d.stop();
	d.pass();
	check(d.told == 0, "where no scan runs there is no end to tell of");
	d.scans();
	d.stop();
	check(d.told == 0 && d.end.owed, "macOS is told nothing inside its own request");
	d.pass();
	check(d.told == 1, "and of the end in the pass after it");
	d.stop();
	d.pass();
	check(d.told == 1, "once");
}

void the_scan_after_a_stopped_one_is_not_ended_by_it()
{
	Driver d;
	d.scans();
	d.stop();
	d.scans();
	d.pass();
	check(d.told == 0 && d.runs, "the first one's end would be taken for the second's");
	d.stop();
	d.pass();
	check(d.told == 1, "which has an end of its own");
}

#if RWLN_MACOS >= 15
// Every method of ReimsWlanRequests.cpp runs inside a request of macOS's, so none of them may tell
// it anything: what they owe it is told by the next pass.
void no_request_tells_macos_anything()
{
	std::ifstream source(RWLN_SRC "/ReimsWlanRequests.cpp");
	check(source.good(), "the requests' source opens");
	std::vector<bool> kept; // of the conditions the line is under, whether macOS 15 and 26 have it
	int lines = 0;
	for (std::string line; std::getline(source, line); lines++) {
		if (line.rfind("#if", 0) == 0) {
			kept.push_back(line != "#if RWLN_MACOS < 15");
		} else if (line.rfind("#else", 0) == 0) {
			kept.back() = !kept.back();
		} else if (line.rfind("#endif", 0) == 0) {
			kept.pop_back();
		} else {
			bool here = true;
			for (const bool one : kept)
				here = here && one;
			for (const char *call : {"tell(", "onScanDone(", "onJoinFailed(", "withdraw(", "announce("})
				if (here && line.find(call) != std::string::npos) {
					std::fprintf(stderr, "ReimsWlanRequests.cpp:%d: %s\n", lines + 1, line.c_str());
					check(false, "a request of macOS's tells it something from inside itself");
				}
		}
	}
	check(lines > 100 && kept.empty(), "the requests were read");
}
#endif

} // namespace

int main()
{
	a_stopped_scan_ends_in_the_next_pass();
	the_scan_after_a_stopped_one_is_not_ended_by_it();
#if RWLN_MACOS >= 15
	no_request_tells_macos_anything();
#endif
	std::printf("scan_test: OK (%d checks)\n", checks);
	return 0;
}
