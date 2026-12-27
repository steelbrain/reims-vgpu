// Native tests of the file kept for BlueTool (src/rgfx_bluetool.h): it is
// written only where it is wanted and missing, and taken away only where it is
// not wanted and holds our line; and the kext looks before the bundle's install,
// which can take seconds, as bluetoothd starts meanwhile.
// Build and run with `make test`.
#include "rgfx_bluetool.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace {
void check(bool ok, const char *what) {
	if (!ok) {
		std::fprintf(stderr, "bluetool_test: FAILED: %s\n", what);
		std::exit(1);
	}
}
} // namespace

int main() {
	// --- the verdict --------------------------------------------------------------
	const uint8_t *ours = reinterpret_cast<const uint8_t *>(kRgfxBluetoolSkip);
	const size_t size = kRgfxBluetoolSkipSize;
	check(size > 0 && kRgfxBluetoolSkip[size - 1] == '\n', "the file is one line");
	check(rgfx_bluetool_skip_verdict(true, false, nullptr, 0) == kRgfxBluetoolSkipWrite,
	      "wanted and missing: written");
	check(rgfx_bluetool_skip_verdict(true, true, ours, size) == kRgfxBluetoolSkipLeave,
	      "wanted and ours: left");
	check(rgfx_bluetool_skip_verdict(true, true, nullptr, 0) == kRgfxBluetoolSkipLeave,
	      "wanted and the user's, empty: left");
	check(rgfx_bluetool_skip_verdict(false, false, nullptr, 0) == kRgfxBluetoolSkipLeave,
	      "not wanted and missing: nothing");
	check(rgfx_bluetool_skip_verdict(false, true, ours, size) == kRgfxBluetoolSkipRemove,
	      "not wanted and ours: removed");
	check(rgfx_bluetool_skip_verdict(false, true, nullptr, 0) == kRgfxBluetoolSkipLeave,
	      "not wanted, empty or not read: left");
	check(rgfx_bluetool_skip_verdict(false, true, ours, size - 1) == kRgfxBluetoolSkipLeave,
	      "not wanted, a part of our line: left");
	std::string other(kRgfxBluetoolSkip, size);
	other[0] = 'w';
	check(rgfx_bluetool_skip_verdict(false, true, reinterpret_cast<const uint8_t *>(other.data()),
	                                 other.size()) == kRgfxBluetoolSkipLeave,
	      "not wanted, other bytes: left");

	// --- the order ------------------------------------------------------------------
	std::ifstream in(RGFX_GATE_SRC "/RgfxGateInstall.cpp");
	const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	const size_t entry = source.find("static void installEntry(void *, wait_result_t) {");
	check(entry != std::string::npos, "the install thread's entry reads");
	const size_t skip = source.find("\tkeepBluetoolSkip();", entry);
	const size_t install = source.find("\tdoInstall();", entry);
	check(skip != std::string::npos && install != std::string::npos && skip < install,
	      "the file is kept before the install");
	std::puts("bluetool_test: OK");
	return 0;
}
