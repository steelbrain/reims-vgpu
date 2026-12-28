// wake-find KERNEL: runs RgfxGate's search for the kernel's step at a wake
// (src/rgfx_wake.h) over an arm64 kernel's file, a thin Mach-O as a Mac or an
// arm64 VM has at /System/Library/Kernels/kernel.release.*, and prints what it
// found, as offsets alone. For a new macOS release, before a VM boots it:
//     c++ -std=c++17 -Isrc tools/wake-find.cpp -o build/wake-find
#include "rgfx_wake.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

int main(int argc, char **argv) {
	if (argc != 2) {
		std::fprintf(stderr, "usage: wake-find KERNEL\n");
		return 2;
	}
	std::ifstream in(argv[1], std::ios::binary);
	const std::vector<char> file((std::istreambuf_iterator<char>(in)), {});
	const auto get = [&file](size_t at, auto zero) {
		if (at <= file.size() && sizeof(zero) <= file.size() - at)
			std::memcpy(&zero, file.data() + at, sizeof(zero));
		return zero;
	};
	if (get(0, 0u) != 0xfeedfacfu || get(4, 0u) != 0x0100000cu) {
		std::fprintf(stderr, "%s is no thin arm64 Mach-O\n", argv[1]);
		return 2;
	}
	struct Segment {
		uint64_t address, offset, size;
	};
	std::vector<Segment> segments;
	std::map<std::string, uint64_t> names;
	size_t at = 32;
	for (uint32_t i = 0; i < get(16, 0u); i++) {
		if (get(at, 0u) == 0x19) {
			segments.push_back({get(at + 24, uint64_t(0)), get(at + 40, uint64_t(0)),
			                    get(at + 48, uint64_t(0))});
		} else if (get(at, 0u) == 0x2) {
			const size_t symbols = get(at + 8, 0u), strings = get(at + 16, 0u);
			for (uint32_t s = 0; s < get(at + 12, 0u); s++) {
				const size_t name = strings + get(symbols + 16 * s, 0u);
				if (name < file.size())
					names[std::string(file.data() + name, strnlen(file.data() + name, file.size() - name))] =
					    get(symbols + 16 * s + 8, uint64_t(0));
			}
		}
		at += get(at + 4, 0u);
	}
	const rgfx_wake_names n = {names[kRgfxWakeDone], names[kRgfxWakeReader], names[kRgfxWakeSysctl],
	                           names[kRgfxWakeLock], names[kRgfxWakeUnlock]};
	const char *why = "";
	const uint64_t step = rgfx_wake_find(
	    n,
	    [&](uint64_t address) {
		    for (const Segment &s : segments)
			    if (address >= s.address && address - s.address < s.size)
				    return get(s.offset + (address - s.address), 0u);
		    return 0u;
	    },
	    &why);
	std::printf("%zu names; ", names.size());
	if (!step) {
		std::printf("not found: %s\n", why);
		return 1;
	}
	std::printf("found at the clock's reader %+lld\n", static_cast<long long>(step - n.reader));
	return 0;
}
