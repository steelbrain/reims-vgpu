// The block each numbered request is answered in on macOS 13, 12 and 11: every request the kext takes
// has a size, and an answer stays inside what the caller has room for.

#include "RwlnBlocks.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>

#if !RWLN_SKYWALK
#include "abi/Requests13.h"

int main()
{
	uint32_t without = 0;
#define RWLN_SIZED(kind, method, argument, number)                                                 \
	without += rwlnBlock(number, #method[0] == 's') == nullptr;
	RWLN_NUMBERED(RWLN_SIZED)
#undef RWLN_SIZED
	check(without == (RWLN_MACOS >= 13 ? 0 : 1), "every request has a block, but for one on macOS 12 and 11");
	for (const RwlnBlock &block : kRwlnBlocks) {
		check(block.get <= kRwlnBlockMax && block.set <= kRwlnBlockMax, "a block fits the room");
		for (const RwlnBlock &other : kRwlnBlocks)
			check(&block == &other || block.number != other.number, "a request is there once");
	}
	check(rwlnBlock(0xb, false)->get == sizeof(void *), "a scan's result is given by its address");
	check(rwlnBlock(0x16, true)->bare, "macOS leaves with no block too");
	check(!rwlnBlock(0x23f, false) && !rwlnBlock(0xb, true), "what is not taken has no block");

	check(rwlnInKernel(reinterpret_cast<void *>(0xffffffba71737c78)) &&
	          !rwlnInKernel(reinterpret_cast<void *>(0x00007ff7bfeff000)),
	      "a program's memory is told from the kernel's");

	static uint8_t room[kRwlnBlockMax];
	uint8_t given[32];
	std::memset(given, 0x5a, sizeof(given));
	const auto fill = [](void *block) {
		std::memset(block, 0xc3, kRwlnBlockMax);
		return 0;
	};
	rwlnInBlock(given, 16, false, room, fill);
	check(given[0] == 0xc3 && given[15] == 0xc3, "an answer reaches the caller");
	check(given[16] == 0x5a && given[31] == 0x5a, "and nothing past its block");
	std::memset(given, 0x5a, sizeof(given));
	rwlnInBlock(given, 16, true, room, fill);
	check(given[0] == 0x5a, "a block that sets something stays as it was");
	rwlnInBlock(given, 16, false, room, [](void *) { return 6; });
	check(given[0] == 0x5a, "so does one whose request failed");
	std::memset(room, 0, sizeof(room));
	rwlnInBlock(given, 16, true, room, [](void *block) {
		const auto *bytes = static_cast<const uint8_t *>(block);
		check(bytes[15] == 0x5a && bytes[16] == 0, "nothing past the block is read");
		return 0;
	});
	rwlnInBlock(nullptr, 8, true, room, [](void *block) {
		check(block != nullptr, "a request with no block has the room all the same");
		return 0;
	});
	std::printf("blocks_test: OK (%d checks)\n", checks);
	return 0;
}
#else
int main() { return 0; } // later releases have each request in a method of its own
#endif
