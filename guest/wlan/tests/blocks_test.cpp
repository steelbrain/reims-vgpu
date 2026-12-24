// The block each numbered request is answered in on macOS 13, 12 and 11: every request the kext takes
// has a size, and an answer stays inside what the caller has room for.

#include "RwlnAwdl.hpp"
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

	// awdl0's, which has the numbers to itself.
	static const struct {
		int number;
		bool set;
		size_t size;
	} kAwdl[] = {{0x75, false, kRwlnAwdlEnabledSize}, {0x75, true, kRwlnAwdlEnabledSize},
	             {0x81, false, kRwlnAwdlSequenceSize}, {0x81, true, kRwlnAwdlSequenceSize},
	             {0x84, false, kRwlnAwdlMasterChannelSize}, {0x84, true, kRwlnAwdlMasterChannelSize},
	             {0x86, false, kRwlnAwdlSyncStateSize}, {0x86, true, kRwlnAwdlSyncStateSize},
	             {0x9b, false, kRwlnAwdlElectionSize}, {0x9b, true, kRwlnAwdlElectionSize},
	             {0x9a, false, kRwlnHtCapabilitySize}, {0xd6, false, kRwlnVhtCapabilitySize},
	             {0x95, true, 0x38}, {0xe1, true, 0x38}, {0x97, true, 0x10}, {0x7e, true, 0x08},
	             {0xcf, false, kRwlnChannelsInfoSize}};
	for (const auto &one : kAwdl) {
		const RwlnBlock *const block = rwlnAwdlBlock(one.number, one.set);
		check(block && (one.set ? block->set : block->get) == one.size && !block->bare,
		      "a request of AWDL's has the block its answer reads or writes");
	}
	for (const RwlnBlock &block : kRwlnAwdlBlocks)
		check(!RWLN_AWDL || (block.get <= kRwlnBlockMax && block.set <= kRwlnBlockMax),
		      "AWDL's fit the room too");
	check(rwlnAwdlBlock(0x04, true)->bare && !rwlnAwdlBlock(0x04, false),
	      "a channel of awdl0's is taken unread, and none is told");
	check(!rwlnAwdlBlock(0x14, true) && !rwlnAwdlBlock(0x5e, true), "nothing of the station's is awdl0's");
	static const int kVersions[] = {0x0c, 0x2b, 0x2c};
	for (const int number : kVersions)
		check(rwlnAwdlAsksAdapter(number, false) && !rwlnAwdlAsksAdapter(number, true) &&
		          rwlnBlock(number, false) && !rwlnAwdlBlock(number, false),
		      "awdl0 is asked for the adapter's versions, which the station's block has");
	check(!rwlnAwdlAsksAdapter(0x01, false) && !rwlnAwdlAsksAdapter(0x13, false), "and for nothing else");
	check((rwlnBlock(0x5e, true) != nullptr) == (RWLN_AWDL != 0), "an interface is made with AWDL alone");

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
