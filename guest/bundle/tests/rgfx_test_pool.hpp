/*
 * rgfx_test_pool.hpp: a stand-in for the kext's side of the Shared pool (RgfxPoolMemory), its blocks
 * plain memory, for the Metal shell's checks.
 */
#ifndef RGFX_TEST_POOL_HPP_
#define RGFX_TEST_POOL_HPP_

#include <cstdint>
#include <mach/kern_return.h>
#include <map>
#include <set>
#include <vector>

#include "RgfxSlabs.hpp"

// The kext's blocks of the Shared pool, for a pool source: each block of the size asked, zero, at
// the next offset of the pool from its second 64 KiB (its first another process's), at the GPU
// address `gpuBase` plus its offset where `gpuBase` is set, else none; no block where `refuse`.
struct TestPoolKext {
	bool refuse = false;
	uint64_t gpuBase = 0;
	std::map<uint64_t, std::vector<uint8_t>> blocks; // by offset in the pool
	uint64_t next = RgfxPoolSlabSource::kUnit;
	std::set<uint64_t> combined; // the offsets of the blocks mapped write-combined
	static int takeWriteCombined(void *context, uint64_t size, uint8_t **bytes, uint64_t *offset,
	                             uint64_t *gpu_address)
	{
		const int kr = take(context, size, bytes, offset, gpu_address);
		if (kr == KERN_SUCCESS)
			static_cast<TestPoolKext *>(context)->combined.insert(*offset);
		return kr;
	}
	static int take(void *context, uint64_t size, uint8_t **bytes, uint64_t *offset,
	                uint64_t *gpu_address)
	{
		TestPoolKext *k = static_cast<TestPoolKext *>(context);
		if (k->refuse)
			return KERN_NO_SPACE;
		*offset = k->next;
		k->next += size;
		k->blocks[*offset].assign(size, 0);
		*bytes = k->blocks[*offset].data();
		*gpu_address = k->gpuBase != 0 ? k->gpuBase + *offset : 0;
		return KERN_SUCCESS;
	}
	static void give(void *context, uint64_t offset)
	{
		static_cast<TestPoolKext *>(context)->blocks.erase(offset);
	}
	RgfxPoolMemory calls()
	{
		RgfxPoolMemory memory;
		memory.context = this;
		memory.take = &TestPoolKext::take;
		memory.takeWriteCombined = &TestPoolKext::takeWriteCombined;
		memory.give = &TestPoolKext::give;
		return memory;
	}
};

#endif // RGFX_TEST_POOL_HPP_
