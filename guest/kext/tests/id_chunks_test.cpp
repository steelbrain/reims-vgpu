// The native test of RgfxIdChunks.hpp: a chunk is taken first fit, each owner's until its close
// gives them back or hands them on, and none is granted twice.
#include "RgfxIdChunks.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "id_chunks_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

constexpr uint32_t kChunks = RGFX_RESOURCE_ID_SMALL_CHUNKS;
} // namespace

int main()
{
	const void *owners[kChunks] = {};
	int a = 0;
	int b = 0;
	for (int32_t k = 0; k < 3; k++)
		check(rgfxIdChunkTake(owners, kChunks, &a) == k, "chunks are taken in order");
	uint32_t taken = 3;
	while (rgfxIdChunkTake(owners, kChunks, &b) >= 0)
		taken++;
	check(taken == kChunks && rgfxIdChunksHeld(owners, kChunks) == kChunks,
	      "the pool holds as many processes' first chunks as it has chunks");
	check(kChunks * RGFX_RESOURCE_ID_SMALL_CHUNK < RGFX_RESOURCE_ID_LIMIT,
	      "the pool's last id is below the limit");
	check(rgfxIdChunkTake(owners, kChunks, &b) < 0, "none once every chunk is held");
	// A close's free gives its chunks back, the first of them taken next.
	check(rgfxIdChunksHand(owners, kChunks, &a, nullptr) == 3, "a's three chunks freed");
	check(rgfxIdChunksHeld(owners, kChunks) == kChunks - 3, "b's stay");
	check(rgfxIdChunkTake(owners, kChunks, &b) == 0, "a freed chunk is taken again");
	std::printf("id_chunks_test: %d checks passed\n", checks);
	return 0;
}
