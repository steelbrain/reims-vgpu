/*
 * RgfxMpsCaller: see RgfxMpsCaller.hpp. Our own C++.
 */
#include "RgfxMpsCaller.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#if __has_feature(ptrauth_calls)
#include <ptrauth.h>
#endif

bool rgfxIsMpsImage(const char *path)
{
	if (path == nullptr)
		return false;
	static const char *const kFrameworks[] = {"/System/Library/Frameworks/MetalPerformanceShaders.framework/",
	                                          "/System/Library/Frameworks/MetalPerformanceShadersGraph.framework/"};
	for (const char *framework : kFrameworks) {
		if (std::strncmp(path, framework, std::strlen(framework)) == 0)
			return true;
	}
	return false;
}

bool rgfxCalledByMps(const void *returnAddress)
{
#if __has_feature(ptrauth_calls)
	returnAddress = ptrauth_strip(returnAddress, ptrauth_key_return_address);
#endif
	const auto address = reinterpret_cast<uintptr_t>(returnAddress);
	// Each slot holds an address and its answer, the address shifted by one over the answer's bit:
	// a user address leaves the top bit free. Two threads that fill one slot each store a whole
	// answer, and an address that finds another's in its slot is looked up again.
	static std::atomic<uintptr_t> kept[64];
	std::atomic<uintptr_t> &slot = kept[(address ^ (address >> 6)) % (sizeof(kept) / sizeof(kept[0]))];
	const uintptr_t was = slot.load(std::memory_order_relaxed);
	if (was != 0 && was >> 1 == address)
		return (was & 1) != 0;
	Dl_info info;
	const bool mps = dladdr(returnAddress, &info) != 0 && rgfxIsMpsImage(info.dli_fname);
	slot.store(address << 1 | static_cast<uintptr_t>(mps), std::memory_order_relaxed);
	return mps;
}
