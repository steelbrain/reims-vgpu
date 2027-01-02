/*
 * RgfxGodotCaller: see RgfxGodotCaller.hpp. Our own Objective-C++.
 */
#include "RgfxGodotCaller.hpp"

#import <Metal/Metal.h>

#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <objc/runtime.h>

#include "RgfxCallerImage.hpp"

bool rgfxIsGodotImage(const char *path)
{
	const Class application = objc_getClass("GodotApplication");
	Dl_info image; // the one that holds the class itself
	return path != nullptr && application != Nil &&
	       dladdr((__bridge const void *)application, &image) != 0 && std::strcmp(path, image.dli_fname) == 0;
}

bool rgfxGodotAsksFamily(int64_t family, const void *returnAddress)
{
	constexpr int64_t kLast = MTLGPUFamilyApple5, kNoApple = MTLGPUFamilyMac1;
	if (family < MTLGPUFamilyApple1 || family >= kNoApple || !rgfxCalledByImage<rgfxIsGodotImage>(returnAddress))
		return false;
	static std::atomic<int64_t> first{0};
	int64_t asked = 0;
	if (first.compare_exchange_strong(asked, family, std::memory_order_relaxed))
		asked = family;
	return family <= kLast && asked > kLast;
}
