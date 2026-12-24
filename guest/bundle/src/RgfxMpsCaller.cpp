/*
 * RgfxMpsCaller: see RgfxMpsCaller.hpp. Our own C++.
 */
#include "RgfxMpsCaller.hpp"

#include <cstring>

#include "RgfxCallerImage.hpp"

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
	return rgfxCalledByImage<rgfxIsMpsImage>(returnAddress);
}
