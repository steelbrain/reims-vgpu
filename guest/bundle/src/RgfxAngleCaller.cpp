/*
 * RgfxAngleCaller: see RgfxAngleCaller.hpp. Our own C++.
 */
#include "RgfxAngleCaller.hpp"

#include <cstring>

#include "RgfxCallerImage.hpp"

bool rgfxIsAngleImage(const char *path)
{
	if (path == nullptr)
		return false;
	const char *slash = std::strrchr(path, '/');
	const char *name = slash != nullptr ? slash + 1 : path;
	return std::strcmp(name, "libANGLE-shared.dylib") == 0 ||
	       std::strcmp(name, "libGLESv2.dylib") == 0;
}

bool rgfxCalledByAngle(const void *returnAddress)
{
	return rgfxCalledByImage<rgfxIsAngleImage>(returnAddress);
}
