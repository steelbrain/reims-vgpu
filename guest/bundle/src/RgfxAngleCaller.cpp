/*
 * RgfxAngleCaller: see RgfxAngleCaller.hpp. Our own C++.
 */
#include "RgfxAngleCaller.hpp"

#include <crt_externs.h>
#include <cstring>
#include <string>

#include "RgfxCallerImage.hpp"

// Whether the image at `path`, a file named `name`, is NAME of an app's NAME.framework: none of the
// system's, and no library that lies in a framework beside it.
static bool isAppFramework(const char *path, const char *name)
{
	const std::string directory = std::string("/") + name + ".framework/";
	return std::strncmp(path, "/System/", 8) != 0 && std::strstr(path, directory.c_str()) != nullptr;
}

bool rgfxIsAngleImage(const char *path, bool gpuProcess)
{
	if (path == nullptr)
		return false;
	const char *slash = std::strrchr(path, '/');
	const char *name = slash != nullptr ? slash + 1 : path;
	return std::strcmp(name, "libANGLE-shared.dylib") == 0 ||
	       std::strcmp(name, "libGLESv2.dylib") == 0 || (gpuProcess && isAppFramework(path, name));
}

bool rgfxIsChromiumGpuProcess(const char *const *argv)
{
	for (; argv != nullptr && *argv != nullptr; argv++) {
		if (std::strcmp(*argv, "--type=gpu-process") == 0)
			return true;
	}
	return false;
}

// The same of the process this runs in, asked once for each caller (rgfxCalledByImage).
static bool isAngleImageHere(const char *path)
{
	return rgfxIsAngleImage(path, rgfxIsChromiumGpuProcess(*_NSGetArgv()));
}

bool rgfxCalledByAngle(const void *returnAddress)
{
	return rgfxCalledByImage<isAngleImageHere>(returnAddress);
}
