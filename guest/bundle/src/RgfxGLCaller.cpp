/*
 * RgfxGLCaller: see RgfxGLCaller.hpp. Our own C++.
 */
#include "RgfxGLCaller.hpp"

#include <cstring>
#include <dlfcn.h>
#if __has_feature(ptrauth_calls)
#include <ptrauth.h>
#endif

bool rgfxIsGLRendererImage(const char *path)
{
	static const char kBundle[] = "/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/";
	return path != nullptr && std::strncmp(path, kBundle, sizeof(kBundle) - 1) == 0;
}

bool rgfxCalledByGLRenderer(const void *returnAddress)
{
#if __has_feature(ptrauth_calls)
	returnAddress = ptrauth_strip(returnAddress, ptrauth_key_return_address);
#endif
	Dl_info info;
	return dladdr(returnAddress, &info) != 0 && rgfxIsGLRendererImage(info.dli_fname);
}
