/*
 * RgfxGLCaller: see RgfxGLCaller.hpp. Our own C++.
 */
#include "RgfxGLCaller.hpp"

#include <cstring>

#include "RgfxCallerImage.hpp"

bool rgfxIsGLRendererImage(const char *path)
{
	static const char kBundle[] = "/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/";
	return path != nullptr && std::strncmp(path, kBundle, sizeof(kBundle) - 1) == 0;
}

bool rgfxIsGLStreamFunction(const char *path, const char *symbol)
{
	return rgfxIsGLRendererImage(path) && symbol != nullptr &&
	       std::strstr(symbol, "GLRDataBufferManager") != nullptr;
}

bool rgfxCalledByGLRenderer(const void *returnAddress)
{
	return rgfxCalledByImage<rgfxIsGLRendererImage>(returnAddress);
}

bool rgfxCalledByGLStreams(const void *returnAddress)
{
	return rgfxCalledBy<rgfxIsGLStreamFunction>(returnAddress);
}
