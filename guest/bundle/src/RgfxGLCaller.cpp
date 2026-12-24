/*
 * RgfxGLCaller: see RgfxGLCaller.hpp. Our own C++.
 */
#include "RgfxGLCaller.hpp"

#include <cstring>

#include "RgfxCallerImage.hpp"
#include "RgfxEncoder.hpp"

bool rgfxIsGLRendererImage(const char *path)
{
	static const char kBundle[] = "/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/";
	return path != nullptr && std::strncmp(path, kBundle, sizeof(kBundle) - 1) == 0;
}

bool rgfxCalledByGLRenderer(const void *returnAddress)
{
	return rgfxCalledByImage<rgfxIsGLRendererImage>(returnAddress);
}

uint64_t rgfxRestartOffIndexFor(bool drawsGLModes, const void *caller)
{
	return drawsGLModes && rgfxCalledByGLRenderer(caller) ? kRgfxRestartNever : kRgfxRestartAtAllOnes;
}
