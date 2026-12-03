// RgfxUnverifiedQueries: the MTLDeviceSPI queries the register lists %spi-unverified, answered as
// the base answers them, logged and counted (RgfxUnverifiedQueries.h). A diagnostic only: no query
// answers otherwise for it.

#import "RgfxUnverifiedQueries.h"

#import <objc/runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "RgfxLog.hpp"

const char *const kRgfxUnverifiedQueryNames[kRgfxUnverifiedQueryCount] = {
    "supportPriorityBand",
    "supportsBfloat16Buffers",
    "supportsBinaryLibraries",
    "supportsDepthClipModeClampExtended",
    "supportsExtendedVertexFormats",
    "supportsFastMathInfNaNPropagation",
    "supportsFloat16InfNanFiltering",
    "supportsForceSeamsOnCubemaps",
    "supportsIndirectTextures",
    "supportsIndirectWritableTextures",
    "supportsMipLevelsSmallerThanBlockSize",
    "supportsMutableTier1ArgumentBuffers",
    "supportsOpenCLTextureWriteSwizzles",
    "supportsPacked32TextureBufferWrites",
    "supportsPartialRenderMemoryBarrier",
    "supportsQuadReduction",
    "supportsReadWriteBufferArguments",
    "supportsReadWriteTextureCubeArguments",
    "supportsRelaxedTextureViewRequirements",
    "supportsTextureOutOfBoundsReads",
    "supportsWritableArrayOfTextures",
};

namespace {

// Per query, the asks so far.
std::atomic<uint64_t> g_asks[kRgfxUnverifiedQueryCount];

// The query `sel` is, by its position in kRgfxUnverifiedQueryNames; the count where it is none.
size_t queryOf(SEL sel)
{
	const char *name = sel_getName(sel);
	for (size_t k = 0; k < kRgfxUnverifiedQueryCount; k++) {
		if (strcmp(name, kRgfxUnverifiedQueryNames[k]) == 0)
			return k;
	}
	return kRgfxUnverifiedQueryCount;
}

BOOL answerNoted(id obj, SEL cmd);

// The class the query `cmd` was added to, from `obj`'s class up: the first whose superclass's
// answer is not this file's, where the base's answer is.
Class addedClass(id obj, SEL cmd)
{
	Class c = object_getClass(obj);
	for (Class up = class_getSuperclass(c); up != Nil; up = class_getSuperclass(c)) {
		if (class_getMethodImplementation(up, cmd) != reinterpret_cast<IMP>(answerNoted))
			break;
		c = up;
	}
	return c;
}

// A query's answer: its base's, noted.
BOOL answerNoted(id obj, SEL cmd)
{
	const Class base = class_getSuperclass(addedClass(obj, cmd));
	if (base == Nil)
		return NO;
	const IMP baseAnswer = class_getMethodImplementation(base, cmd);
	const BOOL answer = reinterpret_cast<BOOL (*)(id, SEL)>(baseAnswer)(obj, cmd);
	const size_t k = queryOf(cmd);
	if (k < kRgfxUnverifiedQueryCount &&
	    g_asks[k].fetch_add(1, std::memory_order_relaxed) == 0) {
		rgfxLogLine(@"RGFX: %s (pid %d) asks %s, which the device answers %s, as its IOGPU base "
		            @"does (a diagnostic: what the query gates is not established; its asks are "
		            @"counted)",
		            getprogname(), (int)getpid(), kRgfxUnverifiedQueryNames[k],
		            answer ? "YES" : "NO");
	}
	return answer;
}

// Whether `method` takes no argument and answers a BOOL: `c` (x86-64's signed char) or `B`
// (arm64's bool), after the type's qualifiers.
bool answersBool(Method method)
{
	if (method_getNumberOfArguments(method) != 2)
		return false;
	char type[16] = {};
	method_getReturnType(method, type, sizeof type);
	const char *t = type;
	while (*t != '\0' && strchr("rnNoORV", *t) != nullptr)
		t++;
	return strcmp(t, "c") == 0 || strcmp(t, "B") == 0;
}

} // namespace

size_t rgfxInstallUnverifiedQueries(Class cls)
{
	const Class base = class_getSuperclass(cls);
	if (base == Nil)
		return 0;
	size_t added = 0;
	for (const char *name : kRgfxUnverifiedQueryNames) {
		const SEL sel = sel_registerName(name);
		const Method baseMethod = class_getInstanceMethod(base, sel);
		if (baseMethod == nullptr || !answersBool(baseMethod))
			continue;
		if (class_addMethod(cls, sel, reinterpret_cast<IMP>(answerNoted),
		                    method_getTypeEncoding(baseMethod)))
			added++;
	}
	return added;
}

uint64_t rgfxUnverifiedQueryAsks(const char *name)
{
	const size_t k = queryOf(sel_registerName(name));
	return k < kRgfxUnverifiedQueryCount ? g_asks[k].load(std::memory_order_relaxed) : 0;
}
