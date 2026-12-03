// RgfxProtectionAsks: the makes that ask for protection options, logged and counted
// (RgfxProtectionAsks.h). A diagnostic only: no make answers otherwise for it.

#import "RgfxProtectionAsks.h"

#import "RgfxMetalPrivate.h"

#import <objc/message.h>

#include <atomic>
#include <cstdlib>
#include <unistd.h>

#include "RgfxLog.hpp"

namespace {

constexpr size_t kMakes = 3;

// Per kind: the asks so far, and the options of every one, or'd.
std::atomic<uint64_t> g_asks[kMakes];
std::atomic<uint64_t> g_options[kMakes];

const char *makeName(RgfxProtectionMake kind)
{
	switch (kind) {
	case RgfxProtectionMake::texture:
		return "a texture's make";
	case RgfxProtectionMake::heap:
		return "a heap's make";
	case RgfxProtectionMake::surfaceTexture:
		return "a texture's make over an IOSurface";
	}
	return "a make";
}

} // namespace

uint64_t rgfxProtectionAskedOf(id descriptor)
{
	if (descriptor == nil || ![descriptor respondsToSelector:@selector(protectionOptions)])
		return 0;
	return ((uint64_t (*)(id, SEL))objc_msgSend)(descriptor, @selector(protectionOptions));
}

void rgfxNoteProtectionAsk(RgfxProtectionMake kind, id descriptor)
{
	const uint64_t options = rgfxProtectionAskedOf(descriptor);
	if (options == 0)
		return;
	const size_t k = static_cast<size_t>(kind);
	if (k >= kMakes)
		return;
	const uint64_t seen = g_options[k].fetch_or(options, std::memory_order_relaxed) | options;
	const uint64_t n = g_asks[k].fetch_add(1, std::memory_order_relaxed) + 1;
	if (n == 1) {
		rgfxLogLine(@"RGFX: %s (pid %d) asks for protection options 0x%llx at %s; the device "
		            @"protects no content, and the make answers as it does without them "
		            @"(a diagnostic: asks of this kind are counted)",
		            getprogname(), (int)getpid(), (unsigned long long)options, makeName(kind));
	} else if ((n & (n - 1)) == 0) {
		rgfxLogLine(@"RGFX: %s (pid %d) has asked for protection options %llu times at %s "
		            @"(options 0x%llx among them)",
		            getprogname(), (int)getpid(), (unsigned long long)n, makeName(kind),
		            (unsigned long long)seen);
	}
}

uint64_t rgfxProtectionAsks(RgfxProtectionMake kind)
{
	const size_t k = static_cast<size_t>(kind);
	return k < kMakes ? g_asks[k].load(std::memory_order_relaxed) : 0;
}
