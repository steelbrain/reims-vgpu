/*
 * rgfxCalledBy and rgfxCalledByImage: whether the code that calls the device is what `Is` names, or
 * in an image `IsImage` names, by the caller's return address, for the answers of the device that
 * differ for one caller of the system's (RgfxMpsCaller.hpp, RgfxGLCaller.hpp). And the callers
 * further out, by the stack's frames (RgfxFormatTable.hpp). Our own C++.
 */

#ifndef RGFX_CALLER_IMAGE_HPP_
#define RGFX_CALLER_IMAGE_HPP_

#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#if __has_feature(ptrauth_calls)
#include <ptrauth.h>
#endif

/// Whether `Is` answers yes for the path of the image that holds `returnAddress` and the symbol at
/// or below it, null where the image names none. An address's answer is kept, so a caller asked
/// about again costs one load of memory.
template <bool (*Is)(const char *path, const char *symbol)> bool rgfxCalledBy(const void *returnAddress)
{
#if __has_feature(ptrauth_calls)
	returnAddress = ptrauth_strip(returnAddress, ptrauth_key_return_address);
#endif
	const auto address = reinterpret_cast<uintptr_t>(returnAddress);
	// Each slot holds an address and its answer, the address shifted by one over the answer's bit:
	// a user address leaves the top bit free. Two threads that fill one slot each store a whole
	// answer, and an address that finds another's in its slot is looked up again.
	// As many slots as leave room for every caller of one kind: two that share a slot and ask in turn
	// are looked up each time, a few microseconds each (measured: the dozen places Metal's table of
	// formats asks from for one format, in 64 slots).
	constexpr unsigned kSlotBits = 10;
	static std::atomic<uintptr_t> kept[1u << kSlotBits];
	std::atomic<uintptr_t> &slot = kept[(uint64_t(address) * 0x9e3779b97f4a7c15u) >> (64 - kSlotBits)];
	const uintptr_t was = slot.load(std::memory_order_relaxed);
	if (was != 0 && was >> 1 == address)
		return (was & 1) != 0;
	Dl_info info;
	const bool is = dladdr(returnAddress, &info) != 0 && Is(info.dli_fname, info.dli_sname);
	slot.store(address << 1 | static_cast<uintptr_t>(is), std::memory_order_relaxed);
	return is;
}

template <bool (*IsImage)(const char *path)> bool rgfxIsAnyOfImage(const char *path, const char *)
{
	return IsImage(path);
}

/// Whether `IsImage` answers yes for the path of the image that holds `returnAddress`.
template <bool (*IsImage)(const char *path)> bool rgfxCalledByImage(const void *returnAddress)
{
	return rgfxCalledBy<rgfxIsAnyOfImage<IsImage>>(returnAddress);
}

#if defined(__arm64__)
/// The return address of the function of the frame `frame`, its __builtin_frame_address(0). Each frame
/// starts with the address of its caller's, 0 in a thread's first, and its return address (Apple's
/// arm64 ABI, which has every function keep them). The system's code signs that in the bits above a
/// user address's 47, in a program without pointer authentication too.
inline const void *rgfxFrameCaller(const void *frame)
{
	const auto address = static_cast<const uintptr_t *>(frame)[1];
	return reinterpret_cast<const void *>(address & ((uintptr_t(1) << 47) - 1));
}

/// The frame of that function's caller; null where the frame is a thread's first. The stack grows
/// down, so it lies above.
inline const void *rgfxFrameOutside(const void *frame)
{
	const void *outer = *static_cast<const void *const *>(frame);
	return outer > frame ? outer : nullptr;
}
#endif

#endif // RGFX_CALLER_IMAGE_HPP_
