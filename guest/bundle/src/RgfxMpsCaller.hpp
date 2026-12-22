/*
 * RgfxMpsCaller: whether code of Metal Performance Shaders calls the device, by the image of
 * the caller's return address. The device's `name` alone asks it (RgfxMetalDevice.mm).
 *
 * Why it asks: MPS takes the width of a GPU's SIMD groups from the device's name. Where the
 * device answers no Apple GPU family, a name that holds "AMD" is a GPU of 64 lanes to it, one
 * that holds "Intel" a GPU of 8, and any other a GPU of 32. Our SIMD groups are 32 wide on every
 * host (threadExecutionWidth), and an x86-64 guest's name holds "AMD" on every host, for the apps
 * that pick a GPU by that word (rgfxMetalNameOf, RgfxCaps.hpp). Under that name MPSNDArray's
 * vector-matrix kernels, MPSGraph's among them, ran in threadgroups of 64 and summed the first
 * SIMD group's share: 384 for 768 ones (measured: macOS 26.7.2 on an RTX 2080 host). Of the
 * device's answers the name alone decides it: with another vendorName, isLowPower or
 * hasUnifiedMemory, or without Mac2 or Metal3, the sum stayed half; with a name of no vendor it
 * was whole. The arm64 slice reads the name the same way (measured: macOS 27.0.1).
 *
 * So MPS gets a name of no vendor (rgfxMpsNameOf), and every other caller the name as it is.
 */

#ifndef RGFX_MPS_CALLER_HPP_
#define RGFX_MPS_CALLER_HPP_

/// Whether the image at `path` is one of MPS's: inside the system's MetalPerformanceShaders
/// framework, its nested frameworks (MPSCore, MPSNDArray, ...) too, or its
/// MetalPerformanceShadersGraph framework. An app's own copy of either name is not.
bool rgfxIsMpsImage(const char *path);

/// Whether the image that holds `returnAddress` is one of MPS's. The answer is kept per address,
/// so a call site is looked up once: MPS is in the dyld shared cache, whose images never unload,
/// so no address changes from its image to another's.
bool rgfxCalledByMps(const void *returnAddress);

#endif // RGFX_MPS_CALLER_HPP_
