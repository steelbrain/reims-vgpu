/*
 * RgfxMpsCaller: whether code of Metal Performance Shaders calls the device, by the image of
 * the caller's return address. The device's `name` asks it (RgfxMetalDevice.mm), and a texture's
 * `pixelFormat` (RgfxTexture.mm).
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
 *
 * What that costs: MPSGraph's 3x3 convolutions take longer, their answers right under both names.
 * 64 to 64 channels on 256x256 took 6.3 ms for 4.5 in float and 5.9 for 4.5 in half on a Radeon
 * 780M host, and 38.9 for 22.6 and 20.6 for 16.4 on an RTX 2080 host (measured: macOS 15.8.2 and
 * 26.7.2). MPS keeps its fast 3x3 kernel for names with AMD. The two can't be had together: MPSCore
 * reads the name once a device, at the first kernel of any kind, and chooses the products' kernels
 * and the convolutions' by that one answer (both measured: macOS 27.0.1).
 *
 * Not before macOS 13. MPS on macOS 11 and 12 keeps the name as it is: under a name of no vendor it
 * gives 0 for the constant that places an image convolution's second group of textures (macOS 27's
 * gives 64), so two textures share a location, which the bundle refuses (RgfxInvalidLocationError),
 * and MPS ends the process. Twelve of the thirteen Vision requests that ran on macOS 11.7.11 died of
 * it, and fifteen of the sixteen on 12.7.6. Under the name as it is they all passed, and products
 * were as right as under the other, in half and in float. From macOS 13.7.8 on no answer was worse
 * under the name of no vendor, and those the name with AMD got wrong were right: one Core ML model
 * on 13.7.8, and that model and twelve MPSGraph runs on 14.8.9 (measured: macOS 11.7.11 on a Radeon
 * 780M host, the others on an RTX 5080 host).
 * kRgfxMpsNameFirstDarwin is the oldest release the name of no vendor was measured right on.
 */

#ifndef RGFX_MPS_CALLER_HPP_
#define RGFX_MPS_CALLER_HPP_

/// Whether MPS on Darwin release `darwinMajor` (22 is macOS 13) gets the name of no vendor: not
/// before the oldest release it was measured right on, nor where the release could not be read (0).
constexpr int kRgfxMpsNameFirstDarwin = 22;
constexpr bool rgfxMpsNameOnRelease(int darwinMajor) { return darwinMajor >= kRgfxMpsNameFirstDarwin; }

/// Whether the image at `path` is one of MPS's: inside the system's MetalPerformanceShaders
/// framework, its nested frameworks (MPSCore, MPSNDArray, ...) too, or its
/// MetalPerformanceShadersGraph framework. An app's own copy of either name is not.
bool rgfxIsMpsImage(const char *path);

/// Whether the image that holds `returnAddress` is one of MPS's. The answer is kept per address,
/// so a call site is looked up once: MPS is in the dyld shared cache, whose images never unload,
/// so no address changes from its image to another's.
bool rgfxCalledByMps(const void *returnAddress);

#endif // RGFX_MPS_CALLER_HPP_
