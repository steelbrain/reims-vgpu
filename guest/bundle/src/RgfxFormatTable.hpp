/*
 * RgfxFormatTable: Metal's own table of formats, as it asks the device which formats it has.
 *
 * Metal answers what a format can do from one table, which asks the device for the GPU families that
 * have it. An Apple GPU's kernels write the 8-bit sRGB formats from Apple2 on (the Metal Feature Set
 * Tables), and no other GPU's do. The host does too, where kRgfxFlagStoresSRGB says so, but the device
 * answers no Apple family, so the table has them written by none.
 *
 * Metal Performance Shaders read the table for each texture they are given, and end the process at a
 * destination it has not written. Apps of an Apple silicon Mac give them sRGB ones, and macOS 27's
 * renderer of 3D models does as it starts, so Preview and Quick Look quit at each model (measured:
 * macOS 27.0.1, where an MPSImageGaussianBlur into BGRA8Unorm_sRGB ends the program on an M3 Max whose
 * Apple families are answered no). So in an arm64 guest the table is told yes to Apple1 and Apple2 as
 * MPS reads it, at the places it asks from for those formats alone: that blur then gives the bytes it
 * gives with the M3 Max's own answers. The table's other formats, its other readers and every other
 * question of a family get the host's answer. An x86-64 guest's macOS runs on no GPU that writes them,
 * and asks for none written.
 */

#ifndef RGFX_FORMAT_TABLE_HPP_
#define RGFX_FORMAT_TABLE_HPP_

#include <cstdint>

#ifdef __OBJC__
#import <objc/NSObject.h>
#endif

class RgfxCaps;

/// Whether `symbol`, the symbol at or below some code, is Metal's table of formats (measured: macOS
/// 27.0.1 and 27.3.1).
bool rgfxIsFormatTable(const char *path, const char *symbol);

#if defined(__arm64__) && defined(__OBJC__)
/// Whether `device`, whose host answers `caps`, tells Metal's table of formats that it is of `family`
/// for the 8-bit sRGB formats, in the `supportsFamily:` whose frame, its __builtin_frame_address(0),
/// is `frame`. `reads` says of a return address whether it is of the code the answer is for
/// (rgfxCalledByMps).
bool rgfxTableWritesSRGB(id device, const RgfxCaps &caps, int64_t family, const void *frame,
                         bool (*reads)(const void *returnAddress));
#endif

#endif // RGFX_FORMAT_TABLE_HPP_
