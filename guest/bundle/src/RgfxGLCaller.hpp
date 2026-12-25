/*
 * RgfxGLCaller: whether the system's OpenGL renderer calls the device, by the image of the
 * caller's return address. The device's `className` and `maxBufferLength` ask it
 * (RgfxMetalDevice.mm).
 *
 * Why it asks: the renderer keeps settings per GPU vendor, and gives a device whose `vendorName`
 * holds "AMD" AMD's settings only where the device's `className` is the one name it compares with,
 * the class of AMD's older Metal driver, and NVIDIA's otherwise (docs/graphics-kext/design.md, "The
 * renderer's settings"). Under NVIDIA's it does not send GL's provoking vertex to the encoder
 * (setProvokingVertexMode:): it rewrites the indices of every draw of triangles with a compute
 * dispatch of its own instead. A game of 770 draws a frame sent 770 dispatches beside them
 * (measured: macOS 26.7.2 on a Radeon 780M host). Under AMD's settings it sends the mode, and
 * GL_POINT polygons as setTriangleFillMode: 2; and as it then draws GL's strips from their own
 * indices, their restart is the encoder's, at any index or none (setPrimitiveRestartEnabled:index:).
 *
 * So the renderer gets that class's name where the host draws all three
 * (kRgfxFlagSupportsGLRasterModes),
 * and every other caller the device's own class, as the renderer does on any other host. The renderer
 * asks once a process, as it makes its first context, and keeps the settings. The name and the
 * settings are the same on macOS 12 to 26, and the name on 11 (read from the renderer of 11.7.11,
 * 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2).
 */

#ifndef RGFX_GL_CALLER_HPP_
#define RGFX_GL_CALLER_HPP_

#include <cstdint>

/// The class name of a device the renderer gives AMD's settings.
constexpr const char *kRgfxGLClassName = "BronzeMtlDevice";

/// The `maxBufferLength` the renderer reads, where every other caller reads `length`, on a device
/// whose `recommendedMaxWorkingSetSize` is `workingSet`: three quarters of that, rounded down to
/// 16 KiB, as the Macs measured answer it (the host's lane_max_buffer_length), but at most four
/// times `length` and never less than it.
///
/// An odd behaviour: the renderer carries the GPU's OpenCL too, and OpenCL answers a quarter of
/// maxBufferLength as CL_DEVICE_MAX_MEM_ALLOC_SIZE (measured: 512 MiB of 2 GiB in a guest,
/// 10436771840 bytes of 41747087360 on an M3 Max, macOS 27.0.1). `length` is at most the 2 GiB
/// the host makes a buffer of, so OpenCL told an app 512 MiB on a card of 8 GiB, where the rule
/// of a Mac with such a card gives 1.5 GiB. That is the renderer's one use of maxBufferLength,
/// and OpenGL has none (read from macOS 27.0.1's x86-64 renderer). The quarter of this answer is
/// at most `length`, so the host makes every allocation OpenCL allows.
constexpr uint64_t rgfxGLBufferLength(uint64_t length, uint64_t workingSet)
{
	const uint64_t mac = workingSet / 4 * 3 / 16384 * 16384;
	const uint64_t most = length > UINT64_MAX / 4 ? UINT64_MAX : length * 4;
	const uint64_t answer = mac < most ? mac : most;
	return answer > length ? answer : length;
}

/// Whether the image at `path` is the system's OpenGL renderer over Metal, in its bundle among the
/// system's extensions. A copy of it anywhere else is not.
bool rgfxIsGLRendererImage(const char *path);

/// Whether the function named `symbol` of the image at `path` is one of the renderer's class that
/// makes its stream buffers, GLRDataBufferManager. The renderer copies a command buffer's vertices,
/// indices and uniforms into one, uses as many in turn as it has command buffers in flight, and
/// reads none of them: 3,358 sampled accesses of a game's were all stores (measured: macOS 26.7.2 on
/// a Radeon 780M host). No app reads one: what glMapBuffer hands out is the memory of the app's own
/// buffer object, over which the renderer makes a no-copy buffer (measured: macOS 27).
///
/// The name tells them from the renderer's other Shared buffers of the same sizes and options, its
/// staging for textures, which it reads where glReadPixels converts what it copied (the same). An
/// image with no such name has no stream buffers known.
bool rgfxIsGLStreamFunction(const char *path, const char *symbol);

/// The least length of a stream buffer kept out of the CPU's caches: under the settings the
/// device's class gets, the renderer's first has it, and one that a command buffer's data does not
/// fit is followed by one of twice the length.
constexpr uint64_t kRgfxGLStreamBytes = 16ull << 20;

/// Whether the image that holds `returnAddress` is the system's OpenGL renderer.
bool rgfxCalledByGLRenderer(const void *returnAddress);

/// Whether the code at `returnAddress` makes one of the renderer's stream buffers.
bool rgfxCalledByGLStreams(const void *returnAddress);

#endif // RGFX_GL_CALLER_HPP_
