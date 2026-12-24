/*
 * RgfxGLCaller: whether the system's OpenGL renderer calls the device, by the image of the
 * caller's return address. The device's `className` asks it (RgfxMetalDevice.mm), and a render
 * encoder's restart of strips where it is not enabled (RgfxCommandObjects.mm).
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

/// Whether the image at `path` is the system's OpenGL renderer over Metal, in its bundle among the
/// system's extensions. A copy of it anywhere else is not.
bool rgfxIsGLRendererImage(const char *path);

/// Whether the image that holds `returnAddress` is the system's OpenGL renderer.
bool rgfxCalledByGLRenderer(const void *returnAddress);

/// The index of the restart op of a setPrimitiveRestartEnabled:index: that is not enabled, from the
/// code at `caller`, its return address, on a device whose host draws OpenGL's modes or not
/// (`drawsGLModes`): kRgfxRestartNever for the renderer there, whose restart is OpenGL's, off, and
/// kRgfxRestartAtAllOnes for any other caller, Metal's strips, and on any other host.
uint64_t rgfxRestartOffIndexFor(bool drawsGLModes, const void *caller);

#endif // RGFX_GL_CALLER_HPP_
