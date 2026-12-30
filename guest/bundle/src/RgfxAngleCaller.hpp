/*
 * RgfxAngleCaller: whether ANGLE, the library WebKit and Chromium run WebGL on, makes a buffer, by
 * the image of the caller's return address. The device's buffer creators ask it
 * (RgfxMetalDevice+Resources.mm).
 *
 * Why they ask: ANGLE keeps what a page fills once (GL's static usages, as most meshes are), and
 * what it converts of a page's attributes and indices, in Shared buffers, but for AMD's vendor
 * alone. On a GPU with memory of its own each draw of a mesh then reads all of it from the CPU's
 * memory, over the bus. A Mac's driver may keep such a buffer where it likes; ours draws it from a
 * copy in the GPU's memory once enough command buffers drew it unwritten
 * (RgfxChooseDrawCopies, RgfxBuffer.h), which it may do only where it hears of every write. Of
 * ANGLE's buffers it does; an app of its own may keep a buffer's `contents` and write there with no
 * call at all.
 *
 * What was read to say so, all of ANGLE's Metal backend's writes into a buffer: WebKit's ANGLE and
 * ANGLE's own repository of December 2026, and the buffer files of WebKit's safari-611 and
 * safari-612 branches (macOS 11 and 12). Every map asks for `contents` first, and every write ends
 * in Buffer::flush, which asks for the buffer's `storageMode`, to say didModifyRange: only of a
 * Managed one. The releases between, macOS 13 to 15's, are taken to do as those on both sides of
 * them. What would not be heard is an ANGLE that keeps the pointer `contents` answered and writes
 * through it later with neither question.
 *
 * Where ANGLE lies: in a library of its own in WebKit, as in Chromium until Chrome 152, since which
 * Chromium links it into the framework that holds the rest of the browser (its 31c546c72d62, July
 * 2026). The product names that framework, so it is known by its process: ANGLE runs in Chromium's
 * GPU process, which every product starts with --type=gpu-process. The helper app of that process
 * says less, as Chrome 159 runs it from another than "Helper (GPU)". And that an image holds ANGLE
 * does not say whose a buffer is: an app may link ANGLE beside a Metal renderer of its own, as
 * Godot's does, whose writes were not read.
 *
 * Beside ANGLE, the framework makes buffers there for Dawn and Skia, and neither draws from a
 * Shared one on a GPU with memory of its own: Dawn's Shared buffers are the mappable ones, which
 * only copies may use unless the GPU shares the CPU's memory, and Skia's are Managed or Private on
 * a GPU of no Apple family. What it holds for machine learning makes Shared ones too, and draws
 * nothing. All this was read from the sources of Chrome 159.0.8154.113, whose ANGLE writes as said.
 *
 * In a product on an older Chromium the framework is taken too, though its ANGLE is a library of
 * its own, for its Dawn's and Skia's buffers alone. Those of nine releases from Chromium 90 to 146
 * were read, and keep to the same: Dawn's mappable buffers and its staging ones are only copied
 * from and to, and what Skia's Ganesh draws from is Managed or Private.
 */

#ifndef RGFX_ANGLE_CALLER_HPP_
#define RGFX_ANGLE_CALLER_HPP_

/// Whether the image at `path` is ANGLE's: WebKit's libANGLE-shared.dylib, or the libGLESv2.dylib
/// of an app built on Chromium, wherever it lies; and in Chromium's GPU process (`gpuProcess`) an
/// app's framework, the file NAME of a NAME.framework that is none of the system's.
bool rgfxIsAngleImage(const char *path, bool gpuProcess);

/// Whether `argv`, a process's arguments up to a null, are those of Chromium's GPU process.
bool rgfxIsChromiumGpuProcess(const char *const *argv);

/// Whether the image that holds `returnAddress` is ANGLE's.
bool rgfxCalledByAngle(const void *returnAddress);

#endif // RGFX_ANGLE_CALLER_HPP_
