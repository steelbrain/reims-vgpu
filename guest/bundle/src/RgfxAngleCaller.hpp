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
 */

#ifndef RGFX_ANGLE_CALLER_HPP_
#define RGFX_ANGLE_CALLER_HPP_

/// Whether the image at `path` is ANGLE's: WebKit's libANGLE-shared.dylib, or the libGLESv2.dylib
/// of Chrome, Edge and every Electron app, wherever it lies.
bool rgfxIsAngleImage(const char *path);

/// Whether the image that holds `returnAddress` is ANGLE's.
bool rgfxCalledByAngle(const void *returnAddress);

#endif // RGFX_ANGLE_CALLER_HPP_
