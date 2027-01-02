/*
 * RgfxGodotCaller: whether Godot's code asks the device something, by the image of the caller's
 * return address. An arm64 guest's device asks it in supportsFamily: (RgfxMetalDevice.mm) and
 * answers that code yes to Apple1 to Apple5.
 *
 * Why: Godot's Metal renderer starts on no GPU short of Apple4, and has no other renderer by default
 * on Apple silicon, so a game made with it stands at its start on a device of no Apple family. Yes to
 * Apple1 to Apple5 and no to the later ones is what the GPU of a virtual Mac under Apple's own
 * Virtualization framework answers, and Godot 4.8's two renderers draw there (measured: macOS 15 and
 * 26 guests).
 *
 * Why Godot alone: Apple1 is also how a program learns that a fragment function may read the colour
 * under it ([[color(n)]]), and a read there does not see what earlier triangles of the same draw wrote
 * (docs/accuracy-ledger.md). Browsers, Skia and emulators turn to that read at a yes to Apple1, and
 * would lose pictures that are right without. Godot's Metal renderer never makes one: it has the
 * translator of its shaders read a texture instead (`use_framebuffer_fetch_subpasses` is false in
 * every release from 4.4, the first with Metal, to 4.8, as read in its sources). Nor does it make a
 * tile pipeline or name a raster order group, which the device has none of at those families.
 *
 * Godot is part of a game's own executable, named as the game is, and its symbols are stripped. What
 * every build keeps is its application's class, GodotApplication, which the app's Info.plist names:
 * the Objective-C runtime finds classes by name. So the image that holds the class is Godot's.
 *
 * A build also holds ANGLE and MoltenVK, which a game draws with where its project asks for OpenGL or
 * Vulkan. They draw with no Apple family answered, and change much of what they do at a yes, so they
 * keep their no: the image is answered yes only where the first Apple family it asks for is a later
 * one than Apple5. Godot's renderer asks for the last it knows, Apple9, and goes down (4.4 to 4.8);
 * both libraries ask for Apple1 to Apple5 first (MoltenVK 1.2.9 to 1.4.1 and ANGLE of January 2027,
 * as read in their sources).
 *
 * It goes when every program of an arm64 guest is answered Apple1 to Apple5, which waits for those
 * reads to see their own draw's colours.
 */

#ifndef RGFX_GODOT_CALLER_HPP_
#define RGFX_GODOT_CALLER_HPP_

#include <cstdint>

/// Whether the image at `path` holds Godot's application class. It takes the Objective-C runtime's
/// lock for the lookup alone and runs no method of the program's, so any thread may ask at any time,
/// before the app has started too: an image's classes are known before its first code runs.
bool rgfxIsGodotImage(const char *path);

/// Whether the code at `returnAddress`, which asks the device for `family`, is Godot's Metal renderer
/// and the family one of Apple1 to Apple5. It notes which Apple family Godot's image asks for first in
/// this process, and keeps for each address whether it is in that image.
bool rgfxGodotAsksFamily(int64_t family, const void *returnAddress);

#endif // RGFX_GODOT_CALLER_HPP_
