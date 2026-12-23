/*
 * RgfxBundlePaths.hpp — the paths the accelerator looks up for its Metal bundle
 * (RgfxAccelerator.cpp, "the bundle"): the executable Metal loads, and the marker
 * the bundle's package carries for the wire's version it speaks
 * (guest/bundle/Makefile, `package`), both under /Library/GPUBundles/NAME.bundle,
 * NAME the accelerator's MetalPluginName; and when what it finds there counts,
 * given how RgfxGate's install pass ended.
 *
 * The bundle maps the region and speaks the messages, so it must be of the
 * kext's wire version (design.md, "The wire's version"). The kext registers the
 * accelerator only where the marker of its own version is there: a bundle of
 * another version leaves it unregistered, and WindowServer composites in
 * software, as without a bundle.
 *
 * Header-only and free of kernel types, so tests/bundle_paths_test.cpp checks it
 * on the Mac.
 */

#ifndef RGFX_BUNDLE_PATHS_HPP_
#define RGFX_BUNDLE_PATHS_HPP_

#ifdef KERNEL
#include <libkern/libkern.h>
#else
#include <stdio.h>
#endif

#include "reims_graphics_wire.h"

struct RgfxBundlePaths {
	// /Library/GPUBundles/NAME.bundle/Contents/MacOS/NAME
	char executable[256];
	// /Library/GPUBundles/NAME.bundle/Contents/Resources/wire-version-VERSION
	char marker[256];
};

// Both paths for `name` and the wire's `version`; false where either does not fit.
inline bool rgfxBundlePaths(const char *name, unsigned version, RgfxBundlePaths *paths)
{
	int executable = snprintf(paths->executable, sizeof(paths->executable),
	                          "/Library/GPUBundles/%s.bundle/Contents/MacOS/%s", name, name);
	int marker = snprintf(paths->marker, sizeof(paths->marker),
	                      "/Library/GPUBundles/%s.bundle/Contents/Resources/wire-version-%u", name,
	                      version);
	return executable >= 0 && static_cast<size_t>(executable) < sizeof(paths->executable) &&
	       marker >= 0 && static_cast<size_t>(marker) < sizeof(paths->marker);
}

// The IOResources property RgfxGate publishes for its install pass (guest/rgfxgate, RgfxGate.hpp's
// kInstallDoneKey, kept in step by hand): false from the pass's start, true once it has ended. A
// guest without RgfxGate has none.
#define kRgfxGateInstallDoneKey "RgfxGateInstallDone"

// RgfxGate's install pass, as its property gives it.
enum RgfxGatePass : unsigned {
	// No property: RgfxGate has not started, Graft or a hook of it was refused, or it is older than
	// the property.
	kRgfxGateAbsent,
	// The pass is under way.
	kRgfxGateInstalling,
	// The pass has ended.
	kRgfxGateDone,
};

// The IOResources property each install pass of RgfxGate's publishes before it publishes the pass
// ended (guest/rgfxgate, RgfxGate.hpp's kInstallResultKey, kept in step by hand): a number, the
// pass's RGFX_GATE_* in bits 0 to 7 and the errno of its first failed write, mkdir or rename in
// bits 8 to 15. An RgfxGate built before it publishes none.
#define kRgfxGateInstallResultKey "RgfxGateInstallResult"

// The highest wire version whose marker the accelerator looks for in a bundle of another version,
// to tell the host which it is (GUEST_BUNDLE's bits 8 to 15).
constexpr unsigned kRgfxOtherMarkerMax = 15;

// GUEST_BUNDLE's value (design.md, "The guest's bundle, told to the host"): what the accelerator
// found, `found` (an RGFX_GUEST_BUNDLE_*), the wire version another version's bundle's marker
// names, `version` (0 for none, or one past a byte), and RgfxGate's pass as its properties give
// it: `pass`, and the number it published, `result`, where it published one (`told`). A pass that
// has ended without a result is an RgfxGate older than the result (RGFX_GATE_UNTOLD); the errno
// goes with a failed pass only.
inline uint32_t rgfxGuestBundleValue(uint32_t found, unsigned version, RgfxGatePass pass, bool told,
                                     uint32_t result)
{
	const uint32_t gate = pass == kRgfxGateAbsent        ? RGFX_GATE_NONE
	                      : pass == kRgfxGateInstalling ? RGFX_GATE_RUNNING
	                      : told                        ? (result & 0xff)
	                                                    : RGFX_GATE_UNTOLD;
	const uint32_t error = pass == kRgfxGateDone && told && gate == RGFX_GATE_FAILED
	                           ? (result >> 8) & 0xff
	                           : 0;
	const uint32_t named = version <= 0xff ? version : 0;
	return (found & 0xff) | named << RGFX_GUEST_BUNDLE_VERSION_SHIFT |
	       gate << RGFX_GUEST_BUNDLE_GATE_SHIFT | error << RGFX_GUEST_BUNDLE_ERRNO_SHIFT;
}

// Whether RgfxGate's pass ended with its own bundle in place: `pass`, and the number it published,
// `result`, where it published one (`told`). RgfxGate's hooks admit the executable of its own
// bundle alone, by its code directory's hash. An older build's of the same wire version has the
// kext's marker too, and stays where a pass fails (a full disk); macOS refuses to load it, and each
// WindowServer aborts under a registered accelerator without a bundle. With no pass at all, Graft
// or a hook of RgfxGate's was refused, and nothing is admitted.
inline bool rgfxGateAdmits(RgfxGatePass pass, bool told, uint32_t result)
{
	const uint32_t gate = result & 0xff;
	return pass == kRgfxGateDone && told &&
	       (gate == RGFX_GATE_PRESENT || gate == RGFX_GATE_INSTALLED || gate == RGFX_GATE_TAGGED);
}

// Whether the accelerator registers for what a check finds: a bundle with this kext's marker on
// disk (`ours`), which RgfxGate's pass left as its own (`admitted`, rgfxGateAdmits), and the
// framebuffer started (`framebuffer`). Every message of a process's context reaches the device
// through the framebuffer's rings, so an accelerator registered before the framebuffer has started
// would hand Metal a GPU that cannot answer: its contexts' messages and their closes would all be
// refused.
inline bool rgfxBundleRegisters(bool admitted, bool ours, bool framebuffer)
{
	return admitted && ours && framebuffer;
}

// The IOResources property arm64's RgfxGate publishes while it watches the Data volumes a boot that
// started in its BaseSystem moves to (guest/rgfxgate, RgfxGate.hpp's kPassRootKey and rgfx_pass.h,
// kept in step by hand): the id of the root file system its last pass ended under, then false
// once the watch has ended. A boot that starts in its full system, and x86-64, have none.
#define kRgfxGatePassRootKey "RgfxGatePassRoot"

// Whether a process's read of the accelerator's MetalPluginName waits: RgfxGate's watch runs
// (`watching`, its property a root's id, `passRoot`) and the root the reader is on (`root`, where
// there is one, `haveRoot`) is not the one its last pass ended under. A boot that leaves arm64's
// BaseSystem for its full system keeps the kernel, and the accelerator the BaseSystem's pass
// registered, so the full system's WindowServer finds a registered accelerator before its own
// Data volume has had a pass; that volume may hold another build's bundle, which RgfxGate's
// hooks do not admit. Metal reads the name before it loads the bundle, so holding the read
// until the pass for the reader's root has ended keeps every load after that pass.
inline bool rgfxMetalNameWaits(bool watching, unsigned long long passRoot, bool haveRoot,
                               unsigned long long root)
{
	return watching && haveRoot && passRoot != root;
}

#endif // RGFX_BUNDLE_PATHS_HPP_
