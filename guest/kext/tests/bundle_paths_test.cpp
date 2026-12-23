// bundle_paths_test: the paths the accelerator looks up for its bundle (RgfxBundlePaths.hpp).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "RgfxBundlePaths.hpp"

static int checks;
#define CHECK(c)                                                                                   \
	do {                                                                                       \
		checks++;                                                                          \
		if (!(c)) {                                                                        \
			std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

int main()
{
	RgfxBundlePaths paths;
	// The executable Metal loads, and the marker the package writes for the wire's version.
	CHECK(rgfxBundlePaths("reims-graphics", 2, &paths));
	CHECK(!std::strcmp(paths.executable,
	                   "/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics"));
	CHECK(!std::strcmp(paths.marker,
	                   "/Library/GPUBundles/reims-graphics.bundle/Contents/Resources/wire-version-2"));
	// Another version names another marker, and the same executable.
	RgfxBundlePaths other;
	CHECK(rgfxBundlePaths("reims-graphics", 13, &other));
	CHECK(!std::strcmp(other.executable, paths.executable));
	CHECK(!std::strcmp(other.marker,
	                   "/Library/GPUBundles/reims-graphics.bundle/Contents/Resources/wire-version-13"));
	// The executable's path is the longer, 43 bytes and the name twice: a 106-byte name fills its
	// 255 bytes, and a 107-byte one does not fit, so it is refused.
	std::string edge(106, 'e');
	CHECK(rgfxBundlePaths(edge.c_str(), 2, &paths));
	CHECK(std::strlen(paths.executable) == 255);
	std::string over(107, 'o');
	CHECK(!rgfxBundlePaths(over.c_str(), 2, &paths));
	// The widest version still fits the marker.
	std::string fits(80, 'f');
	CHECK(rgfxBundlePaths(fits.c_str(), 4294967295u, &paths));
	CHECK(std::strstr(paths.marker, "wire-version-4294967295") != nullptr);
	// Whose bundle macOS loads: RgfxGate's own, once its pass has ended with it in place.
	CHECK(rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_PRESENT));
	CHECK(rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_INSTALLED));
	CHECK(rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_TAGGED));
	// An update at a full disk: the older build's bundle stays, its marker the kext's, and
	// RgfxGate's hooks do not admit it.
	CHECK(!rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_FAILED | 28u << 8));
	CHECK(!rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_NO_DATA_VOLUME));
	CHECK(!rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_SKIPPED));
	CHECK(!rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_REFUSED));
	CHECK(!rgfxGateAdmits(kRgfxGateDone, true, RGFX_GATE_NONE));
	// No result, a pass under way beside an earlier pass's result, and no RgfxGate.
	CHECK(!rgfxGateAdmits(kRgfxGateDone, false, 0));
	CHECK(!rgfxGateAdmits(kRgfxGateInstalling, true, RGFX_GATE_PRESENT));
	CHECK(!rgfxGateAdmits(kRgfxGateAbsent, false, 0));
	// What registers: an admitted bundle with the kext's marker, the framebuffer started.
	CHECK(rgfxBundleRegisters(true, true, true));
	CHECK(!rgfxBundleRegisters(false, true, true));
	CHECK(!rgfxBundleRegisters(true, false, true));
	CHECK(!rgfxBundleRegisters(true, true, false));
	CHECK(!std::strcmp(kRgfxGateInstallDoneKey, "RgfxGateInstallDone"));
	// A read of MetalPluginName waits only while RgfxGate's watch runs and its last pass ended
	// under another root than the reader's: the full system's root, just after FileVault's unlock
	// left the BaseSystem whose pass registered the accelerator.
	const unsigned long long baseRoot = 0x1000000041ull, fullRoot = 0x1000000013ull;
	CHECK(rgfxMetalNameWaits(true, baseRoot, true, fullRoot));
	CHECK(!rgfxMetalNameWaits(true, fullRoot, true, fullRoot));
	CHECK(!rgfxMetalNameWaits(true, baseRoot, true, baseRoot));
	// No watch (a boot that starts in its full system, the watch over, no RgfxGate): no wait.
	CHECK(!rgfxMetalNameWaits(false, baseRoot, true, fullRoot));
	CHECK(!rgfxMetalNameWaits(false, 0, true, fullRoot));
	// No root to compare: no wait.
	CHECK(!rgfxMetalNameWaits(true, baseRoot, false, 0));
	CHECK(!std::strcmp(kRgfxGatePassRootKey, "RgfxGatePassRoot"));
	// GUEST_BUNDLE's value: what was found, another bundle's version, RgfxGate's pass, and the
	// errno of a failed one.
	CHECK(!std::strcmp(kRgfxGateInstallResultKey, "RgfxGateInstallResult"));
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_OURS, 0, kRgfxGateDone, true, RGFX_GATE_PRESENT) ==
	      (RGFX_GUEST_BUNDLE_OURS | RGFX_GATE_PRESENT << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	// An old bundle that RgfxGate could not replace, the disk full: both versions and ENOSPC.
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_OTHER_VERSION, 2, kRgfxGateDone, true,
	                           RGFX_GATE_FAILED | 28u << 8) ==
	      (RGFX_GUEST_BUNDLE_OTHER_VERSION | 2u << RGFX_GUEST_BUNDLE_VERSION_SHIFT |
	       RGFX_GATE_FAILED << RGFX_GUEST_BUNDLE_GATE_SHIFT | 28u << RGFX_GUEST_BUNDLE_ERRNO_SHIFT));
	// The same with the kext's own marker: an older build's of its wire version.
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_NOT_ADMITTED, 0, kRgfxGateDone, true,
	                           RGFX_GATE_FAILED | 28u << 8) ==
	      (RGFX_GUEST_BUNDLE_NOT_ADMITTED | RGFX_GATE_FAILED << RGFX_GUEST_BUNDLE_GATE_SHIFT |
	       28u << RGFX_GUEST_BUNDLE_ERRNO_SHIFT));
	// The Data volume late: RgfxGate gave up, and an errno only goes with a failed write.
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_OTHER_VERSION, 2, kRgfxGateDone, true,
	                           RGFX_GATE_NO_DATA_VOLUME | 5u << 8) ==
	      (RGFX_GUEST_BUNDLE_OTHER_VERSION | 2u << RGFX_GUEST_BUNDLE_VERSION_SHIFT |
	       RGFX_GATE_NO_DATA_VOLUME << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	// A pass that ended without a result is an older RgfxGate's; none, or one under way, say so.
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_OTHER_VERSION, 0, kRgfxGateDone, false, 0) ==
	      (RGFX_GUEST_BUNDLE_OTHER_VERSION | RGFX_GATE_UNTOLD << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_ABSENT, 0, kRgfxGateAbsent, false, 0) ==
	      (RGFX_GUEST_BUNDLE_ABSENT | RGFX_GATE_NONE << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_GATE_BUSY, 0, kRgfxGateInstalling, true,
	                           RGFX_GATE_FAILED | 28u << 8) ==
	      (RGFX_GUEST_BUNDLE_GATE_BUSY | RGFX_GATE_RUNNING << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	// A version past a byte names none.
	CHECK(rgfxGuestBundleValue(RGFX_GUEST_BUNDLE_OTHER_VERSION, 300, kRgfxGateDone, true,
	                           RGFX_GATE_PRESENT) ==
	      (RGFX_GUEST_BUNDLE_OTHER_VERSION | RGFX_GATE_PRESENT << RGFX_GUEST_BUNDLE_GATE_SHIFT));
	CHECK(kRgfxOtherMarkerMax < 256 && RGFX_VERSION <= kRgfxOtherMarkerMax);
	std::printf("bundle_paths_test: OK (%d checks)\n", checks);
	return 0;
}
