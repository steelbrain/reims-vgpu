// Native tests of RgfxGate's matching logic (src/rgfx_match.h): the cdhash
// membership test that gates library validation and file-map-executable, and
// the path-prefix test that gates the boot-time install write. Build and run
// with `make test`.
#include "rgfx_match.h"
#include <cassert>
#include <cstdio>

int main() {
	// --- cdhash membership --------------------------------------------------
	const uint8_t ours[20] = {0x9f,0x64,0x2c,0x63,0x51,0xfc,0xc5,0x85,0x55,0x4e,
	                          0x7f,0x50,0x56,0xa4,0xc5,0xfc,0x90,0x28,0x2f,0xcf};
	const uint8_t other[20] = {0x00,0x64,0x2c,0x63,0x51,0xfc,0xc5,0x85,0x55,0x4e,
	                           0x7f,0x50,0x56,0xa4,0xc5,0xfc,0x90,0x28,0x2f,0xcf};
	const uint8_t allowed[][20] = {
		{0x9f,0x64,0x2c,0x63,0x51,0xfc,0xc5,0x85,0x55,0x4e,
		 0x7f,0x50,0x56,0xa4,0xc5,0xfc,0x90,0x28,0x2f,0xcf},
	};
	// Our cdhash matches; a kernel cdhash is at least 20 bytes.
	assert(rgfx_cdhash_allowed(ours, 20, allowed, 1));
	// A longer candidate still matches on its first 20 bytes.
	uint8_t longer[32]; for (int i = 0; i < 20; i++) longer[i] = ours[i];
	assert(rgfx_cdhash_allowed(longer, 32, allowed, 1));
	// A different hash is rejected (the planted-bundle narrowness check).
	assert(!rgfx_cdhash_allowed(other, 20, allowed, 1));
	// A short or missing candidate is rejected.
	assert(!rgfx_cdhash_allowed(ours, 19, allowed, 1));
	assert(!rgfx_cdhash_allowed(nullptr, 20, allowed, 1));
	// An empty allow-list matches nothing.
	assert(!rgfx_cdhash_allowed(ours, 20, allowed, 0));

	// --- path prefix --------------------------------------------------------
	const char *root = "/Library/GPUBundles";
	assert(rgfx_path_under("/Library/GPUBundles", root));
	assert(rgfx_path_under("/Library/GPUBundles/reims-graphics.bundle", root));
	assert(rgfx_path_under("/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics", root));
	// A sibling that merely shares the prefix string is not under it.
	assert(!rgfx_path_under("/Library/GPUBundlesX", root));
	assert(!rgfx_path_under("/Library/GPUBundlesEvil/x", root));
	// Unrelated and empty paths are rejected.
	assert(!rgfx_path_under("/System/Library/Extensions/x.bundle", root));
	assert(!rgfx_path_under("/Library", root));
	assert(!rgfx_path_under(nullptr, root));
	assert(!rgfx_path_under("/Library/GPUBundles", ""));
	// arm64's BaseSystem names the bundle by its temporary Data volume's path
	// (RgfxGateHooks.cpp, kGpuBundlesDataDir): under that form, not under the
	// firmlinked one, and a sibling of it is not under it.
	const char *dataRoot = "/System/Volumes/Data/Library/GPUBundles";
	const char *dataExec = "/System/Volumes/Data/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics";
	assert(rgfx_path_under(dataExec, dataRoot));
	assert(!rgfx_path_under(dataExec, root));
	assert(!rgfx_path_under("/System/Volumes/Data/Library/GPUBundlesX/x", dataRoot));
	assert(!rgfx_path_under("/System/Volumes/Data/Library/Extensions/x.bundle", dataRoot));

	// --- staging sibling path -----------------------------------------------
	const char *bundle = "/Library/GPUBundles/reims-graphics.bundle";
	char buf[64];
	// The sibling is the bundle path with the suffix appended, under the same
	// container, so the install's writes to it are admitted and the rename
	// stays on one volume.
	assert(rgfx_sibling_path(bundle, ".new", buf, sizeof(buf)));
	assert(strcmp(buf, "/Library/GPUBundles/reims-graphics.bundle.new") == 0);
	assert(rgfx_path_under(buf, root));
	// An exact fit (path + suffix + terminator == cap) is written.
	char tight[46]; // strlen(bundle)=41, +".new"=45, +'\0'=46
	assert(rgfx_sibling_path(bundle, ".new", tight, sizeof(tight)));
	assert(strcmp(tight, "/Library/GPUBundles/reims-graphics.bundle.new") == 0);
	// One byte short leaves the buffer untouched and reports failure.
	char small[45];
	small[0] = 'Z';
	assert(!rgfx_sibling_path(bundle, ".new", small, sizeof(small)));
	assert(small[0] == 'Z');
	// Null arguments and a zero cap are refused.
	assert(!rgfx_sibling_path(nullptr, ".new", buf, sizeof(buf)));
	assert(!rgfx_sibling_path(bundle, nullptr, buf, sizeof(buf)));
	assert(!rgfx_sibling_path(bundle, ".new", nullptr, sizeof(buf)));
	assert(!rgfx_sibling_path(bundle, ".new", buf, 0));

	// --- the signature hook's answer (rgfx_vsig_answer) -------------------
	// Our bundle with a fatal refusal (arm64's BaseSystem, platform binaries
	// only): admitted, and the description dropped without touching its buffer.
	char fatalBuf[1024] = "When validating ...: The system only allows platform binaries";
	char *desc = fatalBuf;
	size_t descLen = sizeof(fatalBuf);
	bool dropped = false;
	assert(rgfx_vsig_answer(1, true, &desc, &descLen, &dropped) == 0);
	assert(dropped && desc == nullptr && descLen == 0);
	assert(strncmp(fatalBuf, "When validating", 15) == 0);
	// Our bundle with a refusal that is not fatal (a full system): admitted,
	// nothing to drop.
	desc = nullptr;
	descLen = 0;
	assert(rgfx_vsig_answer(1, true, &desc, &descLen, &dropped) == 0);
	assert(!dropped && desc == nullptr && descLen == 0);
	// Anything else keeps its refusal and its fatal description, for the
	// dispatcher to report and free.
	desc = fatalBuf;
	descLen = sizeof(fatalBuf);
	assert(rgfx_vsig_answer(1, false, &desc, &descLen, &dropped) == 1);
	assert(!dropped && desc == fatalBuf && descLen == sizeof(fatalBuf));
	// No out-parameters given: admitted all the same.
	assert(rgfx_vsig_answer(1, true, nullptr, nullptr, &dropped) == 0);
	assert(!dropped);

	// --- the platform mark (rgfx_vsig_flags), for a dyld that asks for it --
	// dyld asks up to macOS 14.3.1 (Darwin 23.3), and from 14.4 no more.
	assert(rgfx_dyld_asks_platform(23, 0) && rgfx_dyld_asks_platform(23, 3));
	assert(!rgfx_dyld_asks_platform(23, 4) && !rgfx_dyld_asks_platform(23, 6));
	assert(!rgfx_dyld_asks_platform(24, 0) && !rgfx_dyld_asks_platform(26, 1));
	// As the hook decides it: our executable's hash in the bundle's folder is
	// marked, its other flags kept. A binary beside it with another hash, our
	// hash outside the folder and one refused stay unmarked, and so does ours
	// where dyld does not ask.
	const uint8_t ourHash[1][kRgfxCDHashLen] = {{0xa5, 1, 2, 3}};
	uint8_t otherHash[kRgfxCDHashLen];
	memcpy(otherHash, ourHash[0], sizeof(otherHash));
	otherHash[kRgfxCDHashLen - 1] ^= 1;
	const char *place = "/Library/GPUBundles";
	const char *exec = "/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics";
	const char *beside = "/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/other";
	auto flags = [&](const uint8_t *hash, const char *path, int answer, bool asks) {
		const bool ours =
		    rgfx_cdhash_allowed(hash, kRgfxCDHashLen, ourHash, 1) && rgfx_path_under(path, place);
		return rgfx_vsig_flags(0x2u, answer, ours, asks);
	};
	assert(flags(ourHash[0], exec, 0, true) == (0x2u | RGFX_CS_PLATFORM_BINARY));
	assert(flags(otherHash, beside, 0, true) == 0x2u);
	assert(flags(otherHash, exec, 0, true) == 0x2u);
	assert(flags(ourHash[0], "/tmp/reims-graphics", 0, true) == 0x2u);
	assert(flags(ourHash[0], exec, 1, true) == 0x2u);
	assert(flags(ourHash[0], exec, 0, false) == 0x2u);

	// --- rootless trusted-class classifier (the Sandbox policy_syscall hook) --
	const char *OP = RGFX_ROOTLESS_OP;        // "file-write-data"
	const char *CLS = RGFX_ROOTLESS_CLASS;    // "KernelExtensionManagement"
	const char *P = "/Library/GPUBundles/reims-graphics.bundle";
	// The exact query for our bundle is answered.
	assert(rgfx_rootless_trust_ours(2, 1, OP, CLS, P));
	// A deeper path under the bundle is answered too (IOGPU also checks files in it).
	assert(rgfx_rootless_trust_ours(2, 1, OP, CLS,
	                                "/Library/GPUBundles/reims-graphics.bundle/Contents/MacOS/reims-graphics"));
	// Each field wrong in turn is chained (returns false).
	assert(!rgfx_rootless_trust_ours(3, 1, OP, CLS, P));              // wrong call
	assert(!rgfx_rootless_trust_ours(2, 0xf0, OP, CLS, P));           // fd selector, not a path
	assert(!rgfx_rootless_trust_ours(2, 0, OP, CLS, P));              // selector 0
	assert(!rgfx_rootless_trust_ours(2, 1, "file-read-data", CLS, P)); // wrong operation
	assert(!rgfx_rootless_trust_ours(2, 1, "file-write-dat", CLS, P)); // operation a prefix
	assert(!rgfx_rootless_trust_ours(2, 1, OP, "KernelExtensionManagemen", P)); // class a prefix
	assert(!rgfx_rootless_trust_ours(2, 1, OP, "SystemPolicy", P));   // wrong class
	assert(!rgfx_rootless_trust_ours(2, 1, OP, CLS, "/Library/GPUBundles/other.bundle")); // other bundle
	assert(!rgfx_rootless_trust_ours(2, 1, OP, CLS, "/Library/GPUBundles")); // the container, not the bundle
	assert(!rgfx_rootless_trust_ours(2, 1, OP, CLS,
	                                "/Library/GPUBundles/reims-graphics.bundleX")); // shared-prefix sibling
	// Any null string is chained.
	assert(!rgfx_rootless_trust_ours(2, 1, nullptr, CLS, P));
	assert(!rgfx_rootless_trust_ours(2, 1, OP, nullptr, P));
	assert(!rgfx_rootless_trust_ours(2, 1, OP, CLS, nullptr));
	// rgfx_streq is exact (neither a prefix nor an extension matches).
	assert(rgfx_streq("abc", "abc"));
	assert(!rgfx_streq("abc", "ab"));
	assert(!rgfx_streq("ab", "abc"));

	printf("rgfxgate match_test: all assertions passed\n");
	return 0;
}
