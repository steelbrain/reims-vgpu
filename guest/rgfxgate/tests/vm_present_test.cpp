// The names the update gate knows (src/rgfx_vm_present.h): which sysctl it answers, and to whom.
#include "rgfx_vm_present.h"
#include <cstdio>

static int gFailed;
static void check(bool ok, const char *what) {
	if (!ok) {
		printf("FAIL: %s\n", what);
		gFailed++;
	}
}

int main() {
	check(rgfx_is_vm_present("hv_vmm_present"), "the sysctl");
	for (const char *other : {"", "h", "hv", "hv_support", "hv_vmm_presen", "hv_vmm_present2",
	                          "hibernatecount", "osrevision"})
		check(!rgfx_is_vm_present(other), other);
	check(!rgfx_is_vm_present(nullptr), "an oid with no name");

	// As the kernel cuts an executable's name.
	for (const char *full : {"softwareupdated", "osinstallersetupd",
	                         "com.apple.MobileSoftwareUpdate.UpdateBrainService",
	                         "com.apple.MobileSoftwareUpdate.CleanupPreparePathService"}) {
		char name[kRgfxProcName];
		snprintf(name, sizeof(name), "%s", full);
		check(rgfx_sees_vm(name), full);
	}
	// What must go on seeing none: Safari's video service, the App Store, iCloud, a person's shell.
	for (const char *other : {"", "softwareupdate", "softwareupdated2", "com.apple.WebKit",
	                          "com.apple.Mobil", "appstored", "akd", "cloudd", "sysctl", "sandboxd"})
		check(!rgfx_sees_vm(other), other);
	check(!rgfx_sees_vm(nullptr), "no name");
	if (gFailed == 0)
		printf("vm_present_test: ok\n");
	return gFailed != 0;
}
