// The names the update gate knows (src/rgfx_vm_present.h): which sysctl it answers, and to whom.
#include "rgfx_vm_present.h"
#include <cstdio>
#include <cstring>
#include <initializer_list>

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

	// Each as the kernel cuts an executable's name.
	const auto sees = [](const char *full) {
		char name[kRgfxProcName];
		snprintf(name, sizeof(name), "%s", full);
		return rgfx_sees_vm(name);
	};
	for (const char *updater :
	     {"softwareupdated", "com.apple.MobileSoftwareUpdate.UpdateBrainService"})
		check(sees(updater), updater);
	// What must go on seeing none: Apple ID's daemon and others that ask, the services whose names
	// begin as the updater's does, Safari's service and a person's shell.
	for (const char *other :
	     {"", "softwareupdate", "softwareupdated2", "SoftwareUpdateNotificationManager", "akd",
	      "mobileassetd", "networkserviceproxy", "com.apple.Mobile",
	      "com.apple.MobileSoftwareUpdate.", "com.apple.MobileSoftwareUpdate.CleanupPreparePathService",
	      "com.apple.MobileAsset.DownloadService.Builtin",
	      "com.apple.MobileInstallationHelperService", "com.apple.WebKit.WebContent", "appstored",
	      "cloudd", "sysctl", "sandboxd"})
		check(!sees(other), other);
	check(!rgfx_sees_vm(nullptr), "no name");

	check(rgfx_is_bluetoothd("bluetoothd"), "macOS's Bluetooth service");
	for (const char *other : {"", "bluetooth", "bluetoothd2", "bluetoothuserd", "BlueTool"})
		check(!rgfx_is_bluetoothd(other), other);
	check(!rgfx_is_bluetoothd(nullptr) && !sees("bluetoothd"), "it is no updater");

	// An arm64 guest's flag, by who reads it: each name whole, as an arm64 kernel keeps it. An Apple
	// Account's services read 0, or its sign-in ends before the password.
	const auto flag = [](const char *name) {
		unsigned int value = 2;
		memcpy(&value, rgfx_vm_flag_for(name), kRgfxVmFlagBytes);
		return value;
	};
	for (const char *service :
	     {"adid", "akd", "apsd", "avconferenced", "callservicesd", "fairplayd",
	      "fairplaydeviceidentityd", "identityservicesd", "imagent"})
		check(strlen(service) < kRgfxProcName && flag(service) == 0, service);
	// What must go on seeing the VM: what updates, starts, watches and draws, and names near a service's.
	for (const char *other :
	     {"", "ak", "akd2", "amfid", "fairplaydeviceid", "identityservices", "kernel_task", "launchd",
	      "softwareupdated", "com.apple.MobileSoftwareUpdate.U", "mobileassetd", "bluetoothd",
	      "watchdogd", "WindowServer", "mobileactivationd", "trustd", "sysctl"})
		check(flag(other) == 1, other);
	check(flag(nullptr) == 1, "a read with no process");

	// The property is replaced only where it is the plain number 1 the kernel is known to read.
	const unsigned char one[] = {1, 0, 0, 0, 0, 0, 0, 0}, zero[] = {0, 0, 0, 0}, odd[] = {1, 0, 0, 1};
	check(rgfx_is_plain_vm_flag(one, 4), "the flag as it is");
	check(!rgfx_is_plain_vm_flag(one, 8) && !rgfx_is_plain_vm_flag(one, 1) &&
	          !rgfx_is_plain_vm_flag(one, 0) && !rgfx_is_plain_vm_flag(nullptr, 4) &&
	          !rgfx_is_plain_vm_flag(zero, 4) && !rgfx_is_plain_vm_flag(odd, 4),
	      "a flag of another form is left alone");

	// The oid is looked at before any process: no other oid's read asks who reads.
	struct Oid {
		const char *oid_name;
	};
	Oid vm = {"hv_vmm_present"}, count = {"hibernatecount"}, unnamed = {nullptr};
	Oid *known = nullptr;
	const char *reader = "softwareupdated";
	int asked = 0;
	bool lent = false;
	const auto answers = [&](Oid *oid) {
		return rgfx_answers_vm(oid, &known, [&](char *name, size_t size) {
			asked++;
			if (reader)
				snprintf(name, size, "%s", reader);
		}, lent);
	};
	check(!answers(&count) && !answers(&unnamed) && !answers(nullptr), "other oids before the first read");
	check(asked == 0 && known == nullptr, "no process looked at for them");
	check(answers(&vm) && asked == 1 && known == &vm, "the first read");
	check(!answers(&count) && !answers(&unnamed) && !answers(nullptr) && asked == 1, "other oids after it");
	reader = "launchd";
	check(!answers(&vm) && asked == 2, "a process that does not see it");
	reader = nullptr;
	check(!answers(&vm) && asked == 3, "a read with no process");
	reader = "bluetoothd";
	check(answers(&vm), "bluetoothd in a VM without the host's Bluetooth sees the VM");
	check(!answers(&count), "for that oid alone");
	lent = true;
	check(!answers(&vm), "bluetoothd in a VM with it does not");
	reader = "softwareupdated";
	check(answers(&vm), "the updater does either way");
	if (gFailed == 0)
		printf("vm_present_test: ok\n");
	return gFailed != 0;
}
