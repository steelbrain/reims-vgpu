// Who is told that macOS runs in a VM (kern.hv_vmm_present), where the VM's OpenCore image hides it
// from every process. The Mac an x86-64 VM presents has a T2 chip, and the VM has none: Apple's
// update servers offer such a Mac no macOS update, and offer a VM each one (measured on macOS
// 15.8.2 and 26.7.2: docs/lessons.md). So softwareupdated, which asks them, sees the VM, and so does
// the service that prepares an update, which refuses it otherwise (measured on 26.7.2).
//
// macOS's Bluetooth service, bluetoothd, sees it too where the VM isn't lent the host's Bluetooth.
// It then leaves the chip alone and runs on. As the Mac it is told it is on, it looks for the chip
// that Mac has, ends itself after half a minute without it, and launchd starts it again, for as long
// as the guest runs (measured on 26.7.2). Where the VM is lent the host's Bluetooth, its image names
// the adapter in the boot arguments, and the service is to find that, so it is told what everything
// else is. An adapter given to the VM as a USB device is no reason to tell it so: macOS 15.7.9 and
// 26.7.2 don't use one, and start the service over and over beside it. macOS 11.7.10 does use one,
// but its service never asks (measured). No kernel or Graft dependency: tests/vm_present_test.cpp
// runs the code the kext runs.
#pragma once
#include <stddef.h>
#ifdef KERNEL
#include <libkern/libkern.h> // strlen, strncmp in the kext
#else
#include <string.h>
#endif

// The sysctl's last name, as its oid has it; its parent is kern, and no other node has one so
// named.
#define RGFX_VM_PRESENT "hv_vmm_present"

// The bytes of the longer name the kernel keeps of a process (proc_best_name): 32 characters of its
// executable's name and the terminator. Its shorter name, which an x86-64 kernel's proc_selfname
// gives, is cut at 16, where every service named com.apple.Mobile... reads the same. An arm64 kernel's
// gives the longer one (**read**, macOS 14.6.1 to 27.3.1).
enum { kRgfxProcName = 33 };

// The property of an arm64 guest's device tree, in /defaults, that kern.hv_vmm_present reads.
#define RGFX_VMM_PRESENT_PROPERTY "vmm-present"

static inline bool rgfx_same_name(const char *a, const char *b) {
	const size_t n = strlen(b);
	return strncmp(a, b, n) == 0 && a[n] == '\0';
}

// Whether the oid named `oid` is kern.hv_vmm_present.
static inline bool rgfx_is_vm_present(const char *oid) {
	return oid != NULL && rgfx_same_name(oid, RGFX_VM_PRESENT);
}

// Whether `name`, a process's as the kernel cuts it, is that of the executable `full`.
static inline bool rgfx_is_process(const char *name, const char *full) {
	return strncmp(name, full, kRgfxProcName - 1) == 0;
}

// Whether the process named `name`, as the kernel cuts it, sees the VM: softwareupdated, which asks
// for an update, and UpdateBrainService, which checks that the update is for this Mac and prepares
// it. A name and not a signature: a process that takes one learns only what it can tell from its
// processor.
static inline bool rgfx_sees_vm(const char *name) {
	return name != NULL &&
	       (rgfx_is_process(name, "softwareupdated") ||
	        rgfx_is_process(name, "com.apple.MobileSoftwareUpdate.UpdateBrainService"));
}

// Whether the process named `name`, as the kernel cuts it, is macOS's Bluetooth service.
static inline bool rgfx_is_bluetoothd(const char *name) {
	return name != NULL && rgfx_is_process(name, "bluetoothd");
}

// Whether the process named `name`, as an arm64 kernel keeps it, is one of the services of an Apple
// Account, which an arm64 guest shows no VM. In one they try to make themselves known to Apple as a
// VM's, which no VM of ours can: akd, which signs in, asks adid for what identifies the computer, and
// that ended with the error -43004 before a password was asked for. With the two seeing none it
// succeeds (both measured on macOS 27.3, under HVF and under Rootstock). The other seven, those of push
// notifications, FaceTime, Messages and FairPlay, are not measured to need it: a user signed in with
// these nine on macOS 27.3.1, and an x86-64 guest shows none of them a VM. mobileactivationd, trustd, transparencyd and the App Store's services ask too:
// they see the VM, and nothing else was tried. The updaters, bluetoothd, watchdogd and what draws need
// to see it.
static inline bool rgfx_serves_account(const char *name) {
	static const char *const kServices[] = {
	    "adid",          "akd",           "apsd",
	    "avconferenced", "callservicesd", "fairplayd",
	    "fairplaydeviceidentityd",        "identityservicesd",
	    "imagent",
	};
	if (name == NULL)
		return false;
	for (const char *const service : kServices)
		if (rgfx_same_name(name, service))
			return true;
	return false;
}

// The bytes of an arm64 guest's vmm-present for the process named `name`: never null, as the kernel
// copies from them unasked, and `kRgfxVmFlagBytes` long.
static inline const void *rgfx_vm_flag_for(const char *name) {
	static const unsigned int kVm = 1, kNoVm = 0;
	return rgfx_serves_account(name) ? &kNoVm : &kVm;
}
enum { kRgfxVmFlagBytes = 4 };

// Whether `bytes`, `length` of them, are the plain flag an arm64 guest's vmm-present is known to be.
static inline bool rgfx_is_plain_vm_flag(const void *bytes, size_t length) {
	const unsigned char *const b = (const unsigned char *)bytes;
	return b != NULL && length == kRgfxVmFlagBytes && b[0] == 1 && b[1] == 0 && b[2] == 0 && b[3] == 0;
}

// Whether a read of the integer oid `oid` is answered 1. `known` is kern.hv_vmm_present's oid once a
// read of it has come here, which one does early in each boot, as many programs ask: from then on
// every other oid is passed on after one comparison of pointers, and until then after one of names.
// Only for kern.hv_vmm_present is `process_name` (void(char *name, size_t size)) called; where there
// is no process it leaves the name empty, and an empty name doesn't see the VM. `lent` says whether
// the VM is lent the host's Bluetooth.
template <typename Oid, typename ProcessName>
static inline bool rgfx_answers_vm(Oid *oid, Oid **known, ProcessName &&process_name, bool lent) {
	Oid *const vm = __atomic_load_n(known, __ATOMIC_ACQUIRE);
	if (__builtin_expect(oid != vm, 1)) {
		if (vm != NULL || oid == NULL || !rgfx_is_vm_present(oid->oid_name))
			return false;
		__atomic_store_n(known, oid, __ATOMIC_RELEASE);
	} else if (oid == NULL) {
		return false;
	}
	char name[kRgfxProcName] = {};
	process_name(name, sizeof(name));
	return rgfx_sees_vm(name) || (rgfx_is_bluetoothd(name) && !lent);
}
