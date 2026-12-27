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
// executable's name and the terminator. Its shorter name, proc_selfname's, is cut at 16, where every
// service named com.apple.Mobile... reads the same.
enum { kRgfxProcName = 33 };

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
