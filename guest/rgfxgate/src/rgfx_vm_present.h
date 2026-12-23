// Which processes are told that macOS runs in a VM (kern.hv_vmm_present), where the VM's OpenCore
// image hides it from all of them. The Mac an x86-64 VM presents has a T2 chip, and the VM has
// none: Apple's update servers offer such a Mac no macOS update, and offer a VM each one
// (measured on macOS 26.7.2: docs/lessons.md). So the parts of macOS that look for an update,
// fetch it and prepare it see the VM, and everything else keeps the hidden answer. No kernel or
// Graft dependency: tests/vm_present_test.cpp runs the code the kext runs.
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

// The bytes proc_selfname writes at most: the kernel keeps 16 characters of an executable's name
// and the terminator.
enum { kRgfxProcName = 17 };

static inline bool rgfx_same_name(const char *a, const char *b) {
	const size_t n = strlen(b);
	return strncmp(a, b, n) == 0 && a[n] == '\0';
}

// Whether the oid named `oid` is kern.hv_vmm_present: its first letters are looked at first, for
// each integer a process reads comes here.
static inline bool rgfx_is_vm_present(const char *oid) {
	return oid != NULL && oid[0] == 'h' && oid[1] == 'v' && rgfx_same_name(oid, RGFX_VM_PRESENT);
}

// Whether the process named `name`, cut at 16 characters, sees the VM: softwareupdated, which asks
// for an update; the services of com.apple.MobileSoftwareUpdate, which prepare it; and
// osinstallersetupd, which prepares a whole installer's. Names and not signatures: a process that
// takes one of them learns only what it can tell from its processor.
static inline bool rgfx_sees_vm(const char *name) {
	return name != NULL && (rgfx_same_name(name, "softwareupdated") ||
	                        rgfx_same_name(name, "com.apple.Mobile") ||
	                        rgfx_same_name(name, "osinstallersetup"));
}
