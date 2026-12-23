// The file RgfxGate keeps for BlueTool, macOS's own firmware tool for Bluetooth
// adapters, shared with the native tests. No kernel or Graft dependency.
//
// At its start bluetoothd runs BlueTool to bring up the Mac's internal module's
// firmware, and BlueTool waits minutes for that module. A VM has none: its
// adapter is a USB one, which bluetoothd opens only where BlueTool ended well.
// BlueTool leaves the step out where the file RGFX_BLUETOOL_SKIP_PATH exists; it
// looks at no more than that, so the file holds one line that says who wrote it.
//
// A VM that has the adapter boots with the argument RGFX_BLUETOOL_BOOT_ARG,
// which has bluetoothd open a USB adapter, so the argument is the sign that the
// file is wanted. In a boot without it, a file of ours is taken away, as the disk
// may have gone to a Mac whose module BlueTool is to update.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef KERNEL
#include <libkern/libkern.h> // memcmp, strlen, strncmp in the kext
#else
#include <string.h>
#endif

#define RGFX_BLUETOOL_DIR "/private/etc/bluetool"
#define RGFX_BLUETOOL_SKIP_PATH RGFX_BLUETOOL_DIR "/SkipBluetoothAutomaticFirmwareUpdate"
#define RGFX_BLUETOOL_BOOT_ARG "bt-transport-override"

// The file's one line, by which a later boot knows it for ours.
static const char kRgfxBluetoolSkip[] = "Written by ai.aneesiqbal.RgfxGate: this VM's Bluetooth adapter is a USB one.\n";

// The line's bytes, without the string's terminator.
static const size_t kRgfxBluetoolSkipSize = sizeof(kRgfxBluetoolSkip) - 1;

// Whether the kernel's boot arguments `args`, separated by white space, hold
// `name`, alone or as name=value.
static inline bool rgfx_has_boot_arg(const char *args, const char *name) {
	if (args == NULL || name == NULL || name[0] == '\0')
		return false;
	const size_t len = strlen(name);
	bool start = true;
	for (const char *p = args; *p != '\0'; p++) {
		const bool space = *p == ' ' || *p == '\t';
		if (start && !space && strncmp(p, name, len) == 0) {
			const char end = p[len];
			if (end == '\0' || end == '=' || end == ' ' || end == '\t')
				return true;
		}
		start = space;
	}
	return false;
}

// What a boot does with the file.
enum RgfxBluetoolSkip {
	kRgfxBluetoolSkipLeave,
	kRgfxBluetoolSkipWrite,
	kRgfxBluetoolSkipRemove,
};

// The boot's verdict: `wanted`, its arguments name the USB transport; `exists`,
// something is at the path; `bytes`, the file's `size` bytes, NULL where it is
// empty or was not read. A file that is there does its work whoever wrote it, and
// one that is not ours is never taken away.
static inline RgfxBluetoolSkip rgfx_bluetool_skip_verdict(bool wanted, bool exists,
                                                          const uint8_t *bytes, size_t size) {
	if (wanted)
		return exists ? kRgfxBluetoolSkipLeave : kRgfxBluetoolSkipWrite;
	const bool ours = exists && bytes != NULL && size == kRgfxBluetoolSkipSize &&
	                  memcmp(bytes, kRgfxBluetoolSkip, kRgfxBluetoolSkipSize) == 0;
	return ours ? kRgfxBluetoolSkipRemove : kRgfxBluetoolSkipLeave;
}
