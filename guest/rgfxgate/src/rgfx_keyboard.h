// The keyboard type RgfxGate saves for macOS, shared with the native tests. No
// kernel or Graft dependency.
//
// macOS takes the type of every keyboard not made by Apple for unknown, whatever
// the keyboard says of itself, and at each login opens the Keyboard Setup
// Assistant, until the type is saved in RGFX_KEYBOARD_PREF_PATH. There it stands
// by the keyboard's product, vendor and country code: 1-1575-0 is QEMU's
// usb-kbd, whose country code is 0. The assistant saves the type its user picks,
// and Change Keyboard Type in the settings does; at a login with a saved type
// macOS gives the keyboard that type and asks nothing.
//
// QEMU's usb-kbd says which kind the user's own keyboard is in its device
// version, its "layout" property (hw/usb/dev-hid.c); without one the version is
// 0, nothing is saved, and macOS asks.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef KERNEL
#include <libkern/libkern.h> // snprintf in the kext
#else
#include <stdio.h>
#endif

#define RGFX_KEYBOARD_PREF_PATH "/Library/Preferences/com.apple.keyboardtype.plist"

// The keyboard's USB vendor, product and product name.
static const uint32_t kRgfxKeyboardVendor = 0x0627;
static const uint32_t kRgfxKeyboardProduct = 1;
static const char kRgfxKeyboardName[] = "QEMU USB Keyboard";

// macOS's type for the keyboard whose device version is `version`: its generic
// ANSI, ISO or JIS keyboard, or 0 where the version names none.
static inline unsigned rgfx_keyboard_type(uint32_t version) {
	switch (version) {
	case 1:
		return 40; // ANSI
	case 3:
		return 41; // ISO
	case 5:
		return 42; // JIS
	default:
		return 0;
	}
}

// The preferences file with `type` saved for the keyboard, an XML plist, into
// `out`: its length without the terminator, or 0 where it does not fit.
static inline size_t rgfx_keyboard_pref(unsigned type, char *out, size_t cap) {
	const int len = snprintf(out, cap,
	                         "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
	                         "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
	                         "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
	                         "<plist version=\"1.0\">\n"
	                         "<dict>\n"
	                         "\t<key>keyboardtype</key>\n"
	                         "\t<dict>\n"
	                         "\t\t<key>%u-%u-0</key>\n"
	                         "\t\t<integer>%u</integer>\n"
	                         "\t</dict>\n"
	                         "</dict>\n"
	                         "</plist>\n",
	                         (unsigned)kRgfxKeyboardProduct, (unsigned)kRgfxKeyboardVendor, type);
	return len > 0 && (size_t)len < cap ? (size_t)len : 0;
}
