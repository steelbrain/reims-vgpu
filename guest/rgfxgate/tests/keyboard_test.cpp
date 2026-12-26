// Native tests of the keyboard type saved for macOS (src/rgfx_keyboard.h): each
// kind the VM's keyboard can say it is has macOS's type for it, a keyboard that
// says none has none, and the file reads as a plist with the type under the
// name macOS looks it up by.
// Build and run with `make test`.
#include "rgfx_keyboard.h"

#include <CoreFoundation/CoreFoundation.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
void check(bool ok, const char *what) {
	if (!ok) {
		std::fprintf(stderr, "keyboard_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

// The type `file` saves for the keyboard 1-1575-0; -1 where it saves none.
int savedType(const char *file, size_t len) {
	CFDataRef data = CFDataCreate(nullptr, reinterpret_cast<const UInt8 *>(file), static_cast<CFIndex>(len));
	CFPropertyListRef plist = CFPropertyListCreateWithData(nullptr, data, kCFPropertyListImmutable, nullptr, nullptr);
	CFRelease(data);
	int type = -1;
	if (plist != nullptr && CFGetTypeID(plist) == CFDictionaryGetTypeID()) {
		auto top = static_cast<CFDictionaryRef>(plist);
		auto types = static_cast<CFDictionaryRef>(CFDictionaryGetValue(top, CFSTR("keyboardtype")));
		if (types != nullptr && CFDictionaryGetCount(top) == 1 && CFDictionaryGetCount(types) == 1) {
			auto number = static_cast<CFNumberRef>(CFDictionaryGetValue(types, CFSTR("1-1575-0")));
			if (number != nullptr)
				CFNumberGetValue(number, kCFNumberIntType, &type);
		}
	}
	if (plist != nullptr)
		CFRelease(plist);
	return type;
}
} // namespace

int main() {
	// The versions are QEMU's usb_keyboard_layouts (hw/usb/dev-hid.c).
	check(rgfx_keyboard_type(1) == 40, "ANSI");
	check(rgfx_keyboard_type(3) == 41, "ISO");
	check(rgfx_keyboard_type(5) == 42, "JIS");
	check(rgfx_keyboard_type(0) == 0, "a keyboard that says no kind");
	check(rgfx_keyboard_type(0x0100) == 0, "another device's version");

	char file[1024];
	for (unsigned type : {40u, 41u, 42u}) {
		const size_t len = rgfx_keyboard_pref(type, file, sizeof(file));
		check(len != 0 && savedType(file, len) == static_cast<int>(type), "the file saves the type");
	}
	check(rgfx_keyboard_pref(40, file, 64) == 0, "no room");
	std::puts("keyboard_test: ok");
	return 0;
}
