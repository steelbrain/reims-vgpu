// What RgfxDeviceBars.hpp takes of IOKit's kernel classes, for the native test of it
// (tests/device_bars_test.cpp): a device whose BAR 0 is the test's own array, and whose properties and
// BAR 2 the test sets.
#pragma once

#include <libkern/OSTypes.h>

#include <cstdint>
#include <cstring>

enum { kIOPCIConfigBaseAddress0 = 0x10, kIOPCIConfigBaseAddress2 = 0x18 };

inline void IOLog(const char *, ...) {}

struct OSObject {
	int retains = 1;
	void retain() { retains++; }
};

struct IOMemoryMap : OSObject {
	uintptr_t address = 0;
	uintptr_t getVirtualAddress() const { return address; }
};

struct IODeviceMemory : OSObject {
	UInt64 length = 0;
	UInt64 getLength() const { return length; }
};

struct IOPCIDevice : OSObject {
	IOMemoryMap bar0;
	IODeviceMemory bar2;
	const char *property = nullptr;
	int asked = 0;

	IOMemoryMap *mapDeviceMemoryWithRegister(int bar)
	{
		return bar == kIOPCIConfigBaseAddress0 ? &bar0 : nullptr;
	}
	IODeviceMemory *getDeviceMemoryWithRegister(int bar)
	{
		return bar == kIOPCIConfigBaseAddress2 ? &bar2 : nullptr;
	}
	OSObject *getProperty(const char *key)
	{
		asked++;
		return property && std::strcmp(property, key) == 0 ? this : nullptr;
	}
};
