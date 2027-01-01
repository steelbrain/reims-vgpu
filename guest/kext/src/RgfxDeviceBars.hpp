/*
 * RgfxDeviceBars.hpp — what both drivers take of the device as they start: its registers, in BAR 0,
 * and its region, in BAR 2 (ReimsGraphics::start, RgfxAccelerator::start); and how they reach the
 * registers.
 */

#ifndef RGFX_DEVICE_BARS_HPP_
#define RGFX_DEVICE_BARS_HPP_

#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOLib.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "RgfxRegionMapping.hpp"
#include "RgfxRegisterMailbox.hpp"
#include "reims_graphics_wire.h"

// A 32-bit read or write of the device's register `offset`, the one way both drivers reach them:
// BAR 0's own, mapped at `registers`, and where `mailbox`, as rgfxMapRegisters found it, a request in
// the mailbox page mapped there (RgfxRegisterMailbox.hpp). Nothing of the mailbox's runs otherwise:
// neither its page's protocol nor its port read, which on another hypervisor than VMware's is a port
// nobody answers.
static inline UInt32 rgfxDeviceRead32(volatile UInt8 *registers, UInt32 offset, bool mailbox)
{
	return mailbox ? rgfxMailboxRead(registers, offset) : rgfxRegisterRead32(registers + offset);
}

static inline void rgfxDeviceWrite32(volatile UInt8 *registers, UInt32 offset, UInt32 value,
                                     bool mailbox)
{
	rgfxRegisterWriteBarrier();
	if (mailbox)
		rgfxMailboxWrite(registers, offset, value);
	else
		rgfxRegisterWrite32(registers + offset, value);
}

// Maps the device's registers for driver `who`, into `*map`, the caller's to release, and
// `*registers`, and says in `*mailbox` whether they are a mailbox page in the guest's RAM, which
// every access then goes through (RgfxRegisterMailbox.hpp). False, said in the log, where BAR 0
// does not map, the device is not ours, or it speaks another version of the wire: the version
// names the region's layout and the messages (design.md, "The wire's version"), which a kext of
// another version misreads, so it leaves the device, writing nothing to it.
static inline bool rgfxMapRegisters(IOPCIDevice *pci, const char *who, IOMemoryMap **map,
                                    volatile UInt8 **registers, bool *mailbox)
{
	*map = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
	if (!*map) {
		IOLog("%s: BAR0 not mapped\n", who);
		return false;
	}
	volatile UInt8 *at = reinterpret_cast<volatile UInt8 *>((*map)->getVirtualAddress());
	*registers = at;
	*mailbox = pci->getProperty(kRgfxMailboxProperty) != nullptr;
	const UInt32 magic = rgfxDeviceRead32(at, RGFX_REG_MAGIC, *mailbox);
	if (magic != RGFX_MAGIC) {
		IOLog("%s: not the device: magic 0x%x\n", who, magic);
		return false;
	}
	const UInt32 version = rgfxDeviceRead32(at, RGFX_REG_VERSION, *mailbox);
	if (version != RGFX_VERSION) {
		IOLog("%s: the device speaks wire version %u, this kext version %u: not starting. "
		      "The kext and the host must come from one build.\n",
		      who, version, RGFX_VERSION);
		return false;
	}
	return true;
}

// The device's region for driver `who`, retained in `*region` for the caller, and its length in
// `*size`, as `registers` (a mailbox page where `mailbox`) gives it, of no more than BAR 2 has.
// False, said in the log, where the device has no BAR 2 or the region is no longer than `least`.
static inline bool rgfxFindRegion(IOPCIDevice *pci, const char *who,
                                  volatile UInt8 *registers, bool mailbox, UInt64 least,
                                  IODeviceMemory **region, UInt64 *size)
{
	*region = pci->getDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2);
	if (!*region) {
		IOLog("%s: no BAR2\n", who);
		return false;
	}
	(*region)->retain();
	const UInt32 hi = rgfxDeviceRead32(registers, RGFX_REG_REGION_SIZE_HI, mailbox);
	const UInt32 lo = rgfxDeviceRead32(registers, RGFX_REG_REGION_SIZE_LO, mailbox);
	*size = (static_cast<UInt64>(hi) << 32) | lo;
	if (*size > (*region)->getLength())
		*size = (*region)->getLength();
	if (*size <= least) {
		IOLog("%s: the region is too small: 0x%llx bytes\n", who, *size);
		return false;
	}
	return true;
}

#endif
