// Reads the types Apple's Wi-Fi is built of from the running kernel (RwlnTypes.hpp), on a macOS build
// the kext does not know.
#include "RwlnTypes.hpp"

#include "RwlnBuild.hpp"
#include "reims_wlan_wire.h"

#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <libkern/OSKextLib.h>
#include <mach/kmod.h>

// The kmod_info of Apple's two kexts, by names of our own, as each kext has one of that name: Graft
// binds them (graft-types.json), and says so where there is none.
extern "C" {
extern kmod_info_t rwlnFamilyKmod __attribute__((weak_import));
extern kmod_info_t rwlnSkywalkKmod __attribute__((weak_import));
}

namespace {

// How far a kext's header is from its data at most, both in the kernel's one collection.
constexpr uint64_t kCollectionMax = 1ull << 30;

bool read(const kmod_info_t *kmod, const char *name, uint64_t *room, RwlnTypes &out)
{
	if (static_cast<const void *>(kmod) == gOSKextUnresolved ||
	    strncmp(kmod->name, name, sizeof(kmod->name)) != 0)
		return false;
	const uint64_t header = kmod->address, here = reinterpret_cast<uint64_t>(kmod);
	const uint64_t apart = header < here ? here - header : header - here;
	if (header % PAGE_SIZE != 0 || apart > kCollectionMax)
		return false;
	RwlnKext kext;
	return kext.open(reinterpret_cast<const void *>(header)) && kext.has(kmod, sizeof(*kmod)) &&
	       kext.types(room, out);
}

} // namespace

uint32_t rwlnCompareTypes(IOService *device)
{
	const vm_size_t size = RwlnKext::kRecordsMax * sizeof(uint64_t);
	auto *room = static_cast<uint64_t *>(IOMalloc(size));
	RwlnTypes family = {}, skywalk = {};
	const bool compared = room && read(&rwlnFamilyKmod, "com.apple.iokit.IO80211Family", room, family) &&
	                      read(&rwlnSkywalkKmod, "com.apple.iokit.IOSkywalkFamily", room, skywalk);
	if (room)
		IOFree(room, size);
	if (!compared) {
		IOLog("ReimsWlan: this macOS's Wi-Fi types could not be read\n");
		return RWL_DRIVER_NO_TYPES;
	}
	// For whoever adds the build to the list.
	char text[96];
	snprintf(text, sizeof(text), "{0x%x, 0x%llx}, {0x%x, 0x%llx}", family.count, family.sum,
	         skywalk.count, skywalk.sum);
	device->setProperty("ReimsWlanTypes", text);
	const RwlnKnownTypes *same = rwlnTypesKnown(family, skywalk);
	IOLog("ReimsWlan: this macOS's Wi-Fi types are %s%s: %s\n", same ? "the ones of macOS " : "others",
	      same ? same->macos : "", text);
	return same ? RWL_DRIVER_SAME_TYPES : RWL_DRIVER_OTHER_TYPES;
}
