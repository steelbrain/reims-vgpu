// macOS updates, and a Bluetooth service at rest, in an x86-64 VM whose OpenCore image hides the VM:
// kern.hv_vmm_present answers 1 to the two processes that look for an update and prepare it, and to
// bluetoothd where the VM isn't lent the host's Bluetooth (rgfx_vm_present.h), and what it answered
// before to all others. In an arm64 guest, which sees the VM, it answers 0 to the services of an
// Apple Account (the first half below).
//
// The OpenCore image hides it by swapping two names in the kernel, so the name reads the count of
// hibernations, 0 in a VM, through sysctl_handle_int, as every plain integer of the tree is read;
// kern.hibernatecount reads whether there is a VM, by another function. sysctl_handle_int is
// routed, in a request of its own that leaves the client's published state as it was
// (rgfx_route_keeping_state), as the free-page order's is: a refusal leaves only updates off, and
// bluetoothd starting again and again. Where the image doesn't hide the VM, the name's own handler
// answers 1 to all, and nothing comes here.

#include <pexpert/pexpert.h>
#include <sys/param.h>
#include <sys/proc.h>
#include <sys/sysctl.h>

#include "RgfxGate.hpp"
#include "rgfx_bluetool.h"
#include "rgfx_free_order.h"
#include "rgfx_vm_present.h"
#include "rgfx_wifi_address.h"

#if defined(__arm64e__)

#include <IOKit/IODeviceTreeSupport.h>
#include <IOKit/IORegistryEntry.h>
#include <libkern/c++/OSData.h>

// An arm64 kernel's kern.hv_vmm_present has no name a kext could route, and reads the property
// vmm-present of the device tree's /defaults on each call, through getLength() and getBytesNoCopy()
// (**read**, macOS 14.6.1, 15.6.1, 26.6.2, 27.3 and 27.3.1). This is that property, with the bytes
// each process is to read: 0 for an Apple Account's services (rgfx_serves_account), and 1, which
// the property held before, for all others.
class RgfxVmPresent final : public OSData {
	OSDeclareDefaultStructors(RgfxVmPresent);

public:
	using OSData::getBytesNoCopy;
	// Never null: the kernel copies from it unasked.
	const void *getBytesNoCopy() const override;
};
OSDefineMetaClassAndStructors(RgfxVmPresent, OSData)

const void *RgfxVmPresent::getBytesNoCopy() const
{
	char name[kRgfxProcName] = {};
	proc_selfname(name, sizeof(name));
	return rgfx_vm_flag_for(name);
}

namespace rgfxgate {

void installVmPresent()
{
	const char *why = "the device tree has no /defaults";
	IORegistryEntry *const defaults = IORegistryEntry::fromPath("/defaults", gIODTPlane);
	if (defaults != nullptr) {
		// This reference is never released: the kernel reads the property with none of its own, so
		// another CPU may be reading the old one as it is replaced. Ours stays for the boot too.
		OSObject *const old = defaults->copyProperty(RGFX_VMM_PRESENT_PROPERTY);
		OSData *const data = OSDynamicCast(OSData, old);
		if (OSTypeID(OSData)->getClassSize() != sizeof(OSData)) {
			// An object of ours would be too small for such a kernel's own code.
			why = "this kernel's OSData has another size";
		} else if (data == nullptr ||
		           !rgfx_is_plain_vm_flag(data->getBytesNoCopy(), data->getLength())) {
			why = "its vmm-present is not the number 1";
		} else {
			why = "its vmm-present was not replaced";
			RgfxVmPresent *const ours = OSTypeAlloc(RgfxVmPresent);
			if (ours != nullptr && ours->initWithBytes(data->getBytesNoCopy(), kRgfxVmFlagBytes) &&
			    defaults->setProperty(RGFX_VMM_PRESENT_PROPERTY, ours))
				why = nullptr;
		}
		defaults->release();
	}
	if (why == nullptr)
		graft_client_log(kClientID, "Apple Account: its services see no VM");
	else
		graft_client_log(kClientID, "Apple Account: its services see the VM, as %s", why);
}

void installWifiAddress()
{
	const char *done = "the device tree has no /chosen";
	IORegistryEntry *const chosen = IORegistryEntry::fromPath("/chosen", gIODTPlane);
	if (chosen != nullptr) {
		OSObject *known = chosen->copyProperty(RGFX_WIFI_ADDRESS_PROPERTY);
		OSObject *id = chosen->copyProperty(RGFX_ECID_PROPERTY);
		const OSData *const ecid = OSDynamicCast(OSData, id);
		if (known != nullptr) {
			done = "the device tree names one already";
		} else if (ecid == nullptr || ecid->getLength() != kRgfxEcidBytes) {
			done = "none, as the device tree has no ECID to make one from";
		} else {
			uint8_t address[kRgfxAddressBytes];
			rgfx_wifi_address(static_cast<const uint8_t *>(ecid->getBytesNoCopy()), address);
			done = chosen->setProperty(RGFX_WIFI_ADDRESS_PROPERTY, address, sizeof(address))
			           ? "the device tree names the VM's own"
			           : "none, as the device tree did not take it";
		}
		OSSafeReleaseNULL(known);
		OSSafeReleaseNULL(id);
		chosen->release();
	}
	graft_client_log(kClientID, "Apple Account: Wi-Fi address: %s", done);
}

} // namespace rgfxgate

#else

namespace rgfxgate {
namespace {

using t_handle_int = int (*)(struct sysctl_oid *, void *, int, struct sysctl_req *);

// proc_best_name(proc_t) -> the longer of the names the kernel keeps of a process. The kernel doesn't
// export it to kexts, so Graft looks it up. The kernels of macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9,
// 15.8.2 and 26.7.2 have it.
using t_best_name = const char *(*)(proc_t);
t_best_name gBestName;
// Graft writes the original as a void * (Graft.h), converted where it is called.
void *gOrgHandleInt;
// kern.hv_vmm_present's oid, once a read of it has come (rgfx_answers_vm).
struct sysctl_oid *gVmPresent;

// bootNamesUsbAdapter(), read once before the route.
bool gAdapterNamed;

int handleInt(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req)
{
	if (rgfx_answers_vm(oidp, &gVmPresent, [](char *name, size_t size) {
		    const proc_t self = proc_self();
		    if (self == nullptr)
			    return;
		    strlcpy(name, gBestName(self), size);
		    proc_rele(self);
	    }, gAdapterNamed)) {
		const int present = 1;
		return SYSCTL_OUT(req, &present, sizeof(present));
	}
	return reinterpret_cast<t_handle_int>(gOrgHandleInt)(oidp, arg1, arg2, req);
}

} // namespace

bool bootNamesUsbAdapter()
{
	int transport = 0;
	return PE_parse_boot_argn(RGFX_BLUETOOL_BOOT_ARG, &transport, sizeof(transport));
}

void installVmPresent()
{
	gAdapterNamed = bootNamesUsbAdapter();
	char published[sizeof(rgfx_client_state::reason) + sizeof(rgfx_client_state::state)] = {};
	publishedClientState(published, sizeof(published));
	const bool routed = published[0] && rgfx_route_keeping_state(
	    published,
	    []() {
		    uint64_t best = 0;
		    if (!graft_kernel_symbol(kClientID, "_proc_best_name", &best))
			    return false;
		    gBestName = reinterpret_cast<t_best_name>(best);
		    const graft_route_request req[] = {
		        {"_sysctl_handle_int", reinterpret_cast<void *>(handleInt), &gOrgHandleInt},
		    };
		    return graft_route_kernel(kClientID, req, 1);
	    },
	    [](const char *state, const char *reason) {
		    graft_client_state(kClientID, state, reason);
	    });
	graft_client_log(kClientID, routed ? "updates: macOS's updaters see the VM"
	                                   : "updates: not routed, so macOS may be offered no update");
	if (routed && !gAdapterNamed)
		graft_client_log(kClientID, "Bluetooth: bluetoothd sees the VM");
}

} // namespace rgfxgate

#endif
