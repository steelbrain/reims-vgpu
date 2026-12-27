// macOS updates, and a Bluetooth service at rest, in an x86-64 VM whose OpenCore image hides the VM:
// kern.hv_vmm_present answers 1 to the two processes that look for an update and prepare it, and to
// bluetoothd where the VM has no Bluetooth adapter (rgfx_vm_present.h), and what it answered before
// to all others.
//
// The image hides it by swapping two names in the kernel, so the name reads the count of
// hibernations, 0 in a VM, through sysctl_handle_int, as every plain integer of the tree is read;
// kern.hibernatecount reads whether there is a VM, by another function. sysctl_handle_int is
// routed, in a request of its own that leaves the client's published state as it was
// (rgfx_route_keeping_state), as the free-page order's is: a refusal leaves only updates off, and
// bluetoothd starting again and again. Where
// the image doesn't hide the VM, the name's own handler answers 1 to all, and nothing comes here.

#include <IOKit/IOService.h>
#include <pexpert/pexpert.h>
#include <sys/param.h>
#include <sys/proc.h>
#include <sys/sysctl.h>

#include "RgfxGate.hpp"
#include "rgfx_bluetool.h"
#include "rgfx_free_order.h"
#include "rgfx_vm_present.h"

#if !defined(__arm64e__)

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

// Whether the boot arguments have bluetoothd open a USB adapter, as where the VM has QEMU's.
bool gAdapterNamed;

// Whether the VM has a Bluetooth adapter: its own, by the boot arguments, or one of the host's that
// it was given as a USB device. bluetoothd asks on its own thread, in a system call.
bool hasBluetoothAdapter()
{
	if (gAdapterNamed)
		return true;
	OSDictionary *matching = IOService::serviceMatching("IOUSBHostDevice");
	OSDictionary *properties = OSDictionary::withCapacity(3);
	IOService *adapter = nullptr;
	bool made = matching != nullptr && properties != nullptr;
	const struct {
		const char *key;
		unsigned value;
	} is[] = {
	    {"bDeviceClass", kRgfxBtClass},
	    {"bDeviceSubClass", kRgfxBtSubClass},
	    {"bDeviceProtocol", kRgfxBtProtocol},
	};
	for (const auto &p : is) {
		OSNumber *n = made ? OSNumber::withNumber(p.value, 8) : nullptr;
		made = n != nullptr && properties->setObject(p.key, n);
		OSSafeReleaseNULL(n);
	}
	if (made && matching->setObject("IOPropertyMatch", properties))
		adapter = IOService::copyMatchingService(matching);
	OSSafeReleaseNULL(properties);
	OSSafeReleaseNULL(matching);
	const bool has = adapter != nullptr;
	OSSafeReleaseNULL(adapter);
	return has;
}

int handleInt(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req)
{
	if (rgfx_answers_vm(oidp, &gVmPresent, [](char *name, size_t size) {
		    const proc_t self = proc_self();
		    if (self == nullptr)
			    return;
		    strlcpy(name, gBestName(self), size);
		    proc_rele(self);
	    }, hasBluetoothAdapter)) {
		const int present = 1;
		return SYSCTL_OUT(req, &present, sizeof(present));
	}
	return reinterpret_cast<t_handle_int>(gOrgHandleInt)(oidp, arg1, arg2, req);
}

} // namespace

void installVmPresent()
{
	int transport = 0;
	gAdapterNamed = PE_parse_boot_argn(RGFX_BLUETOOL_BOOT_ARG, &transport, sizeof(transport));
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
		graft_client_log(kClientID, "Bluetooth: bluetoothd sees the VM where it has no USB adapter");
}

} // namespace rgfxgate

#endif
