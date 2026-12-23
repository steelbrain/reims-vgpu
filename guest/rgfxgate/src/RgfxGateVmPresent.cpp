// macOS updates in an x86-64 VM whose OpenCore image hides the VM: kern.hv_vmm_present answers 1
// to softwareupdated, which looks for an update (rgfx_vm_present.h), and what it answered before to
// all others.
//
// The image hides it by swapping two names in the kernel, so the name reads the count of
// hibernations, 0 in a VM, through sysctl_handle_int, as every plain integer of the tree is read;
// kern.hibernatecount reads whether there is a VM, by another function. sysctl_handle_int is
// routed, in a request of its own that leaves the client's published state as it was
// (rgfx_route_keeping_state), as the free-page order's is: a refusal leaves only updates off. Where
// the image doesn't hide the VM, the name's own handler answers 1 to all, and nothing comes here.

#include <sys/param.h>
#include <sys/proc.h>
#include <sys/sysctl.h>

#include "RgfxGate.hpp"
#include "rgfx_free_order.h"
#include "rgfx_vm_present.h"

#if !defined(__arm64e__)

namespace rgfxgate {
namespace {

using t_handle_int = int (*)(struct sysctl_oid *, void *, int, struct sysctl_req *);

// Graft writes the original as a void * (Graft.h), converted where it is called.
void *gOrgHandleInt;
// kern.hv_vmm_present's oid, once a read of it has come (rgfx_answers_vm).
struct sysctl_oid *gVmPresent;

int handleInt(struct sysctl_oid *oidp, void *arg1, int arg2, struct sysctl_req *req)
{
	if (rgfx_answers_vm(oidp, &gVmPresent, [](char *name, size_t size) {
		    proc_selfname(name, static_cast<int>(size));
	    })) {
		const int present = 1;
		return SYSCTL_OUT(req, &present, sizeof(present));
	}
	return reinterpret_cast<t_handle_int>(gOrgHandleInt)(oidp, arg1, arg2, req);
}

} // namespace

void installVmPresent()
{
	char published[sizeof(rgfx_client_state::reason) + sizeof(rgfx_client_state::state)] = {};
	publishedClientState(published, sizeof(published));
	const bool routed = published[0] && rgfx_route_keeping_state(
	    published,
	    []() {
		    const graft_route_request req[] = {
		        {"_sysctl_handle_int", reinterpret_cast<void *>(handleInt), &gOrgHandleInt},
		    };
		    return graft_route_kernel(kClientID, req, 1);
	    },
	    [](const char *state, const char *reason) {
		    graft_client_state(kClientID, state, reason);
	    });
	graft_client_log(kClientID, routed ? "updates: softwareupdated sees the VM"
	                                   : "updates: not routed, so macOS may be offered no update");
}

} // namespace rgfxgate

#endif
