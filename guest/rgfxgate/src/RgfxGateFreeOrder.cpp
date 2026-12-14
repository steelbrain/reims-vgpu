// The free-page order route (x86-64): vm_page_free_queue_grab's list, reversed, so a CPU's free
// pages come out in the order the kernel took them off its free queues, each clump's pages
// ascending (rgfx_free_order.h says why, and what it checks first).
//
// The route is asked at the client's initialization, before BSD, in a request of its own, after
// the hooks, and only where the kernel has both vm_page_free_queue_grab (macOS 15 and 26) and
// vm_page_get_next; a kernel without them, or a refusal, leaves the kernel's own order, and the
// client's published state is put back either way (rgfx_route_keeping_state), so only this route
// is off. Graft's log gets one line for what was routed or why nothing was.
//
// The replacement is called under the free-page lock with preemption off. It forwards all six
// argument registers to the original as it got them (macOS 26 passes five, macOS 15 four), returns
// the original's RAX:RDX with RAX's list reversed and RDX as it came, and only moves pointers and
// adds to atomics: no lock, no log, no allocation, and no call but the original and, once,
// vm_page_get_next. Its code, the original's pointer and the counters stay for the boot, routed or
// not (Graft.h).
//
// Its state and counters are RgfxGate's registry property RgfxFreeOrder, made when the registry is
// read (RgfxGate::serializeProperties): "route" (what was routed, or why nothing), "link"
// (unchecked, checked or mismatch: a release whose check fails passes every list through), and
// "calls", "reversed" and "pages", the lists reversed and the pages in them.
//
// For the route's proof boots, and removed before it lands: "kernel", the kernel's free-page
// geometry (vm_clump_size, vm_colors, vm_free_magazine_refill_limit, real_ncpus), each an
// unsigned int read as the registry is read, or "no symbol".

#include <IOKit/IOLib.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>

#include "RgfxGate.hpp"
#include "rgfx_free_order.h"

#if !defined(__arm64e__)

namespace rgfxgate {
namespace {

using t_grab = rgfx_grab (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
using t_get_next = uint64_t (*)(uint64_t);

// Graft writes the original as a void * (Graft.h), converted where it is called.
void *gOrgGrab;
t_get_next gGetNext;
rgfx_free_order gOrder;
// What was routed, or why nothing was; written once, at initialization, before any read.
char gRoute[160] = "not asked";

// The kernel's free-page geometry (proof boots only): each symbol's address, looked up at
// initialization, 0 where the kernel has none.
struct KernelValue {
	const char *symbol;
	const char *key;
	uint64_t at;
};
KernelValue gKernel[] = {
    {"_vm_clump_size", "clump_size", 0},
    {"_vm_colors", "colors", 0},
    {"_vm_free_magazine_refill_limit", "refill_limit", 0},
    {"_real_ncpus", "real_ncpus", 0},
};

rgfx_grab grabInOrder(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
                      uint64_t a5)
{
	const rgfx_grab got = reinterpret_cast<t_grab>(gOrgGrab)(a0, a1, a2, a3, a4, a5);
	return rgfx_free_order_take(&gOrder, got, RGFX_KERNEL_HALF,
	                            [](uint64_t page) { return gGetNext(page); });
}

// Looks `symbol` up keeping the client's published state (rgfx_gpu_stat.h): its address, or 0.
uint64_t lookUp(const char *published, const char *symbol)
{
	return rgfx_look_up_keeping_state(
	    published, symbol,
	    [](const char *s, uint64_t *found) { return graft_kernel_symbol(kClientID, s, found); },
	    [](const char *state, const char *reason) {
		    graft_client_state(kClientID, state, reason);
	    });
}

void notRouted(const char *why)
{
	snprintf(gRoute, sizeof(gRoute), "not routed: %s", why);
	graft_client_log(kClientID, "free order: %s", gRoute);
}

const char *linkName(uint32_t link)
{
	switch (link) {
	case RGFX_LINK_CHECKED:
		return "checked";
	case RGFX_LINK_MISMATCH:
		return "mismatch";
	default:
		return "unchecked";
	}
}

void setNumber(OSDictionary *d, const char *key, uint64_t value, unsigned bits)
{
	if (OSNumber *n = OSNumber::withNumber(static_cast<unsigned long long>(value), bits)) {
		d->setObject(key, n);
		n->release();
	}
}

} // namespace

void installFreeOrder()
{
	char published[sizeof(rgfx_client_state::reason) + sizeof(rgfx_client_state::state)] = {};
	publishedClientState(published, sizeof(published));
	if (!published[0]) {
		notRouted("no client state to keep");
		return;
	}
	for (KernelValue &v : gKernel)
		v.at = lookUp(published, v.symbol);
	if (lookUp(published, "_vm_page_free_queue_grab") == 0) {
		notRouted("this kernel has no vm_page_free_queue_grab");
		return;
	}
	const uint64_t next = lookUp(published, "_vm_page_get_next");
	if (next == 0) {
		notRouted("this kernel has no vm_page_get_next");
		return;
	}
	gGetNext = reinterpret_cast<t_get_next>(next);
	const bool routed = rgfx_route_keeping_state(
	    published,
	    []() {
		    const graft_route_request req[] = {
		        {"_vm_page_free_queue_grab", reinterpret_cast<void *>(grabInOrder), &gOrgGrab},
		    };
		    return graft_route_kernel(kClientID, req, 1);
	    },
	    [](const char *state, const char *reason) {
		    graft_client_state(kClientID, state, reason);
	    });
	if (!routed) {
		notRouted("Graft refused the route (its log says why)");
		return;
	}
	snprintf(gRoute, sizeof(gRoute), "routed: vm_page_free_queue_grab");
	graft_client_log(kClientID, "free order: routed: vm_page_free_queue_grab's lists are reversed "
	                            "once the link is checked");
}

void addFreeOrder(OSDictionary *props)
{
	OSDictionary *d = OSDictionary::withCapacity(8);
	if (!d)
		return;
	if (OSString *route = OSString::withCString(gRoute)) {
		d->setObject("route", route);
		route->release();
	}
	if (OSString *link = OSString::withCString(linkName(__atomic_load_n(&gOrder.link, __ATOMIC_ACQUIRE)))) {
		d->setObject("link", link);
		link->release();
	}
	setNumber(d, "calls", __atomic_load_n(&gOrder.calls, __ATOMIC_RELAXED), 64);
	setNumber(d, "reversed", __atomic_load_n(&gOrder.reversed, __ATOMIC_RELAXED), 64);
	setNumber(d, "pages", __atomic_load_n(&gOrder.pages, __ATOMIC_RELAXED), 64);
	if (OSDictionary *k = OSDictionary::withCapacity(4)) {
		for (const KernelValue &v : gKernel) {
			if (v.at != 0) {
				setNumber(k, v.key, *reinterpret_cast<const volatile uint32_t *>(v.at), 32);
			} else if (OSString *none = OSString::withCString("no symbol")) {
				k->setObject(v.key, none);
				none->release();
			}
		}
		d->setObject("kernel", k);
		k->release();
	}
	props->setObject("RgfxFreeOrder", d);
	d->release();
}

} // namespace rgfxgate

#endif
