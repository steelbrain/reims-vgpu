// The free-page order route's logic (x86-64; RgfxGateFreeOrder.cpp), free of the kernel's
// headers, so the native tests run the exact code the kext runs (tests/free_order_test.cpp).
//
// An x86-64 macOS kernel keeps its free pages on queues a clump at a time (4 pages unless the
// clump_size boot-arg says otherwise), each clump's pages in ascending order. Where it refills a
// CPU's list of free pages through vm_page_free_queue_grab (macOS 15 and 26), that function
// takes a clump's pages in ascending order and pushes each onto the head of the list it builds
// (each page's word 0 links the next, 0 ends it), so the list comes back each clump backwards, and
// the pages a range faults in from its first page up land one page a run of guest RAM, which the
// host maps a run at a time. **Measured** on the 26.7.2 kernel's code (`mov -0x40(%rbp),%rcx; mov
// %rcx,(%rax)` for each page) and on its views: an app's no-copy buffer 0.91 runs a page (walk
// m3-max-99017). macOS 11 to 14 have no such function and build the list head to tail, so their
// lists come out ascending already (**measured** on their kernels' vm_page_grab_options).
//
// The route reverses the list the function returns, so it comes out in the order the function
// took the pages: a range faulted from its first page up gets each clump's pages in ascending
// order. It runs under the free-page lock with preemption off, so it only moves pointers: no lock,
// no log, no allocation. Before the first reversal it checks, once, that word 0 is the link
// (against the kernel's own vm_page_get_next) and that the first list of two or more pages ends
// after exactly the pages the function counted, following a link only where it is 0 or an aligned
// kernel-half address: a vm_page's word 0 is a union with two packed 32-bit links, and
// vm_page_get_next agreeing shows only that it reads word 0, not that word 0 holds a pointer.
// Where either check fails, every list passes through unchanged for the rest of the boot. Lists
// after the check are followed unguarded, as the check showed how the function links them.
#pragma once
#include <stdint.h>

#include "rgfx_gpu_stat.h" // rgfx_client_state, rgfx_split_client_state

// What vm_page_free_queue_grab returns, in RAX and RDX (two INTEGER eightbytes: the System V
// ABI returns them in that pair): the list's head, then the page count in bits 0 to 31 and a flag
// in bit 32, which passes through untouched.
struct rgfx_grab {
	uint64_t head;
	uint64_t second;
};
static_assert(sizeof(struct rgfx_grab) == 16, "returned in RAX:RDX");

// The link check's state (rgfx_free_order::link).
enum : uint32_t {
	RGFX_LINK_UNCHECKED = 0, // no list of two or more pages yet
	RGFX_LINK_CHECKED = 1,   // word 0 is the link and the first list ended on its count: reversing
	RGFX_LINK_MISMATCH = 2,  // either check failed: every list passes through
};

// The route's state and counters, all atomics: calls, lists reversed, and the pages in them.
struct rgfx_free_order {
	uint32_t link;
	uint64_t calls;
	uint64_t reversed;
	uint64_t pages;
};

// The lowest address a link the check follows may hold in the kernel: the kernel half of the
// address space, where every vm_page is (some outside the vm_pages array, so the check takes no
// narrower range).
constexpr uint64_t RGFX_KERNEL_HALF = 0xffff800000000000ull;

// The page count the function returned with its list (bits 0 to 31 of its second word).
static inline uint64_t rgfx_grab_count(struct rgfx_grab got) {
	return got.second & 0xffffffffull;
}

// The word that links `page` to the next page of a list.
static inline uint64_t rgfx_page_link(uint64_t page) {
	return *reinterpret_cast<const volatile uint64_t *>(page);
}

// Whether `link` may be followed: 0 (the list's end), or 8-byte aligned and at or above `lowest`
// (RGFX_KERNEL_HALF in the kext).
static inline bool rgfx_link_plausible(uint64_t link, uint64_t lowest) {
	return link == 0 || ((link & 7) == 0 && link >= lowest);
}

// Whether the list at `head` (the function's own, read as it is) ends, a link of 0, after exactly
// `count` pages, each link checked with rgfx_link_plausible before it is followed: a link that
// fails is an answer of false, never read through.
static inline bool rgfx_list_ends_after(uint64_t head, uint64_t count, uint64_t lowest) {
	uint64_t n = 0;
	for (uint64_t at = head; at != 0;) {
		if (++n > count)
			return false;
		const uint64_t next = rgfx_page_link(at);
		if (!rgfx_link_plausible(next, lowest))
			return false;
		at = next;
	}
	return n == count;
}

// Reverses the list at `head` in place: each page's link turned to the page before it, the old
// head's to 0, so the list still ends. The new head, and the pages it holds in `*pages`.
static inline uint64_t rgfx_reverse_pages(uint64_t head, uint64_t *pages) {
	uint64_t before = 0, n = 0;
	while (head != 0) {
		const uint64_t next = rgfx_page_link(head);
		*reinterpret_cast<volatile uint64_t *>(head) = before;
		before = head;
		head = next;
		n++;
	}
	*pages = n;
	return before;
}

// What the route returns for the original's answer `got`: the list reversed where it holds two or
// more pages and the link is checked, else `got` as it is; `second` always as the original gave
// it. `get_next` is the kernel's vm_page_get_next (uint64_t(uint64_t)), called once, at the first
// list of two or more pages, before anything is reversed; `lowest` is the check's bound for the
// links it follows (RGFX_KERNEL_HALF in the kext).
template <typename GetNext>
static inline struct rgfx_grab rgfx_free_order_take(struct rgfx_free_order *s, struct rgfx_grab got,
                                                    uint64_t lowest, GetNext &&get_next) {
	__atomic_add_fetch(&s->calls, 1, __ATOMIC_RELAXED);
	if (got.head == 0 || rgfx_page_link(got.head) == 0)
		return got;
	uint32_t link = __atomic_load_n(&s->link, __ATOMIC_ACQUIRE);
	if (link == RGFX_LINK_UNCHECKED) {
		const bool ok = get_next(got.head) == rgfx_page_link(got.head) &&
		                rgfx_list_ends_after(got.head, rgfx_grab_count(got), lowest);
		uint32_t expected = RGFX_LINK_UNCHECKED;
		const uint32_t want = ok ? RGFX_LINK_CHECKED : RGFX_LINK_MISMATCH;
		// The free-page lock already serializes the calls; the exchange is a second guard.
		link = __atomic_compare_exchange_n(&s->link, &expected, want, false, __ATOMIC_ACQ_REL,
		                                   __ATOMIC_ACQUIRE)
		           ? want
		           : expected;
	}
	if (link != RGFX_LINK_CHECKED)
		return got;
	uint64_t pages = 0;
	got.head = rgfx_reverse_pages(got.head, &pages);
	__atomic_add_fetch(&s->reversed, 1, __ATOMIC_RELAXED);
	__atomic_add_fetch(&s->pages, pages, __ATOMIC_RELAXED);
	return got;
}

// Runs `route` (bool(): graft_route_kernel's request, bound to the client) where `published`, the
// client's state as Graft published it before (GraftClient.<id>, "<state>: <reason>"), splits,
// and then puts that state back with `set_state` (graft_client_state's shape), whatever the
// route's outcome: Graft publishes each route call's outcome as the client's state, and this
// route is optional, so the client reads as it did before it ("routed" from its hooks), and the
// route's outcome goes to the log and the route's own property. Whether the route went in; no
// route is asked where there is no state to put back.
template <typename Route, typename SetState>
static inline bool rgfx_route_keeping_state(const char *published, Route &&route,
                                            SetState &&set_state) {
	struct rgfx_client_state before;
	if (!rgfx_split_client_state(published, &before))
		return false;
	const bool routed = route();
	set_state(before.state, before.reason);
	return routed;
}
