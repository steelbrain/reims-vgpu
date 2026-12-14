// Native tests of the free-page order route's logic (src/rgfx_free_order.h): lists built as macOS
// 26.7.2's vm_page_free_queue_grab builds them (each clump's pages, taken in ascending order, each
// pushed onto the list's head through its word 0) come out in the order they were taken, ending in
// 0, with the function's second word untouched; empty and one-page lists pass through; the link is
// checked once, against vm_page_get_next and against the first list's count, and a failed check
// leaves that list and every later one as they came; the check follows a link only where it is 0
// or an aligned kernel-half address, so a word 0 that holds no pointer is a mismatch and is never
// read through; and the route asked keeping the client's published state. Build and run with
// `make test`.
#include "rgfx_free_order.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

namespace {
// A page as the route sees one: 64 bytes, its word 0 the link (as a vm_page's on x86-64).
struct Page {
	uint64_t link;
	uint64_t rest[7];
};

uint64_t at(Page &p) { return reinterpret_cast<uint64_t>(&p); }

// What vm_page_free_queue_grab returns after taking `taken`, in that order: each page pushed onto
// the head, so the list runs from the last taken to the first; the count in bits 0 to 31 and
// `flag` in bit 32.
rgfx_grab grab(const std::vector<Page *> &taken, bool flag = false) {
	uint64_t head = 0;
	for (Page *p : taken) {
		p->link = head;
		head = at(*p);
	}
	return {head, taken.size() | (flag ? (1ull << 32) : 0)};
}

// The pages of the list at `head`, in its order, up to `most`.
std::vector<uint64_t> walk(uint64_t head, size_t most = 64) {
	std::vector<uint64_t> out;
	for (uint64_t p = head; p != 0 && out.size() < most; p = reinterpret_cast<Page *>(p)->link)
		out.push_back(p);
	return out;
}

std::vector<uint64_t> addresses(const std::vector<Page *> &pages) {
	std::vector<uint64_t> out;
	for (Page *p : pages)
		out.push_back(at(*p));
	return out;
}

// The lowest link the tests' own lists pass: their pages are this process's, not the kernel's, so
// any aligned link goes (the kext passes RGFX_KERNEL_HALF; the checks against it are below).
constexpr uint64_t kAnyLink = 0;

// The kernel's vm_page_get_next: word 0, counting its calls.
struct GetNext {
	int calls = 0;
	uint64_t operator()(uint64_t page) {
		calls++;
		return reinterpret_cast<Page *>(page)->link;
	}
};
} // namespace

int main() {
	Page mem[32] = {};
	// Two clumps of four, each taken in ascending order: the list comes back 7 6 5 4 3 2 1 0, and
	// the route gives 0 1 2 3 4 5 6 7, ending in 0, the second word as it came.
	{
		rgfx_free_order s = {};
		GetNext next;
		std::vector<Page *> taken;
		for (int i = 0; i < 8; i++)
			taken.push_back(&mem[i]);
		const rgfx_grab got = grab(taken, true);
		assert(walk(got.head).front() == at(mem[7]));
		const rgfx_grab out = rgfx_free_order_take(&s, got, kAnyLink, next);
		assert(walk(out.head) == addresses(taken));
		assert(mem[7].link == 0);
		assert(out.second == got.second && rgfx_grab_count(out) == 8 && (out.second >> 32) == 1);
		assert(s.link == RGFX_LINK_CHECKED && next.calls == 1);
		assert(s.calls == 1 && s.reversed == 1 && s.pages == 8);

		// Later lists: reversed, with no second check.
		std::vector<Page *> more = {&mem[12], &mem[13], &mem[14], &mem[15]};
		const rgfx_grab out2 = rgfx_free_order_take(&s, grab(more), kAnyLink, next);
		assert(walk(out2.head) == addresses(more) && mem[15].link == 0);
		assert(next.calls == 1 && s.calls == 2 && s.reversed == 2 && s.pages == 12);
	}
	// An empty list and a one-page list (vm_page_grablo's) pass through, counted as calls, and do
	// not check the link.
	{
		rgfx_free_order s = {};
		GetNext next;
		const rgfx_grab empty = {0, 0};
		const rgfx_grab out = rgfx_free_order_take(&s, empty, kAnyLink, next);
		assert(out.head == 0 && out.second == 0);
		const rgfx_grab one = grab({&mem[20]});
		const rgfx_grab out1 = rgfx_free_order_take(&s, one, kAnyLink, next);
		assert(out1.head == at(mem[20]) && mem[20].link == 0 && out1.second == 1);
		assert(s.link == RGFX_LINK_UNCHECKED && next.calls == 0);
		assert(s.calls == 2 && s.reversed == 0 && s.pages == 0);
	}
	// A kernel whose vm_page_get_next does not read word 0: the list passes through, and so does
	// every later one, with no further check.
	{
		rgfx_free_order s = {};
		int calls = 0;
		auto other = [&calls](uint64_t page) {
			calls++;
			return page + 64;
		};
		std::vector<Page *> taken = {&mem[0], &mem[1], &mem[2], &mem[3]};
		const rgfx_grab got = grab(taken);
		const rgfx_grab out = rgfx_free_order_take(&s, got, kAnyLink, other);
		assert(out.head == got.head && walk(out.head).front() == at(mem[3]));
		assert(s.link == RGFX_LINK_MISMATCH && calls == 1);
		const rgfx_grab later = grab({&mem[4], &mem[5]});
		const rgfx_grab out2 = rgfx_free_order_take(&s, later, kAnyLink, other);
		assert(out2.head == later.head && walk(out2.head).front() == at(mem[5]));
		assert(calls == 1 && s.calls == 2 && s.reversed == 0 && s.pages == 0);
	}
	// A first list that does not end after the function's count, longer or shorter: a mismatch,
	// and nothing is reversed.
	for (uint64_t claimed : {3ull, 5ull, 0ull}) {
		rgfx_free_order s = {};
		GetNext next;
		rgfx_grab got = grab({&mem[0], &mem[1], &mem[2], &mem[3]});
		got.second = claimed;
		const rgfx_grab out = rgfx_free_order_take(&s, got, kAnyLink, next);
		assert(out.head == got.head && out.second == claimed);
		assert(s.link == RGFX_LINK_MISMATCH && s.reversed == 0);
		assert(walk(out.head) == addresses({&mem[3], &mem[2], &mem[1], &mem[0]}));
	}
	// A list that loops (no 0 within its count) fails the count walk without running away.
	{
		rgfx_free_order s = {};
		GetNext next;
		mem[0].link = at(mem[1]);
		mem[1].link = at(mem[0]);
		const rgfx_grab got = {at(mem[0]), 2};
		const rgfx_grab out = rgfx_free_order_take(&s, got, kAnyLink, next);
		assert(out.head == at(mem[0]) && s.link == RGFX_LINK_MISMATCH);
	}
	// The count walk alone.
	{
		grab({&mem[8], &mem[9], &mem[10]});
		assert(rgfx_list_ends_after(at(mem[10]), 3, kAnyLink));
		assert(!rgfx_list_ends_after(at(mem[10]), 2, kAnyLink));
		assert(!rgfx_list_ends_after(at(mem[10]), 4, kAnyLink));
		assert(rgfx_list_ends_after(0, 0, kAnyLink) && !rgfx_list_ends_after(0, 1, kAnyLink));
	}
	// The links the check follows, at the kext's bound: 0 and aligned kernel-half addresses; not
	// two packed 32-bit links (vm_page's word 0 is a union with them), a misaligned kernel address
	// or a user-half one.
	{
		const uint64_t packed = 0x0000123400005678ull;
		const uint64_t misaligned = 0xffffff8000123444ull;
		const uint64_t user = 0x00007ff000001000ull;
		assert(rgfx_link_plausible(0, RGFX_KERNEL_HALF));
		assert(rgfx_link_plausible(0xffffff8000123440ull, RGFX_KERNEL_HALF));
		assert(rgfx_link_plausible(RGFX_KERNEL_HALF, RGFX_KERNEL_HALF));
		assert(!rgfx_link_plausible(packed, RGFX_KERNEL_HALF));
		assert(!rgfx_link_plausible(misaligned, RGFX_KERNEL_HALF));
		assert(!rgfx_link_plausible(0xffffff8000123441ull, RGFX_KERNEL_HALF));
		assert(!rgfx_link_plausible(user, RGFX_KERNEL_HALF));
		assert(!rgfx_link_plausible(RGFX_KERNEL_HALF - 8, RGFX_KERNEL_HALF));
		// A first list whose head links one of those, with vm_page_get_next reading word 0 as it
		// is: a mismatch, nothing reversed, the head's word 0 as it was, and the link never read
		// through (a read of any of them would fault here).
		for (uint64_t bad : {packed, misaligned, user}) {
			rgfx_free_order s = {};
			GetNext next;
			mem[24].link = bad;
			const rgfx_grab got = {at(mem[24]), 2};
			const rgfx_grab out = rgfx_free_order_take(&s, got, RGFX_KERNEL_HALF, next);
			assert(out.head == at(mem[24]) && out.second == 2 && mem[24].link == bad);
			assert(s.link == RGFX_LINK_MISMATCH && next.calls == 1);
			assert(s.calls == 1 && s.reversed == 0 && s.pages == 0);
		}
		// Deeper in the first list: the third page's link misaligned, and a count that would read
		// through it.
		{
			rgfx_free_order s = {};
			GetNext next;
			grab({&mem[26], &mem[27], &mem[28]});
			mem[26].link = misaligned;
			const rgfx_grab got = {at(mem[28]), 4};
			const rgfx_grab out = rgfx_free_order_take(&s, got, kAnyLink, next);
			assert(out.head == at(mem[28]) && mem[28].link == at(mem[27]) && mem[27].link == at(mem[26]));
			assert(mem[26].link == misaligned);
			assert(s.link == RGFX_LINK_MISMATCH && s.reversed == 0 && s.pages == 0);
		}
	}
	// The route asked keeping the client's state: put back after a refusal and after a success,
	// and not asked where there is no state to put back.
	{
		const std::string routed = "routed: 6 kernel routes installed";
		for (bool outcome : {false, true}) {
			std::string published = routed;
			int asked = 0;
			const bool r = rgfx_route_keeping_state(
			    routed.c_str(),
			    [&]() {
				    asked++;
				    published = outcome ? "routed: 1 kernel routes installed"
				                        : "refused: _vm_page_free_queue_grab: no such symbol";
				    return outcome;
			    },
			    [&](const char *state, const char *reason) {
				    published = std::string(state) + ": " + reason;
			    });
			assert(r == outcome && asked == 1 && published == routed);
		}
		for (const char *none : {"", "routed"}) {
			int asked = 0, sets = 0;
			const bool r = rgfx_route_keeping_state(
			    none, [&]() { asked++; return true; }, [&](const char *, const char *) { sets++; });
			assert(!r && asked == 0 && sets == 0);
		}
	}
	std::printf("free_order_test: ok\n");
	return 0;
}
