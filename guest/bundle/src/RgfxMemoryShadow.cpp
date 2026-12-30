/*
 * RgfxMemoryShadow: the app's pages mapped again for the shadows, the counts of the process's
 * shadows' syncs, and their report
 * (RgfxMemoryShadow.hpp).
 */

#include "RgfxMemoryShadow.hpp"

#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <malloc/malloc.h>
#include <os/log.h>
#include <sys/mman.h>

#include "RgfxLog.hpp"

namespace {

struct Totals {
	std::atomic<uint64_t> commits[RgfxShadowCounts::kKinds] = {};
	std::atomic<uint64_t> bytes[RgfxShadowCounts::kKinds] = {};
	std::atomic<uint64_t> ns[RgfxShadowCounts::kKinds] = {};
	std::atomic<uint64_t> writeBacks{0};
	std::atomic<uint64_t> lines[2] = {};
	std::atomic<uint64_t> lineBytes[2] = {};
	std::atomic<uint64_t> stale{0};
};

Totals &totals()
{
	static Totals *t = new Totals;
	return *t;
}

// A report is due within a minute of the first change since the last (docs/conventions.md: a
// summary at most once a minute).
std::atomic<bool> gReportDue{false};
const int64_t kReportNs = 60ll * 1000 * 1000 * 1000;

void report(void *)
{
	gReportDue.store(false);
	const RgfxShadowCounts c = rgfxShadowCounts();
	const unsigned w = RgfxShadowCounts::kWritable, r = RgfxShadowCounts::kReadOnly;
	// The process's id and name are the log's own.
	os_log_info(rgfxLog(),
	            "RGFX: memory shadows, totals: writable: %llu commits, %llu write-backs, %llu "
	            "KiB synced, %.3f ms; read-only: %llu commits, %llu KiB copied whole, %.3f ms; "
	            "made for a shared line: %llu of %llu KiB, and %llu longer than 64 KiB of %llu KiB; "
	            "%llu uses beside a write in flight through another",
	            (unsigned long long)c.commits[w], (unsigned long long)c.writeBacks,
	            (unsigned long long)(c.bytes[w] / 1024), c.ns[w] / 1e6,
	            (unsigned long long)c.commits[r], (unsigned long long)(c.bytes[r] / 1024),
	            c.ns[r] / 1e6, (unsigned long long)c.lines[0],
	            (unsigned long long)(c.lineBytes[0] / 1024), (unsigned long long)c.lines[1],
	            (unsigned long long)(c.lineBytes[1] / 1024), (unsigned long long)c.stale);
}

} // namespace

bool rgfxSharesALine(const void *memory, size_t length)
{
	if (reinterpret_cast<uintptr_t>(memory) % kRgfxWrittenLine != 0)
		return true;
	if (length % kRgfxWrittenLine == 0)
		return false;
	return length <= kRgfxSmallNoCopy ||
	       !rgfxLastLineIsItsBlocks(length, malloc_size(memory), malloc_good_size(length));
}

RgfxHeldPages::RgfxHeldPages(const void *memory, size_t length, bool writable)
    : m_bytes(static_cast<uint8_t *>(const_cast<void *>(memory)))
{
	if (length == 0)
		return;
	const mach_vm_address_t page = vm_page_size;
	const mach_vm_address_t at = reinterpret_cast<uintptr_t>(memory);
	const mach_vm_address_t first = at & ~(page - 1);
	const mach_vm_size_t size = ((at + length + page - 1) & ~(page - 1)) - first;
	mach_vm_address_t base = 0;
	vm_prot_t current = VM_PROT_NONE, most = VM_PROT_NONE;
	kern_return_t kr = mach_vm_remap(mach_task_self(), &base, size, 0, VM_FLAGS_ANYWHERE,
	                                 mach_task_self(), first, /* copy = */ FALSE, &current, &most,
	                                 VM_INHERIT_NONE);
	// It has the protections of the app's mapping, `current` those that every region of it has.
	const vm_prot_t needed = writable ? VM_PROT_READ | VM_PROT_WRITE : VM_PROT_READ;
	if (kr == KERN_SUCCESS && (current & needed) != needed) {
		munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(base)), size);
		kr = KERN_PROTECTION_FAILURE;
	}
	if (kr != KERN_SUCCESS) {
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true))
			os_log(rgfxLog(),
			       "RGFX: %zu bytes under a no-copy buffer are not mapped again (error %d): the "
			       "buffer reads them at the program's address (the process's first)",
			       length, kr);
		return;
	}
	m_base = base;
	m_mapped = size;
	m_bytes = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(base + (at - first)));
}

void RgfxHeldPages::enter()
{
	if (m_entered)
		return;
	m_entered = true;
	// Where the kernel makes none, the faults do.
	if (m_mapped != 0)
		(void)madvise(reinterpret_cast<void *>(static_cast<uintptr_t>(m_base)), m_mapped,
		              MADV_WILLNEED);
}

RgfxHeldPages::~RgfxHeldPages()
{
	if (m_mapped != 0)
		munmap(reinterpret_cast<void *>(static_cast<uintptr_t>(m_base)), m_mapped);
}

void rgfxShadowsNote(const RgfxShadowCounts &delta)
{
	Totals &t = totals();
	for (unsigned k = 0; k < RgfxShadowCounts::kKinds; k++) {
		t.commits[k] += delta.commits[k];
		t.bytes[k] += delta.bytes[k];
		t.ns[k] += delta.ns[k];
	}
	t.writeBacks += delta.writeBacks;
	t.stale += delta.stale;
	for (unsigned k = 0; k < 2; k++) {
		t.lines[k] += delta.lines[k];
		t.lineBytes[k] += delta.lineBytes[k];
	}
	bool due = false;
	if (gReportDue.compare_exchange_strong(due, true))
		dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, kReportNs),
		                 dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), nullptr, &report);
}

RgfxShadowCounts rgfxShadowCounts()
{
	Totals &t = totals();
	RgfxShadowCounts c = {};
	for (unsigned k = 0; k < RgfxShadowCounts::kKinds; k++) {
		c.commits[k] = t.commits[k];
		c.bytes[k] = t.bytes[k];
		c.ns[k] = t.ns[k];
	}
	c.writeBacks = t.writeBacks;
	c.stale = t.stale;
	for (unsigned k = 0; k < 2; k++) {
		c.lines[k] = t.lines[k];
		c.lineBytes[k] = t.lineBytes[k];
	}
	return c;
}
