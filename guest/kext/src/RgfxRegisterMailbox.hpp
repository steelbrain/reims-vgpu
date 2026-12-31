/*
 * RgfxRegisterMailbox: BAR 0 where it is RAM rather than the device's registers, as on VMware,
 * whose hypervisor maps no device of a host process's into the guest but whose host shares the
 * guest's RAM. The IOPCIDevice that stands for the device there says so with the property
 * kRgfxMailboxProperty; its BAR 0 is a page of RAM the guest and the host both reach, and each
 * register access is a request in one of the page's slots, which the host carries out on the
 * device (rvg_graphics_device_mmio_read and _write_taking) and answers. A thread's accesses keep
 * their order, each waiting for its answer, as a read or a non-posted write of MMIO does; the
 * host takes the slots of several threads as it finds them.
 *
 * The page's other side is the VMware port's, https://github.com/sonyps5201314/VMware-vGPU: its
 * kext guest/vmware-pci publishes that IOPCIDevice and steps the guest's half of the page, and its
 * host/reims-vmware-host serves it (src/mailbox.rs).
 *
 * Free of the kernel's headers but for the clock, so the native test
 * (tests/register_mailbox_test.cpp) builds the slots' protocol as the kext does.
 *
 * The page (all little-endian u32):
 *   0     magic, RGFX_MAILBOX_MAGIC once the host serves the page, else anything
 *   4     version, RGFX_MAILBOX_VERSION
 *   8     the host's epoch: a new value at each host start
 *   12    pending interrupt vectors, bit v for vector v: the host sets bits, the guest takes them
 *   16    RGFX_MAILBOX_GUEST_MAGIC while the guest waits for the host, else anything
 *   20    the guest's heartbeat: a count the guest steps while it waits for the host
 *   24    the epoch the guest's device was published for, 0 while it has none yet,
 *         RGFX_MAILBOX_SERVED_SPENT once it was taken away, and RGFX_MAILBOX_SERVED_LATE where
 *         the guest found no host before its WindowServer started (the guest's)
 *   28    the host's heartbeat: a count the host steps while it serves the page
 *   32    how long, in microseconds, the guest's thread that takes the pending vectors spins on
 *         them after it took some, before it sleeps (0: it sleeps at once): the host's, which it
 *         may change while it serves. A guest's sleep ends on its timer, whose tick may be far
 *         longer than the host's answer (about 0.5 ms on VMware on Windows)
 *   64    RGFX_MAILBOX_SLOTS slots of RGFX_MAILBOX_SLOT_SIZE bytes: state, op, offset, value
 *
 * The page and the region behind it are RAM the guest's firmware set aside: until then they are
 * the guest's own memory. So the host writes nothing there, and makes no region there, before
 * it has seen the guest's heartbeat step under the guest's magic, which only a guest that set
 * them aside writes; bytes an earlier boot left behind do not step. The guest clears the magic
 * at its start, so a magic another boot's host left is never taken for a host serving this one,
 * and steps the heartbeat for as long as it runs, so a host started later finds it. A host that
 * finds its magic gone takes it as the guest's restart: it lets the device go, and makes a new
 * one once the heartbeat steps again.
 *
 * The device a guest publishes lives as long as the host's epoch it was published for. The guest
 * takes it away, as a device pulled out, when the host's magic goes (the host stopped), when the
 * epoch changes, or when the host's heartbeat stands still for RGFX_MAILBOX_HOST_GONE_NS (the
 * host died); once its drivers have stopped it writes RGFX_MAILBOX_SERVED_SPENT at offset 24.
 * It publishes no other device until it restarts: the kext drives one device a boot, its state
 * kept for the kernel's life (RgfxAcceleratorContexts.cpp). A host that starts over a page whose
 * magic is still there (its predecessor died) clears the magic, waits for offset 24 to leave
 * the epoch it read there, and serves only while it reads 0; a host whose guest took the device
 * away lets its device go and waits for the guest's restart, which writes 0.
 *
 * A guest publishes the device only for a host it found before its WindowServer started: one
 * whose WindowServer runs writes RGFX_MAILBOX_SERVED_LATE at offset 24 instead, and publishes
 * none until it restarts, as for a device taken away. macOS's WindowServer takes a GPU that
 * arrives while it runs, at the login window as on the desktop, as a fatal error (macOS 26.7.3:
 * an assertion on its display presents), which a QEMU guest, whose device is there from its
 * first instruction, never meets. A host that reads it lets any device it made go and waits for
 * the guest's restart.
 *
 * A slot's state moves FREE -> CLAIMED (the guest, which then writes op, offset and value) ->
 * POSTED (the guest) -> BUSY (the host, as it takes it) -> DONE (the host, with a read's answer
 * in value) -> FREE (the guest, once it read the value). A guest that has waited past
 * RGFX_MAILBOX_TIMEOUT_NS for a POSTED slot, or sees the host's magic go, takes it back
 * (POSTED -> FREE): a read then answers all ones, as a read nothing answers does on PCI, and a
 * write is dropped. A BUSY slot is waited for however long the host takes: a STATUS write of 0
 * waits for the GPU's work. A slot the guest finds FREE or CLAIMED while it waits was cleared by a
 * host that started over the page: the access answers all ones at once.
 */

#ifndef RGFX_REGISTER_MAILBOX_HPP
#define RGFX_REGISTER_MAILBOX_HPP

#ifdef KERNEL
#include <kern/clock.h>
#endif
#include <stdint.h>

#define RGFX_MAILBOX_MAGIC 0x574D5652u /* "RVMW" */
#define RGFX_MAILBOX_VERSION 1u
#define RGFX_MAILBOX_MAGIC_OFFSET 0u
#define RGFX_MAILBOX_VERSION_OFFSET 4u
#define RGFX_MAILBOX_EPOCH_OFFSET 8u
#define RGFX_MAILBOX_PENDING_OFFSET 12u
#define RGFX_MAILBOX_GUEST_MAGIC 0x474D5652u /* "RVMG" */
#define RGFX_MAILBOX_GUEST_OFFSET 16u
#define RGFX_MAILBOX_HEARTBEAT_OFFSET 20u
#define RGFX_MAILBOX_SERVED_OFFSET 24u
#define RGFX_MAILBOX_SERVED_SPENT 0xffffffffu
#define RGFX_MAILBOX_SERVED_LATE 0xfffffffeu
#define RGFX_MAILBOX_HOST_BEAT_OFFSET 28u
#define RGFX_MAILBOX_SPIN_OFFSET 32u
#define RGFX_MAILBOX_SLOTS_OFFSET 64u
#define RGFX_MAILBOX_SLOT_SIZE 16u
#define RGFX_MAILBOX_SLOTS 32u
#define RGFX_MAILBOX_TIMEOUT_NS 2000000000ull
#define RGFX_MAILBOX_HOST_GONE_NS 5000000000ull

/* Where the host offers VMware's backdoor in place of the slots: when the field's high 16 bits are
 * RGFX_MAILBOX_BACKDOOR_READY, its low 16 bits are a backdoor command, and a register access is one
 * port read, which the host's handler carries out on this vCPU's thread, with no slot and no host
 * that polls (the port's src/vmx.rs). The field is 0 where the host has no such handler: the guest
 * then uses the slots, which every host serves. */
#define RGFX_MAILBOX_BACKDOOR_OFFSET 40u
#define RGFX_MAILBOX_BACKDOOR_READY 0x4244u /* "BD" in the field's high 16 bits */

/* The command's protocol. In: eax = magic, ecx's low 16 bits = the command, its high 16 = the op,
 * ebx = the register's offset, esi = a write's value; `in eax, dx` with dx = the port. Out: eax = a
 * read's value, ebx = RGFX_BDOOR_STATUS_PREFIX | a status code. A command no handler has leaves ebx
 * as it was, so the prefix tells the handler's answer from none. */
#define RGFX_BDOOR_MAGIC 0x564D5868u
#define RGFX_BDOOR_PORT 0x5658u
#define RGFX_BDOOR_OP_READ 0u
#define RGFX_BDOOR_OP_WRITE 1u
#define RGFX_BDOOR_OP_POLL 2u
#define RGFX_BDOOR_OP_HELLO 3u
#define RGFX_BDOOR_STATUS_PREFIX 0x52564D00u
#define RGFX_BDOOR_STATUS_MASK 0xFFFFFF00u
#define RGFX_BDOOR_ST_OK 0u
#define RGFX_BDOOR_ST_DEFERRED 1u

enum : uint32_t {
	kRgfxSlotFree = 0,
	kRgfxSlotClaimed = 1,
	kRgfxSlotPosted = 2,
	kRgfxSlotBusy = 3,
	kRgfxSlotDone = 4,
};

enum : uint32_t {
	kRgfxMailboxRead = 0,
	kRgfxMailboxWrite = 1,
};

/* The IOPCIDevice property that says BAR 0 is the mailbox page. */
#define kRgfxMailboxProperty "RgfxRegisterMailbox"

static inline void rgfxMailboxPause()
{
#if defined(__x86_64__)
	__builtin_ia32_pause();
#else
	__asm__ volatile("yield");
#endif
}

/* One register access through a slot of `page`: it takes a free slot, posts the access in it, and
 * waits for the host's answer. `late` says whether the access has waited past
 * RGFX_MAILBOX_TIMEOUT_NS. */
template <typename Late>
static inline uint32_t rgfxMailboxSlotAccess(volatile uint8_t *page, uint32_t op, uint32_t offset,
                                             uint32_t value, Late late)
{
	const volatile uint32_t *magic =
	    reinterpret_cast<const volatile uint32_t *>(page + RGFX_MAILBOX_MAGIC_OFFSET);
	for (;;) {
		for (uint32_t i = 0; i < RGFX_MAILBOX_SLOTS; i++) {
			volatile uint32_t *slot = reinterpret_cast<volatile uint32_t *>(
			    page + RGFX_MAILBOX_SLOTS_OFFSET + i * RGFX_MAILBOX_SLOT_SIZE);
			uint32_t expected = kRgfxSlotFree;
			if (!__atomic_compare_exchange_n(slot, &expected, kRgfxSlotClaimed, false,
			                                 __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
				continue;
			slot[1] = op;
			slot[2] = offset;
			slot[3] = value;
			__atomic_store_n(slot, kRgfxSlotPosted, __ATOMIC_RELEASE);
			for (;;) {
				const uint32_t state = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
				if (state == kRgfxSlotDone) {
					const uint32_t answer = slot[3];
					__atomic_store_n(slot, kRgfxSlotFree, __ATOMIC_RELEASE);
					return answer;
				}
				if (state == kRgfxSlotPosted &&
				    (late() || __atomic_load_n(magic, __ATOMIC_ACQUIRE) != RGFX_MAILBOX_MAGIC)) {
					expected = kRgfxSlotPosted;
					if (__atomic_compare_exchange_n(slot, &expected, kRgfxSlotFree, false,
					                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
						return 0xffffffffu;
				}
				if (state != kRgfxSlotPosted && state != kRgfxSlotBusy)
					return 0xffffffffu;
				rgfxMailboxPause();
			}
		}
		if (late())
			return 0xffffffffu;
		rgfxMailboxPause();
	}
}

#if defined(KERNEL)
#if defined(__x86_64__)
/* A backdoor command's registers. The compiler keeps %rbx for itself on macOS, so the port read
 * takes and leaves them in this struct, %rbx saved on the stack around it, as open-vm-tools'
 * Backdoor_InOut does (lib/backdoor/backdoorGcc64.c). 64 bits each, for movq; the protocol is in
 * the low 32. */
typedef struct {
	uint64_t rax, rbx, rcx, rdx, rsi;
} RgfxBackdoorRegs;

static inline void rgfxBackdoorInOut(RgfxBackdoorRegs *r)
{
	uint64_t dummy;
	__asm__ __volatile__("pushq %%rbx"           "\n\t"
	                     "pushq %%rax"           "\n\t"
	                     "movq 32(%%rax), %%rsi" "\n\t"
	                     "movq 24(%%rax), %%rdx" "\n\t"
	                     "movq 16(%%rax), %%rcx" "\n\t"
	                     "movq  8(%%rax), %%rbx" "\n\t"
	                     "movq   (%%rax), %%rax" "\n\t"
	                     "inl %%dx, %%eax"       "\n\t" /* NB: there is no inq */
	                     "xchgq %%rax, (%%rsp)"  "\n\t"
	                     "movq %%rsi, 32(%%rax)" "\n\t"
	                     "movq %%rdx, 24(%%rax)" "\n\t"
	                     "movq %%rcx, 16(%%rax)" "\n\t"
	                     "movq %%rbx,  8(%%rax)" "\n\t"
	                     "popq          (%%rax)" "\n\t"
	                     "popq %%rbx"            "\n\t"
	                     : "=a"(dummy)
	                     : "0"(r)
	                     : "rcx", "rdx", "rsi", "memory");
}

/* One backdoor command: its eax, and its ebx in `*status`, which is the prefix and a status code
 * where the handler ran. */
static inline uint32_t rgfxBackdoorCall(uint32_t cmd, uint32_t op, uint32_t offset, uint32_t value,
                                        uint32_t *status)
{
	RgfxBackdoorRegs r;
	r.rax = RGFX_BDOOR_MAGIC;
	r.rbx = offset;
	r.rcx = (op << 16) | (cmd & 0xFFFFu);
	r.rdx = RGFX_BDOOR_PORT;
	r.rsi = value;
	rgfxBackdoorInOut(&r);
	*status = static_cast<uint32_t>(r.rbx);
	return static_cast<uint32_t>(r.rax);
}

/* A register access over the backdoor: a read's value in `*out`, 0 for a write's. False where no
 * handler answered, as the host goes: the caller takes a slot instead. The host defers a STATUS
 * write of 0 to a thread of its own and answers DEFERRED, and the guest asks until it is done, as
 * it waits on a BUSY slot. */
static inline bool rgfxBackdoorAccess(uint32_t cmd, uint32_t op, uint32_t offset, uint32_t value,
                                      uint32_t *out)
{
	uint32_t status = 0;
	uint32_t answer = rgfxBackdoorCall(cmd, op, offset, value, &status);
	if ((status & RGFX_BDOOR_STATUS_MASK) != RGFX_BDOOR_STATUS_PREFIX)
		return false;
	while ((status & 0xFFu) == RGFX_BDOOR_ST_DEFERRED) {
		rgfxMailboxPause();
		answer = rgfxBackdoorCall(cmd, RGFX_BDOOR_OP_POLL, 0, 0, &status);
		if ((status & RGFX_BDOOR_STATUS_MASK) != RGFX_BDOOR_STATUS_PREFIX)
			return false;
	}
	*out = op == RGFX_BDOOR_OP_WRITE ? 0u : answer;
	return true;
}
#endif /* __x86_64__ */

/* One register access through the mailbox page `page` (rgfxMailboxRead/Write below). */
static inline uint32_t rgfxMailboxAccess(volatile uint8_t *page, uint32_t op, uint32_t offset,
                                         uint32_t value)
{
	const volatile uint32_t *words = reinterpret_cast<const volatile uint32_t *>(page);
	if (__atomic_load_n(&words[RGFX_MAILBOX_MAGIC_OFFSET / 4], __ATOMIC_ACQUIRE) !=
	    RGFX_MAILBOX_MAGIC)
		return 0xffffffffu;
#if defined(__x86_64__)
	/* The offer is one host's: a new host clears it, and offers its own once it serves. */
	const uint32_t offer =
	    __atomic_load_n(&words[RGFX_MAILBOX_BACKDOOR_OFFSET / 4], __ATOMIC_ACQUIRE);
	if ((offer >> 16) == RGFX_MAILBOX_BACKDOOR_READY) {
		const uint32_t asked =
		    op == kRgfxMailboxWrite ? RGFX_BDOOR_OP_WRITE : RGFX_BDOOR_OP_READ;
		uint32_t out = 0xffffffffu;
		if (rgfxBackdoorAccess(offer & 0xFFFFu, asked, offset, value, &out))
			return out;
	}
#endif
	uint64_t timeout = 0;
	nanoseconds_to_absolutetime(RGFX_MAILBOX_TIMEOUT_NS, &timeout);
	const uint64_t deadline = mach_absolute_time() + timeout;
	return rgfxMailboxSlotAccess(page, op, offset, value,
	                             [deadline] { return mach_absolute_time() > deadline; });
}

static inline uint32_t rgfxMailboxRead(volatile uint8_t *page, uint32_t offset)
{
	return rgfxMailboxAccess(page, kRgfxMailboxRead, offset, 0);
}

static inline void rgfxMailboxWrite(volatile uint8_t *page, uint32_t offset, uint32_t value)
{
	rgfxMailboxAccess(page, kRgfxMailboxWrite, offset, value);
}
#endif /* KERNEL */

#endif /* RGFX_REGISTER_MAILBOX_HPP */
