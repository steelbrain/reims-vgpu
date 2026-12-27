// RgfxFeatures: the device's feature bits as the kext negotiates them (design.md, "The wire's
// version").
//
// The host offers its bits in FEATURES_LO and FEATURES_HI. Bits 0 to 2 need no answer: the host
// acts on them as it offers them, and the kext and the bundle use them where offered. From bit 3,
// the host acts on a bit only where the guest's driver took it: the framebuffer writes
// DRIVER_FEATURES_LO and _HI after its reset and before DRIVER_READY with the bits the kext and its
// bundle carry out, masked by the offer, and reads back the ones the host took. What each bit means
// is the wire header's own (reims_graphics_wire.h, RGFX_FEATURE_*); here is which kext takes it:
//  - both take kRgfxCarriedFeatures' bits but these;
//  - the arm64e kext alone (RGFX_GUEST_ARM64) takes PAGES_16K, as its kernel's pages are 16 KiB,
//    and CURSOR_COLOR, as an x86-64 guest gives its cursor no ICC chain. A host whose page is
//    16 KiB shows its features over guest RAM only once PAGES_16K is taken (design.md, "Negotiated
//    features"), so the framebuffer writes it alone first (rgfxDriverFeaturesFirst), reads the
//    offer again, and then writes both halves from that offer;
//  - the x86-64 kext alone takes DISPLAY_POWER, as an arm64 guest has no display wrangler;
//  - the arm64e kext takes MULTI_DISPLAY, and POINTER_OVER and DISPLAY_BOUNDS, which go with it,
//    only where the firmware placed a node under /arm-io for display 1 as well as display 0
//    (rgfxDriverFeatures' `mobileNodes`): a process waits for a service of each display node it
//    counts, and counts nodes before the kext can add any (design.md, "Multiple displays").
//
// The accelerator answers the bundle's Features call with the feature word (rgfxFeatureWord), and
// grants a queue's flags (kRgfxAccelMethodQueueCreate's seventh input) only where their feature
// was taken (rgfxQueueFlagsGranted). RGFX_QUEUE_UNSHARED is never granted to a process that asks
// for it: the kext alone sets it, from the kernel's own view of the client's task. Nor is
// RGFX_QUEUE_COUNT: the kext sets it with the count of the create's eighth input where it took
// QUEUE_COUNT of feature bits 64 to 95 (rgfxQueueTail).
//
// Header-only and free of the kernel's headers, so its native test (tests/features_test.cpp)
// builds it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_FEATURES_HPP_
#define RGFX_FEATURES_HPP_

#include "reims_graphics_wire.h"

#ifndef RGFX_GUEST_ARM64
#define RGFX_GUEST_ARM64 0
#endif

// The bits the host acts on as it offers them, with no write: bits 0 to 2.
constexpr uint64_t kRgfxOfferedFeatures =
    RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_CB_SUBMITTED;

// The bits from bit 3 the kext and its bundle carry out, which the framebuffer writes to
// DRIVER_FEATURES where the host offers them.
constexpr uint64_t kRgfxCarriedFeatures =
    RGFX_FEATURE_QUIET_SCHEDULED | RGFX_FEATURE_QUEUE_BARRIER | RGFX_FEATURE_PAGES_BUFFERS |
    RGFX_FEATURE_SURFACE_ORDER | RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS |
    RGFX_FEATURE_UNSHARED_QUEUES | RGFX_FEATURE_SUBMIT_ROOM | RGFX_FEATURE_ICB_SLOTS |
    RGFX_FEATURE_COMMIT_ORDER | RGFX_FEATURE_SURFACE_DEFERRED | RGFX_FEATURE_HOST_TIME |
    RGFX_FEATURE_MANAGED_TEXTURE_SLABS | RGFX_FEATURE_MANAGED_BUFFER_SLABS |
    RGFX_FEATURE_SMALL_ID_CHUNKS | RGFX_FEATURE_DISPLAY_COLOR | RGFX_FEATURE_MESH_PIPELINES |
    RGFX_FEATURE_SHARED_EVENT_NAMES | RGFX_FEATURE_OPENCL_MODE |
    RGFX_FEATURE_PRIVATE_RENDER_STATE | RGFX_FEATURE_UNCHANGING_PAGES |
    RGFX_FEATURE_SURFACE_DEFERRED_CARRY | RGFX_FEATURE_SCHEDULED_ASK |
    RGFX_FEATURE_DISPLAY_SCALE | RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA | RGFX_FEATURE_RATE_MAPS |
    RGFX_FEATURE_FUNCTION_POINTERS | RGFX_FEATURE_DYNAMIC_LIBRARIES |
    RGFX_FEATURE_PIPELINE_KEYS | RGFX_FEATURE_ICB_SLOTS_IN_PAGES |
    RGFX_FEATURE_DOORBELL_ASKS | RGFX_FEATURE_GUEST_TIMES |
    RGFX_FEATURE_READ_ONLY_PAGES | RGFX_FEATURE_DOORBELL_PAGES | RGFX_FEATURE_POINTER_MOTION |
    RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER | RGFX_FEATURE_DISPLAY_BOUNDS |
    RGFX_FEATURE_UPLOADS_WRITTEN | RGFX_FEATURE_BUFFER_ESCAPED | RGFX_FEATURE_SURFACE_REFILL |
    RGFX_FEATURE_VT_MESSAGES | RGFX_FEATURE_VT_RING |
    (RGFX_GUEST_ARM64 ? RGFX_FEATURE_PAGES_16K | RGFX_FEATURE_CURSOR_COLOR
                      : RGFX_FEATURE_DISPLAY_POWER) |
    RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES | RGFX_FEATURE_PRIVATE_BLOCKS |
    RGFX_FEATURE_IMPORT_ADDRESSES | RGFX_FEATURE_IMPORT_ADDRESSES_LATER |
    RGFX_FEATURE_SURFACE_CACHE_EVERY | RGFX_FEATURE_MANAGED_AT_COPY;

// What the framebuffer writes to DRIVER_FEATURES, given the host's offer and, on arm64, the
// displays whose node the firmware placed under /arm-io, counted from display 0 (`mobileNodes`):
// MULTI_DISPLAY, and POINTER_OVER and DISPLAY_BOUNDS, which mean nothing without it, only where
// display 1 has one too. The x86-64 kext reads no nodes.
inline uint64_t rgfxDriverFeatures(uint64_t offered, uint32_t mobileNodes = RGFX_DISPLAYS_MAX)
{
	uint64_t carried = kRgfxCarriedFeatures;
	if (RGFX_GUEST_ARM64 && mobileNodes < 2)
		carried &= ~static_cast<uint64_t>(RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER |
		                                  RGFX_FEATURE_DISPLAY_BOUNDS);
	return offered & carried;
}

// What the framebuffer writes to DRIVER_FEATURES_HI before it reads the offer again, given the
// host's first offer: PAGES_16K where the kext carries it (the arm64e kext) and the host offers
// it, else nothing, and the offer is read once.
inline uint64_t rgfxDriverFeaturesFirst(uint64_t offered)
{
	return offered & kRgfxCarriedFeatures & RGFX_FEATURE_PAGES_16K;
}

// The feature word the bundle works by: bits 0 to 2 as offered, and from bit 3 the ones the host
// took (DRIVER_FEATURES read back), of those the kext carries out.
inline uint64_t rgfxFeatureWord(uint64_t offered, uint64_t taken)
{
	return (offered & kRgfxOfferedFeatures) | (taken & kRgfxCarriedFeatures);
}

// The accelerator's copy of the feature word, as each read of the word from the device's registers is
// four exits to the host, and the word is asked at each block of pages a process wires. It is kept as
// the first context opens, which the framebuffer's take precedes, and until then each ask reads
// the registers (`read`). The host fixes the bits it took as the framebuffer says the driver is
// ready, and clears them at a reset alone, which the guest starts again from. Bits 0 to 2 are the
// host's offer, which another host may make otherwise after a suspension: kept again at RESUMED
// (an x86-64 guest's; the accelerator holds bits 0 and 1 from the first context's open on
// either guest). A GPU the host lost changes no feature.
class RgfxFeatureWordCopy {
public:
	template <typename Read> uint64_t get(Read read) const
	{
		if (__atomic_load_n(&kept_, __ATOMIC_ACQUIRE))
			return __atomic_load_n(&word_, __ATOMIC_RELAXED);
		return read();
	}
	void keep(uint64_t word)
	{
		__atomic_store_n(&word_, word, __ATOMIC_RELAXED);
		__atomic_store_n(&kept_, true, __ATOMIC_RELEASE);
	}
	bool kept() const { return __atomic_load_n(&kept_, __ATOMIC_ACQUIRE); }

private:
	uint64_t word_ = 0;
	bool kept_ = false;
};

// The flags of `wanted` (RGFX_QUEUE_*) a queue gets, given the feature word: each one whose
// feature was taken. A queue granted none is created without the flags tail.
inline uint32_t rgfxQueueFlagsGranted(uint32_t wanted, uint64_t word)
{
	uint32_t allowed = 0;
	if (word & RGFX_FEATURE_QUIET_SCHEDULED)
		allowed |= RGFX_QUEUE_QUIET_SCHEDULED;
	return wanted & allowed;
}

// The flags a queue's QUEUE_CREATE carries: those `granted` to its process
// (rgfxQueueFlagsGranted), and RGFX_QUEUE_UNSHARED for a queue of WindowServer's (`windowServer`,
// the client's task as initWithTask found it) where the feature word holds UNSHARED_QUEUES. A
// host that does not offer the feature never sees the flag, and a create with no flag goes
// without the tail.
inline uint32_t rgfxQueueFlagsSent(uint32_t granted, bool windowServer, uint64_t word)
{
	if (windowServer && (word & RGFX_FEATURE_UNSHARED_QUEUES))
		granted |= RGFX_QUEUE_UNSHARED;
	return granted;
}

// The tail a queue's QUEUE_CREATE carries: `flags` (rgfxQueueFlagsSent), and RGFX_QUEUE_COUNT with
// `count`, the count of command buffers the bundle holds the queue to (its maxCommandBufferCount,
// kRgfxAccelMethodQueueCreate's eighth input), where the kext took QUEUE_COUNT (`takenExt`,
// DRIVER_FEATURES_EXT as it reads, RgfxSurfaceHold.hpp) and the bundle sent a count, 1 or more:
// the host's queue then holds that many and its own command buffers besides, so no begin of the
// queue's waits there. Else no count: a host that does not offer the feature never sees the flag,
// and a tail of no flag is not sent (openQueue).
inline RgfxQueueCreateFlags rgfxQueueTail(uint32_t flags, uint32_t takenExt, uint32_t count)
{
	RgfxQueueCreateFlags tail = {};
	tail.flags = flags;
	if ((takenExt & RGFX_FEATURE_EXT_QUEUE_COUNT) != 0 && count != 0) {
		tail.flags |= RGFX_QUEUE_COUNT;
		tail.max_command_buffer_count = count;
	}
	return tail;
}

#endif // RGFX_FEATURES_HPP_
