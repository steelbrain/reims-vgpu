/*
 * RgfxAccelerator: the reims-graphics device's Metal accelerator for x86-64 macOS
 * guests (docs/graphics-kext/design.md, "Stage 3 guest stack"). It is a SECOND
 * IOService on the same PCI device as the Stage-2 framebuffer (ReimsGraphics):
 * the framebuffer matches in category IOFramebuffer, this matches in category
 * IOAccelerator, and both are children of the one IOPCIDevice (the notes require
 * the accelerator and the framebuffer to share a provider).
 *
 * What it is for: Metal does not scan /Library/GPUBundles. It loads our guest GPU
 * bundle from two properties on THIS service's registry entry — MetalPluginName
 * (the bundle path) and MetalPluginClassName (the Obj-C class Metal instantiates as
 * the MTLDevice, RgfxMetalDevice) — which it finds because the service matches
 * IOServiceMatching("IOAccelerator") under IOMatchCategory IOAccelerator. start sets
 * those two keys, with the accelerator's other driver keys, on the entry before it
 * registers the service (RgfxAccelerator.cpp, setDriverKeys; stage3-apple-metal-iface.md
 * section 1). This service then exposes, over OUR protocol (not Apple's IOGPU
 * user-client ABI), the two things the bundle's transport needs:
 *   - the process's part of the device's BAR-2 region, mapped into the Metal client's
 *     task in its window (RgfxAcceleratorUserClient.hpp), so the bundle's RgfxRegion /
 *     RgfxRingWriter write into real device memory, and
 *   - the doorbell: a write of a ring id to RGFX_REG_DOORBELL in BAR 0, to wake the
 *     host's consumer of a queue's submission ring (ringDoorbell, reached from the
 *     user client's external method).
 *
 * ========================= BOOT-GATED DECISION (UNKNOWN #1) =========================
 * BASE CLASS / KERNEL FAMILY. stage3-apple-metal-iface.md section 3 and
 * docs/graphics-kext/design.md Decided 15 record that our guest runs the ported
 * IOGPUFamily stack, that IOAcceleratorFamily2 cannot start in a kernel where
 * IOGPUFamily runs, and that our accelerator therefore aligns with IOGPU. The exact
 * IOGPU kernel base class (an IOGPU, itself an IOAccelerator) and its submission /
 * allocation user-client ABI are Apple-private and are NOT in the macOS SDK or the
 * KDK, so they cannot be subclassed off the guest — only a guest boot + IORegistry +
 * user-client trace settles them (notes UNKNOWN #1; design.md Open).
 *
 * This scaffold subclasses the base the SDK DOES expose, IOAccelerator
 * (IOKit/graphics/IOAccelerator.h), which is what Metal's IOServiceMatching(
 * "IOAccelerator") enumeration matches. That is enough to publish the Metal
 * discovery keys and to stand up OUR own region-map + doorbell user client, which is
 * all that compiles offline. On the guest the base very likely becomes the IOGPU
 * family class; the Metal keys, the PCI match, and our user-client protocol below are
 * expected to carry over unchanged. DO NOT fabricate the IOGPU base or its selectors
 * here.
 * ===================================================================================
 *
 * Our own code; it names only SDK-public IOKit classes.
 */

#ifndef RGFX_ACCELERATOR_HPP_
#define RGFX_ACCELERATOR_HPP_

#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOAccelerator.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "RgfxBlockTable.hpp"
#include "RgfxDeferCarry.hpp"
#include "RgfxDeviceName.hpp"
#include "RgfxDoorbellPages.hpp"
#include "RgfxMemorySize.hpp"
#include "RgfxPat.hpp"
#include "RgfxPoolBlocks.hpp"
#include "RgfxRegionMapping.hpp"
#include "RgfxUserClientABI.hpp"
#include "reims_graphics_wire.h"

// OUR user-client protocol (not Apple's IOGPU ABI). The bundle's wire handshake opens the
// accelerator with IOServiceOpen(acceleratorPort, task, kRgfxAccelUserClientType, &connect),
// reads the device info (kRgfxAccelMethodDeviceInfo), opens its context and window
// (kRgfxAccelMethodOpenContext), and rings a ring's doorbell with
// IOConnectCallScalarMethod(kRgfxAccelMethodDoorbell, {ringId}).

// Our own user-client type (kRgfxAccelUserClientType), the selectors of our own protocol and
// the shared block header's CPU generation word are the bundle's too: RgfxUserClientABI.hpp.
// The IOAccel surface client, the public kIOAccelSurfaceClientType (RgfxSurfaceUserClient).
static const UInt32 kRgfxSurfaceUserClientType = 0;
// The type Apple's IOGPUMetalDevice base opens to build its device
// (RgfxAcceleratorUserClient::deviceMethod).
static const UInt32 kRgfxIOGPUDeviceUserClientType = 5;

// clientMemoryForType ids: the whole BAR-2 device region, which is refused
// (kIOReturnUnsupported): the region holds every process's blocks, the rings and the device
// page, and a process maps only its own part of it, in its window.
enum {
	kRgfxAccelMemoryRegion = 0,
};

// The doorbell's dispatch table (kRgfxAccelMethodDoorbell, RgfxUserClientABI.hpp): its one entry.
enum {
	kRgfxAccelMethodCount = 1,
};

// The kext's own features (kRgfxKextFeature*, RgfxUserClientABI.hpp) this kext carries out, the
// second word kRgfxAccelMethodFeatures answers: PagesBlock and PagesChunked, SubmitBatch, Submit's
// deferred and shared flags and TakeAnswers, OpenContext's span, shared events' ports and Alloc's
// write-combined part, where the region's write-combined mappings are ordinary memory
// (RgfxRegionMapping.hpp), SurfaceSeeds, which Features leaves out where IOSurface exports no
// unlock seed (rgfxSurfaceUnlockSeedExported), SubmitBatch's publish of a queue's ring,
// OpenContext's doorbell page, on x86-64 CpuPats (RgfxPat.hpp), ZeroedBlocks (RgfxBlockZero.hpp),
// Pool and PoolAddresses, which Features leaves out where the device has no pool (poolMemory),
// PrivateBlocks, ImportAddresses, UnchangingPages, SoleHolderPages, GpuTime, which Features
// leaves out before macOS 26 (rgfxGpuTimeRelease, RgfxGpuTime.hpp), QueueCount and
// SharedEventTokens. Each bit is set by the change that lands its call.
constexpr uint64_t kRgfxKextFeatureWord = kRgfxKextFeaturePagesBlock |
                                          kRgfxKextFeaturePagesChunked |
                                          kRgfxKextFeatureSubmitBatch |
                                          kRgfxKextFeatureQueuePublish |
                                          kRgfxKextFeatureDoorbellPage |
                                          kRgfxKextFeatureDeferredAnswers |
                                          kRgfxKextFeatureSharedPipelines |
                                          kRgfxKextFeatureContextSpan |
                                          kRgfxKextFeatureSharedEvents |
                                          kRgfxKextFeatureSurfaceSeeds |
                                          kRgfxKextFeatureRegionWriteCombined |
                                          kRgfxKextFeatureCpuPatsRead |
                                          kRgfxKextFeatureZeroedBlocks |
                                          kRgfxKextFeaturePool |
                                          kRgfxKextFeaturePoolAddresses |
                                          kRgfxKextFeaturePrivateBlocks |
                                          kRgfxKextFeatureImportAddresses |
                                          kRgfxKextFeatureUnchangingPages |
                                          kRgfxKextFeatureSoleHolderPages |
                                          kRgfxKextFeatureGpuTime |
                                          kRgfxKextFeatureQueueCount |
                                          kRgfxKextFeatureSharedEventTokens;

class RgfxAccelerator;
class RgfxAcceleratorUserClient;
struct RgfxSurfaceEntry;
// How a SURFACE_PAGES naming a block's pages ended (RgfxSurfaceBlocks.hpp).
enum RgfxPagesNaming : uint32_t;
class RgfxSurfaceUserClient;
class ReimsGraphics;

// A surface's shared block goes (RgfxAcceleratorContexts.cpp): its device cache's pending writes
// go, waking the locks waiting on them. Either of the cache and the IOSurface may be null. A
// cached block's surface stays cached until its BLOCK_RELEASE is answered where `releasing`
// (rgfxSurfaceCacheReleased), its locks waiting for the answer and its cache, its surface and its
// memory's wiring held until then; else it goes, or, where a lock is naming a deferred block's
// pages, goes once that attach is answered, which lets it go: the call waits for no host. True
// where the block's references of its device cache and IOSurface are the caller's to release,
// out of every lock of the kext's, the cache's first (the contexts' lock order,
// RgfxAcceleratorContexts.cpp); false where the cached state keeps them. A surface that goes
// takes the wiring of its memory with it, unless `wire` is given: that wiring is then the
// caller's (`*wire`, null where the surface was not cached, or its memory was never wired), to
// hand to a block the device may still map in place, or to unwire. The block is the one at
// `offset`: the surface's cached state is its cached block's alone, which another block of the
// surface leaves as it is (rgfxCacheBlockLetGo). `blockWired`: the block keeps a wire of the
// surface's pages of its own while it is in the table; decided in the same hold of the locks'
// state as the attach in flight, a block kept for good without one has that attach keep its
// pages' wiring for good (rgfxCacheLetGo).
bool rgfxSurfaceLocksForget(void *cache, void *surface, UInt64 offset, bool releasing,
                            bool blockWired, void **wire = nullptr);
// The surface `surface` of device cache `cache` (rgfxSurfaceLocksAttach), IOSurfaceID
// `surfaceId`, has its block at `offset` cached (RgfxSurfaceCaches.hpp), the block's header span
// and hold page mapped at `header`, which the kext keeps (and releases once the surface is cached
// no more) to write its CPU generation at `genOffset`, 0 from here, its hold word at
// `holdOffset` (rgfxSurfaceHoldFrom), 0 from here, and its clients at kRgfxSurfaceClientsOffset,
// its count now from here (rgfxCacheNoteClients). The surface's
// memory is wired until then. Where the surface's previous block is cached still, a let-go's
// attach of its pages in flight, waits for the answer first, as a lock does, with no deadline,
// ending at `accel`'s device's stop or the thread's abort; a previous block's release
// unanswered is the ask's to wait for (rgfxSurfaceCacheAwaitWriteBack), and goes on at once.
// False, `header` the caller's and the table as it was, where it cannot be.
bool rgfxSurfaceCacheAdd(RgfxAccelerator *accel, void *cache, void *surface, UInt64 offset,
                         uint32_t surfaceId, IOMemoryMap *header, UInt32 genOffset,
                         UInt64 holdOffset);
// Whether the pages of IOSurface `surface` are still to take a write-back: a cached block of it
// went, and the host copies its cache into them before it answers the block's release
// (rgfxCacheWritingBack). Takes the locks' lock alone, which may be under the contexts' lock.
bool rgfxSurfaceCacheWritingBack(OSObject *surface);
// The CPU locks so far that slept for their surface's block's release to be answered, and the
// longest of those waits in microseconds (RgfxReleaseLockWaits). Takes the locks' lock alone.
void rgfxSurfaceLocksReleaseWaits(uint64_t *count, uint64_t *mostUs);
// Waits, holding no lock of the kext's, until the pages of IOSurface `surface` took their
// write-back, with no deadline: the host answers the release once the buffers that used the
// cache have finished, behind its other work, a pipeline's compile among it. False where the
// wait ended first, at `accel`'s device's stop or the thread's abort (its process ending).
bool rgfxSurfaceCacheAwaitWriteBack(RgfxAccelerator *accel, OSObject *surface);
// The cached block at `offset` was held again by a process, which holds its surface: the
// surface's clients written into the block's header anew (rgfxCacheNoteClients). Takes the
// locks' lock alone.
void rgfxSurfaceCacheNoteClients(UInt64 offset);
// The cached surface of device cache `cache` has its block dormant (RgfxSurfaceBlocks.hpp), or
// held again: false where it is not cached, made empty (it does not sleep), or, held again,
// where it is to be let go. `*purgeable` where the surface is volatile.
bool rgfxSurfaceCacheSleep(void *cache, bool *purgeable);
bool rgfxSurfaceCacheWake(void *cache);
// The dormant cached block at `offset` is to be let go: its surface had no client left at its
// sleep (rgfxCacheUnclaimed). Takes the locks' lock alone.
void rgfxSurfaceCacheUnclaimed(UInt64 offset);
// Why the dormant cached block at `offset` is to be let go (a RgfxDormantCause), else
// kRgfxCacheKept; `*written` where a buffer wrote its cache since its last copy, `*purgeable`
// where its surface is volatile.
uint32_t rgfxSurfaceCacheLetGoOf(UInt64 offset, bool *written, bool *purgeable);
// How many surfaces' blocks went uncached as the table of cached surfaces had no room
// (kRgfxCachedMaxSurfaces). Takes the locks' lock alone.
UInt64 rgfxSurfaceCacheNoRoom();
// Whether the table of cached surfaces grows where it is full rather than leave a surface
// uncached: where the device caches every surface (RGFX_FEATURE_SURFACE_CACHE_EVERY), set at the
// first context's open. And how many times it grew. The second takes the locks' lock alone.
void rgfxSurfaceCacheSetGrows(bool grows);
UInt64 rgfxSurfaceCacheGrown();
// How many releases posted unheld (RGFX_BLOCK_RELEASE_UNHELD) and answered OK had their surface
// taken again by a process before the answer (rgfxCacheRetaken). Takes the locks' lock alone.
UInt64 rgfxSurfaceCacheRetaken();
// How the deferrals whose asks listed resident pages ended so far, each RgfxCarryOutcome's count
// in `counts`.
void rgfxSurfaceCacheCarries(UInt64 counts[kRgfxCarryOutcomes]);
// The flags of the BLOCK_RELEASE of the cached block at `offset`, its surface `surface`
// (rgfxSurfaceCacheReleasingSurface's), whose counts are read out of every lock and decided on
// under the locks' lock (rgfxCacheReleaseFlags). Takes the locks' lock alone.
uint32_t rgfxSurfaceCacheReleaseFlags(UInt64 offset, OSObject *surface);
// The surface of the cached block at `offset` whose BLOCK_RELEASE is posted (rgfxSurfaceLocksForget
// with `releasing`), retained for the caller, who releases it; `*written` where a buffer wrote
// its cache since its last copy. Null where no cached surface is releasing the block.
OSObject *rgfxSurfaceCacheReleasingSurface(UInt64 offset, bool *written);
// What a cached surface held for its block's release, taken out by rgfxSurfaceCacheReleased: its
// header's mapping, its device cache's reference, the surface's and its memory, and whether that
// memory is wired (a deferred block's whose pages were never named is not).
struct RgfxReleasedSurface {
	void *map;
	void *cache;
	void *surface;
	void *wire;
	bool wired;
	// The wire of the pages the block's deferral carried, where it still held it.
	void *carried;
};
// The BLOCK_RELEASE of the block at `offset` was answered: a cached surface releasing it is
// cached no more and its locks go on, what it held in `*gone`, for the caller to let go with
// rgfxSurfaceCacheLetGo out of the contexts' lock (all null where none was releasing the block).
// Takes the locks' lock alone, so the caller may hold the contexts' lock.
void rgfxSurfaceCacheReleased(UInt64 offset, RgfxReleasedSurface *gone);
// Lets go of what rgfxSurfaceCacheReleased took out: the mapping, the device cache's reference,
// then the surface's, then the memory's wiring. Under none of the kext's locks: a release may
// free the cache or the surface, which call back into the kext.
void rgfxSurfaceCacheLetGo(const RgfxReleasedSurface &gone);
// The CPU generation of the cached surface of IOSurfaceID `surfaceId`, for a present of it;
// false where it is not cached.
bool rgfxSurfaceCacheGeneration(uint32_t surfaceId, uint64_t *gen);
// Makes the device cache of the surface of ID `surfaceId` that `task` may see, whose memory holds
// the physical byte `phys` (a shared block's first), with the kext's control function: its
// IOSurface and its cache, each retained, or false. Under no lock of the kext's: it calls into
// IOSurface (the contexts' lock order, RgfxAcceleratorContexts.cpp).
bool rgfxSurfaceLocksAttach(RgfxAccelerator *accel, task_t task, uint32_t surfaceId, UInt64 phys,
                            void **surface, void **cache);
// The device raised its vector: the locks waiting for a surface look at the queues' completions
// again.
void rgfxSurfaceLocksWake();
// The locks waiting now on the GPU's writes or on a raised hold word (RgfxPassWanted.hpp): any
// context, the device vector's filter's at primary interrupt context among them.
uint32_t rgfxSurfaceLocksWaiting();
// The device stopped (ReimsGraphics::quiesce): every wait of the locks wakes, finds the device
// answering no more (RgfxAccelerator::deviceAnswers), and ends.
void rgfxSurfaceLocksStopped();
// The IOSurface of ID `surfaceId` that `task` may see, retained, or null. Under no lock of the
// kext's: it calls into IOSurface (the contexts' lock order, RgfxAcceleratorContexts.cpp).
OSObject *rgfxSurfaceLocksLookup(RgfxAccelerator *accel, task_t task, uint32_t surfaceId);
// IOSurfaceRoot, found at the first call (the accelerator ID of the kext's caches for CPU locks
// is its), or null where there is none. Under no lock of the kext's.
void *rgfxSurfaceLocksRoot(RgfxAccelerator *accel);
// The device stopped (RgfxSharedTextures.cpp): the host forgot every shared texture's and every
// token-named shared event's name at its reset, so the kext lets go of their tokens, on the
// sweeps' thread calls.
void rgfxSharedTexturesStopped();
// Whether this release's IOSurface exports its unlock seed (rgfxIOSurfaceUnlockSeed).
bool rgfxSurfaceUnlockSeedExported();
// The lock seed and the unlock seed of the IOSurface of ID `surfaceId` that `task` may see
// (kRgfxAccelMethodSurfaceSeeds): kIOReturnNotFound where it may see none, kIOReturnUnsupported
// where IOSurface exports no unlock seed. Under no lock of the kext's, as the lookup.
IOReturn rgfxSurfaceLocksSeeds(RgfxAccelerator *accel, task_t task, uint32_t surfaceId,
                               uint32_t *lockSeed, uint32_t *unlockSeed);
// Whether `task` maps `surface`'s memory from its first byte at `address`, `length` bytes of it
// or more: IOSurface's own mapping of it for the task's client, found, never made, and not wired.
bool rgfxSurfaceLocksMapsAt(OSObject *surface, task_t task, UInt64 address, UInt64 length);
// Whether `surface`'s memory, wired, is the `count` runs of `runs` from its first byte, over
// `length` bytes.
bool rgfxSurfaceLocksStartsAt(OSObject *surface, const RgfxPageRun *runs, UInt32 count,
                              UInt64 length);
struct RgfxSurfacePageCounts;
// What the kernel counts of `surface`'s pages, resident and compressed or paged out
// (RgfxSurfaceCaches.hpp), from the regions of a mapping of its memory in the kernel's map:
// counted only where its memory is a buffer the kernel allocated and those regions are exactly
// the mapping (rgfxRegionPageCounts). Takes no lock, so a caller may hold the surface's read-only
// lock across it.
RgfxSurfacePageCounts rgfxSurfaceLocksPageCounts(OSObject *surface);
// Whether `surface` reads fresh, to look at: its seed 0, its pages counted, none of them
// compressed or paged out, none resident or as many as `listed`, the pages the ask lists of them
// (rgfxDeferRead, RgfxDeferCarry.hpp; 0 for none), and its memory holding `length` bytes. Racy:
// the deferral's own read is rgfxSurfaceLocksDefer's. Called holding no lock of the kext's: its
// count makes a mapping, which may wait milliseconds.
bool rgfxSurfaceLocksFresh(OSObject *surface, UInt64 length, uint64_t listed);
// What rgfxSurfaceLocksDefer found.
enum RgfxDeferAnswer {
	// No device cache, or no state for it: the block is neither deferred nor cached.
	kRgfxDeferNoCache,
	// The cache made, the surface not fresh: the block's pages are named now, as any cached
	// block's, and rgfxSurfaceCacheSettle says so.
	kRgfxDeferStale,
	// The cache made, the surface fresh, or fresh but for the resident pages it carries: the host
	// is asked to defer the block, and rgfxSurfaceCacheSettle gives its answer, locks waiting for
	// it meanwhile.
	kRgfxDeferFresh,
};
// For the new deferred block at `offset` of surface `surface` (retained by its entry), IOSurfaceID
// `surfaceId`, made by context `context`, its holders mapping `size` bytes and the plane `length`:
// makes the surface's device cache with the kext's control function, and records the block
// cached and gating (RgfxSurfaceCaches.hpp), the block's header span and hold page mapped at
// `header` (its hold word at rgfxSurfaceHoldFrom(`size`)), which the table keeps, its memory retained but not wired; then reads whether the surface is fresh, under
// a read-only lock of it. Where the ask listed the surface's `resident` pages (null for none) and
// `task` maps the surface at `address`, a surface fresh but for those, proven
// (RgfxDeferCarry.hpp), is fresh too: their wire, prepared with no fault under the read, is kept
// by the entry, and the deferral's runs (rgfxCarryRuns) are in `runs`, `room` at most, their count
// in `*runCount` (0 for a surface that carries none). `*cache` is the cache, retained, for the
// entry, where it answers other than kRgfxDeferNoCache, which leaves `header` the caller's. Under
// no lock of the kext's.
RgfxDeferAnswer rgfxSurfaceLocksDefer(RgfxAccelerator *accel, OSObject *surface,
                                      uint32_t surfaceId, UInt64 offset, UInt64 size,
                                      UInt64 length, UInt32 context, IOMemoryMap *header,
                                      task_t task, UInt64 address,
                                      const RgfxSurfaceResident *resident, RgfxPageRun *runs,
                                      UInt32 room, UInt32 *runCount, void **cache);
// The host refused the deferral of the block of device cache `cache`: the wire of the pages it
// carried goes, as nothing reads them (rgfxCacheRefusedCarried). Under no lock of the kext's.
void rgfxSurfaceLocksRefusedCarry(void *cache);
// The host answered the ask of the block of device cache `cache`: deferred where `deferred`,
// else its pages are named, its surface's memory wired. Locks waiting for the answer go on.
void rgfxSurfaceCacheSettle(void *cache, bool deferred);
// The block of device cache `cache`, made for its deferral (rgfxSurfaceLocksDefer), had its pages
// named asking, and the host answered that they lie in place: the surface is not cached, so the
// cache's entry goes (rgfxCacheUngated), with its mapping, its reference of the surface's memory
// and the cache's reference, and locks waiting for the answer go on. Under no lock of the kext's.
void rgfxSurfaceLocksUngate(void *cache);
// What rgfxSurfaceCacheReleaseAttach did.
enum RgfxReleaseAttach {
	// Nothing: not a deferred block, or one whose pages were named before.
	kRgfxReleaseAsIs,
	// A deferred block going with its pages never named: nothing reads them.
	kRgfxReleaseUnattached,
	// Its pages were named now, or asked and not answered: the host may map them until the
	// block's release is answered OK, so the block takes a wire of them
	// (rgfxSurfaceCacheHostPages).
	kRgfxReleaseAttached,
	// Nothing yet, asked with `name` false: its pages are to be named first, or a lock is naming
	// them, each waiting on the host's answer. The release thread hands the release to the
	// naming worker, which asks again with `name` true (RgfxReleaseTable.hpp).
	kRgfxReleaseNameFirst,
};
// The BLOCK_RELEASE of the cached block at `offset`, of surface `surface` (retained by the
// caller), is to be posted: a deferred block's pages are named first where the GPU wrote it and
// the surface lives past the kext's own references (rgfxCacheReleaseNext), and a lock's naming
// in flight is waited for, where `name`; else neither is, and kRgfxReleaseNameFirst says one is
// owed. Under no lock of the kext's.
RgfxReleaseAttach rgfxSurfaceCacheReleaseAttach(RgfxAccelerator *accel, UInt64 offset,
                                                OSObject *surface, bool name);
// The pages of the deferred block of device cache `cache`, or else of the block at `offset`,
// where the host may map them (rgfxCacheHostPages): its surface's memory, retained and wired once
// more for the block to hold until its release is answered OK; else null. Takes the locks' lock
// alone, and wires out of it.
IOMemoryDescriptor *rgfxSurfaceCacheHostPages(void *cache, UInt64 offset);

// A command queue's completion ring the accelerator watches for its client
// (RgfxAcceleratorContexts.cpp): the ring's header, mapped into the kernel, and the producer
// count last seen there.
// A watched ring, and the producer the work loop's last look and the vector's filter's last look
// saw (RgfxQueueWakes.hpp).
struct RgfxWatchedRing {
	RgfxAcceleratorUserClient *client;
	UInt64 objId;
	IOMemoryMap *map;
	volatile UInt8 *header;
	UInt64 lastProducer;
	UInt64 filterProducer;
};

class RgfxAccelerator : public IOAccelerator {
	OSDeclareDefaultStructors(RgfxAccelerator);

public:
	// IOService
	bool start(IOService *provider) override;
	void stop(IOService *provider) override;
	void free() override;

	// Our own user client: the region-map + doorbell transport the bundle opens.
	IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
	                       OSDictionary *properties, IOUserClient **handler) override;

	// GPU time a client charged (RgfxGpuTime.hpp): summed into the device's busy time, whose share
	// of each second the accelerator publishes (PerformanceStatistics). Any thread, no lock held.
	void addGpuBusy(uint64_t ns);

	// Reached from the user client. The BAR-2 device region to map into the Metal
	// client's task (retained for the caller), and the doorbell write that wakes the
	// host's consumer of ring `ringId`.
	IODeviceMemory *copyRegion() const;
	// The region again, as a descriptor of its own that only write-combined spans are mapped
	// from (retained for the caller; null before the contexts' start, or where it could not be
	// made). A mapping's cache mode is set on its descriptor's one VM object for every page of
	// it (xnu's IOKit hands the mode to mach_make_memory_entry with MAP_MEM_ONLY, which changes
	// the object's WIMG bits), and the fault path maps a physically contiguous object's pages in
	// the object's mode (vm_fault's pmap_map_block_addr; both read from the public xnu source).
	// So a write-combined span mapped from the region's own descriptor would leave each region
	// page faulted after it write-combined, and each write-back span after it would walk the
	// object's resident pages to take the mode back. Measured on the Radeon 780M host:
	// draws.10k's encode took 7.7 ms with the spans write-back, 1.05-1.3 ms write-combined.
	// Defined with the contexts' state (RgfxAcceleratorContexts.cpp).
	IODeviceMemory *copyWriteCombinedRegion() const;
	// BAR 5, the scanouts of displays 1 and up, whose byte x is region offset
	// RGFX_SCANOUTS_OFFSET + x (RgfxDisplayTable.hpp, rgfxDisplayRoom), retained for the caller:
	// null where the framebuffer did not take DISPLAY_CONNECT, or the BAR is short of the span.
	// Defined with the contexts' state (RgfxAcceleratorContexts.cpp).
	IODeviceMemory *copyScanouts();
	// The region offsets a client's window covers (RgfxAcceleratorUserClient::openWindow): BAR
	// 2's, and BAR 5's past them where the framebuffer took DISPLAY_CONNECT.
	UInt64 windowSpan();
	// The device's Shared pool (RgfxPoolBlocks.hpp), defined with the contexts' state: its range
	// as a descriptor of its own, made at the first call where the kext took RGFX_FEATURE_POOL
	// and the device reads a range of it, and kept for the kernel's life (not retained for the
	// caller); null where there is none. takePoolBlock posts context `context`'s POOL_TAKE of
	// `length` bytes, waits for the host's answer however long it takes, and maps the block into
	// `task`, read and write and write-back, as a range of its own: the block in *block, its
	// mapping (an IOMemoryMap) the caller's, which holds it until the caller gives it back.
	// kIOReturnUnsupported where there is no pool; kIOReturnBadArgument for 0 bytes or past
	// RGFX_POOL_TAKE_MAX; kIOReturnNoMemory where the host had no room, or the task got no
	// mapping, the block then given back. givePoolBlock posts the block's POOL_GIVE and returns,
	// once no process maps it.
	IODeviceMemory *poolMemory();
	IOReturn takePoolBlock(UInt32 context, task_t task, UInt64 length, RgfxHeldPoolBlock *block,
	                       UInt64 *gpuAddress);
	IOReturn givePoolBlock(UInt32 context, UInt64 offset, UInt64 length);
	// Context `context`'s Private blocks (kRgfxAccelMethodPrivateTake, design.md, "Private
	// blocks"), where the kext took RGFX_FEATURE_PRIVATE_BLOCKS: takePrivateBlock posts its
	// PRIVATE_TAKE of `length` bytes and waits for the host's answer however long it takes, the
	// block's GPU address and length in *gpuAddress and *blockLength. kIOReturnUnsupported where
	// the kext did not take the feature; kIOReturnBadArgument for 0 bytes or past
	// RGFX_PRIVATE_TAKE_MAX; kIOReturnNoMemory where the host had no block for it.
	// givePrivateBlock posts the block's PRIVATE_GIVE and returns.
	IOReturn takePrivateBlock(UInt32 context, UInt64 length, UInt64 *gpuAddress,
	                          UInt64 *blockLength);
	IOReturn givePrivateBlock(UInt32 context, UInt64 gpuAddress, UInt64 length);
	// The region's first `size` bytes from RGFX_DEVICE_INFO_OFFSET (the device info, and the
	// video caps after it), mapped read-only into the kernel: the map, which the caller
	// releases, with *info its first byte; null where it cannot be mapped.
	IOMemoryMap *mapDeviceInfo(UInt64 size, const void **info) const;
	void ringDoorbell(UInt32 ringId);
	// The doorbell pages of BAR 4 (RgfxDoorbellPages.hpp), defined with the contexts' state. A
	// page bound to `context` and mapped into `task`, its mapping in *map, which the caller
	// releases to unmap it: the page, or kRgfxNoDoorbellPage with no map where the context gets
	// none (the kext took no RGFX_FEATURE_DOORBELL_PAGES or BAR 4 is not mapped, every page is
	// held, the context is one the bind cannot name, or the mapping failed). A page whose
	// process's mapping is gone is unbound and given back by closeDoorbellPage; ringDoorbellPage
	// writes `ringId` at a page's doorbell through the kernel's mapping of BAR 4, as
	// ringDoorbell writes DOORBELL.
	UInt32 openDoorbellPage(UInt32 context, task_t task, IOMemoryMap **map);
	void closeDoorbellPage(UInt32 page);
	void ringDoorbellPage(UInt32 page, UInt32 ringId);
	// BAR 2's size, as the device's REGION_SIZE registers give it (no more than the BAR's).
	UInt64 getRegionSize() const { return regionSize; }
	// The GPU memory the guest is told of, from the host's device info (RgfxMemorySize.hpp):
	// false where the region is not mapped.
	bool readMemorySize(RgfxMemorySize *out) const;
	// The GPU's `model` bytes, from the host's device name (RgfxDeviceName.hpp): how many, 0
	// where the region is not mapped or, on an arm64 guest, the host gave no name.
	size_t readDeviceModel(uint8_t (&out)[kRgfxDeviceModelMax]) const;

	// Shared events' ports (RgfxSharedEventUserClient.hpp): the client of ours that holds context
	// `ctx` open for task `caller`, retained for the caller, or null where none does; a name for an
	// export, unique from the kext's start, never 0; and a name's SHARED_EVENT_UNNAME, posted once
	// its port has gone (or an export posted it unanswered), waiting for no answer.
	RgfxAcceleratorUserClient *copyContextClient(task_t caller, UInt64 ctx);
	UInt64 takeSharedEventName();
	void unnameSharedEvent(UInt64 name);

	// Shared textures (RgfxSharedTextureNames.hpp, RgfxSharedTextures.cpp): the export of the
	// caller's shared texture `objId` by its token, the IOSurface `surfaceId` that `task` holds,
	// posted through `client` (its SHARED_TEXTURE_NAME of a name unique from the kext's start, the
	// device's status in `*status`), and the import of the texture a token names as the caller's
	// new texture `objId` at resource id `resourceId` (its SHARED_TEXTURE_IMPORT, the status and
	// the texture's descriptor in `*status` and `*desc`); each returns as
	// kRgfxAccelMethodSharedTextureExport and Import say (RgfxUserClientABI.hpp). Each calls into
	// IOSurface, so under no lock of the kext's. A name's SHARED_TEXTURE_UNNAME, posted once its
	// token is held by nothing but the kext, waiting for no answer; the exports refused for want of
	// room in the table, since the kext's start; and the device's FEATURES_EXT.
	IOReturn exportSharedTexture(RgfxAcceleratorUserClient *client, task_t task, UInt64 ctx,
	                             UInt64 objId, UInt32 surfaceId, UInt32 *status);
	IOReturn importSharedTexture(RgfxAcceleratorUserClient *client, task_t task, UInt64 ctx,
	                             UInt64 objId, UInt64 resourceId, UInt32 surfaceId,
	                             UInt32 *status, RgfxTextureDescriptor *desc);
	void unnameSharedTexture(UInt64 name);
	static UInt64 sharedTextureRefusals();
	// Shared events named by a token (RgfxSharedTextures.cpp, its table of event tokens): the
	// export of the caller's shared event `eventId`, its listen queue `listen`, by the IOSurface
	// `surfaceId` that `task` holds, posted through `client` (its SHARED_EVENT_NAME of a name
	// takeSharedEventName gives, the device's status in `*status`), and the import of the event a
	// token names as the caller's new event `eventId` (its SHARED_EVENT_IMPORT, the status and the
	// event's value in `*status` and `*value`); each returns as
	// kRgfxAccelMethodSharedEventTokenExport and Import say (RgfxUserClientABI.hpp). Each calls
	// into IOSurface, so under no lock of the kext's. A name goes (unnameSharedEvent) once its
	// token is held by nothing but the kext.
	IOReturn exportSharedEventToken(RgfxAcceleratorUserClient *client, task_t task, UInt64 ctx,
	                                UInt64 eventId, UInt64 listen, UInt32 surfaceId,
	                                UInt32 *status);
	IOReturn importSharedEventToken(RgfxAcceleratorUserClient *client, task_t task, UInt64 ctx,
	                                UInt64 eventId, UInt64 listen, UInt32 surfaceId,
	                                UInt32 *status, UInt64 *value);
	uint32_t featureExt() const;
	// Whether the framebuffer took SURFACE_HOLD in DRIVER_FEATURES_EXT as it started the device
	// (RgfxSurfaceHold.hpp): a read-write lock of a cached surface then waits while its block's
	// hold word is raised, and a texture over a pages buffer may be posted answered. Read once
	// the first context opens, from the register before that.
	bool surfaceHold() const;

	// The framebuffer on our PCI device (ReimsGraphics), retained for the caller, or nullptr
	// before it is attached. A lookup that finds it names this accelerator on it by its path as
	// it stands (IOAccelTypes), as a display pipe's accelerator does; the first that finds it
	// started keeps it, and the lookups after take the kept one while it has started and is not
	// terminated, else look it up again (RgfxKeptService.hpp).
	ReimsGraphics *copyFramebuffer();
	// The framebuffer that drives display `display` (ReimsGraphics::copyDisplay; 0 is the one
	// copyFramebuffer finds, which owns the device), retained for the caller, or nullptr.
	ReimsGraphics *copyDisplay(UInt32 display);
	// Whether that framebuffer has started (ReimsGraphics::hasStarted): before, and once its stop
	// has begun, the device holds nothing of any context, and no message of one reaches it.
	bool framebufferStarted();
	// Publishes the nub the guest's HEVC encoder plug-in finds a GPU encoder by
	// (RgfxAccelerator.cpp, publishHevcEncoder), where publishVideoCodecs found the host encodes
	// HEVC; once the accelerator has registered, so the plug-in finds it only with the bundle,
	// and RgfxGate's link to it, in place.
	void publishHevcEncoder();

	// The bundle (RgfxAccelerator.cpp, "The bundle"): the accelerator registers only once the
	// bundle MetalPluginName names is on disk and the framebuffer has started, and opens no user
	// client before. A check from start repeats until both hold; the framebuffer's first server
	// connection, WindowServer's, settles it with a last check of its own, before IOFramebuffer
	// makes the connection, and no check runs after. A bundle installed later is used from the
	// next boot.
	void settleBundle();

	// The processes' contexts (RgfxAcceleratorContexts.cpp). A context number below 2^24, in turn
	// from 1 (RgfxContextNumbers.hpp), held until both its close is answered OK (closeContext,
	// or a late close's answer) and its client is freed (dropContextNumber); a run of units of
	// the GPU-address space (RgfxContextSlots.hpp), `*units` from
	// `*first`, is held until the close: the units a context holds, or RGFX_CONTEXT_VA_SPAN's
	// for a bundle that takes no span from the kext (`oldSpan`). WindowServer's
	// (`windowServer`) may take the last units free. kIOReturnNoResources where no run is free,
	// kIOReturnNotReady where the framebuffer has not started (framebufferStarted), taking none.
	// kIOReturnNoResources too where every number is held, taking none.
	IOReturn openContext(UInt32 *context, bool oldSpan, bool windowServer, UInt32 *first,
	                     UInt32 *units);
	// Drops the hold of context number `context` its client had, at the client's free: no call
	// of the client's is in flight from then on, so none posts a message of the context, and
	// the number is given out again once its close's hold is dropped too. Static, as the
	// contexts' state is the kernel's, and a client is freed after the accelerator's stop too.
	static void dropContextNumber(UInt32 context);
	// How a context's close ended (closeContext).
	enum CloseAnswer {
		// Answered OK in time: the device holds nothing of the context, and every command
		// buffer of it has finished. Its units are given back, and the caller lets go of the
		// rest (freeIdChunks, freeBlocks, dropSurfaceBlocks closed). So too where no framebuffer
		// has started to post the close through: none has carried a message of the context since
		// the device's last reset, which drops every context's objects (design.md, "Reset"), so
		// the device holds nothing of it.
		kCloseAnswered,
		// Refused, or not posted to a started framebuffer: the device may hold all of it for
		// good, its units too, so the caller keeps the rest from use (keepIdChunks, keepBlocks,
		// dropSurfaceBlocks not closed).
		kCloseRefused,
		// Not answered in kCloseAnswerMs: the caller hands the rest to the close (parkClose
		// with `*late`), whose answer, however late, lets go of all of it as one in time does.
		kCloseLate,
	};
	CloseAnswer closeContext(UInt32 context, UInt32 first, UInt32 units, int32_t *late);
	// A late close's holdings: the client's resource-id chunks, blocks and holds of shared
	// surface blocks are the close's own (its token's, RgfxCloseTable.hpp) from here on, none of
	// them anyone else's, until its answer lets go of them on the release thread. Never answered,
	// they stay the device's for good, as its units do.
	void parkClose(const void *client, int32_t late);
	// Chunks of the texture resource ids, each owned by `owner` for context `context` and posted
	// to the device (RESOURCE_ID_SMALL_CHUNK, or RESOURCE_ID_CHUNK where the guest did not take
	// RGFX_FEATURE_SMALL_ID_CHUNKS) before takeIdChunk returns its first id and how many ids it
	// holds; the owner's are freed after its context's close is answered.
	IOReturn takeIdChunk(const void *owner, UInt32 context, UInt64 *firstId, UInt64 *ids);
	void freeIdChunks(const void *owner);
	// The owner's chunks are kept from use for good: its close was refused.
	void keepIdChunks(const void *owner);
	// Blocks of the region past RGFX_CONTEXT_ALLOCATIONS_OFFSET (RgfxBlockTable.hpp), each owned
	// by `owner` of context `context`. freeBlock returns at once; the block is given out again
	// once the device answers its BLOCK_RELEASE OK, posted from a thread of the kext's own, and
	// is kIOReturnBusy while a create naming it is in flight (pinRange). freeBlocks frees the
	// owner's blocks after its close is answered; keepBlocks keeps them from use for good after
	// a close that was not.
	// allocBlock maps the block into the client's window before it returns, its bytes from
	// `writeCombinedFrom` on write-combined (none where that is past the block); freeBlock takes
	// it back from the window before the block is freed.
	IOReturn allocBlock(RgfxAcceleratorUserClient *owner, UInt32 context, UInt64 size,
	                    UInt64 align, UInt64 writeCombinedFrom, UInt64 *offset);
	IOReturn freeBlock(RgfxAcceleratorUserClient *owner, UInt64 offset);
	// A pages block (kRgfxAccelMethodPagesBlock) of `owner` of context `context` over the
	// `length` bytes at `address` in `task`, mapped there as `how` says (kRgfxPagesWritable,
	// kRgfxPagesUnchanging, kRgfxPagesCopyOnWrite, kRgfxPagesSoleHolder; rgfxPagesWiring), made
	// for memory named a sole holder's only where no writable block of the kext's covers a page
	// of it, nor is being made (soleHolderAlone): the
	// block's offset and size, and the GPU address the device gave its view, 0 where none
	// (RGFX_FEATURE_IMPORT_ADDRESSES, rgfxPagesAnswer), as where the device answers before the
	// view has one (RGFX_FEATURE_IMPORT_ADDRESSES_LATER). The
	// block is never in the owner's window; freeBlock frees it, and its pages are unwired once
	// its release is answered OK, or once freeBlocks frees it after the owner's close.
	IOReturn pagesBlock(RgfxAcceleratorUserClient *owner, UInt32 context, task_t task,
	                    UInt64 address, UInt64 length, UInt64 how, UInt64 *offset,
	                    UInt64 *size, UInt64 *gpuAddress);
	// A chunked pages block (kRgfxAccelMethodPagesChunked) of `owner` of context `context`: the
	// `length` bytes of the kext's own chunks, mapped into `task` at `*address`, and the block of
	// their runs, its offset and size. The block holds the chunks and their mapping: freeBlock
	// frees it, and the mapping goes from `task` and the chunks back to the kernel once its
	// release is answered OK, or once freeBlocks frees it after the owner's close.
	IOReturn pagesChunked(RgfxAcceleratorUserClient *owner, UInt32 context, task_t task,
	                      UInt64 length, UInt64 *address, UInt64 *offset, UInt64 *size);
	void freeBlocks(const void *owner);
	// Before the owner's close is posted: none of its blocks is released from here on, a freed
	// or a refused one included, so no release of its comes behind the close, which the device
	// would take with the context gone and answer without waiting for its buffers. The close's
	// answer lets go of them (freeBlocks), or hands them on (parkClose).
	void holdBlocks(const void *owner);
	void keepBlocks(const void *owner);
	// Pins the owner's live block that holds the `length` bytes at `offset`, for a create that
	// names them, until unpinBlock: false where no block of the owner's does.
	bool pinRange(const void *owner, UInt64 offset, UInt64 length, RgfxBlockPin *pin);
	// Whether the block at region offset `offset` is a live block of `owner`'s own in the region
	// (not a pages block), which only its free, or its owner's close, lets go of.
	bool ownsBlock(const void *owner, UInt64 offset);
	void unpinBlock(const RgfxBlockPin &pin);
	// The shared blocks of IOSurface planes (RgfxSurfaceBlocks.hpp), for our user client `client`
	// of context `context` in `task`: the block of the plane of `length` bytes at `address` in
	// the task, of `size` bytes, a copy block or one in place (`inPlace`,
	// kRgfxAccelMethodSurfaceBlock), and letting go of one ask of it. dropSurfaceBlocks lets go of every one of the client's after its close, the device
	// answered (`closed`) or not; pinRange pins a span of one the client holds. Each holder has
	// the block mapped in its window from its first ask until its hold ends, which takes it
	// back before the block can go to anyone else.
	// A block in place made for an ask with `surfaceId` and `cacheable` is cached where the
	// device has RGFX_FEATURE_SURFACE_CACHE, and where the device answers which surfaces need a
	// cache (RGFX_FEATURE_SURFACE_CACHE_REFUSED), where it answers so for the surface laid out as
	// `layout` says (kRgfxAccelMethodSurfaceBlock).
	struct SurfaceBlock {
		UInt64 offset;
		UInt64 size;
		UInt64 serial;
		bool fresh;
		bool cached;
	};
	IOReturn acquireSurfaceBlock(RgfxAcceleratorUserClient *client, UInt32 context, task_t task,
	                             UInt64 address, UInt64 length, UInt64 size, bool inPlace,
	                             uint32_t surfaceId, bool cacheable,
	                             const RgfxSurfacePagesLayout *layout,
	                             const RgfxSurfaceResident *resident, SurfaceBlock *block);
	// A dormant block's surface asked it to go (RgfxAcceleratorLocks.cpp): the release thread
	// lets it go (RgfxAcceleratorContexts.cpp). From any thread holding no lock of the kext's, the
	// device caches' control function among them, under IOSurface's lock: it takes no lock (the
	// contexts' lock order, RgfxAcceleratorContexts.cpp).
	void wakeReleases();
	// Posts again the release of every block the device refused (an object of some context lay in
	// it): a context close may have dropped that object. Called after a context closes, from the
	// releasing client's thread, under no lock of the kext's.
	void retryRefusedBlocks();
	// A CPU lock of the cached surface whose block is at `offset` follows a GPU write: the host
	// copies its device cache into its pages (SURFACE_DOWNLOAD). kIOReturnSuccess once answered
	// OK, waiting in `timeoutMs`'s mode (RgfxAnswerWait.hpp); kIOReturnUnsupported where the host
	// answered otherwise, else what postLifecycle returned (kIOReturnAborted, kIOReturnNotReady
	// or kIOReturnTimeout where no answer came).
	IOReturn downloadSurfaceCache(UInt64 offset, UInt32 timeoutMs);
	// Whether the device answers asks: its framebuffer is up and has not stopped
	// (ReimsGraphics::answers). A wait for the host with no deadline ends where it does not.
	bool deviceAnswers();
	// Names the pages of the in-place block at `offset` made by context `context`: wires the
	// first `length` bytes of the surface's memory `memory`, writes their runs past the `size`
	// bytes its holders map, and posts its SURFACE_PAGES with `flags` (RGFX_SURFACE_PAGES_*): a
	// deferred block's attach, or the pages of a block its ask meant to defer. With `layout`, a
	// device that answers which surfaces need a cache is asked first
	// (RGFX_SURFACE_PAGES_ASK_CACHE): answered OK, the pages are named in place, `*inPlace` set;
	// answered RGFX_STATUS_CACHE, they are posted again with `flags`. Posted with `flags` alone,
	// the message carries `carriedLayout` where given, the surface's layout for a cached block on a
	// device that asks nothing (rgfxPagesCarryLayout). Named, the device answered OK, `memory`
	// wired, and the runs in `*runs` (IOMalloc'd, `*count` of them, the caller's) where asked for;
	// not named, `memory` as it was; unanswered, `memory` left wired once more, which the caller
	// keeps until the block's release is answered OK, the host free to take the pages yet
	// (rgfxPagesNaming). Under no lock of the kext's.
	RgfxPagesNaming attachSurfacePages(UInt32 context, UInt64 offset, UInt64 size, UInt64 length,
	                                   IOMemoryDescriptor *memory, UInt32 flags,
	                                   RgfxPageRun **runs, UInt32 *count,
	                                   const RgfxSurfacePagesLayout *layout = nullptr,
	                                   bool *inPlace = nullptr,
	                                   const RgfxSurfacePagesLayout *carriedLayout = nullptr);
	IOReturn releaseSurfaceBlock(RgfxAcceleratorUserClient *client, UInt64 offset);
	void dropSurfaceBlocks(const void *client, bool closed);
	// The processes' object lifecycle, on the framebuffer's control ring
	// (ReimsGraphics::postLifecycle). openQueue's QUEUE_CREATE is answered once the device has
	// the queue's rings; closeContext's CONTEXT_CLOSE once the device has dropped the context's
	// objects.
	IOReturn postLifecycle(UInt32 type, const void *message, UInt32 size, UInt32 replyType,
	                       void *reply, UInt32 replyCapacity, UInt32 *replyLength, UInt64 *seqno,
	                       UInt32 timeoutMs);
	// `count` lifecycle messages of `type` no thread waits for, `size` bytes each (with `type` 0,
	// each its own header's type and size), in one hold of the control ring
	// (ReimsGraphics::postRun): *posted those posted.
	IOReturn postRun(UInt32 type, const void *messages, UInt32 size, UInt32 count,
	                 UInt32 *posted);
	// The deferred pipeline creates (ReimsGraphics::postDeferred, takeDeferred, dropDeferred,
	// forgetDeferred).
	IOReturn postDeferred(UInt32 context, UInt32 type, const void *message, UInt32 size,
	                      UInt64 *seqno, const UInt8 *key = nullptr);
	IOReturn takeDeferred(UInt32 context, UInt64 waitFor, UInt32 timeoutMs, UInt8 *out,
	                      UInt32 capacity, UInt32 *length, UInt32 *count);
	void dropDeferred(UInt32 context);
	void forgetDeferred(UInt64 seqno);
	// The answers kept by pipeline key (ReimsGraphics::findSharedPipeline, learnSharedPipeline).
	bool findSharedPipeline(const UInt8 *key, UInt64 seqno, UInt64 objId,
	                        RgfxPipelineReflection *out);
	void learnSharedPipeline(const UInt8 *reply, UInt32 length);
	// `tail` (rgfxQueueTail: the RGFX_QUEUE_* flags sent and the queue's count) follows the
	// QUEUE_CREATE where it holds a flag; with none, the message has no tail.
	UInt32 openQueue(const RgfxQueueCreate &create, const RgfxQueueCreateFlags &tail);
	// The device's feature word (kRgfxAccelMethodFeatures), read from its registers.
	uint64_t featureWord() const;
	// Feature bits 64 to 95 the framebuffer took (DRIVER_FEATURES_EXT), read from the register.
	uint32_t featureExtTaken() const;
	void closeQueue(UInt64 objId);
	// The completion rings of the clients' queues: watchQueue maps queue `objId`'s ring header
	// at region offset `completeOffset`, and from then on each interrupt of the device's vector
	// that finds records the client has not taken there wakes the client's completion waiters
	// (queueFilter, at the vector's filter as the interrupt arrives, and queueInterrupt, on the
	// framebuffer's work loop after it; RgfxQueueWakes.hpp). unwatchQueue and unwatchClient stop
	// it.
	IOReturn watchQueue(RgfxAcceleratorUserClient *client, UInt64 objId, UInt64 completeOffset);
	void unwatchQueue(RgfxAcceleratorUserClient *client, UInt64 objId);
	// A kernel mapping of the ring header at region offset `offset`, write-back as the bundle maps
	// the region, with `*header` the header in it, held for the caller, who releases it: a retain
	// of the kept mapping of the blocks' range where the header lies there, else a mapping of the
	// header's own pages; nullptr where it lies outside the region or none is made. A watched
	// completion ring's, and a submission ring's the kext publishes on (RgfxQueuePublish.hpp).
	IOMemoryMap *mapRingHeader(UInt64 offset, volatile UInt8 **header);
	void unwatchClient(RgfxAcceleratorUserClient *client);
	void queueInterrupt();
	void queueFilter();
	// The vector's counts as the registry property RgfxVectorCounts, at most once a second
	// (RgfxVectorCounts.hpp). Thread context.
	void publishVectorCounts();
	// The seqno the device last completed on queue `objId` (RgfxRingHeader::completed_seqno, 0
	// where it writes none), read from its watched completion ring; 0 where it is not watched.
	UInt64 queueCompleted(UInt64 objId);

	// CPU locks of the surfaces the GPU writes (RgfxAcceleratorLocks.cpp, RgfxSurfaceLocks.hpp):
	// queue `queue`'s buffer at `seqno`, of client `client` (context `context`, in `task`),
	// writes the surfaces of the `count` pairs (block offset, IOSurfaceID) at `pairs`; the
	// client's queue `queue` retired its writes up to `seqno`; and a queue gone, its writes with
	// it.
	void noteSurfaceWrites(RgfxAcceleratorUserClient *client, task_t task, UInt64 queue,
	                       UInt64 seqno, const UInt64 *pairs, UInt32 count);
	// The device cache of the shared block at `offset`, which `client` holds, for the surface of
	// ID `surfaceId` (RgfxAcceleratorContexts.cpp): made at the first ask and kept with the
	// block's entry. It and its IOSurface come retained, for the caller to release, as the
	// block's let-go may release the entry's meanwhile, and `*inPlace` says
	// whether the device draws it in place. Else why there is none: the client holds no such
	// block, its pages are not yet the device's, its surface is another, or no cache could be made
	// (logged where it was tried).
	enum SurfaceCacheAnswer : UInt32 {
		kSurfaceCacheMade,
		kSurfaceCacheNotHeld,
		kSurfaceCachePending,
		kSurfaceCacheOtherSurface,
		kSurfaceCacheNone,
	};
	SurfaceCacheAnswer surfaceDeviceCache(RgfxAcceleratorUserClient *client, task_t task,
	                                      UInt64 offset, uint32_t surfaceId, void **cache,
	                                      OSObject **surface, bool *inPlace);
	void retireSurfaceWrites(UInt64 queue, UInt64 seqno);
	void forgetQueueWrites(UInt64 queue);

	// The IOAccel surfaces (RgfxAcceleratorSurfaces.cpp). registerSurface names `surface`'s id
	// (kIOReturnExclusiveAccess where another surface holds it); unregisterSurface drops it and
	// the grants made for it.
	IOReturn registerSurface(RgfxSurfaceUserClient *surface, UInt32 surfaceId);
	void unregisterSurface(RgfxSurfaceUserClient *surface);
	// The framebuffer's scanout as it is now: its place and bytes in the region, its shape.
	struct Scanout {
		UInt64 offset;
		UInt64 length;
		UInt32 width;
		UInt32 height;
		UInt32 rowBytes;
	};
	// Of display `display`'s framebuffer (copyDisplay); false where no framebuffer drives it.
	bool currentScanout(Scanout *scanout, UInt32 display = 0);
	// Whether `task` owns the scanout of display `display`'s framebuffer
	// (ReimsGraphics::ownsScanout), or of display 0's where none drives it: only the owner locks a
	// surface over it or is granted it.
	bool ownsScanout(task_t task, UInt32 display = 0);
	// The display an IOAccel surface of framebuffer index `index` is drawn for: the display of
	// that index where a framebuffer drives it, else display 0, as before several displays.
	UInt32 surfaceDisplay(UInt32 index);
	// For our user client `client` in `task`, of context `context`: the scanout surface
	// `surfaceId` of that task is drawn into, whose span `client` may name from then on
	// (grantedRange) until revokeGrants or the surface goes. The device is told the span is
	// `context`'s (BLOCK_GRANT) before this returns, and the span is mapped in the client's
	// window while the grant lasts. kIOReturnNotPermitted where `task` does not own the scanout.
	IOReturn grantSurfaceScanout(RgfxAcceleratorUserClient *client, UInt32 context, task_t task,
	                             UInt32 surfaceId, Scanout *scanout);
	void revokeGrants(const void *client);
	bool grantedRange(const void *client, UInt64 offset, UInt64 length);
	// The scanout's owner moved to `owner` (a new server connection, ReimsGraphics): every other
	// task's grant of the scanout goes, its span out of the client's window, and so does every
	// other task's lock mapping of it (RgfxScanoutOwner.hpp, rgfxKeepsScanout). Called with no
	// lock of the framebuffer's held.
	void scanoutOwnerMoved(task_t owner);

#if RGFX_FB_TRACE || defined(__arm64e__)
	// A trace build logs the properties processes read of the accelerator. On arm64 a process's
	// read of MetalPluginName, alone or with the other properties, waits for RgfxGate's pass of
	// the root it is on (RgfxAccelerator.cpp, "the bundle"; RgfxBundlePaths.hpp,
	// rgfxMetalNameWaits).
	using IOAccelerator::copyProperty;
	OSObject *copyProperty(const OSSymbol *aKey) const override;
	OSObject *copyProperty(const OSString *aKey) const override;
	OSObject *copyProperty(const char *aKey) const override;
#endif
#if defined(__arm64e__)
	bool serializeProperties(OSSerialize *s) const override;
#endif

private:
	IOReturn newDisplayPipe(task_t owningTask, void *securityID, UInt32 type,
	                        OSDictionary *properties, IOUserClient **handler);
	IOReturn newSharedEventPort(task_t owningTask, void *securityID, UInt32 type,
	                            OSDictionary *properties, IOUserClient **handler);
	IOReturn newSurface(task_t owningTask, void *securityID, UInt32 type,
	                    OSDictionary *properties, IOUserClient **handler);
	IOReturn newGLClient(task_t owningTask, void *securityID, UInt32 type,
	                     OSDictionary *properties, IOUserClient **handler);
	UInt32 readRegister(UInt32 offset) const;
	void writeRegister(UInt32 offset, UInt32 value);
	// Starts the bundle's check (settleBundle); false where it cannot.
	bool watchBundle();
	// Tells the host, once a boot, what the settling connection found of the bundle (GUEST_BUNDLE,
	// design.md, "The guest's bundle, told to the host"): `found`, an RGFX_GUEST_BUNDLE_*, the
	// wire version another version's bundle's marker names, `version` (0 for none), and
	// RgfxGate's pass, `pass`, an RgfxGatePass (RgfxBundlePaths.hpp), with the number its pass
	// published.
	void tellBundle(uint32_t found, unsigned version, unsigned pass);
	// Names the GPU's PCI provider GFX0, as AMD Macs do, so AppleGVA's video routing finds it
	// (its definition says what breaks without it); a no-op where another device is named GFX0.
	void nameProviderForVideo();
	// Publishes the host's hardware video that AppleGVA reads from the accelerator, from the
	// video caps the host wrote (RgfxVideoCodecs.hpp): its video driver, H.264 encode and HEVC
	// decode, each where the host has it, and the level of its HEVC encode, which
	// publishHevcEncoder publishes.
	void publishVideoCodecs();
	// Has IOSurface align the bytes per row it works out for a surface as the host's GPU takes
	// such rows in place (RgfxSurfaceRows.hpp; IOSurface's own where the host asks no more), and
	// answer surfaces no larger than the device's textures take (RgfxSurfaceLimits.hpp), from
	// the host's device info, as a GPU's accelerator does at its start.
	void setSurfaceLimits();
	// A fresh block in place's SURFACE_PAGES (RgfxAcceleratorContexts.cpp): its `count` runs of
	// the surface's `length` bytes written at `size` bytes into the block of `total` bytes at
	// `offset`, and posted for context `context`, its block cached where `cached`, else asking
	// whether it needs a device cache with `layout` where given, which a cached block's carries
	// too where given (rgfxPagesCarryLayout); true where the device answered OK, its status in
	// `*status` where it answered and that is asked for.
	bool postSurfacePages(UInt32 context, UInt64 offset, UInt64 total, UInt64 size,
	                      UInt64 length, const RgfxPageRun *runs, UInt32 count, bool cached,
	                      const RgfxSurfacePagesLayout *layout = nullptr,
	                      UInt32 *status = nullptr);
	// SURFACE_PAGES of the block of `total` bytes at `offset` made for context `context`: its
	// `count` runs of `length` bytes at region offset `runsOffset`, already written, with
	// `flags` (RGFX_SURFACE_PAGES_*, none sent where 0) and `layout` after them where given
	// (rgfxPagesCarryLayout). kIOReturnSuccess where the device answered OK,
	// kIOReturnUnsupported where it answered otherwise, its status in `*status` where asked for,
	// and the GPU address it gave the block's view in `*gpuAddress` where asked for, 0 where
	// none (rgfxPagesAnswer); else why it did not answer.
	IOReturn postPages(UInt32 context, UInt64 offset, UInt64 total, UInt64 runsOffset,
	                   UInt64 length, UInt32 count, UInt32 flags, UInt32 *status = nullptr,
	                   const RgfxSurfacePagesLayout *layout = nullptr,
	                   UInt64 *gpuAddress = nullptr);
	// A pages block's making past its memory's (pagesBlock, pagesChunked): the runs of the
	// `length` bytes `md` describes, wired, in a block of `owner`'s that holds `wired` from here
	// on (unwire), the device told of them (SURFACE_PAGES, of `flags`: RGFX_SURFACE_PAGES_PRIVATE,
	// and RGFX_SURFACE_PAGES_READ_ONLY for read-only memory) and the block granted: its offset
	// and size, and in `*gpuAddress` where asked for, the GPU address the device gave its view,
	// 0 where none. `wired` is unwired where no block is made. Where `writableMake`, the block is
	// of writable memory whose make pagesBlock counted (writableMakes), which ends here once the
	// block is in the table, or once no block will be.
	IOReturn pagesBlockOver(RgfxAcceleratorUserClient *owner, UInt32 context,
	                        IOMemoryDescriptor *md, UInt64 length, void *wired, UInt64 *offset,
	                        UInt64 *size, UInt32 flags, UInt64 *gpuAddress,
	                        bool writableMake = false);
	// The new deferred block of entry `e`, pending, held by its asker of context `context` alone,
	// `total` bytes with its runs' room, its surface laid out as `layout`: makes its surface's
	// device cache and reads the surface (rgfxSurfaceLocksDefer); fresh, asks the host to defer
	// it, with the layout where the device answers which surfaces need a cache (askCache), and
	// carrying it where the device asks nothing, its block cached (rgfxPagesCarryLayout); not
	// fresh, refused or with no cache, names its pages now, asking with the layout there, or
	// carrying it, the entry keyed by them from then on. A surface fresh but for the resident
	// pages its asker in `task` at `address` listed (`resident`, RgfxDeferCarry.hpp) is deferred
	// carrying them, where its read proves them. Whether the device took the block, and `*cached`
	// where it is cached. Not under the contexts' lock.
	bool deferSurfaceBlock(RgfxSurfaceEntry &e, UInt32 context, uint32_t surfaceId, UInt64 total,
	                       const RgfxSurfacePagesLayout *layout, task_t task, UInt64 address,
	                       const RgfxSurfaceResident *resident, bool *cached);
	// Holds the dormant block of entry `e`, deferred or cached in place, again for the ask of
	// IOSurfaceID `surfaceId`, its own surface, which found it: false, nothing changed, where its
	// cache asked it to go. Under the contexts' lock.
	bool reviveBlockOfSurface(RgfxSurfaceEntry &e, uint32_t surfaceId);
	// Makes the device cache of the surface of IOSurfaceID `surfaceId` in `task` for the fresh
	// block in place of entry `e` at `offset`, still pending, and records the block cached
	// (rgfxSurfaceCacheAdd): false, nothing made, where it cannot be.
	bool cacheSurface(RgfxSurfaceEntry &e, task_t task, uint32_t surfaceId, UInt64 offset);
	// Holds the dormant block of entry `e`, found by the asker's pages, again for the ask of
	// `surface`, of IOSurfaceID `surfaceId`, the asker's lookup of it (null where none), where it
	// is that block's surface (RgfxSurfaceBlocks.hpp): false, nothing changed, where it is not.
	// Under the contexts' lock, calling nothing of IOSurface's.
	bool reviveSurfaceBlock(RgfxSurfaceEntry &e, OSObject *surface, uint32_t surfaceId);

	IOPCIDevice *pci;
	// The level of the host's HEVC encoder, which publishVideoCodecs read from its caps, and 0
	// where it encodes no HEVC the guest's plug-in can drive (RgfxVideoCodecs.hpp).
	uint32_t hevcEncodeLevel = 0;
	IOMemoryMap *registerMap;
	volatile UInt8 *registers;
	IODeviceMemory *region;
	UInt64 regionSize;

	// The contexts' state lives in RgfxAcceleratorContexts.cpp, not in this class, so the
	// class's layout and its own code stay as the loader's sites were taken from; it is made
	// at the first context's open.
	bool startContexts();
};

#endif // RGFX_ACCELERATOR_HPP_
