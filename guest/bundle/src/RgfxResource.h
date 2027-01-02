/*
 * RgfxResource: the base of every guest Metal object wrapper the reims-graphics
 * bundle vends (buffers, textures, samplers, heaps, queues, pipelines, events…).
 *
 * THE WRAPPER CONVENTION:
 *  - A wrapper is an `NSObject` subclass that conforms to the matching Metal
 *    *protocol* (`RgfxBuffer : RgfxResource <MTLBuffer>`, and so on). It is NOT a
 *    subclass of any Apple-private class, so — unlike the device shell — it
 *    instantiates and is unit-tested on the Mac in user space.
 *  - Every wrapper carries the guest-picked `objId` (RgfxObjId) that names its
 *    host handle, a weak back-pointer to the owning `id<MTLDevice>` (our device
 *    shell at runtime; nil in a unit test), and a raw pointer to that device's
 *    `RgfxSerializer`, which the wrapper routes its mutating Metal calls through.
 *    The serializer and the device own their lifetimes; the wrapper only borrows
 *    them, so the pointers are not retained/freed here.
 *  - A wrapper's getters answer from local state (length, gpuAddress, options,
 *    label…). A wrapper's mutating calls (create, modify, encode) serialise a wire
 *    message through the serializer. A create is done by the device category that
 *    makes the wrapper (it calls the serializer, then hands the RgfxCreated to the
 *    wrapper's initialiser), so a wrapper is never half-created.
 *
 * RgfxResource itself holds the three common fields and the MTLResource `label`.
 * Concrete wrappers add their protocol's state and methods. This is our own
 * ObjC++; it depends only on the serialiser core and the committed wire header,
 * never on Apple's private SPI.
 */

#ifndef RGFX_RESOURCE_H_
#define RGFX_RESOURCE_H_

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "RgfxObjectModel.hpp" // RgfxObjId

#ifdef __cplusplus
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <objc/runtime.h>

#include "RgfxHeapHome.hpp"

class RgfxAllocationCount;
class RgfxSerializer;
#endif

@protocol MTLDevice;
@protocol MTLHeap;

NS_ASSUME_NONNULL_BEGIN

@interface RgfxResource : NSObject {
@package
	// The guest-picked id naming this object's host handle (RgfxObjId == uint64_t). Read by
	// the encoders with no message (RgfxResourceId).
	uint64_t _objId;
	// Borrowed: the owning device's serialiser, the route for mutating calls.
	// Null in a unit test that drives a wrapper without a device.
	RgfxSerializer *_serializer;
	// The keep stamp of the command buffer that last kept the object (RgfxEncoder::keepStamp),
	// 0 before any: its encoders keep it once, at its first naming. Any thread's encoder reads
	// and writes it, relaxed: a lost write only keeps it once more.
	uint64_t _rgfxKeptBy;
	// The texture over an IOSurface the object is, or views through any views (a view holds
	// its texture, so this outlives it); nil for every other.
	__unsafe_unretained id _Nullable _rgfxSurfaceRoot;
	// The texture a render pass draws to where the object is its attachment, nil where that is
	// the object itself, as for all but a texture over an IOSurface with no CPU address and its
	// views (RgfxHiddenSurfaceTexture). Set before any other thread sees the object.
	RgfxResource *_Nullable _rgfxDrawnTo;
	// Whether the note that the object's identity left the process with no wire message is yet
	// to go (RgfxEscapes): set as it is made for a no-copy buffer the note covers (RgfxBuffer.mm)
	// and for a texture or view over one whose note is yet to go, cleared once the buffer's note
	// is posted, and never set again. Read and written by atomic builtins.
	uint8_t _rgfxEscape;
	// The RGFX_RESOURCE_KIND_* of the object, plus one, kept at the first useResource: or barrier
	// that names it (rgfxResourceKind); 0 before. Read and written by atomic builtins.
	uint8_t _rgfxKind;
	// Whether the object is a buffer command buffers may draw from a copy of it in the GPU's
	// memory (RgfxChooseDrawCopies, RgfxBuffer.h): set as one of ANGLE's is made, cleared for good
	// by what may change it unheard (RgfxEndDrawCopies). Read and written by atomic builtins.
	uint8_t _rgfxDrawCopies;
	// The command buffers in flight that name the object's memory: submitted and not yet
	// complete (RgfxInFlightBegin, RgfxInFlightEnd), counted where `_rgfxInFlightAt` points: at
	// `_rgfxInFlight`, or at the count of the object whose memory it lies over (a view's texture,
	// a texture's buffer), which it holds. Read and written by atomic builtins.
	uint32_t _rgfxInFlight;
	uint32_t *_Nonnull _rgfxInFlightAt;
	// Where the bytes of the heap the object is, or of the heap the buffer it is lies in, may move
	// between the Shared pool and the GPU's memory (RgfxHeapHome.hpp): null for every other. The
	// heap's own, which the object holds. Set as the object is made, before any other thread sees it.
	RgfxHeapHome *_Nullable _rgfxHome;
}

/// The object's guest-picked id (0 names no object).
@property(nonatomic, readonly) uint64_t rgfxObjId;

/// The owning device (our shell at runtime). Weak: the device owns its wrappers'
/// lifetimes, not the other way round.
@property(nonatomic, readonly, weak, nullable) id<MTLDevice> device;

/// MTLResource's debug label, kept locally (diagnostics only, not on the wire).
@property(nonatomic, copy, nullable) NSString *label;

/// Designated initialiser: binds the wrapper to its host handle `objId`, owning
/// `device` (may be nil in a test), and that device's `serializer` (may be null).
- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;

/// The borrowed serialiser (null when the wrapper was made without one).
- (nullable RgfxSerializer *)serializer;

/// The heap the resource lies in (MTLResource's `heap`), nil for one that lies in none. The
/// resource keeps it alive, as Metal's heap-placed resources do.
@property(nonatomic, readonly, nullable) id<MTLHeap> heap;

/// Places the resource in `heap` (the heap's sub-allocation sets it).
- (void)rgfxSetHeap:(nullable id<MTLHeap>)heap;

/// Records the resource's offset in its heap (MTLResource's `heapOffset` answers it).
- (void)rgfxSetHeapOffset:(NSUInteger)offset;

/// Holds the `size` bytes at `offset` of its Automatic heap (`heap`, an RgfxHeap) that the heap
/// placed it at. They go back to the heap once, when the resource is made aliasable or else once
/// its host object is dropped (rgfxRetireThen:), as Metal's go when its resource is made
/// aliasable or freed.
- (void)rgfxHoldHeapRange:(uint64_t)offset size:(uint64_t)size;

/// The bytes rgfxHoldHeapRange: held, given back or not; 0 for a resource it never held.
@property(nonatomic, readonly) uint64_t rgfxHeapRangeSize;
/// Where in its heap the resource lies: the offset its Automatic heap placed it at, else its
/// heapOffset. 0 for a resource in no heap.
@property(nonatomic, readonly) uint64_t rgfxHeapPlacement;

#ifdef __cplusplus
/// For a wrapper's dealloc: drops the object's host handle (OBJECT_DESTROY), then runs `after`
/// (when set), which gives back what the host object lay over: its region block, its resource
/// id; then the bytes of its Automatic heap it still holds go back. Where the destroy waits (the
/// kext refused it), they go back once a later destroy or commit posts it
/// (RgfxSerializer::destroy). Either way they go back only once the host has completed every
/// command buffer the process committed before this call (RgfxRetireGate). A command buffer
/// that names the object keeps its wrapper until it completes, so no buffer in flight names a
/// dropped object. Without a serialiser there is no
/// host object. The destroy is held to go with others where the route batches, unless
/// rgfxDestroysAtOnce (RgfxSerializer::destroy).
- (void)rgfxRetireThen:(std::function<void()>)after;
#endif

/// Whether the resource's destroy goes on the ring at once rather than held with others
/// (RgfxSerializer::destroy's `atOnce`): NO, but for a texture over an IOSurface, which a
/// present of the surface waits for.
- (BOOL)rgfxDestroysAtOnce;

/// The MTLResource members every wrapper shares (RgfxResource.mm), declared so a subclass's
/// protocol conformance sees them.
@property(nonatomic, readonly) NSUInteger heapOffset;
- (void)makeAliasable;
- (BOOL)isAliasable;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)identity;

/// The resource SPI's content protection (RgfxMetalPrivate.h): none.
- (uint64_t)protectionOptions;

/// The slow path of RgfxEscapes: posts the note that the identity of the buffer the object is,
/// or lies over, left the process by an act of `kind` (an RGFX_BUFFER_ESCAPED_* value), where it
/// is yet to go, and answers whether it has gone, by this call or an earlier one. YES for an
/// object that owes none.
- (BOOL)rgfxNoteEscape:(uint32_t)kind;

/// What the resource SPI members a buffer and a texture share answer (RGFX_RESOURCE_SPI):
/// the id of the allocation the resource lies in, its heap's, else one of its own;
@property(nonatomic, readonly) uint64_t rgfxAllocationId;
/// the heap its memory lies in, with the offset and the bytes it takes there, nil for none;
- (nullable id<MTLHeap>)rgfxSpanOffset:(uint64_t *)offset size:(uint64_t *)size;
/// and whether the purgeable state it keeps is Volatile or Empty.
@property(nonatomic, readonly) BOOL rgfxIsPurgeable;
@end

#ifdef __cplusplus
/// What holds a device's allocation count (RgfxAllocationCount.hpp): the device shell, or a
/// test's stand-in for it.
@protocol RgfxAllocationCountHolder
- (std::shared_ptr<RgfxAllocationCount>)rgfxAllocationCount;
@end

/// Counts `object` in the allocation count `device` holds until it deallocs, and answers it: a heap
/// by its size, any other resource of ours by its allocatedSize (RgfxAllocationCount.hpp). An
/// object counts once, however many creates hand it on. Nothing for nil, an object not of ours, or
/// a device that holds no count.
id _Nullable RgfxCounted(id _Nullable device, id _Nullable object);

/// Whether `obj` is one of ours (an RgfxResource), with no message: its class is looked up in a
/// small table of classes found to be ours, and only a class not yet there asks isKindOfClass:.
/// A class never leaves the table: classes are not unloaded.
bool RgfxIsResourceClassSlow(__unsafe_unretained id _Nonnull obj, uintptr_t cls);
extern std::atomic<uintptr_t> gRgfxResourceClasses[32];
inline bool RgfxIsResource(__unsafe_unretained id _Nullable obj)
{
	if (obj == nil)
		return false;
	const uintptr_t cls = reinterpret_cast<uintptr_t>((__bridge void *)object_getClass(obj));
	if (gRgfxResourceClasses[(cls >> 4) & 31].load(std::memory_order_relaxed) == cls)
		return true;
	return RgfxIsResourceClassSlow(obj, cls);
}

/// `obj`'s rgfxObjId where it is one of ours, else 0: nil, and an object no device of ours made,
/// name no object. Read with no message and no retain, for the encoders, which name an object
/// for each op that takes one.
inline uint64_t RgfxResourceId(__unsafe_unretained id _Nullable obj)
{
	if (!RgfxIsResource(obj))
		return 0;
	__unsafe_unretained RgfxResource *r = (RgfxResource *)obj;
	return r->_objId;
}

/// An act of `kind` (an RGFX_BUFFER_ESCAPED_* value) that hands the app, or writes where its GPU
/// reads, an identity of `r` with no wire message: a covered no-copy buffer's GPU address, or a
/// texture's resource id over one, read by the app or written by an argument encoder, or the
/// object joining a residency set. The first such act of the buffer's life posts its note
/// (RGFX_CMD_BUFFER_ESCAPED), before the act returns, and every later act of it or of a texture
/// over it is one relaxed load. The note goes ahead of every command buffer committed after a
/// load that finds it gone: the post comes before the release store that clears the flag, and a
/// commit takes an acquire fence before it posts what the serialiser holds (RgfxCommandBuffer's
/// commit).
inline void RgfxEscapes(__unsafe_unretained RgfxResource *_Nonnull r, uint32_t kind)
{
	if (__atomic_load_n(&r->_rgfxEscape, __ATOMIC_RELAXED) != 0)
		[r rgfxNoteEscape:kind];
}

/// Every act by which the CPU may reach `r`'s bytes, or by which a shader may reach them with no
/// command buffer naming it (its address or identity leaves, or a texture lies over it): the Shared
/// heap it is or lies in is in the pool from here, for good (RgfxHeapHome.hpp). May wait for the
/// command buffers in flight that name the heap. A load for any other object.
inline void RgfxSettleHeap(__unsafe_unretained id _Nullable obj)
{
	if (!RgfxIsResource(obj))
		return;
	if (RgfxHeapHome *home = ((RgfxResource *)obj)->_rgfxHome)
		home->settle();
}

/// The slow path of RgfxEndDrawCopies.
void RgfxEndDrawCopiesOf(RgfxResource *_Nonnull buffer);

/// Whether the process ever had a buffer command buffers may draw from a copy of it: where it had
/// none, one load answers for every object an encoder names.
extern std::atomic<bool> gRgfxAnyDrawCopies;

/// Whether `obj` is a buffer command buffers may draw from a copy of it (`_rgfxDrawCopies`).
inline bool RgfxMayDrawCopy(__unsafe_unretained id _Nullable obj)
{
	return gRgfxAnyDrawCopies.load(std::memory_order_relaxed) && RgfxIsResource(obj) &&
	       __atomic_load_n(&((RgfxResource *)obj)->_rgfxDrawCopies, __ATOMIC_RELAXED) != 0;
}

/// Every act by which the GPU may write `obj`, or by which its bytes may be reached or changed with
/// no question asked of it: no command buffer committed after it draws a copy of it, for good. A
/// load for any object that is no such buffer.
inline void RgfxEndDrawCopies(__unsafe_unretained id _Nullable obj)
{
	if (RgfxMayDrawCopy(obj))
		RgfxEndDrawCopiesOf((RgfxResource *)obj);
}

/// The protection options `descriptor` (a texture's or a heap's) asks for: its
/// `protectionOptions` where it answers one, else 0.
uint64_t rgfxProtectionAskedOf(id _Nullable descriptor);

/// Says in the log, once a process, that a make's descriptor asks for protection options, where
/// it does. The device protects no content, and the make answers as it does without them.
void rgfxNoteProtectionAsk(id _Nullable descriptor);

/// Whether `a`'s memory meets `b`'s: both lie in one heap over byte ranges that meet.
BOOL RgfxResourcesAlias(RgfxResource *a, id _Nullable b);

/// Counts `r`'s memory in flight in one more command buffer, as the buffer is submitted.
inline void RgfxInFlightBegin(__unsafe_unretained RgfxResource *r)
{
	__atomic_fetch_add(r->_rgfxInFlightAt, 1u, __ATOMIC_SEQ_CST);
}

/// Counts `r`'s memory out of one command buffer, as the buffer's results land where the CPU
/// sees them, and wakes the threads waiting for it (RgfxResourceWaitUntilComplete) where none
/// is left.
void RgfxInFlightEnd(__unsafe_unretained RgfxResource *r);

/// The resource SPI's isComplete and isWriteComplete (RGFX_RESOURCE_SPI): whether no command
/// buffer that names `r`'s memory is in flight.
BOOL RgfxResourceIsComplete(__unsafe_unretained RgfxResource *r);

/// The resource SPI's waitUntilComplete (RGFX_RESOURCE_SPI): returns once no command buffer that
/// names `r`'s memory is in flight, or once RgfxResourceWaitsStop was called.
void RgfxResourceWaitUntilComplete(__unsafe_unretained RgfxResource *r);

/// Ends RgfxResourceWaitUntilComplete's waits, those under way and every later one: no thread
/// takes the process's completions as they come any more (its completion thread ended, or never
/// started), so a count in flight may not fall until a waiter of a command buffer takes them. A
/// wait then returns at once, as it did before any wait was kept.
void RgfxResourceWaitsStop(void);

/// Whether RgfxResourceWaitsStop was called.
bool RgfxResourceWaitsStopped(void);
#endif

/// The modes `resourceOptions` holds, of a class that answers those: in its @implementation.
#define RGFX_RESOURCE_MODES                                                                        \
	-(MTLStorageMode)storageMode                                                                   \
	{                                                                                              \
		return static_cast<MTLStorageMode>((self.resourceOptions & MTLResourceStorageModeMask) >>  \
		                                   MTLResourceStorageModeShift);                           \
	}                                                                                              \
	RGFX_RESOURCE_MODES_BUT_STORAGE

/// The same but for `storageMode`, for a class that answers that itself.
#define RGFX_RESOURCE_MODES_BUT_STORAGE                                                            \
	-(MTLCPUCacheMode)cpuCacheMode                                                                 \
	{                                                                                              \
		return static_cast<MTLCPUCacheMode>(                                                       \
		    (self.resourceOptions & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift); \
	}                                                                                              \
	-(MTLHazardTrackingMode)hazardTrackingMode                                                     \
	{                                                                                              \
		return static_cast<MTLHazardTrackingMode>(                                                 \
		    (self.resourceOptions & MTLResourceHazardTrackingModeMask) >>                          \
		    MTLResourceHazardTrackingModeShift);                                                   \
	}

/// The resource SPI members (RgfxMetalPrivate.h) a buffer and a texture answer alike, as Metal's
/// (measured on the M3 Max under macOS 27):
///  - allocationID: the id of the allocation it lies in, which a heap's resources share;
///  - doesAliasResource: YES only where both lie in one heap over byte ranges that meet, so a
///    resource in no heap aliases nothing, itself included; doesAliasAllResources:count: and
///    doesAliasAnyResources:count: ask it of each of a list (YES and NO for an empty one);
///  - isComplete and isWriteComplete NO, and waitUntilComplete waits, while a command buffer
///    that names it, or a view of its memory, is submitted and its results are yet to land where
///    the CPU sees them: from its commitAndWaitUntilSubmitted's return, or its scheduling, to its
///    completion's take (RgfxInFlightBegin, RgfxInFlightEnd), for any use. That is the Intel
///    630's answer (macOS 26.7.1); the M3 Max answers isComplete NO for any use and
///    isWriteComplete NO for a write alone, and waits too; the AMD 5300M answers YES and returns
///    at once. All three answer YES and return at once for a buffer not yet scheduled, or not
///    committed. Apple's GL renderer reads a texture back with getBytes: after its
///    waitUntilComplete and a synchronize on a queue of its own, which does not wait for the
///    draw's queue: an answer at once read the texture as it was before the draw;
///  - isPurgeable YES once made Volatile or Empty, NO before and once NonVolatile again.
/// The macro goes in the class's @implementation.
#define RGFX_RESOURCE_SPI                                                                          \
	-(uint64_t)allocationID                                                                        \
	{                                                                                              \
		return self.rgfxAllocationId;                                                              \
	}                                                                                              \
	-(BOOL)doesAliasResource : (id<MTLResource>)resource                                           \
	{                                                                                              \
		return RgfxResourcesAlias(self, resource);                                                 \
	}                                                                                              \
	-(BOOL)doesAliasAllResources : (const id<MTLResource> _Nonnull[_Nullable])resources count      \
	    : (NSUInteger)count                                                                        \
	{                                                                                              \
		for (NSUInteger i = 0; i < count; i++) {                                                   \
			if (!RgfxResourcesAlias(self, resources[i]))                                           \
				return NO;                                                                         \
		}                                                                                          \
		return YES;                                                                                \
	}                                                                                              \
	-(BOOL)doesAliasAnyResources : (const id<MTLResource> _Nonnull[_Nullable])resources count      \
	    : (NSUInteger)count                                                                        \
	{                                                                                              \
		for (NSUInteger i = 0; i < count; i++) {                                                   \
			if (RgfxResourcesAlias(self, resources[i]))                                            \
				return YES;                                                                        \
		}                                                                                          \
		return NO;                                                                                 \
	}                                                                                              \
	-(BOOL)isComplete                                                                              \
	{                                                                                              \
		return RgfxResourceIsComplete(self);                                                       \
	}                                                                                              \
	-(BOOL)isWriteComplete                                                                         \
	{                                                                                              \
		return RgfxResourceIsComplete(self);                                                       \
	}                                                                                              \
	-(void)waitUntilComplete                                                                       \
	{                                                                                              \
		RgfxResourceWaitUntilComplete(self);                                                       \
	}                                                                                              \
	-(BOOL)isPurgeable                                                                             \
	{                                                                                              \
		return self.rgfxIsPurgeable;                                                               \
	}

/// What the descriptions of Metal's own resources (`formattedDescription:`, SPI) say of
/// `resource`, one "name = value" each: its label, and its CPU cache, storage and hazard tracking
/// modes and its options. The last two are worded by Metal's own MTLHazardTrackingModeString and
/// MTLResourceOptionsString, where the guest's Metal has them, and are numbers where it does not.
NSString *RgfxLabelText(id<MTLResource> resource);
NSArray<NSString *> *RgfxResourceModeTexts(id<MTLResource> resource);
/// Its purgeable state, "purgeableState = ...", which asking leaves as it is.
NSString *RgfxPurgeableText(id<MTLResource> resource);

/// A description of `object` as Metal's objects give theirs: its class and address, then each of
/// `fields` on a line of its own, indented by `indent` + 4 spaces.
NSString *RgfxDescriptionOf(id object, NSArray<NSString *> *fields, NSUInteger indent);

/// The options Metal answers for an object made with `options`: a Default hazard tracking mode is
/// `fallback`, as Metal resolves it as it makes the object (Untracked for a heap, Tracked for a
/// resource in no heap; measured on the M3 Max under macOS 27).
static inline MTLResourceOptions RgfxResolveHazardTracking(MTLResourceOptions options,
                                                           MTLResourceOptions fallback)
{
	return (options & MTLResourceHazardTrackingModeMask) != 0 ? options : (options | fallback);
}

NS_ASSUME_NONNULL_END

#endif // RGFX_RESOURCE_H_
