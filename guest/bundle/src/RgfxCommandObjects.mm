/*
 * RgfxCommandObjects: see RgfxCommandObjects.h for the object graph and conventions.
 * Each encoder selector is a thin forwarder to the matching RgfxEncoder op; the op
 * stream, its framing and the command-buffer header are RgfxEncoder's (RgfxEncoder.hpp),
 * which mirrors the host decoder crates/reims-vgpu/src/graphics/decode/{cmdbuf,render,
 * compute,blit}.rs. Our own ObjC++; no Apple private SPI.
 *
 * ARGUMENT HANDLES. Every resource/pipeline/state/event argument Metal hands an
 * encoder is one of our RgfxResource wrappers; `rgfxId` reads its host handle (0 for
 * nil), as the convention requires.
 *
 * SINGLE vs ARRAY ops. Where the wire has only the array form of a binding op (a stage's samplers,
 * for one), the single Metal selector (setVertexSamplerState:atIndex:) forwards a one-element array
 * at the given index, exactly as the host reads it.
 *
 * INLINE BYTES. The set*Bytes:length:atIndex: setters have no op of their own: the bytes go
 * to an upload chunk of the command buffer's in the device region (RgfxUploads.h), bound as a
 * buffer at their offset there.
 *
 * QUEUE BARRIERS. barrierAfterQueueStages:beforeStages: is RGFX_OP_QUEUE_BARRIER, with its raw
 * stages, at each call: the host carries it out on the encoder at its place, and the queue keeps
 * no fences for it. Every host offers RGFX_FEATURE_QUEUE_BARRIER, and the kext takes it.
 *
 * Of the render SPI with no public selector these classes send three: line width, provoking vertex
 * and primitive restart. The depth/stencil "cleared" hints do nothing, as Metal's base encoders
 * do; tile dispatches over a region, vertex-amplification modes and GPU-side control flow are
 * refused and logged (RgfxUnsupported.h); the blit fills and the invalidations raise an
 * unrecognized selector, as Metal's x86 encoders do; and the others are absent, as from the x86
 * Macs' encoders (tests/protocol_members.txt). The wire has an op for each, which the host
 * decodes and no RgfxEncoder method writes. Of the three sent, rt builds a line width of 1 and an
 * enabled primitive restart (crates/reims-vgpu-vulkan's rt_platform render.rs). The public
 * members of features the device does not support
 * (function tables, acceleration structures, mesh and object stages, counters, tensors,
 * depth bounds, colour attachment maps, depth store-action options) do nothing on the wire
 * and are logged (RgfxUnsupported.h).
 */

#import "RgfxCommandObjects.h"
#include "RgfxLogOnce.hpp"
#import "RgfxBuffer.h"
#import "RgfxComputePipelineState.h"
#import "RgfxDescriptorRead.h"
#import "RgfxEvent.h"
#import "RgfxGLFunction.h"
#import "RgfxSharedEvent.h"
#import "RgfxIOSurface.h"
#import "RgfxIndirectCommandBuffer.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxMetalPrivate.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxResidencySet.h"
#import "RgfxUnsupported.h"
#import "RgfxUploads.h"

#include <Block.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <mach/mach_time.h>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <os/lock.h>
#include <vector>

// The GPU time of the process's command buffers completed and not yet handed to the kext, in
// nanoseconds: each completion adds its buffer's (rgfxNoteGPUTimes:), and the completion thread's
// wait hands the sum over (rgfxKextWaitCompletions, RgfxMetalDevice.mm), where the kext takes it
// (kRgfxKextFeatureGpuTime). Defined here, with the wrappers the unit tests link too.
std::atomic<uint64_t> gRgfxGpuNsPending{0};

#include "../../kext/src/RgfxUserClientABI.hpp" // kRgfxPublishWrites
#include "RgfxCommitOrder.hpp"
#include "RgfxPieces.hpp"
#include "RgfxCompletionThread.hpp"
#include "RgfxEncoder.hpp"
#include "RgfxMemoryShadow.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxRegion.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxResidentChanges.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSubmittedWaits.hpp"
#include "RgfxTextureUploads.hpp"
#include "reims_graphics_wire.h"
#include "RgfxLog.hpp"

namespace {

// The guest's host time in seconds, the clock CACurrentMediaTime reads (mach_absolute_time).
CFTimeInterval rgfxHostTime()
{
	static mach_timebase_info_data_t timebase = [] {
		mach_timebase_info_data_t t = {};
		mach_timebase_info(&t);
		return t;
	}();
	return static_cast<CFTimeInterval>(mach_absolute_time()) * timebase.numer / timebase.denom /
	       1e9;
}

} // namespace

// The logs of a command buffer: none, as the device runs no shader that logs.
@interface RgfxLogContainer : NSObject <MTLLogContainer>
@end

@implementation RgfxLogContainer
RGFX_LOG_UNRECOGNIZED

- (NSUInteger)countByEnumeratingWithState:(NSFastEnumerationState *)state
                                  objects:(id __unsafe_unretained _Nullable[_Nonnull])buffer
                                    count:(NSUInteger)len
{
	return 0;
}
@end

// One encoder of a command buffer whose descriptor asked for the encoders' execution status, which
// the buffer's error names it by (MTLCommandBufferEncoderInfoErrorKey). The buffer and the encoder
// both hold it: an encoder goes at its end, and is told its label and signposts till then.
@interface RgfxEncoderInfo : NSObject <MTLCommandBufferEncoderInfo>
@property(readwrite, nonatomic) NSString *label;
@property(readwrite, nonatomic) MTLCommandEncoderErrorState errorState;
- (void)rgfxAddSignpost:(NSString *)string;
@end

@implementation RgfxEncoderInfo {
	NSMutableArray<NSString *> *_signposts;
}
RGFX_LOG_UNRECOGNIZED

// The protocol's property is not declared copy, so the setter copies.
- (void)setLabel:(NSString *)label
{
	_label = [label copy];
}
- (void)rgfxAddSignpost:(NSString *)string
{
	if (string == nil)
		return;
	if (_signposts == nil)
		_signposts = [NSMutableArray array];
	[_signposts addObject:[string copy]];
}
RGFX_ANSWERS(NSArray<NSString *> *, debugSignposts, [NSArray arrayWithArray:_signposts ?: @[]])
@end

namespace {

// What a mesh command answers where the host makes no mesh pipeline (RGFX_FEATURE_MESH_PIPELINES):
// no mesh pipeline can be made, so it draws nothing.
constexpr const char *kNoMeshes = "mesh shading (the host makes no mesh pipeline)";

/// Whether the `n`th (from 0) occurrence of a repeated log line is logged: the first alone, as
/// for every degradation (docs/conventions.md); `count` counts them all.
bool logEventOp(std::atomic<uint64_t> &count, uint64_t *n)
{
	*n = count.fetch_add(1, std::memory_order_relaxed);
	return *n == 0;
}

// The process's command buffers posted and held: every queue's rgfxHeldBuffers together.
std::atomic<uint32_t> gHeldBuffers{0};
// The process's command buffers between their look at that count and their place on their rings, of
// those that may run with a Shared heap in the GPU's memory (RgfxHeapPost).
std::atomic<uint32_t> gHeapPosts{0};

/// One such buffer's count, from begin() to end() or its scope's end.
class RgfxHeapPost {
public:
	RgfxHeapPost() = default;
	RgfxHeapPost(const RgfxHeapPost &) = delete;
	RgfxHeapPost &operator=(const RgfxHeapPost &) = delete;
	~RgfxHeapPost() { end(); }
	void begin()
	{
		gHeapPosts.fetch_add(1, std::memory_order_seq_cst);
		m_counted = true;
	}
	void end()
	{
		if (std::exchange(m_counted, false))
			gHeapPosts.fetch_sub(1, std::memory_order_seq_cst);
	}

private:
	bool m_counted = false;
};

std::atomic<uint64_t> g_foreignEvents{0};
std::atomic<uint64_t> g_bytesDropped{0};

/// Puts an encoder's inline bytes (set*Bytes:length:atIndex:) in its command buffer's upload
/// chunks (RgfxUploads.h), answering the buffer and offset they lie at to bind; false, said in
/// the log, where no chunk could be had (the region has no room): the binding is not made, and
/// the command buffer fails with MTLCommandBufferErrorOutOfMemory when it completes.
bool rgfxPutBytes(RgfxUploadArena *uploads, RgfxUploadCursor &cursor, const void *bytes,
                  NSUInteger length, __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset)
{
	if (uploads != nullptr && uploads->put(cursor, bytes, length, buffer, offset)) {
		return true;
	}
	uint64_t n = 0;
	if (logEventOp(g_bytesDropped, &n)) {
		rgfxLogLine(@"RGFX: %lu inline bytes have no upload chunk (no region room): their binding is "
		            @"not made, and the command buffer fails",
		            (unsigned long)length);
	}
	return false;
}

/// The host handle naming `obj` (0 = nil). Every Metal object the guest sees is one
/// of our RgfxResource wrappers. These helpers take their object unretained: their callers hold
/// it for the call.
uint64_t rgfxId(__unsafe_unretained id obj)
{
	return RgfxResourceId(obj);
}

/// Records on `enc` that its command buffer uses the copy of app memory `obj` reaches, if any
/// (rgfxShadowOf: a no-copy buffer's, or a texture's over one), which its commit syncs in and,
/// where it `writes`, its completion writes back.
void rgfxNoteShadowUse(RgfxEncoder *enc, __unsafe_unretained id obj, bool writes)
{
	if (enc == nullptr || obj == nil || !RgfxMemoryShadow::anyLive())
		return;
	if (std::shared_ptr<RgfxMemoryShadow> shadow = rgfxShadowOf(obj))
		enc->noteShadowUse(shadow, writes);
}

/// The objects a command buffer keeps from its encode until it completes or goes
/// (RgfxEncoder::setKeeper): locked, as a parallel pass's sub-encoders keep on their own threads.
/// Each object comes once a command buffer (its keep stamp), so the lock is taken once an object.
/// The resources among them are in flight from the buffer's submission (begin) until its
/// results land where the CPU sees them (land): the resource SPI's isComplete answers NO and its
/// waitUntilComplete waits meanwhile (RGFX_RESOURCE_SPI).
struct RgfxKept {
	os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
	std::vector<id> objects;
	// A command buffer generally holds only RgfxResource objects. Keep one
	// owning array, and record the indexes of the exceptions only. No second
	// resource array to grow or to populate on every first naming.
	std::vector<size_t> otherIndexes;

	// The caller holds lock, so the owning array cannot move or be cleared.
	// The prefix is in objects, including any non-resource objects in it.
	template <typename Visit> void visitResources(size_t prefix, Visit visit)
	{
		if (__builtin_expect(otherIndexes.empty(), 1)) {
			for (size_t i = 0; i < prefix; ++i)
				visit((RgfxResource *)objects[i]);
			return;
		}
		size_t from = 0;
		for (size_t skip : otherIndexes) {
			if (skip >= prefix)
				break;
			for (; from < skip; ++from)
				visit((RgfxResource *)objects[from]);
			from = skip + 1;
		}
		for (; from < prefix; ++from)
			visit((RgfxResource *)objects[from]);
	}

	// The exact prefix present at begin. Later additions are held too but
	// are not counted out of flight at land.
	size_t inFlight = 0;
	bool begun = false;
	bool landed = false;

	/// Counts the resources kept so far in flight (RgfxInFlightBegin), once, and only before
	/// land: the buffer is submitted.
	void begin()
	{
		os_unfair_lock_lock(&lock);
		if (!begun && !landed) {
			inFlight = objects.size();
			visitResources(inFlight, [](__unsafe_unretained RgfxResource *r) {
				RgfxInFlightBegin(r);
			});
			begun = true;
		}
		os_unfair_lock_unlock(&lock);
	}

	/// Counts the resources begin counted out of flight (RgfxInFlightEnd), once: the buffer's
	/// results are where the CPU sees them, or it goes without them.
	void land()
	{
		os_unfair_lock_lock(&lock);
		if (begun && !landed) {
			visitResources(inFlight, [](__unsafe_unretained RgfxResource *r) {
				RgfxInFlightEnd(r);
			});
		}
		landed = true;
		os_unfair_lock_unlock(&lock);
	}

	/// Keeps what `other` keeps too (a part's, RgfxCmdBuffer's rgfxCutPass).
	void keepAll(RgfxKept &other)
	{
		os_unfair_lock_lock(&other.lock);
		objects = other.objects;
		otherIndexes = other.otherIndexes;
		os_unfair_lock_unlock(&other.lock);
	}

	/// Lets every object go, outside the lock (a dealloc may run), landed first.
	void clear()
	{
		land();
		std::vector<id> gone;
		os_unfair_lock_lock(&lock);
		gone.swap(objects);
		otherIndexes.clear();
		os_unfair_lock_unlock(&lock);
	}
};

/// The keeper of a command buffer with retained references (RgfxEncoder::setKeeper): `context`
/// is the buffer's RgfxKept; `resource` says whether `object` is an RgfxResource.
void rgfxKeep(void *context, const void *object, bool resource)
{
	RgfxKept *kept = static_cast<RgfxKept *>(context);
	os_unfair_lock_lock(&kept->lock);
	// Delay the first allocation until an object is actually named.
	if (__builtin_expect(kept->objects.empty(), 0))
		kept->objects.reserve(32);
	if (__builtin_expect(!resource, 0))
		kept->otherIndexes.push_back(kept->objects.size());
	kept->objects.push_back((__bridge id)object);
	os_unfair_lock_unlock(&kept->lock);
}

/// Records on `enc` that its command buffer runs `state`, where the host is not known to have
/// compiled it (RgfxEncoder::noteCompile).
void rgfxNoteCompile(RgfxEncoder *enc, __unsafe_unretained id state)
{
	if (![state isKindOfClass:[RgfxPipelineState class]])
		return;
	const RgfxPipelineCompiled &compiled = [(RgfxPipelineState *)state rgfxCompiled];
	if (!compiled->load(std::memory_order_acquire))
		enc->noteCompile(compiled);
}

/// How an encoder names a resource (rgfxNote): only by its id (a pipeline, a state, a fence);
/// as one the command buffer reads, writes, or binds to a function, which may write it.
enum RgfxNaming { kRgfxNamed, kRgfxReads, kRgfxWrites, kRgfxBinds };

/// Records on `enc` the use of the copy of app memory our `obj` reaches (rgfxNoteShadowUse), as
/// the naming `how` uses it: a bound texture writes it where its usage has ShaderWrite. Whether
/// `obj` reaches one.
bool rgfxNoteShadowAs(RgfxEncoder *enc, __unsafe_unretained id obj, RgfxNaming how)
{
	if (std::shared_ptr<RgfxMemoryShadow> shadow = rgfxShadowOf(obj)) {
		bool writes = how == kRgfxWrites;
		if (how == kRgfxBinds)
			writes = ![obj isKindOfClass:[RgfxTexture class]] ||
			         ([(RgfxTexture *)obj usage] & MTLTextureUsageShaderWrite) != 0;
		enc->noteShadowUse(shadow, writes);
		return true;
	}
	return false;
}

/// rgfxId of `obj`, named by an encoder of `enc`'s command buffer as `how` says, which the buffer
/// keeps where it keeps what it encodes (RgfxEncoder::setKeeper): one of ours once a command
/// buffer, by the stamp it records (RgfxResource's _rgfxKeptBy), any other each time it is not
/// the last named. A resource read, written or bound also has its copies noted: of app memory
/// (rgfxNoteShadowAs) and of an IOSurface (rgfxIOSurfaceNoteUse); `*overSurface` (when not null)
/// says whether it is a texture over an IOSurface or a view of one. One class lookup in all.
template <RgfxNaming how>
__attribute__((always_inline)) inline uint64_t rgfxNote(RgfxEncoder *enc, __unsafe_unretained id obj,
                                                        bool *overSurface = nullptr)
{
	// (Of a buffer drawn from a copy no id is noted, below, so each write of it is seen here.)
	uint64_t id = 0;
	if (enc != nullptr && enc->namedBefore((__bridge const void *)obj, &id))
		return id; // kept, and over no copy (RgfxEncoder::namedNote)
	if (!RgfxIsResource(obj)) {
		if (enc != nullptr && obj != nil)
			enc->keep((__bridge const void *)obj, false);
		return 0;
	}
	__unsafe_unretained RgfxResource *r = (RgfxResource *)obj;
	const bool surface = r->_rgfxSurfaceRoot != nil;
	bool mayHaveShadow = RgfxMemoryShadow::anyLive();
	const bool copies = __atomic_load_n(&r->_rgfxDrawCopies, __ATOMIC_RELAXED) != 0;
	if (copies && (how == kRgfxWrites || how == kRgfxBinds))
		RgfxEndDrawCopiesOf(r);
	if (how != kRgfxNamed) {
		if (overSurface != nullptr)
			*overSurface = surface;
		if (enc != nullptr && mayHaveShadow)
			mayHaveShadow = rgfxNoteShadowAs(enc, obj, how);
		if (surface)
			rgfxIOSurfaceNoteUse(enc, obj);
	}
	id = r->_objId;
	if (enc != nullptr) {
		const uint64_t stamp = enc->keepStamp();
		if (__atomic_load_n(&r->_rgfxKeptBy, __ATOMIC_RELAXED) != stamp) {
			__atomic_store_n(&r->_rgfxKeptBy, stamp, __ATOMIC_RELAXED);
			enc->keep((__bridge const void *)obj, true);
			if (__builtin_expect(r->_rgfxHome != nullptr, 0))
				enc->noteHeapHome(*r->_rgfxHome);
		}
		// A buffer's shadow, its texture's backing buffer and a view's
		// parent are fixed at creation. A lookup that found no shadow on
		// this object is conclusive even if another object has one.
		// A name alone performs no lookup and stays conservative.
		if (!surface && !mayHaveShadow && !copies)
			enc->namedNote((__bridge const void *)obj, id);
	}
	return id;
}

/// rgfxId of an object an encoder of the command buffer names, which the buffer keeps where it
/// keeps what it encodes.
uint64_t rgfxNamed(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxNamed>(enc, obj);
}

/// rgfxId of a resource the command buffer only reads (a blit's source, an index or indirect
/// buffer).
uint64_t rgfxReads(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxReads>(enc, obj);
}

/// rgfxId of a resource the command buffer writes (a blit's destination, a fill, a synchronize,
/// a render attachment).
uint64_t rgfxWrites(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxWrites>(enc, obj);
}

/// rgfxId of a resource bound to a shader, which may write a buffer, and a texture whose usage
/// has ShaderWrite; `*overSurface` as rgfxNote's.
uint64_t rgfxBinds(RgfxEncoder *enc, __unsafe_unretained id obj, bool *overSurface = nullptr)
{
	return rgfxNote<kRgfxBinds>(enc, obj, overSurface);
}

/// rgfxId of a resource used with `usage` (useResource:usage:), which writes it where the usage
/// has Write: a texture over an IOSurface, or a view of one, among them.
uint64_t rgfxUses(RgfxEncoder *enc, __unsafe_unretained id obj, MTLResourceUsage usage)
{
	const bool writes = (usage & MTLResourceUsageWrite) != 0;
	if (!writes && !RgfxMemoryShadow::anyLive())
		return rgfxReads(enc, obj);
	if (writes) {
		rgfxIOSurfaceNoteWrite(enc, obj);
		RgfxEndDrawCopies(obj);
	}
	rgfxNoteShadowUse(enc, obj, writes);
	rgfxIOSurfaceNoteUse(enc, obj);
	return rgfxNamed(enc, obj);
}

/// Records that the op about to be put draws by the indices of `buffer`, named at `field` of its
/// body, where it may be drawn from a copy (RgfxNoteDrawn).
__attribute__((always_inline)) inline void rgfxNoteIndices(RgfxEncoder *enc,
                                                           __unsafe_unretained id buffer,
                                                           size_t field)
{
	if (__builtin_expect(RgfxMayDrawCopy(buffer), 0))
		RgfxNoteDrawn(*enc, (RgfxBuffer *)buffer, enc->streamBytes() + RGFX_OP_BODY_OFFSET + field);
}

/// The records of one encoding call's list, which the encoder copies before the call returns: a
/// short list lies on the stack, a longer one in a vector. Each record starts as zeros, as the
/// host reads all of it: a field the call leaves alone, padding among them, is 0 there and never
/// what the stack held.
template <typename Binding>
class RgfxBindingScratch {
public:
	Binding *forCount(NSUInteger count)
	{
		if (count <= kLocal) {
			std::fill_n(m_local, count, Binding{});
			return m_local;
		}
		m_large.resize(count);
		return m_large.data();
	}

private:
	// Of the records wider than a buffer's with its stride (a viewport is 48 bytes) half as many, so
	// that no list takes more than 768 bytes of the app's stack.
	static constexpr NSUInteger kLocal =
	    sizeof(Binding) > sizeof(RgfxBufferStrideBinding) ? 16 : 32;
	Binding m_local[kLocal];
	std::vector<Binding> m_large;
};

// A stage's bindings, for `op`, the stage's array op of the kind (RgfxEncoder::setBindings), each
// noted and named as the encoder binds it. A texture is recorded in `surfaces`, the stage's
// textures over IOSurfaces, where the stage keeps them. The caller holds each object for the call
// (objc_externally_retained at the encoders).

__attribute__((always_inline)) inline void rgfxSetBuffer(RgfxEncoder *enc, uint16_t op,
                                                         __unsafe_unretained id buffer,
                                                         NSUInteger offset, NSUInteger index)
{
	RgfxBufferBinding e = {};
	e.buffer_obj_id = rgfxBinds(enc, buffer);
	e.offset = offset;
	enc->setBindings(op, index, &e, 1);
}

void rgfxSetBuffers(RgfxEncoder *enc, uint16_t op, const id<MTLBuffer> *buffers,
                    const NSUInteger *offsets, NSRange range)
{
	std::vector<RgfxBufferBinding> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	enc->setBindings(op, range.location, b.data(), static_cast<uint32_t>(range.length));
}

void rgfxSetStridedBuffers(RgfxEncoder *enc, uint16_t op, const id<MTLBuffer> *buffers,
                           const NSUInteger *offsets, const NSUInteger *strides, NSRange range)
{
	std::vector<RgfxBufferStrideBinding> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(enc, buffers[i]);
		b[i].offset = offsets[i];
		b[i].stride = strides[i];
	}
	enc->setBindings(op, range.location, b.data(), static_cast<uint32_t>(range.length));
}

__attribute__((always_inline)) inline void rgfxSetTexture(RgfxEncoder *enc, uint16_t op,
                                                          RgfxSurfaceBindings *surfaces,
                                                          __unsafe_unretained id<MTLTexture> texture,
                                                          NSUInteger index)
{
	bool overSurface = false;
	RgfxTextureBinding e = {};
	e.texture_obj_id = rgfxBinds(enc, texture, &overSurface);
	if (surfaces != nullptr)
		surfaces->bind(index, texture, overSurface);
	enc->setBindings(op, index, &e, 1);
}

void rgfxSetTextures(RgfxEncoder *enc, uint16_t op, RgfxSurfaceBindings *surfaces,
                     const id<MTLTexture> *textures, NSRange range)
{
	std::vector<RgfxTextureBinding> t(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(enc, textures[i], &overSurface);
		if (surfaces != nullptr)
			surfaces->bind(range.location + i, textures[i], overSurface);
	}
	enc->setBindings(op, range.location, t.data(), static_cast<uint32_t>(range.length));
}

__attribute__((always_inline)) inline void rgfxSetSampler(RgfxEncoder *enc, uint16_t op,
                                                          __unsafe_unretained id sampler,
                                                          NSUInteger index)
{
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(enc, sampler);
	enc->setBindings(op, index, &e, 1);
}

void rgfxSetSamplers(RgfxEncoder *enc, uint16_t op, const id<MTLSamplerState> *samplers,
                     NSRange range)
{
	std::vector<RgfxSamplerBinding> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++)
		s[i].sampler_obj_id = rgfxNamed(enc, samplers[i]);
	enc->setBindings(op, range.location, s.data(), static_cast<uint32_t>(range.length));
}

__attribute__((always_inline)) inline void rgfxSetClampedSampler(RgfxEncoder *enc, uint16_t op,
                                                                 __unsafe_unretained id sampler,
                                                                 float lodMinClamp,
                                                                 float lodMaxClamp,
                                                                 NSUInteger index)
{
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	enc->setBindings(op, index, &e, 1);
}

void rgfxSetClampedSamplers(RgfxEncoder *enc, uint16_t op, const id<MTLSamplerState> *samplers,
                            const float *lodMinClamps, const float *lodMaxClamps, NSRange range)
{
	std::vector<RgfxSamplerLodBinding> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(enc, samplers[i]);
		std::memcpy(&s[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&s[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	enc->setBindings(op, range.location, s.data(), static_cast<uint32_t>(range.length));
}

// A cache hit after rgfxUses means this object has no surface or app
// memory copy. The original write and shadow notes precede this check.
// Each stage still holds and examines its own residents at the next draw.
inline RgfxSurfaceBindings::Residency rgfxResidency(RgfxEncoder *enc,
                                                  __unsafe_unretained id resource,
                                                  MTLResourceUsage usage)
{
	uint64_t ignored = 0;
	if ((usage & MTLResourceUsageWrite) != 0 ||
	    (enc && enc->namedBefore((__bridge const void *)resource, &ignored)))
		return RgfxSurfaceBindings::Residency::None;
	return RgfxSurfaceBindings::classify(resource);
}

/// Logs a command buffer's flush of ICB records (RgfxSerializer::flushIcbWrites): the process's
/// first 16, then each one longer than any before, with its messages, bytes and time.
void rgfxNoteIcbFlush(const RgfxIcbFlush &flush)
{
	static std::atomic<uint32_t> logged{0};
	static std::atomic<uint64_t> longest{0};
	uint64_t was = longest.load(std::memory_order_relaxed);
	bool longer = false;
	while (flush.nanoseconds > was &&
	       !(longer = longest.compare_exchange_weak(was, flush.nanoseconds,
	                                                std::memory_order_relaxed))) {
	}
	if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || longer) {
		rgfxLogLine(@"RGFX: ICB_WRITE flush: %u messages, %llu bytes, %llu us", flush.messages,
		            (unsigned long long)flush.bytes, (unsigned long long)(flush.nanoseconds / 1000));
	}
}

/// The RGFX_RESOURCE_KIND_* of a Metal resource, for the resource-reference ops. A visible
/// function table is none: the host makes nothing resident, and its table is read through its
/// gpuResourceID, so a useResource: of one only keeps it while the command buffer runs.
uint32_t rgfxAskResourceKind(__unsafe_unretained id<MTLResource> res)
{
	if ([res conformsToProtocol:@protocol(MTLBuffer)])
		return RGFX_RESOURCE_KIND_BUFFER;
	if ([res conformsToProtocol:@protocol(MTLTexture)])
		return RGFX_RESOURCE_KIND_TEXTURE;
	if ([res conformsToProtocol:@protocol(MTLIndirectCommandBuffer)])
		return RGFX_RESOURCE_KIND_ICB;
	return RGFX_RESOURCE_KIND_NONE;
}

/// rgfxAskResourceKind's answer, which one of our objects keeps (`_rgfxKind`): an app that uses
/// argument buffers names a resource here once an encoder, and a protocol check takes the
/// runtime's lock for each class it walks.
uint32_t rgfxResourceKind(__unsafe_unretained id<MTLResource> res)
{
	if (!RgfxIsResource(res))
		return rgfxAskResourceKind(res);
	__unsafe_unretained RgfxResource *r = (RgfxResource *)res;
	uint8_t kept = __atomic_load_n(&r->_rgfxKind, __ATOMIC_RELAXED);
	if (kept == 0) {
		kept = static_cast<uint8_t>(rgfxAskResourceKind(res) + 1);
		__atomic_store_n(&r->_rgfxKind, kept, __ATOMIC_RELAXED);
	}
	return kept - 1u;
}

#if RgfxMakesResidencySets
/// Whether `texture`'s usage lets a shader write it: ShaderWrite, or Unknown, which allows every use.
bool rgfxShadersMayWrite(__unsafe_unretained id<MTLTexture> texture)
{
	const MTLTextureUsage usage = texture.usage;
	return usage == MTLTextureUsageUnknown || (usage & MTLTextureUsageShaderWrite) != 0;
}

/// The most resources an op of rgfxDeclareOverBuffers names.
constexpr size_t kResidentsPerOp = 1024;
#endif

/// The level of `t` whose size is `other`'s first level's, in `*level`; false where none is.
bool rgfxLevelMatching(id<MTLTexture> t, id<MTLTexture> other, NSUInteger *level)
{
	for (NSUInteger m = 0; m < t.mipmapLevelCount; m++) {
		if (std::max<NSUInteger>(1, t.width >> m) == other.width &&
		    std::max<NSUInteger>(1, t.height >> m) == other.height &&
		    std::max<NSUInteger>(1, t.depth >> m) == other.depth) {
			*level = m;
			return true;
		}
	}
	return false;
}

/// The slices a blit's whole-surface copy counts in `t`: its array length, six faces a cube.
NSUInteger rgfxSurfaceSlices(id<MTLTexture> t)
{
	NSUInteger slices = t.arrayLength != 0 ? t.arrayLength : 1;
	if (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray)
		slices *= 6;
	return slices;
}

/// The f64 bits of `v`, as a clear-colour/viewport field travels on the wire.
uint64_t f64bits(double v)
{
	uint64_t bits;
	std::memcpy(&bits, &v, sizeof(bits));
	return bits;
}

/// The colour attachments a render pass has.
constexpr uint32_t kRgfxPassColors = 8;

/// The textures a render pass's descriptor holds, each read of it once: a getter's answer is
/// retained and let go again, and an app may make thousands of passes a second.
struct RgfxPassTextures {
	struct Attachment {
		id<MTLTexture> texture;
		id<MTLTexture> resolve;
	};
	struct Color : Attachment {
		MTLRenderPassColorAttachmentDescriptor *descriptor;
		uint64_t textureId;
	};
	// Only populated descriptors construct ARC fields. Keep their textures
	// alive until the pass has passed validation and all writes are noted.
	std::optional<Color> colors[kRgfxPassColors];
	Attachment depth;
	Attachment stencil;
};

/// The texture a pass draws to where its descriptor attaches `t`: `t`, but for a texture over an
/// IOSurface with no CPU address and its views (RgfxHiddenSurfaceTexture).
id<MTLTexture> rgfxDrawnTo(id<MTLTexture> t)
{
	if (!RgfxIsResource(t))
		return t;
	RgfxResource *other = ((RgfxResource *)t)->_rgfxDrawnTo;
	return other != nil ? (id<MTLTexture>)other : t;
}

/// Fills a colour attachment record from a Metal descriptor, whose textures are `t`.
void fillColor(RgfxRenderPassColorAttachment *c, const RgfxPassTextures::Color &t)
{
	__unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = t.descriptor;
	*c = {};
	c->texture_obj_id = t.textureId;
	c->resolve_texture_obj_id = rgfxId(t.resolve);
	MTLClearColor cc = d.clearColor;
	c->clear_color_bits[0] = f64bits(cc.red);
	c->clear_color_bits[1] = f64bits(cc.green);
	c->clear_color_bits[2] = f64bits(cc.blue);
	c->clear_color_bits[3] = f64bits(cc.alpha);
	c->load_action = static_cast<uint32_t>(d.loadAction);
	c->store_action = static_cast<uint32_t>(d.storeAction);
	c->store_action_options = static_cast<uint32_t>(d.storeActionOptions);
	c->level = static_cast<uint32_t>(d.level);
	c->slice = static_cast<uint32_t>(d.slice);
	c->depth_plane = static_cast<uint32_t>(d.depthPlane);
	c->resolve_level = static_cast<uint32_t>(d.resolveLevel);
	c->resolve_slice = static_cast<uint32_t>(d.resolveSlice);
	c->resolve_depth_plane = static_cast<uint32_t>(d.resolveDepthPlane);
}

/// Records on `enc` the textures a pass writes, its attachments and their resolve targets: those
/// over an IOSurface or over app memory (a no-copy buffer's), and every one as the command
/// buffer's to keep.
void noteRenderPassWrites(RgfxEncoder *enc, const RgfxPassTextures &textures)
{
	auto note = [enc](__unsafe_unretained id<MTLTexture> t) {
		if (t == nil)
			return;
		rgfxIOSurfaceNoteWrite(enc, t);
		(void)rgfxWrites(enc, t);
	};
	for (const auto &color : textures.colors) {
		if (color) {
			note(color->texture);
			note(color->resolve);
		}
	}
	note(textures.depth.texture);
	note(textures.depth.resolve);
	note(textures.stencil.texture);
	note(textures.stencil.resolve);
}

/// The sample positions `d` holds (setSamplePositions:count:), as the pass's record carries them;
/// false where it holds none, so the pass keeps the device's default positions. Metal's descriptor
/// takes only counts of 2, 4 or 8 (measured on the M3 Max, macOS 27: any other count asserts in
/// setSamplePositions:count:), all within the record's sixteen.
bool fillSamplePositions(MTLRenderPassDescriptor *d, RgfxRenderPassSamplePositions *out)
{
	*out = {};
	const NSUInteger n = [d getSamplePositions:NULL count:0];
	if (n == 0 || n > RGFX_PASS_MAX_SAMPLE_POSITIONS)
		return false;
	MTLSamplePosition positions[RGFX_PASS_MAX_SAMPLE_POSITIONS];
	[d getSamplePositions:positions count:n];
	out->count = static_cast<uint32_t>(n);
	for (NSUInteger i = 0; i < n; i++) {
		std::memcpy(&out->position_bits[i][0], &positions[i].x, sizeof(uint32_t));
		std::memcpy(&out->position_bits[i][1], &positions[i].y, sizeof(uint32_t));
	}
	return true;
}

/// Whether `device` takes the sample positions `p` of a pass. Metal's render pass validation fails
/// an assertion at a count the device makes no texture of ("Custom sample positions were specified,
/// but the device does not support the number of samples supplied": measured on the M3 Max, macOS
/// 27, at 8), and takes any count it makes, whatever the attachments' sample count (4 positions on
/// a 2-sample pass, 2 on a 4-sample or a 1-sample one). The bundle answers no encoder for the pass
/// it refuses, sending nothing, and logs the first.
bool rgfxTakesSamplePositions(id<MTLDevice> device, const RgfxRenderPassSamplePositions &p)
{
	if ([device supportsTextureSampleCount:p.count])
		return true;
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true))
		rgfxLogLine(@"RGFX: a render pass of %u sample positions, a sample count the device does not "
		            @"make: answered no encoder",
		            p.count);
	return false;
}

/// The visibility result buffer of pass `d` (visibilityResultBuffer) and its type
/// (visibilityResultType, macOS 26), as the pass's record carries them, the buffer's write noted
/// on `enc` as an attachment's is (noteRenderPassWrites); false where the pass has none of ours,
/// so it carries none. A pass of type Accumulate adds each Counting result to the word at its
/// offset and ORs each Boolean one into it, as Metal's docs promise and the M3 Max under macOS
/// 27 does; the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1 reset it
/// (measured).
bool fillVisibility(RgfxEncoder *enc, MTLRenderPassDescriptor *d, RgfxRenderPassVisibility *out)
{
	*out = {};
	id<MTLBuffer> buffer = d.visibilityResultBuffer;
	if (buffer == nil)
		return false;
	rgfxIOSurfaceNoteWrite(enc, buffer);
	out->buffer_obj_id = rgfxWrites(enc, buffer);
	if (out->buffer_obj_id == 0)
		return false;
	static const bool typed =
	    [MTLRenderPassDescriptor instancesRespondToSelector:@selector(visibilityResultType)];
	if (typed)
		out->result_type = static_cast<uint32_t>(d.visibilityResultType);
	return true;
}

/// The rasterization rate map of pass `d` (rasterizationRateMap), named on `enc` so the command
/// buffer keeps it until it completes; false where the pass has none of ours, so it carries none.
bool fillRateMap(RgfxEncoder *enc, MTLRenderPassDescriptor *d, RgfxRenderPassRateMap *out)
{
	*out = {};
	id<MTLRasterizationRateMap> map = d.rasterizationRateMap;
	if (map == nil)
		return false;
	out->map_obj_id = rgfxNamed(enc, map);
	return out->map_obj_id != 0;
}

/// The size of the target of pass `d`, which Metal's default viewport and scissor rectangle
/// cover: the smallest of its attachments (ours, RgfxTexture) at their levels, else its
/// renderTargetWidth and renderTargetHeight where it has none.
RgfxRenderTargetSize rgfxTargetSize(MTLRenderPassDescriptor *d)
{
	RgfxRenderTargetSize size = {UINT64_MAX, UINT64_MAX};
	auto meet = [&size](MTLRenderPassAttachmentDescriptor *a) {
		id t = a.texture;
		if (![t isKindOfClass:[RgfxTexture class]])
			return;
		RgfxTexture *texture = t;
		size.width = std::min<uint64_t>(size.width, std::max<NSUInteger>(1, texture.width >> a.level));
		size.height =
		    std::min<uint64_t>(size.height, std::max<NSUInteger>(1, texture.height >> a.level));
	};
	const auto attachments = RgfxEntriesOf(d.colorAttachments);
	for (uint32_t i = 0; i < kRgfxPassColors; i++)
		meet(attachments[i]);
	meet(d.depthAttachment);
	meet(d.stencilAttachment);
	if (size.width == UINT64_MAX)
		size = {d.renderTargetWidth, d.renderTargetHeight};
	return size;
}

/// Whether pass `d` is in OpenGL's mode, a private property of Metal's (`openGLModeEnabled`) that
/// the system's OpenGL renderer sets on each of its passes; false where the descriptor lacks it.
bool openGLPass(MTLRenderPassDescriptor *d)
{
	const id<RgfxOpenGLPassDescriptor> spi = (id)d;
	return [spi respondsToSelector:@selector(openGLModeEnabled)] && [spi openGLModeEnabled];
}

/// Translates pass `d` into the wire's pass descriptor `desc` (its size, depth and stencil) and its
/// colour attachments, `colors`, and answers how many those are: the highest set attachment's index
/// + 1, so a gap stays as an absent attachment. `textures` takes every texture the pass holds. Its
/// supportColorAttachmentMapping (macOS 26) is not carried, so each fragment output lands in the attachment of its index: the device answers no
/// Apple family, and a colour attachment map the encoder is given is logged and dropped
/// (setColorAttachmentMap:). With it and no map, the M3 Max under macOS 27 draws so too, where
/// the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1 draw no colour at all
/// (measured), and Metal's docs say neither: the lane takes the M3's.
uint32_t fillRenderPass(MTLRenderPassDescriptor *d, RgfxRenderPassDesc *desc,
                        RgfxRenderPassColorAttachment (&colors)[kRgfxPassColors],
                        RgfxPassTextures *textures)
{
	*desc = {};

	uint32_t count = 0;
	const auto attachments = RgfxEntriesOf(d.colorAttachments);
	for (uint32_t i = 0; i < kRgfxPassColors; i++) {
		MTLRenderPassColorAttachmentDescriptor *attachment = attachments[i];
		if (attachment == nil)
			continue;
		auto &color = textures->colors[i].emplace();
		color.descriptor = attachment;
		color.texture = rgfxDrawnTo(attachment.texture);
		color.resolve = rgfxDrawnTo(attachment.resolveTexture);
		color.textureId = rgfxId(color.texture);
		if (color.textureId != 0)
			count = i + 1;
	}
	for (uint32_t i = 0; i < count; i++) {
		if (const auto &color = textures->colors[i])
			fillColor(&colors[i], *color);
		else
			colors[i] = {}; // a gap the app never made: no texture
	}

	uint32_t flags = 0;
	const NSUInteger width = d.renderTargetWidth, height = d.renderTargetHeight;
	if (width != 0 || height != 0) {
		flags |= RGFX_PASS_FLAG_RT_SIZE;
		desc->render_target_width = static_cast<uint32_t>(width);
		desc->render_target_height = static_cast<uint32_t>(height);
	}
	if (const NSUInteger length = d.renderTargetArrayLength; length != 0) {
		flags |= RGFX_PASS_FLAG_RT_ARRAY_LENGTH;
		desc->render_target_array_length = static_cast<uint32_t>(length);
	}
	if (const NSUInteger samples = d.defaultRasterSampleCount; samples != 0) {
		flags |= RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT;
		desc->default_raster_sample_count = static_cast<uint32_t>(samples);
	}
	if (openGLPass(d))
		flags |= RGFX_PASS_FLAG_OPENGL_MODE;
	desc->flags = flags;

	MTLRenderPassDepthAttachmentDescriptor *dep = d.depthAttachment;
	textures->depth.texture = rgfxDrawnTo(dep.texture);
	textures->depth.resolve = rgfxDrawnTo(dep.resolveTexture);
	if (const uint64_t texture = rgfxId(textures->depth.texture); texture != 0) {
		desc->depth.texture_obj_id = texture;
		desc->depth.resolve_texture_obj_id = rgfxId(textures->depth.resolve);
		desc->depth.clear_depth_bits = f64bits(dep.clearDepth);
		desc->depth.load_action = static_cast<uint32_t>(dep.loadAction);
		desc->depth.store_action = static_cast<uint32_t>(dep.storeAction);
		desc->depth.store_action_options = static_cast<uint32_t>(dep.storeActionOptions);
		desc->depth.level = static_cast<uint32_t>(dep.level);
		desc->depth.slice = static_cast<uint32_t>(dep.slice);
		desc->depth.depth_plane = static_cast<uint32_t>(dep.depthPlane);
		desc->depth.resolve_level = static_cast<uint32_t>(dep.resolveLevel);
		desc->depth.resolve_slice = static_cast<uint32_t>(dep.resolveSlice);
		desc->depth.resolve_depth_plane = static_cast<uint32_t>(dep.resolveDepthPlane);
		desc->depth.depth_resolve_filter = static_cast<uint32_t>(dep.depthResolveFilter);
	}

	MTLRenderPassStencilAttachmentDescriptor *st = d.stencilAttachment;
	textures->stencil.texture = rgfxDrawnTo(st.texture);
	textures->stencil.resolve = rgfxDrawnTo(st.resolveTexture);
	if (const uint64_t texture = rgfxId(textures->stencil.texture); texture != 0) {
		desc->stencil.texture_obj_id = texture;
		desc->stencil.resolve_texture_obj_id = rgfxId(textures->stencil.resolve);
		desc->stencil.load_action = static_cast<uint32_t>(st.loadAction);
		desc->stencil.store_action = static_cast<uint32_t>(st.storeAction);
		desc->stencil.store_action_options = static_cast<uint32_t>(st.storeActionOptions);
		desc->stencil.level = static_cast<uint32_t>(st.level);
		desc->stencil.slice = static_cast<uint32_t>(st.slice);
		desc->stencil.depth_plane = static_cast<uint32_t>(st.depthPlane);
		desc->stencil.resolve_level = static_cast<uint32_t>(st.resolveLevel);
		desc->stencil.resolve_slice = static_cast<uint32_t>(st.resolveSlice);
		desc->stencil.resolve_depth_plane = static_cast<uint32_t>(st.resolveDepthPlane);
		desc->stencil.stencil_resolve_filter = static_cast<uint32_t>(st.stencilResolveFilter);
		desc->stencil.clear_stencil = static_cast<uint32_t>(st.clearStencil);
	}

	return count;
}

/// Opens `d`'s pass on `enc`, with its programmable sample positions, visibility buffer and rate
/// map; false, with nothing written, where `device` does not take its sample positions.
bool beginRenderPass(RgfxEncoder *enc, id<MTLDevice> device, MTLRenderPassDescriptor *d,
                     BOOL *openGL = nullptr)
{
	RgfxRenderPassDesc desc = {};
	RgfxRenderPassColorAttachment colors[kRgfxPassColors];
	RgfxPassTextures textures;
	uint32_t count = fillRenderPass(d, &desc, colors, &textures);
	if (openGL != nullptr)
		*openGL = (desc.flags & RGFX_PASS_FLAG_OPENGL_MODE) != 0;
	RgfxRenderPassSamplePositions positions;
	const bool programmed = fillSamplePositions(d, &positions);
	if (programmed && !rgfxTakesSamplePositions(device, positions))
		return false;
	noteRenderPassWrites(enc, textures);
	RgfxRenderPassVisibility visibility;
	const bool visible = fillVisibility(enc, d, &visibility);
	RgfxRenderPassRateMap rateMap;
	const bool mapped = fillRateMap(enc, d, &rateMap);
	enc->beginRenderPass(desc, count == 0 ? nullptr : colors, count,
	                     programmed ? &positions : nullptr, visible ? &visibility : nullptr,
	                     mapped ? &rateMap : nullptr);
	return true;
}

} // namespace

// =============================================================================
// RgfxCommandQueue
// =============================================================================

@interface RgfxCmdBuffer ()
/// The buffer holds one of its queue's `slots` (maxCommandBufferCount), given back once its
/// completed handlers have run, or at its dealloc where it never completes.
- (void)rgfxHoldSlot:(dispatch_semaphore_t)slots;
/// If it is long, its first ops go to the host as they are encoded, where it takes them. Told
/// before its first op.
- (void)rgfxSendsPieces;
/// Its long OpenGL passes may go to the host in parts as they are encoded (PASSES IN PARTS).
- (void)rgfxCutsPasses;
/// None of its passes is cut from here, for the reason `why`, which the log names once in the
/// process: it sends pieces, as a buffer of any other queue does, and so does the one open beside it.
- (void)rgfxCutsNoPassFor:(const char *)why;
/// Null where nothing of the buffer keeps it from being cut, else why it never is
/// (rgfxCutsNoPassFor:).
- (nullable const char *)rgfxNeverCut;
/// Whether its passes are cut (rgfxCutsPasses).
- (BOOL)rgfxCuts;
/// Whether it is not committed yet.
- (BOOL)rgfxOpen;
/// Whether a part of it would run at once (its queue's rgfxPartRunsNow).
- (BOOL)rgfxPartRunsNow;
/// Cuts its open render pass and commits the first part, behind what the queue's other open buffer
/// has. Null where it did, and the rest of the pass goes to its new rgfxBuilder; else why no draw of
/// it can be cut before (rgfxCutsNoPassFor:).
- (nullable const char *)rgfxCutPass;
- (RgfxEncoder *)rgfxBuilder;
/// Where its encoders' inline bytes go from now.
- (std::shared_ptr<RgfxUploadArena>)rgfxUploads;
/// The host is done with a part of it, run from `start` (rgfxHostTime), which failed with the
/// MTLCommandBufferError `error`, 0 where it did not.
- (void)rgfxPartDoneFrom:(CFTimeInterval)start error:(NSInteger)error;
/// Under its queue's order lock: whether it was not yet enqueued; it is from now on.
- (BOOL)rgfxTakeEnqueue;
/// Whether it is committed and ready to post (rgfxPost), once every buffer before it is.
- (BOOL)rgfxReadyToPost;
/// Posts its message on the queue's submission ring: its queue's poster calls it in enqueue
/// order (rgfxPostReady).
- (void)rgfxPost;
/// How many drawables it presents (presentDrawable: and its variants): the present-scheduled
/// signals its queue waits for once it is posted, before it posts a later buffer (PRESENT HOLD).
- (uint32_t)rgfxPresentWaits;
@end

/// The quality of service of a queue no descriptor names (qosLevel).
constexpr NSUInteger kRgfxDefaultQosLevel = 2;

/// The GPU priority and the background GPU priority a new queue reads back (getGPUPriority,
/// getBackgroundGPUPriority), as a new queue of the AMD 5300M's and the Intel 630's reads them
/// (measured, macOS 26.7.1, docs/graphics-kext/dgpu-oracle.md Q50).
constexpr NSUInteger kRgfxDefaultGpuPriority = 1;
constexpr NSUInteger kRgfxDefaultBackgroundGpuPriority = 2;

@interface RgfxCommandQueue ()
- (std::shared_ptr<RgfxUploadPool>)rgfxUploadPool;
- (std::shared_ptr<RgfxBodyPool>)rgfxBodyPool;
/// Its command buffers' first ops, sent before their commits (RgfxPieces.hpp), in blocks of `pool`,
/// the queue's.
- (nullable RgfxPieces *)rgfxPiecesIn:(const std::shared_ptr<RgfxBodyPool> &)pool;
/// Whether the app lately waited for its GPU work, where it sends pieces; null where it sends none.
- (nullable RgfxQueueWaits *)rgfxWaits;
/// The buffers its next command buffers are built in (RgfxMessageStores).
- (std::shared_ptr<RgfxMessageStores>)rgfxMessageStores;
/// Whether its buffers' long passes go in parts (PASSES IN PARTS), and whether the host has so
/// little of its work to finish that a part runs at once.
- (BOOL)rgfxCutsPasses;
- (BOOL)rgfxPartRunsNow;
/// An OpenGL renderer's queue's buffers that are made and not yet committed.
- (std::vector<RgfxCmdBuffer *>)rgfxOpenBuffers;
/// A command buffer of it for a part of another, which takes no slot.
- (nullable RgfxCmdBuffer *)rgfxNewPart;
/// A buffer of it is on its way to the host (1), or the host is done with it (-1).
- (void)rgfxCountUnfinished:(int32_t)by;
/// Takes a committed message's `bytes` into rgfxMessageReserve.
- (void)rgfxNoteMessageBytes:(uint64_t)bytes;
/// At the take of the completion of a buffer whose writes are named to the kext: whether its
/// writes retire there, `now` (all in place and named) and no buffer before it retiring later;
/// else it is one of those until rgfxRetiredLate.
- (BOOL)rgfxRetiresAtTake:(BOOL)now;
/// A buffer rgfxRetiresAtTake: left to retire later has retired.
- (void)rgfxRetiredLate;
/// How many of its posted buffers are held: posted with their surface accesses not yet named,
/// until they are scheduled (RgfxCmdBuffer's rgfxPost). Read and raised by its posts, one at a
/// time; lowered as each held buffer is scheduled, or goes unposted.
- (uint32_t)rgfxHeldBuffers;
- (void)rgfxNoteHeld;
- (void)rgfxNoteHeldGone;
/// How many of its posted buffers, not yet done, run a pipeline the host may still be compiling
/// (RgfxCmdBuffer's _compiles). Read and raised by its posts; lowered as each is done.
- (uint32_t)rgfxCompiling;
- (void)rgfxNoteCompiling;
- (void)rgfxNoteCompiled;
/// A buffer of the queue that may write a texture is committed, and is done, which the rows the
/// device's getBytes: calls read ahead are told of (RgfxReadAhead.hpp).
- (void)rgfxNoteCommitted;
- (void)rgfxNoteDone;
/// Where the queue's buffers whose writes do not retire at the take write their copies back and
/// retire, one at a time in the ring's order (rgfxHostDone:): a serial queue of the queue's own,
/// made with its first such buffer, which runs no handler.
- (dispatch_queue_t)rgfxWriteBackQueue;
/// Runs `record` on the queue's completion queue, behind the records before it, or here.
- (void)rgfxDeliver:(dispatch_block_t)record here:(BOOL)here;
/// Puts `cb` last in the enqueue order, where it is not in it yet: whether it was not.
- (BOOL)rgfxEnqueue:(RgfxCmdBuffer *)cb;
/// Posts the buffers at the front of the enqueue order that are ready, in that order.
- (void)rgfxPostReady;
/// A drawable a posted buffer presents reports its present scheduled, or the buffer failed before
/// presenting it: one signal of the present hold (PRESENT HOLD), which posts what it held.
- (void)rgfxPresentScheduled;
/// A buffer of the queue presents a drawable: from then on every buffer the queue commits asks
/// for its submission where the device answers it (PRESENT HOLD).
- (void)rgfxNotePresents;
/// Whether a buffer of the queue has presented a drawable (rgfxNotePresents).
- (BOOL)rgfxPresents;
/// Whether the posts of the process's other queues name its buffers (RgfxCommitOrder).
- (BOOL)rgfxNamesCommitOrder;
/// Copy this post's waits on other queues into the encoder.
- (void)rgfxPrependCommitOrder:(RgfxEncoder *)encoder;
/// The post failed before the host could see those waits, or went without them (`_eventsAlone`).
- (void)rgfxCancelCommitOrder;
/// A buffer of the queue went on its ring at `seqno` (RgfxCommitOrder::posted).
- (void)rgfxNotePosted:(uint64_t)seqno;
/// The texture upload the buffer being posted runs after, where the queue has named none so late;
/// rgfxNamedUpload: once the buffer that names it is on its ring.
- (BOOL)rgfxNameUpload:(RgfxSurfaceOrderWait *)upload;
- (void)rgfxNamedUpload:(uint64_t)seqno;
/// The group finish waits on: a buffer committed with a reader enters it, and leaves it once it
/// has completed and run its handlers.
- (dispatch_group_t)rgfxCommittedGroup;
/// Whether its command buffers profile from their start (setProfilingEnabled:, MTLCommandQueueSPI).
- (BOOL)isProfilingEnabled;
#if RgfxMakesResidencySets
/// Whether it holds a residency set (addResidencySet:).
- (BOOL)rgfxHoldsSets;
/// Adds the residency sets of ours it holds (addResidencySet:), once each, as they are now.
- (void)rgfxAddResidencySets:(std::vector<RgfxResidencySet *> &)sets;
#endif
@end

#if RgfxMakesResidencySets
// The counted set's NSInvalidArgumentException at a nil residency set, which Metal's queue and
// buffer raise (addObject:'s "attempt to insert nil", removeObject:'s "attempt to remove nil"),
// raised by a counted set of its own, so no lock of the queue's or the buffer's is held while the
// app's handler of it runs.
static void rgfxRaiseAtNilSet(BOOL adding)
{
	NSCountedSet *scratch = [NSCountedSet set];
	id none = nil;
	if (adding)
		[scratch addObject:none];
	else
		[scratch removeObject:none];
}
#endif

@implementation RgfxCommandQueue {
	RgfxRingWriter *_submitRing;   // borrowed: the queue's submission ring
	RgfxIdSpace *_ids;             // borrowed: the device id space, for cb ids
	NSUInteger _maxCount;
	// maxCommandBufferCount slots, one taken by each command buffer made while the queue has a
	// reader, given back once its completed handlers have run (rgfxTakeSlot).
	dispatch_semaphore_t _slots;
	NSString *_queueLabel;
	std::shared_ptr<RgfxReplyReader> _ownedReader; // adoptReplyReader:'s per-queue completion reader
	std::function<void()> _release;                // rgfxSetRelease:'s, run at the queue's end
	dispatch_queue_t _submissionQueue; // kept for -submissionQueue (setSubmissionQueue: SPI)
	// Where its command buffers' records run (rgfxDeliver:): the queue setCompletionQueue: gave,
	// under `_completionQueueLock`, else the serial queue of its own it is made with.
	std::mutex _completionQueueLock;
	dispatch_queue_t _completionQueue;
	dispatch_queue_t _ownCompletionQueue;
	// The records handed to a dispatch queue and not yet run: while there are any, a record the
	// taker of the ring could run itself goes behind them instead.
	std::atomic<uint32_t> _deliveriesInFlight;
	// Its buffers taken whose writes retire on the write-back queue, not yet retired: while there
	// are any, a later buffer's retire goes behind them too, as the kext retires a queue's writes
	// up to a seqno (rgfxRetiresAtTake:).
	std::atomic<uint32_t> _lateRetires;
	// rgfxHeldBuffers.
	std::atomic<uint32_t> _heldBuffers;
	std::atomic<uint32_t> _compiling; // rgfxCompiling
	// rgfxWriteBackQueue's queue, made once.
	std::once_flag _writeBackOnce;
	dispatch_queue_t _writeBackQueue;
	NSUInteger _gpuPriority; // kept for -GPUPriority (setGPUPriority: SPI)
	NSUInteger _backgroundGpuPriority; // and -backgroundGPUPriority
	// The chunks its command buffers' inline bytes go to (RgfxUploads.h), made with the first
	// command buffer, over the queue's region.
	std::shared_ptr<RgfxUploadPool> _uploadPool;
	// The blocks of its command buffers too large for its ring (RgfxUploads.h), made with the
	// first such buffer, over the queue's region.
	std::shared_ptr<RgfxBodyPool> _bodyPool;
	// Its command buffers' first ops, sent before they are committed (rgfxPieces), made with the
	// first command buffer where the kext took COMMAND_BUFFER_PIECES.
	std::once_flag _piecesOnce;
	std::unique_ptr<RgfxPieces> _pieces;
	RgfxQueueWaits _waits; // rgfxWaits
	// Its latest command buffers, those still open among them (rgfxOpenBuffers): under _stateLock.
	std::vector<__weak RgfxCmdBuffer *> _latestBuffers;
	// Its command buffers committed the host is not done with (rgfxCountUnfinished:).
	std::atomic<int32_t> _unfinishedBuffers;
	// The buffers its last command buffers were built in, made with the queue.
	std::shared_ptr<RgfxMessageStores> _messageStores;
	uint64_t _traceId; // globalTraceObjectID
	// rgfxMessageReserve's bytes. Command buffers commit on any thread; a lost update only
	// sizes one message's first allocation.
	std::atomic<uint32_t> _messageReserve;
	// The enqueue order (rgfxEnqueue:): the buffers enqueued and not yet posted, oldest first,
	// under `_orderLock`; `_postingFront` while the oldest is being posted. One thread at a time
	// posts the ready ones (`_postLock`, which the poster's own handlers may take again where it
	// runs them, with no thread driving the ring).
	std::mutex _orderLock;
	std::deque<RgfxCmdBuffer *> _order;
	bool _postingFront;
	// The present hold (PRESENT HOLD, below), under `_orderLock`: the present-scheduled signals the
	// buffers posted so far owe, and those their drawables (or their failures) gave.
	uint64_t _presentsOwed;
	uint64_t _presentsSignalled;
	// Where a report posts what it held, made with the first report that holds anything.
	std::once_flag _heldPostsOnce;
	dispatch_queue_t _heldPosts;
	// A buffer of the queue has presented a drawable (rgfxNotePresents).
	std::atomic<bool> _presents;
	std::recursive_mutex _postLock;
	// Its process's commit order (rgfxJoinCommitOrder:), its slot there, and what its posts named
	// last, which only its posts read and write, one at a time (`_postLock`).
	std::shared_ptr<RgfxCommitOrder> _commitOrder;
	size_t _commitSlot;
	RgfxCommitNamed _commitNamed;
	// Only the front post uses these, through its success or failure. A handler that commits
	// on this queue leaves its buffer behind that post (rgfxPostReady).
	std::vector<RgfxSurfaceOrderWait> _commitWaits;
	// Its process's texture uploads (rgfxSetTextureUploads:), and the seqno of the latest its
	// posts named, which only they read and write, one at a time (`_postLock`).
	std::shared_ptr<RgfxTextureUploads> _textureUploads;
	uint64_t _uploadNamed;
	// What Metal's base queue keeps for its SPI (MTLCommandQueueSPI, below): what its descriptor
	// named (rgfxTakeDescriptor:), its switches, and the statistics' and counters' settings.
	NSUInteger _qosLevel;
	dispatch_queue_t _commitQueue;
	BOOL _commitSynchronously;
	BOOL _commitsWithQoS;
	BOOL _disableCrossQueueHazardTracking;
	BOOL _openGLQueue;
	int _backgroundTrackingPID;
	BOOL _executionEnabled;
	BOOL _skipRender;
	BOOL _profilingEnabled;
	BOOL _statEnabled;
	NSUInteger _statOptions;
	NSUInteger _statLocations;
	NSUInteger _numRequestedCounters;
	NSUInteger _numInternalSampleCounters;
	std::mutex _counterInfoLock;
	NSMutableDictionary *_counterInfo; // under `_counterInfoLock`, as Metal's property is atomic
	// finish's: each command buffer committed to it with a reader is in it until it has
	// completed (RgfxCmdBuffer's commit and rgfxDeliverCompletion:).
	dispatch_group_t _committedGroup;
	// The residency sets it is given, each as many times as it was added (RESIDENCY SETS, below),
	// under `_stateLock`: made with the queue on the arm64 device, none on the x86 one.
	NSCountedSet *_residencySets;
	// The lock of `_bodyPool`, `_uploadPool` and `_residencySets`. The queue's own, never the
	// object's: an app may hold @synchronized(queue) while it waits for work another thread does
	// with the queue (AN APP'S LOCKS, tests/queue_tests.mm). A plain mutex, as nothing done under
	// it takes it again: it is held over no block, handler, release or raise, and over no message
	// but the counted set's.
	std::mutex _stateLock;
}

+ (instancetype)queueWithSubmitRing:(RgfxRingWriter *)submitRing
                       submitOffset:(uint64_t)submitOffset
                     completeOffset:(uint64_t)completeOffset
                   completeDataSize:(uint32_t)completeDataSize
                                ids:(RgfxIdSpace *)ids
                           maxCount:(NSUInteger)maxCount
                             device:(id<MTLDevice>)device
                         serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr || ids == nullptr || submitRing == nullptr) {
		return nil; // a queue must have a route, an id space and a ring
	}
	// The ring offsets and the completion-ring size are the region allocator's
	// (RgfxRegion::allocateRingPair); the submission ring's size is the ring we hold,
	// and the queue's own objId is picked by the create. The count of command buffers it holds made and
	// not completed, Metal's 64 for a queue made with 0, goes with the create, so the host's
	// queue holds as many (the kext's rgfxQueueTail), the largest count of 32 bits at most.
	const NSUInteger held = maxCount != 0 ? maxCount : 64;
	const uint32_t count = static_cast<uint32_t>(std::min<NSUInteger>(held, UINT32_MAX));
	RgfxCreated created = serializer->createQueue(submitOffset, completeOffset,
	                                              submitRing->dataSize(), completeDataSize, count);
	// One the device never opened (the kext refuses a context's queues past its limit) is no
	// queue: nothing would take its ring, and a wait for a buffer committed to it would never
	// return. nil, as Metal's newCommandQueue answers where it can make none.
	if (!created.posted)
		return nil;
	RgfxCommandQueue *q = [[RgfxCommandQueue alloc] initWithObjId:created.obj_id
	                                                       device:device
	                                                   serializer:serializer];
	if (q != nil) {
		q.quiet = (created.queueFlags & RGFX_QUEUE_QUIET_SCHEDULED) != 0;
		q->_traceId = RgfxNextTraceObjectId();
		q->_submitRing = submitRing;
		q->_ids = ids;
		q->_maxCount = held;
		q->_slots = dispatch_semaphore_create(static_cast<long>(q->_maxCount));
		q->_messageStores = std::make_shared<RgfxMessageStores>();
		// Its command buffers' handlers run on a serial queue of its own, as Metal's do where no
		// completion queue is set: Metal's has this label and user-interactive QoS, one queue's
		// handlers run one at a time and two queues' at once (measured on the M3 Max, an AMD
		// 5300M and an Intel 630).
#if RgfxMakesResidencySets
		q->_residencySets = [NSCountedSet set];
#endif
		q->_ownCompletionQueue = dispatch_queue_create(
		    "com.Metal.CompletionQueueDispatch",
		    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE,
		                                            0));
		// As Metal's base queue starts (_MTLCommandQueue, macOS 27.0.1): its
		// process tracked for background work, its buffers run, and the quality of service of
		// a queue no descriptor names, 2 (measured: the AMD 5300M's and the Intel 630's queues
		// of newCommandQueue, macOS 26.7.1).
		q->_qosLevel = kRgfxDefaultQosLevel;
		// Its priorities as those Macs' new queues read them back (Q50). Their getters read no
		// offset back, so what a new queue's offsets are is not measured: they start at 0.
		q->_gpuPriority = kRgfxDefaultGpuPriority;
		q->_backgroundGpuPriority = kRgfxDefaultBackgroundGpuPriority;
		q->_backgroundTrackingPID = getpid();
		q->_executionEnabled = YES;
		q->_committedGroup = dispatch_group_create();
	}
	return q;
}

// The device ends the queue as it goes, once its command buffers have (each keeps the queue
// alive), and only then do its rings go back: the completion ring is read no more first, as the
// completion thread may still hold its reader.
- (void)dealloc
{
	if (_ownedReader != nullptr)
		_ownedReader->close();
	if (_commitOrder != nullptr)
		_commitOrder->leave(_commitSlot);
	if (_serializer != nullptr)
		_serializer->destroyQueue(_objId);
	if (_release)
		_release();
}

- (void)rgfxSetRelease:(std::function<void()>)release
{
	_release = std::move(release);
}

- (void)rgfxJoinCommitOrder:(std::shared_ptr<RgfxCommitOrder>)order
{
	if (order == nullptr || _commitOrder != nullptr)
		return;
	_commitSlot = order->join(_objId);
	_commitOrder = std::move(order);
}

RGFX_ANSWERS(BOOL, rgfxNamesCommitOrder,
             _commitOrder != nullptr && _commitSlot != RgfxCommitOrder::kNoSlot)

- (void)rgfxPrependCommitOrder:(RgfxEncoder *)encoder
{
	if (_commitOrder == nullptr)
		return;
	_commitWaits.clear();
	_commitOrder->name(_commitSlot, _commitNamed, _commitWaits);
	encoder->prependCommitOrder(_commitWaits.data(), _commitWaits.size());
}

- (void)rgfxCancelCommitOrder
{
	if (!_commitWaits.empty())
		_commitNamed.unposted(_commitWaits);
}

- (void)rgfxNotePosted:(uint64_t)seqno
{
	if (_commitOrder != nullptr)
		_commitOrder->posted(_commitSlot, seqno);
}

- (void)rgfxSetTextureUploads:(std::shared_ptr<RgfxTextureUploads>)uploads
{
	_textureUploads = std::move(uploads);
}

- (BOOL)rgfxNameUpload:(RgfxSurfaceOrderWait *)upload
{
	return _textureUploads != nullptr && _textureUploads->name(_objId, _uploadNamed, upload);
}

- (void)rgfxNamedUpload:(uint64_t)seqno
{
	_uploadNamed = seqno;
}

RGFX_ANSWERS(NSUInteger, maxCommandBufferCount, _maxCount)
RGFX_ANSWERS(uint32_t, rgfxMessageReserve, _messageReserve.load(std::memory_order_relaxed))

- (void)rgfxNoteMessageBytes:(uint64_t)bytes
{
	const uint32_t was = _messageReserve.load(std::memory_order_relaxed);
	const uint64_t next = std::max<uint64_t>(bytes, was - was / 8);
	_messageReserve.store(static_cast<uint32_t>(std::min<uint64_t>(next, UINT32_MAX)),
	                      std::memory_order_relaxed);
}

// The takes come in the ring's order, one at a time; a write-back lets one go only after its
// retire, so a take that finds none pending finds every earlier buffer's copies written back.
- (BOOL)rgfxRetiresAtTake:(BOOL)now
{
	if (now && _lateRetires.load(std::memory_order_acquire) == 0)
		return YES;
	_lateRetires.fetch_add(1, std::memory_order_acq_rel);
	return NO;
}

- (void)rgfxRetiredLate
{
	_lateRetires.fetch_sub(1, std::memory_order_acq_rel);
}

RGFX_ANSWERS(uint32_t, rgfxHeldBuffers, _heldBuffers.load(std::memory_order_acquire))

- (void)rgfxNoteHeld
{
	_heldBuffers.fetch_add(1, std::memory_order_acq_rel);
	gHeldBuffers.fetch_add(1, std::memory_order_seq_cst);
	if (_textureUploads != nullptr)
		_textureUploads->held();
}

- (void)rgfxNoteHeldGone
{
	_heldBuffers.fetch_sub(1, std::memory_order_acq_rel);
	gHeldBuffers.fetch_sub(1, std::memory_order_seq_cst);
	if (_textureUploads != nullptr)
		_textureUploads->heldGone();
}

RGFX_ANSWERS(uint32_t, rgfxCompiling, _compiling.load(std::memory_order_acquire))

- (void)rgfxNoteCompiling
{
	_compiling.fetch_add(1, std::memory_order_acq_rel);
}

- (void)rgfxNoteCompiled
{
	_compiling.fetch_sub(1, std::memory_order_acq_rel);
}

- (void)rgfxNoteCommitted
{
	if (_textureUploads != nullptr)
		_textureUploads->readAhead().committed();
}

- (void)rgfxNoteDone
{
	if (_textureUploads != nullptr)
		_textureUploads->readAhead().done();
}

- (dispatch_queue_t)rgfxWriteBackQueue
{
	std::call_once(_writeBackOnce, [self] {
		self->_writeBackQueue = dispatch_queue_create(
		    "com.reims.rgfx.surface-write-back",
		    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE,
		                                            0));
	});
	return _writeBackQueue;
}

// Takes one of the queue's slots, blocking while every one is held, as Metal's -commandBuffer
// does. A buffer gives its slot back once its completed handlers have run, as Metal's does
// (measured on the M3 Max, macOS 27.0.1, tools/oracle/oracle_slots: behind a completed or a
// scheduled handler that stands, a queue makes its count of buffers and no more, though the GPU
// has done them all, and each keeps its resources; and on a queue of one, a completed handler that
// makes the next buffer does not get it; the release of what the buffer kept, 100 ms long there,
// holds nobody up). So an app whose handler stands waits here at the queue's count: given back as
// the completion was taken, its frames went on past it, a new surface each. A part of a buffer
// (rgfxNewPart) takes no slot, so an app has its whole count for its own buffers. Where no thread
// drives the ring (a unit test, or its thread was destroyed), the ring is taken here meanwhile. At
// the device's stop every buffer in flight fails, giving its slot back (RgfxReplyReader::stop).
- (void)rgfxTakeSlot
{
	if (dispatch_semaphore_wait(_slots, DISPATCH_TIME_NOW) == 0)
		return;
	RgfxReplyReader *reader = self.replyReader;
	for (;;) {
		if (reader->driven()) {
			if (dispatch_semaphore_wait(_slots, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0)
				return;
			continue;
		}
		reader->pump();
		if (dispatch_semaphore_wait(_slots, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_MSEC)) == 0)
			return;
	}
}

// --- MTLCommandQueue ---------------------------------------------------------

RGFX_ANSWERS(nullable id<MTLCommandBuffer>, commandBuffer, [self rgfxCommandBufferRetained:YES])
RGFX_ANSWERS(nullable id<MTLCommandBuffer>, commandBufferWithUnretainedReferences,
             [self rgfxCommandBufferRetained:NO])

- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor
{
	BOOL retained = descriptor == nil || descriptor.retainedReferences;
	RgfxCmdBuffer *cb = [self rgfxCommandBufferRetained:retained];
	// The error options are diagnostics: they change what a failed buffer's error names alone.
	if (descriptor != nil)
		[cb rgfxSetErrorOptions:descriptor.errorOptions];
	return cb;
}

RGFX_ANSWERS(std::shared_ptr<RgfxMessageStores>, rgfxMessageStores, _messageStores)

// The queue's pool of message blocks, made over its region on first use.
- (std::shared_ptr<RgfxBodyPool>)rgfxBodyPool
{
	RgfxRegion *region = self.region;
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_bodyPool == nullptr && region != nullptr)
		_bodyPool = std::make_shared<RgfxBodyPool>(region);
	return _bodyPool;
}

// Its command buffers' pieces, made with its first command buffer: null where the kext did not take
// COMMAND_BUFFER_PIECES. Its buffers' builders borrow them, as each buffer keeps the queue alive.
- (nullable RgfxPieces *)rgfxPiecesIn:(const std::shared_ptr<RgfxBodyPool> &)pool
{
	if (!self.sendsPieces || pool == nullptr)
		return nullptr;
	std::call_once(_piecesOnce, [&] {
		__unsafe_unretained RgfxCommandQueue *queue = self;
		RgfxSerializer *serializer = [self serializer];
		self->_pieces = std::make_unique<RgfxPieces>(
		    *self->_submitRing, pool,
		    [queue] {
			    RgfxReplyReader *reader = queue.replyReader;
			    return reader == nullptr || !reader->stopped();
		    },
		    [serializer] { return serializer->postHeldCreates(); });
	});
	return _pieces.get();
}

- (nullable RgfxQueueWaits *)rgfxWaits
{
	return self.sendsPieces ? &_waits : nullptr;
}

// PASSES IN PARTS. The system's OpenGL renderer encodes a frame's draws into one command buffer and
// commits it at the flush, so the GPU has nothing to do while the app draws, and an app that then
// waits for the GPU waits for all of it. OpenGL lets a draw run at any time after its call, and the
// renderer makes each of its queues with the mark of one (isOpenGLQueue) and each of its passes
// with that of one (openGLModeEnabled). So on such a queue, where the app lately waited for its GPU
// work (RgfxQueueWaits), the draws of a pass that has gathered kCutOps bytes of ops go to the host
// at once as a command buffer of their own, a part: the pass ends there with every attachment
// stored, and goes on in the app's buffer with every attachment loaded (RgfxEncoder::cut). The
// app sees one buffer: a part takes none of the queue's slots and runs no handler, and its failure
// and its start are the app's buffer's.
//
// Any other Metal app sees when its buffer runs, so none of its passes is cut. Of what the renderer
// does between a draw and its flush, two things are not a draw's (read in the renderers of macOS
// 11.7.11, 26.7.2 and 27):
// - It waits for the back buffer's surface to go off the screen (IOSurfaceIsInUse): no pass is cut
//   while a surface it draws to is in use.
// - It fills a mipmapped texture's levels with the CPU where the texture answers YES to
//   canGenerateMipmapLevels: no pass is cut where this device's textures answer so.
//
// What its draws need done first, uploads and index work, the renderer encodes into a second buffer,
// which stays open beside the first and which its flush commits ahead of it. So what that one has
// goes ahead of the part, as a part of its own: its blit or compute encoder ends there and goes on
// in the app's buffer with the same state. That gives each draw what it has uncut:
// - The work and the CPU's writes for a draw are there before it: in each of the renderer's calls
//   every one of them precedes the call's first draw, and its queue is its context's own, whose
//   calls come one at a time.
// - What is encoded after a part's draws is a later call's. Uncut it runs before them, so the
//   renderer already keeps it off what they use; and OpenGL has it take effect after them, as here.
// No pass is cut beside any other buffer, which this says nothing of: one that has a pass, more than
// one, or one in its queue's order. So a renderer that did otherwise would have its passes whole, not
// drawn wrong, and the log names why a pass goes whole, once each.
//
// A cut costs the encoding thread a commit, and the GPU a store and a load of the attachments. It
// brings nothing where the GPU has work: none is made while the host has more than one buffer of the
// queue to finish, so a GPU the app keeps busy is given no more passes than the app makes.
//
// A buffer with a long pass that can not be cut, or not from here on, sends pieces instead
// (RgfxPieces.hpp).
- (BOOL)rgfxCutsPasses
{
	return _openGLQueue && self.replyReader != nullptr && _maxCount > 2;
}

RGFX_ANSWERS(BOOL, rgfxPartRunsNow,
             _unfinishedBuffers.load(std::memory_order_acquire) <= 1 && [self rgfxHeldBuffers] == 0)

- (nullable RgfxCmdBuffer *)rgfxNewPart
{
	return [RgfxCmdBuffer commandBufferForQueue:self
	                                       ring:_submitRing
	                                    cbObjId:_ids->allocObjId()
	                                   retained:YES
	                                     device:self.device
	                                 serializer:[self serializer]];
}

- (std::vector<RgfxCmdBuffer *>)rgfxOpenBuffers
{
	// Those that are left go outside the lock, which a buffer's end takes (rgfxBodyPool).
	std::vector<RgfxCmdBuffer *> latest, open;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		latest.assign(_latestBuffers.begin(), _latestBuffers.end());
	}
	for (RgfxCmdBuffer *cb : latest) {
		if (cb != nil && [cb rgfxOpen])
			open.push_back(cb);
	}
	return open;
}

// Its next command buffer, `cb`, whose app waited for its GPU work before if `waited`: as it goes to
// the host while it is encoded, its long passes in parts or its ops in pieces. Two open beside each
// other are cut together, so one is cut only where the other is.
- (void)rgfxNoteMade:(RgfxCmdBuffer *)cb waited:(bool)waited
{
	bool cuts = waited && [self rgfxCutsPasses];
	if (_openGLQueue) {
		const std::vector<RgfxCmdBuffer *> open = [self rgfxOpenBuffers];
		for (RgfxCmdBuffer *other : open)
			cuts = cuts && [other rgfxCuts];
		std::lock_guard<std::mutex> hold(_stateLock);
		_latestBuffers.assign(open.begin(), open.end());
		_latestBuffers.push_back(cb);
	}
	if (cuts)
		[cb rgfxCutsPasses];
	else if (waited)
		[cb rgfxSendsPieces];
}

- (void)rgfxCountUnfinished:(int32_t)by
{
	_unfinishedBuffers.fetch_add(by, std::memory_order_acq_rel);
}

// The queue's upload pool, made over its region on first use.
- (std::shared_ptr<RgfxUploadPool>)rgfxUploadPool
{
	RgfxRegion *region = self.region;
	RgfxSerializer *serializer = [self serializer];
	id<MTLDevice> device = self.device;
	RgfxSlabs *slabs = self.slabs;
	const bool managed = self.uploadsManaged;
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_uploadPool == nullptr)
		_uploadPool = std::make_shared<RgfxUploadPool>(region, serializer, device, slabs, managed);
	return _uploadPool;
}

// ENQUEUE ORDER. The queue's command buffers run in the order they were enqueued, whatever
// order they are committed in, as Metal's do on the M3 Max, an AMD 5300M and an Intel 630
// (measured): one committed before a buffer enqueued ahead of it waits, Committed, until that
// one is committed too, and an enqueued buffer let go uncommitted stays, holding back every
// buffer after it. A commit with no enqueue before it enqueues the buffer there. So the queue
// keeps the enqueued buffers not yet posted, oldest first, and each commit posts the ready ones
// at the front, in order, on the one ring: its own, and those committed behind one it waited for.
- (BOOL)rgfxEnqueue:(RgfxCmdBuffer *)cb
{
	std::lock_guard<std::mutex> hold(_orderLock);
	if (![cb rgfxTakeEnqueue])
		return NO;
	_order.push_back(cb);
	return YES;
}

- (void)rgfxPostReady
{
	RgfxCommandQueue *keep = self; // a buffer posted here may hold the queue's last reference
	std::lock_guard<std::recursive_mutex> posting(keep->_postLock);
	for (;;) {
		RgfxCmdBuffer *next = nil;
		{
			std::lock_guard<std::mutex> hold(_orderLock);
			// Where this thread is already posting the oldest (a handler it runs commits), the
			// outer loop posts the rest after it.
			if (_postingFront || _order.empty() || ![_order.front() rgfxReadyToPost])
				return;
			// Behind a posted present not yet scheduled (PRESENT HOLD, below).
			if (_presentsOwed > _presentsSignalled)
				return;
			next = _order.front();
			_postingFront = true;
		}
		[next rgfxPost];
		{
			std::lock_guard<std::mutex> hold(_orderLock);
			_order.pop_front();
			_postingFront = false;
			_presentsOwed += [next rgfxPresentWaits];
		}
	}
}

// PRESENT HOLD. A buffer that presents drawables holds back the queue's later buffers until each
// of its drawables reports its present scheduled, as Metal's base queue does on the AMD 5300M and
// the Intel 630 (measured, macOS 26.7.1: with the report 200 ms after the present, a buffer
// committed right behind it was scheduled at 200.7 to 210.5 ms against 0.3 to 1.3 ms, and both
// commits returned in 0.03 ms). Metal's queue submits up to and including such a buffer, then
// waits on a semaphore of the queue's once for each of its presents before it submits more
// (_MTLCommandQueue): the signals count, so a
// report that comes before the buffer is posted holds nothing. The held buffers stay Committed and
// unposted, as behind a buffer not yet committed (ENQUEUE ORDER, above); the commits return. A
// CAMetalDrawable reports once the layer's image queue has taken the present, which WindowServer
// paces, so a GPU-bound app's frames reach the GPU as WindowServer takes them, not as fast as its
// queue holds them. The post goes on another thread: a drawable may report inside the app's
// nextDrawable, under the layer's lock. It goes on a serial queue of its own, which gets a thread
// though the app's blocks fill the global queues: those run at most 64 blocks at once, so an app
// whose blocks there each wait for a held buffer would never let a post behind them run.
//
// The hold makes the next frame wait for the report, and the report comes after the presenting
// buffer is scheduled, where its scheduled handler presents. Metal schedules a buffer that waits
// for nothing within a fraction of a millisecond of its commit, whatever its queue runs on the GPU
// before it; the host schedules a buffer that does not ask for its submission at its platform's
// submission, which can wait for the queue's earlier work on the GPU (measured on an RTX 3090 host,
// the Modern Rendering sample: the presenting buffer behind the frame's 89 ms pass was scheduled
// at the pass's end, 88.6 ms after its commit, and the GPU then stood idle 19 to 22 ms a frame
// until the next frame came). So once a buffer of the queue presents, every buffer the queue
// commits asks for its submission (RGFX_OP_SUBMITTED), and the host schedules each at its take
// where it waits for nothing and none before it on its queue owes its scheduling.
- (void)rgfxPresentScheduled
{
	{
		std::lock_guard<std::mutex> hold(_orderLock);
		_presentsSignalled++;
		// Still held, or nothing waits: a later commit posts it.
		if (_presentsOwed > _presentsSignalled || _order.empty())
			return;
	}
	std::call_once(_heldPostsOnce, [self] {
		self->_heldPosts = dispatch_queue_create(
		    "com.reims.rgfx.held-posts",
		    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE,
		                                            0));
	});
	RgfxCommandQueue *queue = self;
	dispatch_async(_heldPosts, ^{
		[queue rgfxPostReady];
	});
}

- (void)rgfxNotePresents
{
	_presents.store(true, std::memory_order_release);
}

RGFX_ANSWERS(BOOL, rgfxPresents, _presents.load(std::memory_order_acquire))

- (RgfxCmdBuffer *)rgfxCommandBufferRetained:(BOOL)retained
{
	// Only completions give a slot back: a queue without a reader (a unit test) takes none.
	bool slotted = self.replyReader != nullptr;
	if (slotted)
		[self rgfxTakeSlot];
	RgfxQueueWaits *waits = [self rgfxWaits];
	const bool waited = waits != nullptr && waits->makes();
	uint64_t cbObjId = _ids->allocObjId();
	RgfxCmdBuffer *cb = [RgfxCmdBuffer commandBufferForQueue:self
	                                                    ring:_submitRing
	                                                 cbObjId:cbObjId
	                                                retained:retained
	                                                  device:self.device
	                                              serializer:[self serializer]];
	if (cb != nil)
		[self rgfxNoteMade:cb waited:waited];
	if (slotted) {
		if (cb != nil)
			[cb rgfxHoldSlot:_slots];
		else
			dispatch_semaphore_signal(_slots);
	}
	return cb;
}

// Its trace id (RgfxInterop.h), taken as it was made.
RGFX_ANSWERS(uint64_t, globalTraceObjectID, _traceId)
RGFX_ANSWERS(NSString *, label, _queueLabel)
- (void)setLabel:(NSString *)label
{
	_queueLabel = [label copy];
}

- (void)adoptReplyReader:(RgfxReplyReader *)reader
{
	if (_ownedReader.get() != reader)
		_ownedReader.reset(reader);
	self.replyReader = reader;
}

RGFX_ANSWERS(std::shared_ptr<RgfxReplyReader>, sharedReplyReader, _ownedReader)

// A capture tool's frame boundary: no capture tool sees this device's work, so nothing
// marks one, as Metal's does with no capture under way.
- (void)insertDebugCaptureBoundary
{
}

// --- RESIDENCY SETS ---------------------------------------------------------------------------
// The arm64 device's queue holds the sets it is given, each as many times as it was added, and
// lets one go once it is removed as many times, as Metal's queue counts them in an NSCountedSet
// (measured: the M3 Max, macOS 27.0.1, tools/oracle/oracle_residency's queue, retain and hold
// cases): the device keeps every allocation resident, so holding them is all a queue does, but
// that each buffer committed to it names the IOSurfaces they hold (rgfxNoteResidentSurfaces). The
// M3's queue lets a set go a moment after its last removal, on a thread of its own (held right
// after it, gone 100 ms later, with no buffer made); this one lets it go at that removal, as no
// correct use can depend on what a moment decides. A nil set
// raises the counted set's NSInvalidArgumentException, as Metal's queue does; a set never added
// is removed with nothing done. The x86 device makes no set (RgfxMakesResidencySets), and its
// queue logs one it is given.

- (void)addResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(YES);
		return;
	}
	std::lock_guard<std::mutex> hold(_stateLock);
	[_residencySets addObject:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets addObject:residencySets[i]];
	}
	if (i < count)
		rgfxRaiseAtNilSet(YES); // the sets before the nil one are added, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(NO);
		return;
	}
	// Kept past the lock: a set the queue held last goes after it.
	NS_VALID_UNTIL_END_OF_SCOPE id<MTLResidencySet> kept = residencySet;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		[_residencySets removeObject:residencySet];
	}
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	// Kept past the lock: the sets the queue held last go after it.
	std::vector<id> kept(residencySets, residencySets + count);
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets removeObject:residencySets[i]];
	}
	if (i < count)
		rgfxRaiseAtNilSet(NO); // the sets before the nil one are removed, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

#if RgfxMakesResidencySets
- (BOOL)rgfxHoldsSets
{
	std::lock_guard<std::mutex> hold(_stateLock);
	return _residencySets.count != 0;
}

- (void)rgfxAddResidencySets:(std::vector<RgfxResidencySet *> &)sets
{
	std::lock_guard<std::mutex> hold(_stateLock);
	for (id set in _residencySets) {
		if ([set isKindOfClass:[RgfxResidencySet class]])
			sets.push_back(set);
	}
}
#endif

// --- dispatch queues and priority (MTLCommandQueue SPI WindowServer sets) -----------
// WindowServer hands its queues the dispatch queues Metal is to run submission and
// completion work on, and a GPU priority. The completion queue is where the queue's command
// buffers' scheduled and completed handlers run from then on, as Metal runs them there (measured
// on the M3 Max, an AMD 5300M and an Intel 630). Our queue submits on the caller's thread, and
// the host schedules every queue alike, so the submission queue and the priorities are kept and
// answered back, and change nothing the queue does.

- (void)setSubmissionQueue:(dispatch_queue_t)queue
{
	_submissionQueue = queue;
}

RGFX_ANSWERS(dispatch_queue_t, submissionQueue, _submissionQueue)

- (void)setCompletionQueue:(dispatch_queue_t)queue
{
	std::lock_guard<std::mutex> hold(_completionQueueLock);
	_completionQueue = queue;
}

- (dispatch_queue_t)completionQueue
{
	std::lock_guard<std::mutex> hold(_completionQueueLock);
	return _completionQueue;
}

// Runs one of its command buffers' records (the buffer's scheduling or completion, with its
// handlers) behind every record handed over before it, on the queue's completion queue: the one
// setCompletionQueue: gave, else its own serial queue. Where `here` and nothing waits on a
// dispatch queue, it runs at once on this thread instead: where no completion thread drives the
// ring, so the thread that took it off delivers, and for a buffer that runs nothing of the app's
// and writes nothing back (_deliversWhereSeen), whose waiters the thread that saw its completion
// then wakes itself, as Metal's does for a buffer with no completed handler (measured on the M3
// Max: the wait returned 3 to 10 us after the status read Completed), one wake where the queue's
// would be two; and for the scheduling of a buffer with no scheduled handler
// (_schedulesWhereSeen), which runs nothing of the app's either, so a buffer with only a completed
// handler pays the queue's wake for its completion alone.
- (void)rgfxDeliver:(dispatch_block_t)record here:(BOOL)here
{
	if (here && _deliveriesInFlight.load(std::memory_order_acquire) == 0) {
		record();
		return;
	}
	dispatch_queue_t target = nil;
	{
		std::lock_guard<std::mutex> hold(_completionQueueLock);
		target = _completionQueue != nil ? _completionQueue : _ownCompletionQueue;
	}
	_deliveriesInFlight.fetch_add(1, std::memory_order_acq_rel);
	RgfxCommandQueue *queue = self; // kept until the record has run
	dispatch_async(target, ^{
		record();
		queue->_deliveriesInFlight.fetch_sub(1, std::memory_order_acq_rel);
	});
}

// The runtime's setter answers whether the priority was taken (`c24@0:8Q16`): it always is.
- (BOOL)setGPUPriority:(NSUInteger)priority
{
	_gpuPriority = priority;
	return YES;
}

RGFX_ANSWERS(NSUInteger, GPUPriority, _gpuPriority)

// RenderBox reads the priority back as it sets up its queue (`Q16@0:8`), and the background
// priority with it; the rest of the family is the runtime's too (MTLCommandQueueSPI). A new queue
// reads 1 and 2 (kRgfxDefaultGpuPriority), and a GPU priority set reads back, with no offset, as
// on the AMD 5300M and the Intel 630 (measured, macOS 26.7.1, dgpu-oracle.md Q50). A background
// priority set reads back here too; Q50 set only 2, a new queue's own.
RGFX_ANSWERS(NSUInteger, getGPUPriority, _gpuPriority)

- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
	_gpuPriority = priority;
	return YES;
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority
{
	_backgroundGpuPriority = priority;
	return YES;
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
	_backgroundGpuPriority = priority;
	return YES;
}

RGFX_ANSWERS(NSUInteger, getBackgroundGPUPriority, _backgroundGpuPriority)

// --- what Core Image sends a queue beyond MTLCommandQueue (RgfxInterop.h) -------------
// Each as Metal's queue answers it, measured on the M3 Max (macOS 27).

// Metal's never called the handler after a command buffer completed; nor does this.
- (void)addPerfSampleHandler:(void (^)(id))handler
{
}

// -1 for every list tried (nil, empty, one counter).
- (int)requestCounters:(NSArray *)counters withIndex:(NSUInteger)index
{
	return -1;
}

// Statistics: Metal keeps the settings, which its getters answer back (MTLCommandQueueSPI,
// below); on is logged here, as its statistics, whatever they are, are not gathered.
- (void)setStatEnabled:(BOOL)enabled
{
	if (enabled)
		RGFX_UNSUPPORTED("command statistics");
	_statEnabled = enabled;
}
- (void)setStatLocations:(NSUInteger)locations
{
	_statLocations = locations;
}
- (void)setStatOptions:(NSUInteger)options
{
	_statOptions = options;
}

// --- MTLCommandQueueSPI ----------------------------------------------------------------------
// The members of Metal's command-queue SPI that the AMD 5300M's and the Intel 630's queues both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m),
// answered as Metal's base queue, _MTLCommandQueue, answers them (macOS 27.0.1);
// the getters of a fresh queue answer what those two GPUs' queues answer (measured:
// oracle_spi_members answers).

// What the descriptor the queue was made with names, as Metal's base queue takes it at its start:
// its quality of service, commit and completion queues, and switches. A guest's descriptor that
// lacks one of them leaves the queue's default.
- (void)rgfxTakeDescriptor:(MTLCommandQueueDescriptor *)descriptor
{
	id<RgfxMetalQueueDescriptorInternals> spi = (id<RgfxMetalQueueDescriptorInternals>)descriptor;
	if ([spi respondsToSelector:@selector(qosLevel)])
		_qosLevel = [spi qosLevel];
	if ([spi respondsToSelector:@selector(commitQueue)])
		_commitQueue = [spi commitQueue];
	if ([spi respondsToSelector:@selector(commitSynchronously)])
		_commitSynchronously = [spi commitSynchronously];
	if ([spi respondsToSelector:@selector(commitsWithQoS)])
		_commitsWithQoS = [spi commitsWithQoS];
	if ([spi respondsToSelector:@selector(disableCrossQueueHazardTracking)])
		_disableCrossQueueHazardTracking = [spi disableCrossQueueHazardTracking];
	if ([spi respondsToSelector:@selector(isOpenGLQueue)])
		_openGLQueue = [spi isOpenGLQueue];
	if (_openGLQueue)
		RgfxGLMakeReady();
	if ([spi respondsToSelector:@selector(completionQueue)]) {
		dispatch_queue_t completion = [spi completionQueue];
		if (completion != nil)
			[self setCompletionQueue:completion];
	}
}

RGFX_ANSWERS(NSUInteger, qosLevel, _qosLevel)

// The queue the descriptor named for Metal's commits, nil where none: the device's buffers post
// on the thread that commits them, which the guest's results do not see.
RGFX_ANSWERS(dispatch_queue_t, commitQueue, _commitQueue)
RGFX_ANSWERS(BOOL, commitSynchronously, _commitSynchronously)
RGFX_ANSWERS(BOOL, commitsWithQoS, _commitsWithQoS)

// Whether the descriptor asked for no tracking of hazards between queues: the device orders its
// queues' buffers by their commits either way (RgfxCommitOrder.hpp), which Metal's tracking does
// at most.
RGFX_ANSWERS(BOOL, disableCrossQueueHazardTracking, _disableCrossQueueHazardTracking)
RGFX_ANSWERS(BOOL, isOpenGLQueue, _openGLQueue)
RGFX_ANSWERS(int, backgroundTrackingPID, _backgroundTrackingPID)

- (void)setBackgroundTrackingPID:(int)pid
{
	_backgroundTrackingPID = pid;
}

RGFX_ANSWERS(BOOL, executionEnabled, _executionEnabled)

// Metal's queue completes the buffers committed while execution is off without running them;
// the device runs them.
- (void)setExecutionEnabled:(BOOL)enabled
{
	if (!enabled)
		RGFX_UNSUPPORTED("completing a queue's command buffers without running them");
	_executionEnabled = enabled;
}

RGFX_ANSWERS(BOOL, skipRender, _skipRender)

// Metal's buffers take the switch from their queue as they are made; the device's render
// passes run.
- (void)setSkipRender:(BOOL)skip
{
	if (skip)
		RGFX_UNSUPPORTED("skipping a queue's render work (setSkipRender:)");
	_skipRender = skip;
}

RGFX_ANSWERS(BOOL, isProfilingEnabled, _profilingEnabled)

// Its command buffers made from now on profile (RgfxCmdBuffer's profilingResults), as Metal's
// take the switch from their queue as they are made.
- (void)setProfilingEnabled:(BOOL)enabled
{
	_profilingEnabled = enabled;
}

RGFX_ANSWERS(BOOL, isStatEnabled, _statEnabled)
RGFX_ANSWERS(NSUInteger, StatOptions, _statOptions)
RGFX_ANSWERS(NSUInteger, getStatOptions, _statOptions)
RGFX_ANSWERS(NSUInteger, StatLocations, _statLocations)
RGFX_ANSWERS(NSUInteger, getStatLocations, _statLocations)
RGFX_ANSWERS(NSUInteger, numRequestedCounters, _numRequestedCounters)

- (void)setNumRequestedCounters:(NSUInteger)count
{
	_numRequestedCounters = count;
}

RGFX_ANSWERS(NSUInteger, numInternalSampleCounters, _numInternalSampleCounters)

- (void)setNumInternalSampleCounters:(NSUInteger)count
{
	_numInternalSampleCounters = count;
}

- (NSMutableDictionary *)counterInfo
{
	std::lock_guard<std::mutex> hold(_counterInfoLock);
	return _counterInfo;
}

- (void)setCounterInfo:(NSMutableDictionary *)info
{
	std::lock_guard<std::mutex> hold(_counterInfoLock);
	_counterInfo = info;
}

// The counters the queue's statistics can gather: the device gathers none (setStatEnabled: YES
// is unsupported) and samples none, where the AMD 5300M's and the Intel 630's queues list their
// GPUs' own (measured).
RGFX_ANSWERS(NSArray *, availableCounters, @[])

// The counters requested, none where none were: nil, as both GPUs' queues answer (measured).
RGFX_ANSWERS(NSArray *, getRequestedCounters, nil)

// -1, as requestCounters:withIndex: answers for every list tried (measured: M3 Max, macOS 27):
// the device samples no counters.
- (int)requestCounters:(NSArray *)counters
{
	return -1;
}

// The list in a list of its own, as Metal's base queue answers.
- (NSArray *)subdivideCounterList:(NSArray *)list
{
	NSMutableArray *lists = [[NSMutableArray alloc] init];
	[lists addObject:list];
	return lists;
}

// Metal's base queue delivers its notifications as they come, and does nothing here; so does
// this queue (rgfxDeliver:here:).
- (void)dispatchAvailableCompletionNotifications
{
}

// Returns once every command buffer committed to the queue before the call has completed and
// run its completed handlers, as Metal's waits on its buffers' group. Where no thread drives the
// queue's ring (none could be made, or it was destroyed), the ring is taken here meanwhile, as a
// buffer's waits take it (rgfxWaitFor); at the device's stop every buffer in flight fails
// (RgfxReplyReader::stop).
- (void)finish
{
	RgfxReplyReader *reader = self.replyReader;
	if (reader == nullptr) {
		dispatch_group_wait(_committedGroup, DISPATCH_TIME_FOREVER);
		return;
	}
	for (;;) {
		if (reader->driven()) {
			// The completion thread takes the ring. A thread that ends leaves the reader
			// undriven, so look again each second.
			if (dispatch_group_wait(_committedGroup, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) ==
			    0)
				return;
			continue;
		}
		reader->pump();
		if (dispatch_group_wait(_committedGroup, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_MSEC)) == 0)
			return;
	}
}

RGFX_ANSWERS(dispatch_group_t, rgfxCommittedGroup, _committedGroup)

@end

// =============================================================================
// RgfxCmdBuffer
// =============================================================================

// The delivery entries the reader's handlers call (defined below); declared here so the
// lambdas in `commit` see their signatures.
@interface RgfxCmdBuffer ()
- (void)rgfxHostDone:(const RgfxCbComplete *)msg;
- (void)rgfxDeliverCompletion:(const RgfxCbComplete *)msg;
- (void)rgfxWriteBackAndRetire:(uint64_t)seqno;
- (void)rgfxScheduledNamesWrites:(uint64_t)seqno;
- (void)rgfxWriteBackCopies;
- (void)rgfxReachScheduled;
- (void)rgfxReachSubmitted;
/// Lets its commitAndWaitUntilSubmitted return (rgfxReachSubmitted, or its post).
- (void)rgfxLetSubmittedGo;
/// Returns once the host has taken the buffer, whose call returned at its post (RgfxOwedTakes).
- (void)rgfxWaitTaken;
- (void)rgfxAskScheduled;
- (void)rgfxPostScheduledAsk;
- (void)rgfxWaitFor:(dispatch_group_t)group reached:(const std::atomic<bool> *)reached;
- (void)rgfxWaitSubmittedInKext;
- (void)rgfxFailUnposted:(NSInteger)code;
- (void)rgfxLetRegionWorkGo;
- (void)rgfxTakeStopped;
// A new encoder's entry in the buffer's error, or nil where its descriptor did not ask for them.
- (RgfxEncoderInfo *)rgfxNewEncoderInfo;
@end

@interface RgfxCommandEncoder ()
// The getter and endEncoding share a single strong slot. A concurrent getter takes its
// own reference before the encoder lets go of the buffer.
@property(atomic, readonly, nullable) id<MTLCommandBuffer> commandBuffer;
- (void)rgfxHoldCommandBuffer:(nullable id<MTLCommandBuffer>)commandBuffer;
// The command buffer that made it (commandBuffer), which it holds until its end, and what the
// buffer tells of it.
- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
// Its command buffer is cut in two (PASSES IN PARTS): its run of the inline bytes ends with the
// part, whose they are; and the ops to come go to `enc`, their bytes to `uploads`.
- (void)rgfxEndUploads;
- (void)rgfxGoesOnIn:(RgfxEncoder *)enc uploads:(const std::shared_ptr<RgfxUploadArena> &)uploads;
@end
// The encoders' inline bytes go to their command buffer's upload arena, handed over as the
// command buffer vends them.
@interface RgfxRenderCommandEncoder ()
// At a draw: each stage's bound textures over IOSurfaces its function writes, as written. Direct:
// a draw calls it with no message.
- (void)rgfxNoteDrawWrites __attribute__((objc_direct));
- (void)rgfxEndDrawCopiesAt:(uint32_t)slots __attribute__((objc_direct));
// At an execute of an indirect command buffer: what its commands may write
// (RgfxSurfaceBindings::noteIndirectWrites).
- (void)rgfxNoteIndirectWrites __attribute__((objc_direct));
- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads;
// The tile size its pass descriptor asked for (0: the device's choice).
- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height;
// Whether its pass is in OpenGL's mode (openGLPass).
- (void)rgfxSetOpenGLPass:(BOOL)openGL;
// Its pass, that of `d`, is cut as its draws come (PASSES IN PARTS): null, or why it is not; and the
// cut.
- (nullable const char *)rgfxCutsPass:(MTLRenderPassDescriptor *)d;
- (void)rgfxCutPass;
// A parallel pass's sub-encoder: `segment` is the stream it writes, its own (SegmentOf), which
// the pass joins at its end (rgfxSegment).
- (void)rgfxAdoptSegment:(std::unique_ptr<RgfxEncoder>)segment;
- (RgfxEncoder *)rgfxSegment;
@end
@interface RgfxComputeCommandEncoder ()
- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads;
// The dispatch type its pass was opened with.
- (void)rgfxSetDispatchType:(MTLDispatchType)dispatchType;
@end
@interface RgfxParallelRenderCommandEncoder ()
- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads;
- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height;
// The pass's descriptor, a copy of which gives the size of its target, the default viewport and
// scissor rectangle each sub-encoder starts from, where one is to be set back.
- (void)rgfxSetPass:(MTLRenderPassDescriptor *)pass;
@end

namespace {

// A command buffer's surface accesses (RgfxCmdBuffer's _surfaceSlots): named in its surfaces'
// slots and to the kext; the host has finished it; posted held, its accesses left to its
// scheduling; and scheduled.
constexpr uint32_t kRgfxSlotsNamed = 1, kRgfxSlotsFinished = 2, kRgfxSlotsHeld = 4,
                   kRgfxSlotsScheduled = 8;

#if defined(__arm64__)
// A scheduled signal of a command buffer (encodeSignalEventScheduled:value:): the shared event,
// the value it takes, and how many of the buffer's waits were encoded before it.
struct RgfxScheduledSignal {
	RgfxSharedEvent *event;
	uint64_t value;
	size_t waitsBefore;
};
#endif

// A waiting thread's ask of a command buffer's scheduling (RgfxCmdBuffer's _scheduledAsk): a
// thread waits for it to be scheduled; its message is on its ring, held by nothing.
constexpr uint32_t kRgfxAskWanted = 1, kRgfxAskPosted = 2;

// A handler can be a global block without an Objective-C class. Take and let it go
// through the Blocks runtime alone. A list owns each copy until its call returns,
// or until the buffer goes away if there is no delivery.
class CommandHandlers {
	struct Release {
		void operator()(void *p) const { _Block_release(p); }
	};
	using Copy = std::unique_ptr<void, Release>;
	std::vector<Copy> _blocks;

public:
	bool empty() const { return _blocks.empty(); }

	void add(__unsafe_unretained MTLCommandBufferHandler block)
	{
		Copy copy(_Block_copy((__bridge const void *)block));
		if (copy)
			_blocks.push_back(std::move(copy));
	}

	void run(id<MTLCommandBuffer> buffer)
	{
		for (auto &copy : _blocks) {
			__unsafe_unretained MTLCommandBufferHandler block =
			    (__bridge MTLCommandBufferHandler)copy.get();
			block(buffer);
			copy.reset();
		}
		_blocks.clear();
	}
};

} // namespace

// The stages profilingResults times, in the order of its keys (MTLCommandBufferSPI, below).
enum RgfxStage : unsigned {
	kRgfxStageCreation,
	kRgfxStageEnqueue,
	kRgfxStageCommit,
	kRgfxStageSubmitToKernel,
	kRgfxStageKernelScheduled,
	kRgfxStageSubmitToHW,
	kRgfxStageCompletionInterrupt,
	kRgfxStageKernelComplete,
	kRgfxStageCompletionHandlerEnqueue,
	kRgfxStageCompletionHandlerExecution,
	kRgfxStageCount,
};

@implementation RgfxCmdBuffer {
	RgfxCommandQueue *_queue; // kept alive, as Metal's command buffers keep their queue
	RgfxEncoder *_encoder; // owned: built incrementally, posted on commit
	BOOL _retained;
	BOOL _committed;
	// Committed by commitAndWaitUntilSubmitted: the call returns as the buffer goes on its ring
	// where nothing holds it (_returnsAtPost), else it asks for its submission.
	BOOL _waitsSubmitted;
	// It asks the host for its submission (RGFX_OP_SUBMITTED), so its post expects CB_SUBMITTED:
	// set by its commit on a queue that presents (PRESENT HOLD), or by its post.
	std::atomic<bool> _asksSubmitted;
	// Its call returns at its post, ahead of the host's take, set there before the host can see
	// it: from its post until `_taken`, its first record, it is among its process's owed takes
	// (RgfxOwedTakes), whose wait is for `_take`. The group is made at that post alone, and is
	// left with `_taken` set, or at dealloc.
	std::atomic<bool> _returnsAtPost;
	std::atomic<bool> _taken;
	dispatch_group_t _take;
	// The pipelines it runs that the host was not known to have compiled as it was committed,
	// null for one it cannot tell (RgfxEncoder::noteCompile), and whether its queue counts it for
	// them (rgfxNoteCompiling) until the host is done with it.
	std::vector<RgfxPipelineCompiled> _compiles;
	std::atomic<bool> _compilesCounted;
	// It had a scheduled handler or waiter at its commit: on a quiet queue it asks the host to
	// raise its CB_SCHEDULED (RGFX_OP_SCHEDULED_WANTED).
	BOOL _wantsScheduled;
	// Its queue's submission ring, which its message and a waiting thread's ask of its scheduling
	// go on; and where that ask is (kRgfxAsk*: a thread waits, the message is on the ring), so the
	// one of the two that comes second posts it, once (rgfxAskScheduled).
	RgfxRingWriter *_ring;
	std::atomic<uint32_t> _scheduledAsk;
	// In its queue's enqueue order (under the queue's order lock), and committed and ready to
	// post once every buffer before it is.
	BOOL _enqueued;
	std::atomic<bool> _readyToPost;
	// The drawables it presents (rgfxPresentWaits), counted before the commit.
	std::atomic<uint32_t> _presentWaits;
	uint64_t _seqno;
	// Written by the thread that delivers the completion, read by any: atomic.
	std::atomic<MTLCommandBufferStatus> _status;
	NSString *_cbLabel;
	NSMutableDictionary *_userDictionary; // userDictionary, made when first asked
	// The residency sets it uses, each as many times as it was used, under `_stateLock`: made at
	// the first use, let go once it completes (useResidencySet:).
	NSCountedSet *_residencySets;
	// The changes of the residency sets whose buffers it named at its commit, each with its mark
	// (rgfxNameResidentBytes): written at the commit alone.
	std::vector<std::pair<std::shared_ptr<RgfxResidentChanges>, uint64_t>> _namedChanges;
	// The marks of the residency sets whose textures over buffers its encoders declared, and whether
	// it has an encoder that declares them (rgfxDeclareOverBuffers).
	std::vector<uint64_t> _declaredMarks;
	bool _encodersDeclare;
	// The lock of `_residencySets` and `_userDictionary`. The buffer's own, never the object's: an
	// app may hold @synchronized(buffer) across its commit and waitUntilCompleted while the
	// completion thread delivers the buffer's completion (AN APP'S LOCKS, tests/queue_tests.mm). A
	// plain mutex, as nothing done under it takes it again: it is held over no block, handler or
	// release, and no message but to the counted set and the dictionary's class.
	std::mutex _stateLock;
	// What the client asked of the buffer's content protection (setProtectionOptions:).
	uint64_t _protectionOptions;
	// The error options its descriptor asked for (commandBufferWithDescriptor:).
	MTLCommandBufferErrorOption _errorOptions;
	// Its encoders in the order they were made, where those options ask for their status; else nil.
	NSMutableArray<RgfxEncoderInfo *> *_encoderInfos;
	// Its times, in the guest's host time (rgfxHostTime), 0 until known: the CPU's
	// scheduling from commit until the buffer is posted to the device, and the GPU's run
	// (rgfxDeliverCompletion:). Each is written once, before the status that makes it known.
	std::atomic<CFTimeInterval> _kernelStart;
	std::atomic<CFTimeInterval> _kernelEnd;
	std::atomic<CFTimeInterval> _gpuStart;
	std::atomic<CFTimeInterval> _gpuEnd;
	NSError *_cbError;
	// The handlers, added until the commit, which `_handlersLock` orders them against: once
	// committed, the lists are only read, by the thread that delivers.
	std::mutex _handlersLock;
	CommandHandlers _completedHandlers;
	CommandHandlers _scheduledHandlers;
	// The queue's completion-ring reader, taken at commit; null when the queue has none
	// (a unit test driving the queue without one), in which case the buffer holds its
	// seqno. `_readerHold` keeps a reader the queue owns alive while the buffer is in
	// flight, though the queue may go first.
	RgfxReplyReader *_reader;
	std::shared_ptr<RgfxReplyReader> _readerHold;
	// Entered at commit with a reader, left once the completion's handlers have run:
	// what waitUntilCompleted waits on while the completion thread delivers. `_left`
	// says it was left, so a buffer whose completion never came leaves it at dealloc.
	dispatch_group_t _done;
	std::atomic<bool> _left;
	// Its queue's group finish waits on (rgfxCommittedGroup), entered and left with `_done`.
	dispatch_group_t _queueCommitted;
	// Its serial among the process's command buffers in flight
	// (RgfxSerializer::commandBufferCommitted), taken at its commit with a reader, 0 for none;
	// `_flightLeft` says it was given back, at its completion or, where none came, at dealloc
	// (rgfxLeaveFlight).
	uint64_t _flightSerial;
	std::atomic<bool> _flightLeft;
	// Entered at commit with a reader, as `_done` is: `_submitted` is left once the buffer is
	// submitted, `_scheduled` once its scheduled handlers have run, which is what
	// commitAndWaitUntilSubmitted and waitUntilScheduled wait on. The buffer is submitted at its
	// CB_SUBMITTED where it asked for one (rgfxReachSubmitted), and submitted and scheduled at
	// its CB_SCHEDULED, or at its completion where none came first (rgfxReachScheduled).
	// `_submittedReached` and `_scheduledReached` say it got there; each `_*Left` that its group
	// was left, so one never left is left at dealloc.
	dispatch_group_t _submitted;
	dispatch_group_t _scheduled;
	std::atomic<bool> _submittedReached;
	std::atomic<bool> _scheduledReached;
	std::atomic<bool> _scheduledRan;
	std::atomic<bool> _submittedLeft;
	std::atomic<bool> _scheduledLeft;
	// Its message is on its queue's ring (rgfxPost, set with `_seqno` written): from here its
	// fate comes only as records on its completion ring or the kext's close of the process's
	// completions, so a wait for its submission may sleep in the kext (rgfxWaitSubmittedInKext).
	std::atomic<bool> _onRing;
	// The queue's slot this buffer holds (rgfxHoldSlot:), and whether it still does.
	dispatch_semaphore_t _slots;
	std::atomic<bool> _slotHeld;
	// A buffer too large for its ring: the block of its queue's pool its message lies in until
	// it completes.
	std::shared_ptr<RgfxBodyPool> _bodyPool;
	RgfxBodyBlock _body;
	// The blocks its pieces lie in until it completes, with those of the queue's buffers let go of
	// uncommitted, which the host has read by then (RgfxPieces.hpp).
	std::vector<RgfxMessageBlock> _pieceBlocks;
	// What its encoders named, kept from the encode until it completes or goes, so nothing it
	// names leaves the host before it runs, as Metal's buffer with retained references keeps what
	// it encodes.
	RgfxKept _kept;
	// The Shared heaps it names that lie in the GPU's memory while it runs (RgfxHeapHome.hpp),
	// entered at its post and left once the host is done with it.
	std::vector<std::shared_ptr<RgfxHeapHome>> _heapHomes;
	// The IOSurface copies this buffer writes, written back to their surfaces' pages
	// when it completes (RgfxIOSurface.h).
	std::vector<std::shared_ptr<void>> _surfaceWrites;
	// The IOSurface views it uses, taken from its encoder at its commit, for its post to name its
	// order by (rgfxIOSurfaceNameOrder); let go of there.
	std::vector<std::shared_ptr<void>> _surfaceUses;
	// Those of its uses that ask the host to fill a device cache again, until its post
	// (rgfxIOSurfaceRefillsLost).
	std::vector<RgfxSurfaceRefillAsk> _surfaceRefills;
	// The IOSurface views it only reads, where the process names its buffers' order: named among
	// their readers once it is posted, and held until it completes, so the slots stay named while
	// it runs (rgfxIOSurfaceNameOrder).
	std::vector<std::shared_ptr<void>> _surfaceReads;
	// Where this buffer's writes of IOSurfaces' shared blocks are named to the kext, null where
	// it has none: its completion retires them there, so a CPU lock of one of the surfaces waits
	// until then (RgfxIOSurface.h, rgfxIOSurfaceWritesPosted).
	RgfxRegion *_surfaceWritesRegion;
	// Whether every surface it writes is in place, and whether its writes are named to the kext
	// yet: at its completion's take, a buffer of both retires its writes there (rgfxHostDone:).
	bool _writesInPlace;
	std::atomic<bool> _writesNamed;
	// Whether its surface accesses are named, in its surfaces' writer and reader slots and to the
	// kext, and whether the host has finished it (kRgfxSlotsNamed, kRgfxSlotsFinished): the second
	// of the two empties the slots that still name it (rgfxIOSurfaceNoteFinished), as the host may
	// finish a buffer before they are named. A buffer posted held has them named once it is
	// both posted and scheduled (kRgfxSlotsHeld, kRgfxSlotsScheduled: rgfxNameAccesses).
	std::atomic<uint32_t> _surfaceSlots;
	// What its accesses name (rgfxNameAccesses): the views it writes and those it only reads,
	// and where its writes go to the kext; set by its post, emptied by its write-back or its
	// delivery (`_namedGone`), all under `_namedLock`, so one that comes first leaves nothing to
	// name: no write is named to the kext after its retire, and the write-back names those it
	// finds unnamed itself (rgfxWriteBackAndRetire:).
	std::mutex _namedLock;
	std::vector<std::shared_ptr<void>> _namedWrites;
	std::vector<std::shared_ptr<void>> _namedReads;
	// The buffers of other queues its post's order named (rgfxIOSurfaceNameOrder), which it runs
	// after: where a record has no slot left for it, one of this process's naming one of them is.
	std::vector<RgfxSurfaceOrderWait> _namedOrder;
	RgfxRegion *_namedRegion;
	bool _namedGone;
	// The events it waits on, each with its value, and the plain events it signals: whether a
	// wait is met at its post decides whether the post names its accesses (rgfxPost); the host's
	// finish of the buffer raises the value of each as this process knows it.
	std::vector<std::pair<id, uint64_t>> _eventWaits;
	std::vector<std::pair<RgfxEvent *, uint64_t>> _plainSignals;
	// Whether it signals an event, a shared one or a plain one: its post then names its writes to
	// the kext before the host can see it (rgfxPost).
	bool _signalsEvent;
#if defined(__arm64__)
	// Its scheduled signals (encodeSignalEventScheduled:value:), in the order encoded, and how
	// many of them are set: at its post, those its queue's submission reaches there, the rest at
	// its scheduling (rgfxSetScheduledSignalsAtPost, rgfxReachScheduled).
	std::vector<RgfxScheduledSignal> _scheduledSignals;
	size_t _scheduledSignalsSet;
	// A scheduled signal of a nil event on a buffer that retains no references: it fails, as
	// Metal's does (encodeSignalEventScheduled:value:).
	bool _invalidInput;
#endif
	// Signalled once the queue's write-back queue has written its copies back and retired its
	// writes, where its take left them to it (rgfxHostDone:); nil otherwise.
	dispatch_semaphore_t _writtenBack;
	// The copies of app memory (no-copy buffers') this buffer may write, written back to the
	// memory when it completes (RgfxMemoryShadow.hpp).
	std::vector<std::shared_ptr<RgfxMemoryShadow>> _shadowWrites;
	// It waited for an event and completed: its write-back takes the copies the buffers in flight
	// wrote too, the one it waited for among them, whose completion may be taken after its own.
	bool _writesBackInFlight;
	// Whether its records run where they are seen (rgfxDeliver:here:), fixed at its commit: it
	// has no scheduled or completed handler, and nothing to write back at its completion (every
	// surface it writes is in place, and it writes no copy of app memory).
	bool _deliversWhereSeen;
	// Whether its scheduling runs where it is seen, fixed at its commit: it has no scheduled
	// handler, so its scheduling runs nothing of the app's (rgfxDeliver:here:).
	bool _schedulesWhereSeen;
	// Where its encoders' inline bytes go: chunks of the queue's upload pool, given back once
	// the host has completed the buffer (RgfxUploads.h). The encoders share it. `_uploadsFailed`:
	// some found no chunk, noted as they go back (rgfxHostDone:).
	std::shared_ptr<RgfxUploadArena> _uploads;
	bool _uploadsFailed;
	// PASSES IN PARTS: whether its passes may be cut; of a part, the buffer it is a part of, which it
	// keeps until the host is done with it; of a buffer cut, the inline bytes of its parts, which its
	// own ops may still name (each gives its chunks back as the last of the two lets it go), the
	// start of its first part, 0 until known, and the error of the first that failed.
	bool _cutsPasses;
	RgfxCmdBuffer *_whole;
	std::vector<std::shared_ptr<RgfxUploadArena>> _partUploads;
	std::atomic<CFTimeInterval> _partStart;
	std::atomic<NSInteger> _partError;
	std::atomic<bool> _closed; // rgfxOpen, no longer
	// It is among its queue's unfinished buffers (rgfxCountUnfinished:).
	std::atomic<bool> _countedUnfinished;
	// The latest blit or compute encoder it made, which its _encoder tells to be open.
	__unsafe_unretained RgfxCommandEncoder *_latestEncoder;
	// It is an upload into a texture that no call waits for (rgfxCommitUpload:).
	bool _isUpload;
	// It is a getBytes:'s copy (rgfxNoteCpuRead).
	bool _isCpuRead;
	// It failed here, on no ring (rgfxFailUnposted:): the host ran none of it.
	bool _failedUnposted;
	// Its message had no region block, or lay behind an object or a write the kext never took, so
	// its event waits and signals alone went on its ring (rgfxPost): it fails with this
	// MTLCommandBufferError at their completion. 0 where the whole buffer went. Written before
	// their post.
	NSInteger _eventsAlone;
	// They ran: the host completed them.
	bool _eventsRan;
	uint64_t _traceId; // globalTraceObjectID
	// What Metal's base command buffer keeps for its SPI (MTLCommandBufferSPI, below): the
	// private data and its offset, a logging buffer it does not retain, the profiling and
	// shared-indirection-table switches, and the logs it was given.
	id _privateData;
	NSUInteger _privateDataOffset;
	__unsafe_unretained id _privateLoggingBuffer;
	std::atomic<bool> _profilingEnabled;
	BOOL _sharedIndirectionTable;
	id _logs;
	// The blocks __waitUntilScheduledAsync: and __waitUntilCompletedAsync: were given, run once
	// the scheduled or the completed handlers have; each `*Done` says they have, so a block
	// given later runs at once. Nil until one is given. Under `_handlersLock`.
	NSMutableArray *_scheduledWaiters;
	NSMutableArray *_completedWaiters;
	bool _scheduledWaitersDone;
	bool _completedWaitersDone;
	// When it reached each stage, in mach_absolute_time's units, for profilingResults: its
	// creation always, the rest where profiling is enabled then (rgfxNoteStage:).
	std::atomic<uint64_t> _stageTimes[kRgfxStageCount];
}

+ (instancetype)commandBufferForQueue:(RgfxCommandQueue *)queue
                                 ring:(RgfxRingWriter *)ring
                              cbObjId:(uint64_t)cbObjId
                             retained:(BOOL)retained
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	RgfxCmdBuffer *cb = [[RgfxCmdBuffer alloc] initWithObjId:cbObjId
	                                                          device:device
	                                                      serializer:serializer];
	if (cb != nil) {
		cb->_traceId = RgfxNextTraceObjectId();
		cb->_queue = queue;
		cb->_retained = retained;
		cb->_ring = ring;
		cb->_status.store(MTLCommandBufferStatusNotEnqueued);
		cb->_stageTimes[kRgfxStageCreation].store(mach_absolute_time());
		// It profiles from its start where its queue does, as Metal's buffer takes the switch.
		cb->_profilingEnabled.store([queue isProfilingEnabled]);
		const uint32_t reserve = queue.rgfxMessageReserve;
		cb->_encoder =
		    new RgfxEncoder(*ring, queue.rgfxObjId, cbObjId, reserve, [queue rgfxMessageStores]);
		// Its stream starts with the guest's times where the device takes them: made now.
		if (queue.stampsGuestTimes)
			cb->_encoder->stampGuestTimes(rgfxGuestClockNs());
		cb->_encoder->setBarrierResources(queue.barrierResources);
		// Past its ring, the message grows to the size of the queue's recent largest at once, and
		// goes to a block of the queue's pool, at the commit or, a large one, as it grows.
		const std::shared_ptr<RgfxBodyPool> pool = [queue rgfxBodyPool];
		cb->_encoder->setMessageBlocks(pool, reserve);
		// One with unretained references keeps them too, though it answers retainedReferences
		// NO: the host must not drop an object before a buffer that names it has run.
		cb->_encoder->setKeeper(&rgfxKeep, &cb->_kept);
		cb->_uploads = std::make_shared<RgfxUploadArena>([queue rgfxUploadPool]);
	}
	return cb;
}

- (void)dealloc
{
	// A group released while entered ends the process: one whose completion never came
	// (its reader went first) is left here.
	if (_done != nil && !_left.exchange(true)) {
		dispatch_group_leave(_done);
		dispatch_group_leave(_queueCommitted);
	}
	if (_submitted != nil && !_submittedLeft.exchange(true))
		dispatch_group_leave(_submitted);
	if (_take != nil && !_taken.exchange(true))
		dispatch_group_leave(_take);
	if (_scheduled != nil && !_scheduledLeft.exchange(true))
		dispatch_group_leave(_scheduled);
	// A buffer never committed, or whose completion never came, gives its slot back, and lets
	// what it kept go with it, out of flight.
	rgfxShadowsLetGo(_shadowWrites);
	_kept.land();
	[self rgfxLeaveHeapHomes];
	[self rgfxGiveSlotBack];
	[self rgfxLeaveFlight];
	// And the block its message lay in, as its completion would have: a buffer posted with a
	// completion to come is kept until it comes (the reader holds it), so the host has read the
	// message from any block given back here, or will never read it.
	[self rgfxGiveMessageBack];
	if (_countedUnfinished.exchange(false))
		[_queue rgfxCountUnfinished:-1];
	delete _encoder;
}

- (void)rgfxCutsPasses
{
	_cutsPasses = true;
}

- (void)rgfxCutsNoPassFor:(const char *)why
{
	static char site;
	if (rgfxLogFirst(&site, rgfxLogKindOf(why)))
		rgfxLogLine(@"RGFX: an OpenGL pass goes to the host whole: %s", why);
	for (RgfxCmdBuffer *cb : [_queue rgfxOpenBuffers]) {
		if (!cb->_cutsPasses)
			continue;
		cb->_cutsPasses = false;
		if (!cb->_encoder->inBlock())
			[cb rgfxSendsPieces];
	}
}

RGFX_ANSWERS(BOOL, rgfxCuts, _cutsPasses)
RGFX_ANSWERS(BOOL, rgfxPartRunsNow, [_queue rgfxPartRunsNow])
RGFX_ANSWERS(BOOL, rgfxOpen, !_closed.load(std::memory_order_acquire))
RGFX_ANSWERS(std::shared_ptr<RgfxUploadArena>, rgfxUploads, _uploads)

// Its place in the queue's order is its commit's, so one enqueued holds back what would go first; the
// status of its encoders and what its residency sets hold are the whole buffer's.
- (nullable const char *)rgfxNeverCut
{
	if (!_cutsPasses)
		return "a buffer beside it is not cut";
	if (_enqueued)
		return "a buffer is in its queue's order";
	if (_encoderInfos != nil)
		return "the status of its encoders is asked for";
	std::lock_guard<std::mutex> hold(_stateLock);
	return _residencySets != nil ? "it has a residency set" : nullptr;
}

RGFX_ANSWERS(RgfxEncoder *, rgfxBuilder, _encoder)

// Its ops so far go to the host as a part: null where they did, else why not.
- (nullable const char *)rgfxCut
{
	RgfxCmdBuffer *part = [_queue rgfxNewPart];
	if (part == nil)
		return "no command buffer";
	if (const char *why = _encoder->cut(*part->_encoder))
		return why;
	// The part takes the builder that has the ops so far, and this buffer the new one.
	std::swap(_encoder, part->_encoder);
	_encoder->setCommandBuffer([self rgfxObjId]);
	_encoder->setKeeper(&rgfxKeep, &_kept);
	part->_encoder->setCommandBuffer([part rgfxObjId]);
	part->_encoder->setKeeper(&rgfxKeep, &part->_kept);
	// Each holds what the ops so far named until the host is done with it, whichever that is last.
	part->_kept.keepAll(_kept);
	std::swap(_uploads, part->_uploads);
	_partUploads.push_back(part->_uploads);
	part->_whole = self;
	[part commit];
	return nullptr;
}

- (nullable const char *)rgfxCutPass
{
	RgfxCmdBuffer *before = nil;
	for (RgfxCmdBuffer *cb : [_queue rgfxOpenBuffers]) {
		if (const char *why = [cb rgfxNeverCut])
			return why;
		if (cb == self)
			continue;
		if (before != nil)
			return "two more buffers are open";
		if (cb->_encoder->renders())
			return "another buffer with a pass is open";
		before = cb;
	}
	if (before != nil && before->_encoder->hasOps()) {
		RgfxCommandEncoder *encoder =
		    before->_encoder->encoderOpen() ? before->_latestEncoder : nil;
		[encoder rgfxEndUploads];
		if (const char *why = [before rgfxCut])
			return why;
		[encoder rgfxGoesOnIn:before->_encoder uploads:before->_uploads];
	}
	return [self rgfxCut];
}

- (void)rgfxPartDoneFrom:(CFTimeInterval)start error:(NSInteger)error
{
	CFTimeInterval unset = 0;
	_partStart.compare_exchange_strong(unset, start);
	NSInteger none = 0;
	if (error != 0)
		_partError.compare_exchange_strong(none, error);
}

- (void)rgfxSendsPieces
{
	// What its queue's residency sets hold is named ahead of its first op, which only the commit
	// knows (rgfxNameResidentBytes).
#if RgfxMakesResidencySets
	if ([_queue rgfxHoldsSets])
		return;
#endif
	_encoder->setPieces([_queue rgfxPiecesIn:[_queue rgfxBodyPool]]);
}

// The commit is about to return to the app, whose next wait may be for the GPU (RgfxQueueWaits).
- (void)rgfxNoteCommitReturns
{
	if (_whole != nil)
		return; // a part's returns to the draw that made it
	if (RgfxQueueWaits *waits = [_queue rgfxWaits])
		waits->committed(RgfxQueueWaits::now());
}

// The blocks its message and its pieces lay in go back to the queue's pool.
- (void)rgfxGiveMessageBack
{
	if (_bodyPool != nullptr) {
		_bodyPool->giveBack(_body);
		_bodyPool = nullptr;
	}
	if (_pieceBlocks.empty())
		return;
	const std::shared_ptr<RgfxBodyPool> pool = [_queue rgfxBodyPool];
	for (const RgfxMessageBlock &block : _pieceBlocks)
		pool->giveBack(block);
	_pieceBlocks.clear();
}

// Out of the process's command buffers in flight, once: the destroys' give-backs that waited
// for it and no buffer still in flight go back (RgfxRetireGate).
- (void)rgfxLeaveFlight
{
	RgfxSerializer *serializer = [self serializer];
	if (_flightSerial != 0 && serializer != nullptr && !_flightLeft.exchange(true))
		serializer->commandBufferDone(_flightSerial);
}

- (void)rgfxHoldSlot:(dispatch_semaphore_t)slots
{
	_slots = slots;
	_slotHeld.store(true);
}

- (void)rgfxGiveSlotBack
{
	if (_slots != nil && _slotHeld.exchange(false))
		dispatch_semaphore_signal(_slots);
}

// --- vending the encoders ----------------------------------------------------

// An encoder made while one of this buffer is open ends the process with the M3 Max's words, as
// the M3 Max and the Intel 630 end it (measured: oracle_cmdbuf open_newblit_blit and
// open_newcompute_render), on every guest. The AMD 5300M makes the second encoder, where a compute
// encoder made in a render encoder fails the buffer (MTLCommandBufferErrorDomain 9); no guest is
// given that (docs/graphics-kext/dgpu-oracle.md, Q53). The words name the call made.
- (void)rgfxEndAtSecondEncoder:(const char *)maker
{
	if (_encoder == nullptr || !_encoder->encoderOpen())
		return;
	NSString *where = [NSString stringWithFormat:@"-[AGXG15XFamilyCommandBuffer %s]", maker];
	RgfxMetalAssertionFailed(where.UTF8String,
	                         @"A command encoder is already encoding to this command buffer");
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor
{
	[self rgfxEndAtSecondEncoder:"renderCommandEncoderWithDescriptor:"];
	BOOL openGL = NO;
	if (!beginRenderPass(_encoder, self.device, renderPassDescriptor, &openGL))
		return nil;
#if RgfxMakesResidencySets
	[self rgfxDeclareOverBuffers:[self rgfxSetsInUse] pass:renderPassDescriptor];
#endif
	RgfxRenderCommandEncoder *enc = [[RgfxRenderCommandEncoder alloc] initWithEncoder:_encoder
	                                                                          emitEnd:YES
	                                                                           device:self.device];
	[enc rgfxSetCommandBuffer:self];
	[enc rgfxSetUploads:_uploads];
	[enc rgfxSetTileWidth:renderPassDescriptor.tileWidth height:renderPassDescriptor.tileHeight];
	[enc rgfxSetOpenGLPass:openGL];
	if (openGL && _cutsPasses) {
		if (const char *why = [enc rgfxCutsPass:renderPassDescriptor])
			[self rgfxCutsNoPassFor:why];
	}
	return enc;
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder
{
	[self rgfxEndAtSecondEncoder:"computeCommandEncoder"];
	_encoder->beginComputePass();
#if RgfxMakesResidencySets
	[self rgfxDeclareOverBuffers:[self rgfxSetsInUse] pass:nil];
#endif
	RgfxComputeCommandEncoder *enc = [[RgfxComputeCommandEncoder alloc] initWithEncoder:_encoder
	                                                                             device:self.device];
	[enc rgfxSetCommandBuffer:self];
	_latestEncoder = enc;
	[enc rgfxSetUploads:_uploads];
	return enc;
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor
{
	return [self computeCommandEncoderWithDispatchType:computePassDescriptor.dispatchType];
}

// The pass carries the dispatch type, which the encoder answers (dispatchType).
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:
    (MTLDispatchType)dispatchType
{
	[self rgfxEndAtSecondEncoder:"computeCommandEncoderWithDispatchType:"];
	_encoder->beginComputePass(static_cast<uint32_t>(dispatchType));
#if RgfxMakesResidencySets
	[self rgfxDeclareOverBuffers:[self rgfxSetsInUse] pass:nil];
#endif
	RgfxComputeCommandEncoder *enc = [[RgfxComputeCommandEncoder alloc] initWithEncoder:_encoder
	                                                                             device:self.device];
	[enc rgfxSetCommandBuffer:self];
	_latestEncoder = enc;
	[enc rgfxSetUploads:_uploads];
	[enc rgfxSetDispatchType:dispatchType];
	return enc;
}

- (void)rgfxEncodeVideoSession:(uint64_t)session
                         codec:(uint32_t)codec
                 parameterSets:(const uint8_t *)parameterSets
                          size:(uint32_t)size
                     bitstream:(id<MTLBuffer>)bitstream
                       ofBytes:(uint64_t)bytes
                          luma:(id<MTLTexture>)luma
                        chroma:(id<MTLTexture>)chroma
                    outputRows:(uint32_t)outputRows
{
	_encoder->beginVideoPass(session);
	const uint64_t bitstreamId = rgfxReads(_encoder, bitstream);
	rgfxIOSurfaceNoteWrite(_encoder, luma);
	rgfxIOSurfaceNoteWrite(_encoder, chroma);
	const uint64_t lumaId = rgfxWrites(_encoder, luma);
	const uint64_t chromaId = rgfxWrites(_encoder, chroma);
	if (codec == RGFX_VIDEO_CODEC_HEVC) {
		RgfxVideoOpDecode b = {};
		b.bitstream_buffer_obj_id = bitstreamId;
		b.bitstream_size = bytes;
		b.luma_texture_obj_id = lumaId;
		b.chroma_texture_obj_id = chromaId;
		b.output_rows = outputRows;
		_encoder->videoDecodeH265(b, parameterSets, size);
	} else {
		RgfxVideoOpDecode b = {};
		b.bitstream_buffer_obj_id = bitstreamId;
		b.bitstream_size = bytes;
		b.luma_texture_obj_id = lumaId;
		b.chroma_texture_obj_id = chromaId;
		b.output_rows = outputRows;
		_encoder->videoDecodeH264(b, parameterSets, size);
	}
	_encoder->endEncoder();
}

- (void)rgfxEncodeVideoSession:(uint64_t)session
                         codec:(uint32_t)codec
                        encode:(RgfxVideoOpEncode)body
                      settings:(const RgfxVideoEncodeSettings *)settings
                          luma:(id<MTLTexture>)luma
                        chroma:(id<MTLTexture>)chroma
                        output:(id<MTLBuffer>)output
{
	_encoder->beginVideoPass(session);
	body.source_luma_texture_obj_id = rgfxReads(_encoder, luma);
	body.source_chroma_texture_obj_id = rgfxReads(_encoder, chroma);
	body.bitstream_buffer_obj_id = rgfxWrites(_encoder, output);
	body.result_buffer_obj_id = body.bitstream_buffer_obj_id;
	_encoder->videoEncode(codec == RGFX_VIDEO_CODEC_HEVC ? RGFX_OP_VIDEO_ENCODE_H265
	                                                     : RGFX_OP_VIDEO_ENCODE_H264,
	                      body, settings);
	_encoder->endEncoder();
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder
{
	[self rgfxEndAtSecondEncoder:"blitCommandEncoder"];
	_encoder->beginBlitPass();
	RgfxBlitCommandEncoder *enc = [[RgfxBlitCommandEncoder alloc] initWithEncoder:_encoder
	                                                                       device:self.device];
	[enc rgfxSetCommandBuffer:self];
	_latestEncoder = enc;
	return enc;
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:
    (MTLBlitPassDescriptor *)blitPassDescriptor
{
	// The blit pass descriptor carries only sample-buffer attachments (diagnostics);
	// the op stream's blit pass has no body.
	return [self blitCommandEncoder];
}

- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor
{
	[self rgfxEndAtSecondEncoder:"parallelRenderCommandEncoderWithDescriptor:"];
	if (!beginRenderPass(_encoder, self.device, renderPassDescriptor))
		return nil;
#if RgfxMakesResidencySets
	[self rgfxDeclareOverBuffers:[self rgfxSetsInUse] pass:renderPassDescriptor];
#endif
	RgfxParallelRenderCommandEncoder *enc =
	    [[RgfxParallelRenderCommandEncoder alloc] initWithEncoder:_encoder device:self.device];
	[enc rgfxSetCommandBuffer:self];
	[enc rgfxSetUploads:_uploads];
	[enc rgfxSetTileWidth:renderPassDescriptor.tileWidth height:renderPassDescriptor.tileHeight];
	[enc rgfxSetPass:renderPassDescriptor];
	return enc;
}

// --- submission --------------------------------------------------------------

// Its place in its queue's order, which it runs in (ENQUEUE ORDER, above), once: a second
// enqueue, or one after the commit (which enqueues), ends the process with Metal's words, as
// Metal does on the M3 Max, an AMD 5300M and an Intel 630 (measured).
- (void)enqueue
{
	if (![_queue rgfxEnqueue:self])
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer enqueue]",
		                         @"enqueue an already enqueued command buffer");
}

- (BOOL)rgfxTakeEnqueue
{
	if (_enqueued)
		return NO;
	_enqueued = YES;
	MTLCommandBufferStatus expected = MTLCommandBufferStatusNotEnqueued;
	_status.compare_exchange_strong(expected, MTLCommandBufferStatusEnqueued);
	[self rgfxNoteStage:kRgfxStageEnqueue];
	return YES;
}

RGFX_ANSWERS(BOOL, rgfxReadyToPost, _readyToPost.load(std::memory_order_acquire))
RGFX_ANSWERS(uint32_t, rgfxPresentWaits, _presentWaits.load(std::memory_order_acquire))

- (nullable uint8_t *)rgfxStageUpload:(uint64_t)length
                               buffer:(id<MTLBuffer> __strong *)buffer
                               offset:(uint64_t *)offset
{
	RgfxUploadCursor run;
	__unsafe_unretained id<MTLBuffer> chunk = nil;
	if (_uploads == nullptr || !_uploads->put(run, nullptr, length, &chunk, offset))
		return nullptr;
	*buffer = chunk;
	uint8_t *bytes = run.bytes + *offset;
	_uploads->release(run);
	return bytes;
}

- (void)rgfxCommitUpload:(RgfxTextureUploads &)uploads
{
	_isUpload = true;
	std::lock_guard<std::mutex> hold(uploads.commits());
	[self commit];
	if (_onRing.load(std::memory_order_acquire))
		uploads.posted([_queue rgfxObjId], _seqno);
}

- (void)rgfxNoteCpuRead
{
	_isCpuRead = true;
}

- (void)commitAndHold
{
	[self commit];
}

- (void)commit
{
	// A no-copy buffer's escape note that an act on this thread found gone (RgfxEscapes, a
	// relaxed load) goes before this buffer: the fence pairs with the release store that cleared
	// the buffer's flag after the note was posted on the control ring or held in the serialiser,
	// so whichever thread posts this buffer (rgfxPost, after _readyToPost's release) posts the
	// held first (RgfxSerializer::postHeldCreates, publishVia).
	std::atomic_thread_fence(std::memory_order_acquire);
	// Its commit's time, where its stream carries the guest's times: on entry.
	if (_encoder->stampsGuestTimes())
		_encoder->noteCommitted(rgfxGuestClockNs());
	// Commit is once: a second, or a commitAndWaitUntilSubmitted after it, ends the process with
	// Metal's words, as Metal does on the M3 Max, an AMD 5300M and an Intel 630 (measured; the
	// Intel's assertion is its completed handler's). So does a commit with an encoder of the
	// buffer open, a blit, compute, render or parallel render encoder, on all three (measured:
	// oracle_cmdbuf open_commit_*; docs/graphics-kext/dgpu-oracle.md, Q53), in the words of the
	// reference GPU's class.
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (_committed)
			RgfxMetalAssertionFailed("-[IOGPUMetalCommandBuffer validate]",
			                         @"commit an already committed command buffer");
		if (_encoder->encoderOpen())
			RgfxMetalAssertionFailed(rgfxAppleGPU(self.device)
			                             ? "-[IOGPUMetalCommandBuffer validate]"
			                             : "-[MTLIOAccelCommandBuffer validate]",
			                         @"commit command buffer with uncommitted encoder");
		_committed = YES;
	}
	// The rows a getBytes: read ahead are no longer the texture's, as this buffer may write it
	// (RgfxReadAhead.hpp): told once, before the host can see the buffer, and again at its end
	// (rgfxHostDone:).
	if (!_isCpuRead)
		[_queue rgfxNoteCommitted];
	// Not enqueued before, it is now, behind every buffer enqueued before it.
	[_queue rgfxEnqueue:self];
	_kernelStart.store(rgfxHostTime());
	[self rgfxNoteStage:kRgfxStageCommit];
#if RgfxMakesResidencySets
	// The IOSurfaces its residency sets and its queue's hold are among those it uses, with the
	// sets' members as their last commits left them. So are the changed buffers they hold.
	const std::vector<RgfxResidencySet *> sets = [self rgfxSetsInUse];
	if (!sets.empty()) {
		[self rgfxNoteResidentSurfaces:sets];
		[self rgfxNameResidentBytes:sets];
		[self rgfxNoteUndeclared:sets];
	}
#endif
	// Which of the buffers it draws are drawn from their copies in the GPU's memory.
	RgfxChooseDrawCopies(*_encoder);
	// The IOSurface copies the CPU changed since they last synced take the surfaces'
	// pages before the GPU reads them; the copies this buffer writes go back at its
	// completion.
	rgfxIOSurfaceSyncBeforeCommit(_encoder);
	_surfaceWrites = _encoder->takeSurfaceWrites();
	_compiles = _encoder->takeCompiles();
	// The cached surfaces it uses are named before its first encoder, each with the CPU's
	// generation of it as of this commit, so the host fills each one's device cache first where
	// the CPU wrote it since. The buffers of other queues it runs after are named at its post.
	_surfaceUses = rgfxIOSurfaceNameUses(_encoder, _surfaceWrites, &_surfaceRefills);
	// The surfaces it writes are named to the kext once it is posted, and retired at its
	// completion, which may come before the naming: its write-back then names them.
	RgfxRegion *writesRegion = rgfxIOSurfaceWritesRegion(_surfaceWrites);
	_surfaceWritesRegion = writesRegion;
	_writesInPlace = writesRegion != nullptr && rgfxIOSurfaceWritesInPlace(_surfaceWrites);
	// So do the copies of app memory it uses, which take the bytes the CPU wrote since.
	_shadowWrites = rgfxShadowsSyncIn(_encoder->takeShadowUses());
	// Its encoders' inline bytes reach the GPU's copy of their chunks before it runs, where the
	// chunks are Managed: named in its own stream (RgfxUploads.h).
	if (_uploads != nullptr) {
		const std::vector<RgfxUploadWritten> written = _uploads->tellWritten();
		_encoder->prependUploadsWritten(written.data(), written.size());
	}
	// With no handler to run and nothing to write back, its records run on the thread that takes
	// them off the ring, where nothing of the queue's waits on the completion queue: no handler
	// can be added after the commit, so the lists are final here.
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		_deliversWhereSeen = _completedHandlers.empty() && _scheduledHandlers.empty() &&
		                     (_surfaceWrites.empty() || rgfxIOSurfaceWritesInPlace(_surfaceWrites)) &&
		                     _shadowWrites.empty();
		// With no scheduled handler, its scheduling flips its status and lets its waiters go,
		// and runs nothing of the app's: it runs where it is seen too, whatever its completion
		// runs, so a buffer with only a completed handler pays the completion queue's wake once.
		_schedulesWhereSeen = _scheduledHandlers.empty();
		// On a quiet queue, one whose scheduling runs something of the app's asks the host to
		// raise its CB_SCHEDULED (RGFX_OP_SCHEDULED_WANTED).
		_wantsScheduled = !_scheduledHandlers.empty() || _scheduledWaiters.count != 0;
	}
	// Committed before the host can see it, so a completion never finds an older status.
	_status.store(MTLCommandBufferStatusCommitted);

	// With a reader, the RGFX_EVT_CB_COMPLETE for the buffer's seqno fires its handlers,
	// flips its status and wakes a waiter. It is expected under the ring's lock, before the
	// host can see the buffer, so the completion thread never takes the completion first.
	// The handler captures `self` strongly, so a committed buffer lives until its completion
	// lands (as Metal retains an in-flight command buffer); the reader removes the one-shot
	// handler when it fires. Without a reader the status stays Committed and the handlers
	// are held.
	//
	// What the host is done with goes back on the thread that takes a record off the ring:
	// the buffer is submitted (commitAndWaitUntilSubmitted returns), and at its completion its
	// message's block and its inline bytes' chunks go back and its times are known, whatever
	// handlers of the queue still run. What the app sees, its write-backs, its status, its
	// handlers, its queue's slot and its waiters, goes in ring order to its queue's completion queue
	// (rgfxDeliver:here:), where Metal runs its handlers. Where no thread drives the ring, the
	// thread that took it off runs that too.
	RgfxCommandQueue *queue = _queue;
	_reader = queue.replyReader;
	_closed.store(true, std::memory_order_release);
	_countedUnfinished.store(_reader != nullptr);
	if (_reader != nullptr)
		[queue rgfxCountUnfinished:1];
	if (_reader != nullptr) {
		// In flight from here to its completion: a destroy asked for from now waits for it
		// before what its object lay over goes back (RgfxRetireGate).
		if (RgfxSerializer *serializer = [self serializer])
			_flightSerial = serializer->commandBufferCommitted();
		_readerHold = [queue sharedReplyReader];
		_done = dispatch_group_create();
		dispatch_group_enter(_done);
		// In its queue's group, which finish waits on, until it has completed (`_left`).
		_queueCommitted = [queue rgfxCommittedGroup];
		dispatch_group_enter(_queueCommitted);
		_submitted = dispatch_group_create();
		dispatch_group_enter(_submitted);
		_scheduled = dispatch_group_create();
		dispatch_group_enter(_scheduled);
		// Every buffer of a queue that presents asks for its submission, so the host schedules
		// it at its take where it waits for nothing, as Metal schedules it at its commit (PRESENT
		// HOLD). One commitAndWaitUntilSubmitted commits may, at its post.
		_asksSubmitted = [queue rgfxPresents];
		// Before the ask for its submission, which the host answers at the doorbell only where
		// it is the stream's last op.
		if (_wantsScheduled && queue.quiet)
			_encoder->appendScheduledWanted();
	}
	// Posted once every buffer enqueued before it is: here, or by the commit that makes the
	// last of them ready. Either way its message goes on the ring before the commit returns,
	// unless a buffer before it is not yet committed.
	_readyToPost.store(true, std::memory_order_release);
	[queue rgfxPostReady];
	// One that waits for its submission returns after that (commitAndWaitUntilSubmitted).
	if (!_waitsSubmitted)
		[self rgfxNoteCommitReturns];
}

// The Shared heaps it names go to the GPU's memory, or are in it, while it runs, but where it may
// wait for the app: then they are in the pool while it runs (RgfxHeapHome.hpp). It may where any command
// buffer of the process is held (rgfxPost), itself among them: the host runs it after those of other
// queues before it that use a tracked resource it uses. It counts itself (`post`) before it looks, and a
// held one counts itself before it waits for such posts, so one of the two sees the other: this one
// settles, or the held one goes on its ring after it and names it. Entered in the heaps' order, so of
// two buffers that name the same two heaps neither holds the one the other waits for.
- (void)rgfxEnterHeapHomes:(RgfxHeapPost &)post
{
	std::vector<std::shared_ptr<RgfxHeapHome>> homes = _encoder->takeHeapHomes();
	if (__builtin_expect(homes.empty(), 1))
		return;
	std::sort(homes.begin(), homes.end(),
	          [](const auto &a, const auto &b) { return a->serial() < b->serial(); });
	post.begin();
	const bool mayWait = _reader == nullptr || !_reader->driven() ||
	                     gHeldBuffers.load(std::memory_order_seq_cst) != 0;
	if (mayWait)
		post.end();
	for (const std::shared_ptr<RgfxHeapHome> &home : homes) {
		if (home->enter(mayWait) != RgfxHeapHome::Place::settled)
			_heapHomes.push_back(home);
	}
}

- (void)rgfxLeaveHeapHomes
{
	for (const std::shared_ptr<RgfxHeapHome> &home : std::exchange(_heapHomes, {}))
		home->leave();
}

// Posts the committed buffer's message on its queue's submission ring, on the thread of the
// commit that made it the oldest ready buffer of the queue (rgfxPostReady).
- (void)rgfxPost
{
	[self rgfxNoteStage:kRgfxStageSubmitToKernel];
	RgfxCommandQueue *queue = _queue;
	// The device stopped (its queue's reader was stopped, RgfxReplyReader::stop): nothing goes on
	// the ring, which may be gone from the process with the context's window, and nothing of its
	// surfaces is named. It fails here, as a buffer behind a create the stopped device never took
	// fails, as a GPU recovery's victim.
	if (_reader != nullptr && _reader->stopped()) {
		_surfaceUses.clear();
		// The refills its uses asked are asked of no one: the surfaces' blocks may be gone too.
		_surfaceRefills.clear();
		CFTimeInterval unset = 0;
		_kernelEnd.compare_exchange_strong(unset, rgfxHostTime());
		static char stoppedSite;
		if (rgfxLogFirst(&stoppedSite))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: committed after the device stopped: it fails "
			            @"with MTLCommandBufferErrorInternal",
			            (unsigned long long)[self rgfxObjId]);
		[self rgfxFailUnposted:MTLCommandBufferErrorInternal];
		return;
	}
	// Whether the host may still be compiling a pipeline this buffer runs, or one before it on its
	// queue does.
	_compiles.erase(std::remove_if(_compiles.begin(), _compiles.end(),
	                               [](const RgfxPipelineCompiled &compiled) {
		                               return compiled != nullptr &&
		                                      compiled->load(std::memory_order_acquire);
	                               }),
	                _compiles.end());
	const bool compiling = !_compiles.empty() || [queue rgfxCompiling] != 0;
	if (!_compiles.empty()) {
		_compilesCounted.store(true, std::memory_order_release);
		[queue rgfxNoteCompiling];
	}
	// Its commitAndWaitUntilSubmitted returns as it goes on its ring, for what the call promises
	// is set there: the posts of the process's other queues name it, and the host commits them
	// after it (RgfxCommitOrder.hpp); its surfaces name it for the other processes, presents and
	// CPU locks; and a CPU write told of later waits for its take (RgfxOwedTakes.hpp). Else it
	// asks for its submission, and the call returns as the host takes it, or at its scheduling:
	// - where it waits for an event, or is behind one on its queue that does: Metal's call then
	//   returns at the signal (docs/graphics-kext/dgpu-oracle.md, Q7);
	// - where it uses an IOSurface behind a compile, which a Mac's create would have waited for:
	//   its process would hand the surface over, and what reads it next would wait on the GPU
	//   for the compile (design.md, "Submitted");
	// - where its queue is named by no other (RgfxCommitOrder::kSlots).
	if (_reader != nullptr) {
		const bool surfaces = !_surfaceUses.empty() || !_surfaceWrites.empty();
		const bool returns = _waitsSubmitted && [queue rgfxNamesCommitOrder] &&
		                     [queue rgfxHeldBuffers] == 0 && [self rgfxWaitsMet] &&
		                     !(surfaces && compiling);
		if (returns) {
			_take = dispatch_group_create();
			dispatch_group_enter(_take);
			_returnsAtPost.store(true);
		} else if (_waitsSubmitted) {
			_asksSubmitted = true;
		}
		if (_asksSubmitted)
			_encoder->appendSubmitted();
	}
	// Where the process names its buffers' order, the buffers of other queues it runs after, as
	// the surfaces' blocks name them now, as it goes on its ring: a Mac orders a buffer's
	// accesses at its submission, which waits for the buffers enqueued before it on its queue to
	// be committed (rgfxIOSurfaceNameOrder).
	// With them the latest upload into a texture that no call waited for, which every buffer
	// posted after it runs after (RgfxTextureUploads.hpp).
	std::vector<RgfxSurfaceOrderWait> order;
	RgfxSurfaceOrderWait upload = {};
	bool afterUpload = [queue rgfxNameUpload:&upload];
	_surfaceReads =
	    rgfxIOSurfaceNameOrder(_encoder, _surfaceWrites, _surfaceUses, queue.rgfxObjId,
	                           afterUpload || _isUpload ? &upload : nullptr, &order);
	_surfaceUses.clear();
	// The copies it writes, named among their writers once it is posted: its completion may
	// clear _surfaceWrites by then.
	std::vector<std::shared_ptr<void>> written = _surfaceWrites;
	std::vector<std::shared_ptr<void>> read = _surfaceReads;
	RgfxRegion *writesRegion = _surfaceWritesRegion;
	std::function<void(uint64_t)> expect;
	std::function<void()> whileWaiting;
#if defined(__arm64__)
	// The scheduled signals its queue's submission reaches now, before it goes on its ring and
	// before a wait of it on the same event is looked at.
	[self rgfxSetScheduledSignalsAtPost];
#endif
	if (_reader != nullptr) {
		RgfxCmdBuffer *strongSelf = self;
		RgfxReplyReader *reader = _reader;
		const bool asks = _asksSubmitted;
		const bool whereSeen = _deliversWhereSeen;
		const bool schedulesWhereSeen = _schedulesWhereSeen;
		expect = [reader, strongSelf, queue, asks, whereSeen, schedulesWhereSeen](uint64_t seqno) {
			if (asks) {
				reader->expectSubmitted(seqno, [strongSelf](const RgfxCbSubmitted &) {
					[strongSelf rgfxReachSubmitted];
				});
			}
			reader->expectScheduled(seqno, [strongSelf, queue, reader, schedulesWhereSeen](
			                                   const RgfxCbScheduled &m) {
				[strongSelf rgfxReachSubmitted];
				[strongSelf rgfxScheduledNamesAccesses];
				const uint64_t scheduledAt = m.header.seqno;
				[queue rgfxDeliver:^{
					@autoreleasepool {
						// On the queue's completion queue, ahead of its scheduled handlers.
						if (!schedulesWhereSeen)
							[strongSelf rgfxScheduledNamesWrites:scheduledAt];
						[strongSelf rgfxReachScheduled];
					}
				}
				              here:schedulesWhereSeen || !reader->driven()];
			});
			reader->expectCompletion(seqno, [strongSelf, queue, reader, whereSeen](const RgfxCbComplete &m) {
				RgfxCbComplete ended = m;
				if (strongSelf->_eventsAlone != 0 && m.status == RGFX_CB_OK) {
					ended.status = RGFX_CB_INTERNAL;
					ended.error_code = static_cast<uint32_t>(strongSelf->_eventsAlone);
					strongSelf->_eventsRan = true;
				}
				const RgfxCbComplete msg = ended;
				[strongSelf rgfxHostDone:&msg];
				[queue rgfxDeliver:^{
					@autoreleasepool {
						[strongSelf rgfxDeliverCompletion:&msg];
					}
				}
				              here:whereSeen || !reader->driven()];
			});
		};
		// While the ring is full: where no thread drives the ring, take the queue's
		// completions here, as the host may be waiting for room on the completion ring before
		// it takes more. A driving thread takes them whatever handlers run.
		if (!reader->driven())
			whileWaiting = [reader] { reader->pump(); };
	}

	// Held: it waits on an event not at its value as far as this process knows, or is posted
	// behind a held buffer of its queue. Metal submits such a buffer only once it is scheduled,
	// and orders no access of another queue or process after it, nor a CPU lock of a surface it
	// writes, until then (measured on the 5300M and the 630, macOS 26.7.1: another process's
	// blit of the surface, and its CPU lock, went on at once while the write waited on its
	// event); so its accesses are named at its CB_SCHEDULED, not here.
	const bool held = [queue rgfxHeldBuffers] > 0 || ![self rgfxWaitsMet];
	if (held) {
		[queue rgfxNoteHeld];
		// A buffer that found none held, and so may leave a heap in the GPU's memory, goes on its
		// ring first and is named below: the host then never runs it after this one. It waits for
		// nothing of the app's (RgfxHeapPost).
		while (gHeapPosts.load(std::memory_order_seq_cst) != 0)
			std::this_thread::sleep_for(std::chrono::microseconds(20));
	}

	// The buffers of the process's other queues put on their rings since this queue last named
	// them, which the host commits this one after, as Metal orders a tracked resource across
	// queues by commit (RgfxCommitOrder.hpp); read before this one goes on its ring.
	[queue rgfxPrependCommitOrder:_encoder];
	// The Shared heaps it names whose bytes nobody asked for go to the GPU's memory: decided once the
	// buffers it runs after are named, so a held one among them is known. Counted until it is on its
	// ring, or fails.
	RgfxHeapPost heapPost;
	[self rgfxEnterHeapHomes:heapPost];

	// Post the command buffer on the queue's submission ring, waiting for room; one too
	// large for the ring lies in the block of the queue's pool it went to, which the ring
	// names, held until it completes. Its size sizes the queue's next messages first.
	// The block is the buffer's before the host can see it: its completion may come before the
	// post returns.
	const uint64_t messageBytes = _encoder->messageSize();
	[queue rgfxNoteMessageBytes:messageBytes + _encoder->piecedBytes()];
	_encoder->takePieceBlocks(_pieceBlocks);
	const bool outOfLine = !_encoder->fitsRing();
	if (outOfLine)
		_bodyPool = [queue rgfxBodyPool];
	// The CPU's encodes into indirect command buffers go first, on the control ring, which the
	// host carries out before any later command buffer of the process: the buffer sees every
	// encode made before its commit, as on every Mac.
	// So do the destroys the kext refused before (RgfxSerializer::destroy), which free what their
	// objects lay over once posted, and the messages held to go together before them
	// (RgfxSerializer::postHeldCreates): the buffer may name an object one of them makes, which
	// the host has only where the kext took it, so a buffer behind a create it never took fails
	// here, unposted, as Metal's work fails at commit on a GPU that is gone.
	// Where the kext takes it (RgfxSerializer::publishVia), the held go in the call that publishes
	// the buffer, before it, as one call where two were made; a buffer behind a create the kext
	// never took is then taken off its ring unseen, and fails here as below (`via.refused`).
	// So do the writes into objects the kext did not take when they were made, a Managed
	// resource's range or region, a texture's didModifyData, an indirect command buffer's
	// records or slots, a visible function table's entries, a shared event's value
	// (RgfxSerializer::postWaitingWrites), posted after the encodes into indirect command buffers
	// and the waiting destroys, which may add to them: the buffer may read what they change, or
	// signal the event after the value, so it fails where one still waits, or was lost.
	bool heldPosted = true;
	bool writesPosted = true;
	RgfxPublishVia via;
	if (RgfxSerializer *serializer = [queue serializer]) {
		via.control = serializer->publishVia();
		via.queue = queue.rgfxObjId;
		if (via.control == nullptr) {
			heldPosted = serializer->postHeldCreates();
			const RgfxIcbFlush flush = serializer->flushIcbWrites();
			if (flush.messages != 0)
				rgfxNoteIcbFlush(flush);
			serializer->postWaitingDestroys();
			writesPosted = serializer->postWaitingWrites();
		}
	}
	// The surfaces it writes, all in place, go to the kext with its publish, where the kext makes
	// that (rgfxNameAccesses): one call where two were made. A copy's go in a call of their own
	// after its post, as the copy records the seed the kext's naming gave its surface. The naming
	// is under `_namedLock` as rgfxNameAccesses' is, so none reaches the kext after the retire of
	// a buffer that completes meanwhile (rgfxWriteBackAndRetire:).
	// One that signals an event names them before the host can see it: the event's value tells a
	// program that waits for it, or for a buffer that does, that the writes are done, and it may
	// lock the surface while this post has yet to go on. So the bundle publishes it itself, once
	// the kext has the held, which then fail it here, with nothing of it named: past its
	// beforePublish (`expectAt`), a post always goes on its ring.
	const bool namesFirst = _signalsEvent && !held && writesRegion != nullptr && expect != nullptr;
	if (namesFirst && via.control != nullptr) {
		via.control = nullptr;
		heldPosted = [queue serializer]->postHeldCreates();
	}
	std::vector<uint64_t> writeWords;
	std::unique_lock<std::mutex> naming(_namedLock, std::defer_lock);
	if (!held && via.control != nullptr && writesRegion != nullptr && _writesInPlace) {
		writeWords = rgfxIOSurfaceWriteWords(writesRegion, written);
		if (writeWords.size() <= 2 * kRgfxPublishWrites) {
			via.writes = writeWords.data();
			via.writeCount = static_cast<uint32_t>(writeWords.size() / 2);
			naming.lock();
		}
	}
	// The seqno the buffer's completion was expected at, forgotten where it never went.
	uint64_t expectedAt = 0;
	std::function<void(uint64_t)> expectAt = expect;
	if (expect && via.control != nullptr)
		expectAt = [&expect, &expectedAt](uint64_t seqno) {
			expectedAt = seqno;
			expect(seqno);
		};
	// Where its events alone go in its place, it writes no surface (`_surfaceWritesRegion`).
	if (namesFirst)
		expectAt = [&expect, self](uint64_t seqno) {
			expect(seqno);
			std::lock_guard<std::mutex> g(_namedLock);
			[self rgfxNameWrites:seqno];
		};
	bool posted = heldPosted && writesPosted &&
	              _encoder->finish(&_seqno, whileWaiting, expectAt, outOfLine ? &_body : nullptr,
	                               via.control != nullptr ? &via : nullptr);
	if (naming.owns_lock() && !via.named)
		naming.unlock();
	via.writeCount = 0;
	// A held message the kext refused: the buffer came off its ring, and its completion is expected
	// no more.
	const auto noteRefused = [&] {
		if (!via.refused)
			return;
		heldPosted = false;
		if (expectedAt != 0 && _reader != nullptr)
			_reader->forget(expectedAt);
		expectedAt = 0;
	};
	noteRefused();
	// Its uses went with it, or go nowhere, its events alone taking its place below: a refill they
	// asked is owed again, for the next buffer that uses the surface.
	if (!posted && !(_reader != nullptr && _reader->stopped()))
		rgfxIOSurfaceRefillsLost(_surfaceRefills);
	_surfaceRefills.clear();
	// No region block for its message, or behind an object or a write the kext never took: it
	// fails, and what waits for an event it was to signal, on this queue or another, would wait for
	// ever, its queue stopped behind it. So its waits and signals go in its place, which the ring
	// takes, as the host signals for a command buffer it cannot carry out: they are made in the
	// ring's order, and it fails at their completion. It names no surface then, and writes none
	// back. Behind what the kext refused they go with no held message, which would be refused too.
	if (!posted && !(_reader != nullptr && _reader->stopped()) && _encoder->leaveEvents()) {
		const bool noBlock = heldPosted && writesPosted;
		static char blockSite, untakenSite;
		if (rgfxLogFirst(noBlock ? &blockSite : &untakenSite))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: %@: its events alone are signalled, and it "
			            @"fails with MTLCommandBufferError%@",
			            (unsigned long long)[self rgfxObjId],
			            noBlock ? [NSString stringWithFormat:@"no region block for its %llu bytes",
			                                                 (unsigned long long)messageBytes]
			                    : @"an object made before it, or a write into one, never reached the "
			                      @"device",
			            noBlock ? @"OutOfMemory" : @"Internal");
		_surfaceWritesRegion = nullptr;
		writesRegion = nullptr;
		written.clear();
		read.clear();
		order.clear();
		// The orders it named went with its other ops: the queue's next buffer names them again.
		[queue rgfxCancelCommitOrder];
		afterUpload = false;
		if (noBlock) {
			_eventsAlone = MTLCommandBufferErrorOutOfMemory;
			posted = _encoder->finish(&_seqno, whileWaiting, expectAt, nullptr,
			                          via.control != nullptr ? &via : nullptr);
			noteRefused();
		}
		if (!posted && !(heldPosted && writesPosted)) {
			_eventsAlone = MTLCommandBufferErrorInternal;
			posted = _encoder->finish(&_seqno, whileWaiting, expectAt);
		}
	}
	// On its ring: the posts of other queues from here name it (RgfxCommitOrder::posted).
	if (posted) {
		[queue rgfxNotePosted:_seqno];
		if (afterUpload)
			[queue rgfxNamedUpload:upload.seqno];
		_onRing.store(true, std::memory_order_release);
		// The buffers posted after it on its queue run after it, with the bytes it named.
		if (_eventsAlone == 0) {
			for (const auto &changes : _namedChanges)
				changes.first->posted(changes.second, queue.rgfxObjId);
		}
	} else {
		[queue rgfxCancelCommitOrder];
	}
	heapPost.end();
	if (posted) {
		{
			if (!naming.owns_lock())
				naming.lock();
			// Where its write-back came first, it named the writes (rgfxWriteBackAndRetire:).
			if (!_namedGone) {
				if (via.named)
					_writesNamed.store(true, std::memory_order_release);
				_namedWrites = std::move(written);
				_namedReads = std::move(read);
				_namedOrder = std::move(order);
				_namedRegion = writesRegion;
			}
			naming.unlock();
		}
		if (!held)
			[self rgfxNameAccesses];
		else if ((_surfaceSlots.fetch_or(kRgfxSlotsHeld, std::memory_order_acq_rel) &
		          kRgfxSlotsScheduled) != 0)
			[self rgfxNameAccesses];
	} else if (held) {
		[queue rgfxNoteHeldGone];
	}
	if (!posted)
		_surfaceWritesRegion = nullptr;
	// The CPU's part ends here, posted or not; the completion may already have come.
	CFTimeInterval unset = 0;
	_kernelEnd.compare_exchange_strong(unset, rgfxHostTime());
	// A host that answers the buffer on its doorbell's thread posted its CB_SUBMITTED before
	// the doorbell write in the post returned. Where that record is on the ring, the buffer is
	// submitted from here, after everything above that a submitted buffer is held to, so
	// commitAndWaitUntilSubmitted returns with no wake of the completion thread, whose take of
	// the record then finds the buffer submitted already.
	if (posted && _asksSubmitted && _reader != nullptr && _reader->holdsSubmitted(_seqno))
		[self rgfxReachSubmitted];
	if (posted && _returnsAtPost.load()) {
		if (RgfxSerializer *serializer = [self serializer]) {
			RgfxCmdBuffer *strongSelf = self;
			serializer->owedTakes().add([self rgfxObjId], [strongSelf] { [strongSelf rgfxWaitTaken]; },
			                            [strongSelf] { return strongSelf->_taken.load(); });
		}
		[self rgfxLetSubmittedGo];
	}
	// On its ring, and held by nothing as far as this process knows: a thread that waits for it
	// to be scheduled may ask for its record now, and one that already waits is asked for here
	// (rgfxAskScheduled). A held buffer is scheduled past its waits, so no ask is posted for it.
	if (posted && !held && _reader != nullptr &&
	    (_scheduledAsk.fetch_or(kRgfxAskPosted, std::memory_order_acq_rel) & kRgfxAskWanted) != 0)
		[self rgfxPostScheduledAsk];
	// The device stopped as it went on its ring: where its completion was expected after the
	// stop failed what the reader awaited, it fails now, off the committing thread, as nothing
	// else would take it (RgfxReplyReader::stop).
	if (posted && _reader != nullptr && _reader->stopped()) {
		RgfxCmdBuffer *strongSelf = self;
		[queue rgfxDeliver:^{
			[strongSelf rgfxTakeStopped];
		}
		              here:NO];
	}
	if (!posted) {
		// The host may not have read its pieces yet: their blocks wait for a later buffer.
		_encoder->leavePieceBlocks(_pieceBlocks);
		// No block for it: the buffer fails as Metal's does when memory runs out. Behind a
		// create or a write into an object the kext never took (its control ring stayed full, or
		// the device stopped), or where the device stopped as it waited for room on its ring
		// (RgfxRingWriter::post): it fails as a GPU recovery's victim does. Either way its
		// handlers run off the committing thread.
		static char site, heldSite, writeSite, stoppedSite;
		const bool stopped = _reader != nullptr && _reader->stopped();
		if (stopped && rgfxLogFirst(&stoppedSite))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: the device stopped as it waited for room on "
			            @"its queue's ring: it fails with MTLCommandBufferErrorInternal",
			            (unsigned long long)[self rgfxObjId]);
		else if (!stopped && !heldPosted && rgfxLogFirst(&heldSite))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: an object made before it never reached the "
			            @"device: it fails with MTLCommandBufferErrorInternal",
			            (unsigned long long)[self rgfxObjId]);
		else if (!stopped && heldPosted && !writesPosted && rgfxLogFirst(&writeSite))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: a write into an object made before it never "
			            @"reached the device: it fails with MTLCommandBufferErrorInternal",
			            (unsigned long long)[self rgfxObjId]);
		else if (!stopped && heldPosted && writesPosted && rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: command buffer 0x%llx: no region block for its %llu bytes: it fails "
			            @"with MTLCommandBufferErrorOutOfMemory",
			            (unsigned long long)[self rgfxObjId], (unsigned long long)messageBytes);
		[self rgfxFailUnposted:heldPosted && writesPosted && !stopped
		                           ? MTLCommandBufferErrorOutOfMemory
		                           : MTLCommandBufferErrorInternal];
	}
}

// Fails the buffer, which is on no ring, with the MTLCommandBufferError `code`: what the host
// would be done with goes back here, and its handlers run off the committing thread.
- (void)rgfxFailUnposted:(NSInteger)code
{
	RgfxCbComplete failed = {};
	failed.header.type = RGFX_EVT_CB_COMPLETE;
	failed.cb_obj_id = [self rgfxObjId];
	failed.status = RGFX_CB_INTERNAL;
	failed.error_code = static_cast<uint32_t>(code);
	RgfxCmdBuffer *strongSelf = self;
	_failedUnposted = true;
	[self rgfxHostDone:&failed];
	[_queue rgfxDeliver:^{
		@autoreleasepool {
			[strongSelf rgfxDeliverCompletion:&failed];
		}
	}
	               here:NO];
}

// Its reader is stopped: takes what it still awaits, this buffer's completion among it, each
// failing (RgfxReplyReader::stop).
- (void)rgfxTakeStopped
{
	_reader->pump();
}

// The device stopped: the region may be gone from the process, as the kext takes the context's
// window away at its release, so nothing of the buffer's surfaces or copies is touched from here.
// Its writes are not copied back, and its surfaces' slots and the kext are told nothing more of
// it: what it wrote is left as it was, as a failed buffer's results are undefined.
- (void)rgfxLetRegionWorkGo
{
	{
		std::lock_guard<std::mutex> g(_namedLock);
		_namedWrites.clear();
		_namedReads.clear();
		_namedOrder.clear();
		_namedRegion = nullptr;
		_namedGone = true;
	}
	_surfaceWrites.clear();
	_surfaceReads.clear();
	rgfxShadowsLetGo(_shadowWrites);
	_surfaceWritesRegion = nullptr;
}

// The NSError Metal gives a command buffer that failed with `code`, an `MTLCommandBufferError`.
// Each description is the one Metal gave on the M3 Max (macOS 27.0.1), naming the IOGPU error
// behind the code: Apple's x86-64 guest stack gives the same for a hang and for revoked access.
// InvalidResource's on an x86-64 guest is the AMD 5300M's, which names IOAccelerator's error
// (docs/graphics-kext/dgpu-oracle.md, an encoder made with another open).
// Metal puts that IOGPU error under it (`NSUnderlyingError`, `IOGPUCommandQueueErrorDomain`,
// its own description none): measured for InvalidResource, whose IOGPU code is 9 as its own
// is, so only it carries one. Internal's is a recovery's victim, the one failure Metal was seen
// to give that code for. A code with none measured has no description.
static_assert(RgfxReplyReader::kStoppedError == MTLCommandBufferErrorInternal,
              "a buffer the device's stop fails carries Internal, as a recovery's victim");
static NSError *rgfxCommandBufferError(NSInteger code)
{
	struct Known {
		NSInteger code;
		const char *description;
		bool underlying;
	};
	static const Known known[] = {
	    {MTLCommandBufferErrorInternal,
	     "Discarded (victim of GPU error/recovery) "
	     "(00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)",
	     false},
	    {MTLCommandBufferErrorTimeout,
	     "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)", false},
	    {MTLCommandBufferErrorPageFault,
	     "Caused GPU Address Fault Error (0000000b:kIOGPUCommandBufferCallbackErrorPageFault)",
	     false},
	    {MTLCommandBufferErrorAccessRevoked,
	     "Ignored (for causing prior/excessive GPU errors) "
	     "(00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)",
	     false},
	    {MTLCommandBufferErrorOutOfMemory,
	     "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", false},
	    {MTLCommandBufferErrorInvalidResource,
#if defined(__x86_64__)
	     "Invalid Resource (00000009:kIOAccelCommandBufferCallbackErrorInvalidResource)",
#else
	     "Invalid Resource (00000009:kIOGPUCommandBufferCallbackErrorInvalidResource)",
#endif
	     true},
	};
	for (const Known &k : known) {
		if (k.code != code)
			continue;
		NSMutableDictionary *info = [NSMutableDictionary
		    dictionaryWithObject:@(k.description)
		                  forKey:NSLocalizedDescriptionKey];
		if (k.underlying)
			info[NSUnderlyingErrorKey] = [NSError errorWithDomain:@"IOGPUCommandQueueErrorDomain"
			                                                 code:code
			                                             userInfo:nil];
		return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:info];
	}
	return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:nil];
}

#if defined(__arm64__)
// The NSError Metal gives a command buffer that retains no references, one of whose scheduled
// signals names no event: its description, under the code it carries (measured on the M3 Max,
// macOS 27.0.1, oracle_cmdbuf schedsig_nil_unretained; an underlying error is not measured).
static NSError *rgfxInvalidInputError()
{
	return [NSError
	    errorWithDomain:MTLCommandBufferErrorDomain
	               code:MTLCommandBufferErrorInternal
	           userInfo:@{
		           NSLocalizedDescriptionKey :
		               @"Invalid Input (0000000a:kIOGPUCommandBufferCallbackErrorInvalidInput)"
	           }];
}
#endif

// Whether every event it waits on is at its value as this process knows it: a shared event's
// value as the host posted it and the CPU set it, a plain event's as the host finished the
// buffers that signalled it (RgfxEvent's rgfxSignalledValue). A wait it cannot read is not met.
RGFX_ANSWERS(BOOL, rgfxWaitsMet, [self rgfxWaitsMetBefore:_eventWaits.size()])

// Whether the first `count` events it waits on are at their values, as rgfxWaitsMet reads them.
- (BOOL)rgfxWaitsMetBefore:(size_t)count
{
	for (size_t i = 0; i < count && i < _eventWaits.size(); i++) {
		const auto &wait = _eventWaits[i];
		uint64_t now = 0;
		if ([wait.first isKindOfClass:[RgfxSharedEvent class]])
			now = [(RgfxSharedEvent *)wait.first signaledValue];
		else if ([wait.first isKindOfClass:[RgfxEvent class]])
			now = [(RgfxEvent *)wait.first rgfxSignalledValue];
		if (now < wait.second)
			return NO;
	}
	return YES;
}

#if defined(__arm64__)
// At its post, the scheduled signals its queue's submission reaches there, in the order
// encoded: where no buffer posted before it on its queue is held, each whose waits encoded before
// it are met as this process knows them (rgfxWaitsMetBefore:). The rest are set at its
// scheduling, which then runs on its queue's completion queue, as a scheduled handler's does.
// Metal's queue submits a buffer's stream in order: a scheduled signal takes its value as the
// submission reaches it, behind every wait before it on the queue, its buffer's own and an
// earlier buffer's, and ahead of the buffer's GPU work and of a wait encoded after it (measured
// on the M3 Max, macOS 27.0.1, oracle_cmdbuf schedsig: 0.04 to 0.1 ms after the commit, before
// GPUStartTime and the scheduled handler, behind a 190 ms buffer of its queue too; behind a wait,
// 0.04 to 0.15 ms after the CPU set its event; with a wait on its own event after it, the
// buffer runs). One held at its post is set later than Metal's, at its buffer's scheduling,
// where a wait after it on the buffer is not yet met.
- (void)rgfxSetScheduledSignalsAtPost
{
	if (_scheduledSignals.empty())
		return;
	if ([_queue rgfxHeldBuffers] == 0) {
		while (_scheduledSignalsSet < _scheduledSignals.size() &&
		       [self rgfxWaitsMetBefore:_scheduledSignals[_scheduledSignalsSet].waitsBefore])
			[self rgfxSetScheduledSignal:_scheduledSignals[_scheduledSignalsSet++]];
	}
	if (_scheduledSignalsSet < _scheduledSignals.size()) {
		_schedulesWhereSeen = false;
		_deliversWhereSeen = false;
	}
}

// Sets a scheduled signal's event to its value, as the CPU's set does: the host first, then
// this process's listeners and waits; a lower value leaves the event, as Metal's does.
- (void)rgfxSetScheduledSignal:(const RgfxScheduledSignal &)signal
{
	[signal.event setSignaledValue:signal.value];
}
#endif

// Names its surface accesses, once: its queue among the writers of each view it writes and the
// readers of each it only reads, so a present of the surface waits for it and a buffer of
// another queue posted after it that uses the surface runs after it where one of the two writes
// it (rgfxIOSurfaceNameOrder); and its writes to the kext, so a CPU lock of a surface it writes
// waits for it, as Metal's does once the buffer is submitted. At its post, before the commit
// returns, or, held, once it is posted and scheduled. The kext may have its writes already, from
// the call that published it.
- (void)rgfxNameAccesses
{
	RgfxCommandQueue *queue = _queue;
	const uint64_t queueId = queue.rgfxObjId;
	std::lock_guard<std::mutex> g(_namedLock);
	if (!_namedWrites.empty())
		rgfxIOSurfaceNoteCommitted(_namedWrites, queue, queueId, _seqno, _namedOrder);
	if (!_namedReads.empty())
		rgfxIOSurfaceNoteRead(_namedReads, queue, queueId, _seqno, _namedOrder);
	if (_namedRegion != nullptr) {
		// Named already where the kext published the buffer with them (rgfxPost).
		if (!_writesNamed.load(std::memory_order_acquire)) {
			rgfxIOSurfaceWritesPosted(_namedRegion, _namedWrites, queueId, _seqno);
			_writesNamed.store(true, std::memory_order_release);
		}
	}
	const uint32_t was = _surfaceSlots.fetch_or(kRgfxSlotsNamed, std::memory_order_acq_rel);
	if ((was & kRgfxSlotsHeld) != 0)
		[queue rgfxNoteHeldGone];
	// Where the host has finished it already, the slots just named go now.
	if ((was & kRgfxSlotsFinished) != 0)
		rgfxIOSurfaceNoteFinished(_namedWrites, _namedReads, queueId, _seqno);
}

// It is scheduled (its CB_SCHEDULED taken, or its scheduling reached): a buffer posted held has
// its accesses named now, where its post is done.
- (void)rgfxScheduledNamesAccesses
{
	const uint32_t was = _surfaceSlots.fetch_or(kRgfxSlotsScheduled, std::memory_order_acq_rel);
	if ((was & kRgfxSlotsScheduled) == 0 && (was & kRgfxSlotsHeld) != 0)
		[self rgfxNameAccesses];
}

// Whether the host ran the buffer whose completion is `msg`, and so its signals of plain events:
// completed, or failed only to tell the app of an object whose create the host refused, with
// InvalidResource, or with OutOfMemory's code under Internal (the host's `cb_status`).
static bool rgfxHostRanSignals(const RgfxCbComplete *msg)
{
	return msg->status == RGFX_CB_OK || msg->status == RGFX_CB_INVALID_RESOURCE ||
	       (msg->status == RGFX_CB_INTERNAL &&
	        msg->error_code == static_cast<uint32_t>(MTLCommandBufferErrorOutOfMemory));
}

// What the host is done with at the buffer's completion, on the thread that took it off the
// ring, before its record goes to the queue's completion queue: it is submitted where it was
// not yet (its CB_COMPLETE stands for both); its writes of surfaces all in place retire; its
// message's block and its inline bytes' chunks go back, whether some found none noted for its
// status; and its times are taken. Its queue's slot waits for its handlers
// (rgfxDeliverCompletion:).
- (void)rgfxHostDone:(const RgfxCbComplete *)msg
{
	// Failed at the device's stop (RgfxReplyReader::stop), or taken as it stopped.
	if (_reader != nullptr && _reader->stopped())
		[self rgfxLetRegionWorkGo];
	if (!_isCpuRead)
		[_queue rgfxNoteDone];
	[self rgfxNoteStage:kRgfxStageCompletionInterrupt];
	[self rgfxNoteStage:kRgfxStageKernelComplete];
	[self rgfxReachSubmitted];
	// It ran to its end, so every pipeline it names is compiled.
	if (msg->status == RGFX_CB_OK) {
		for (const RgfxPipelineCompiled &compiled : _compiles) {
			if (compiled != nullptr)
				compiled->store(true, std::memory_order_release);
		}
	}
	if (_compilesCounted.exchange(false, std::memory_order_acq_rel))
		[_queue rgfxNoteCompiled];
	// The GPU's copies have the bytes it named, for the buffers of every queue.
	for (const auto &changes : _namedChanges) {
		if (msg->status == RGFX_CB_OK)
			changes.first->ran(changes.second);
		else
			changes.first->failed(changes.second);
	}
	// The slots of its surfaces that still name it are free: a buffer that named it would wait
	// for nothing. Where its accesses are yet to be named, they are emptied once they are.
	if ((_surfaceSlots.fetch_or(kRgfxSlotsFinished, std::memory_order_acq_rel) &
	     kRgfxSlotsNamed) != 0) {
		std::lock_guard<std::mutex> g(_namedLock);
		rgfxIOSurfaceNoteFinished(_namedWrites, _namedReads, [_queue rgfxObjId], _seqno);
	}
	// The plain events it signalled are at their values, where the host ran it: completed, or
	// failed only to tell the app it named an object whose create the host refused, the rest of
	// its work and its signals carried out (docs/graphics-kext/design.md, "Guest input the host
	// refuses"), with InvalidResource, or OutOfMemory's code under Internal; or where the buffer's
	// events alone went to it and it ran them. Not one failed here, unposted, nor one its reader's
	// stop failed with Internal's code.
	if (!_failedUnposted && (_eventsRan || rgfxHostRanSignals(msg))) {
		for (const auto &signal : _plainSignals)
			[signal.first rgfxNoteSignalled:signal.second];
	}
	// So are the events it waited for, whoever signalled them. The host posts a signal of another
	// queue's buffer with that buffer's records, which may come after this one's; on Metal the
	// value is there once a buffer that waited for it has completed. That record then finds the
	// value reached and its listeners told.
	if (msg->status == RGFX_CB_OK) {
		for (const auto &wait : _eventWaits) {
			if ([wait.first isKindOfClass:[RgfxSharedEvent class]])
				[(RgfxSharedEvent *)wait.first rgfxRaiseTo:wait.second];
			else if ([wait.first isKindOfClass:[RgfxEvent class]])
				[(RgfxEvent *)wait.first rgfxNoteSignalled:wait.second];
		}
	}
	_writesBackInFlight = msg->status == RGFX_CB_OK && !_eventWaits.empty() &&
	                      RgfxShadowsInFlight::all().any.load(std::memory_order_acquire);
	_uploadsFailed = _uploads != nullptr && _uploads->failed();
	// A part's are its whole's too.
	if (_whole != nil)
		_uploads = nullptr;
	else if (_uploads != nullptr)
		_uploads->giveBack();
	_partUploads.clear();
	// The host read the message and the pieces out of their blocks before it ran the buffer.
	[self rgfxGiveMessageBack];
	// A buffer that writes only surfaces in place has its results in their pages now that the
	// device has completed it: its writes retire here, so a CPU lock waiting for them goes on
	// at once, not behind the queue's earlier handlers. The retire is also that lock's wake: the
	// host raises no vector for a completion that comes while this thread still takes earlier
	// records, and without the retire the lock would wait for the kext's 20 ms backstop
	// (RgfxAcceleratorLocks.cpp, kBackstopMs). One with a copy to write back, behind
	// one, or not yet named (its post's naming still to come) writes its copies back and retires
	// on the queue's write-back queue, in the ring's order, and its delivery waits for that: not
	// behind the queue's earlier handlers either, so a handler that locks a surface a later
	// buffer of its queue writes waits for that buffer's write-back alone, as Metal's lock waits
	// for the GPU alone. The record's seqno is the buffer's: _seqno is written after the post,
	// which the host may complete first.
	if (_surfaceWritesRegion != nullptr) {
		const uint64_t seqno = msg->header.seqno;
		if ([_queue rgfxRetiresAtTake:_writesInPlace &&
		                              _writesNamed.load(std::memory_order_acquire)]) {
			rgfxIOSurfaceRetire(_surfaceWritesRegion, [_queue rgfxObjId], seqno);
			_surfaceWritesRegion = nullptr;
		} else {
			_writtenBack = dispatch_semaphore_create(0);
			RgfxCmdBuffer *strongSelf = self;
			dispatch_async([_queue rgfxWriteBackQueue], ^{
				[strongSelf rgfxWriteBackAndRetire:seqno];
			});
		}
	}
	// The copies it wrote that no retire waits for, of surfaces (no write named to the kext) and
	// of app memory under no-copy buffers, go back on the write-back queue too, in the ring's
	// order, as the completion is taken: not behind the queue's earlier handlers, so the CPU sees
	// the GPU's writes as the buffer is done, as on Metal's shared memory. Its delivery waits for
	// them.
	if (_writtenBack == nil &&
	    (!_shadowWrites.empty() || _writesBackInFlight ||
	     (!_surfaceWrites.empty() && !rgfxIOSurfaceWritesInPlace(_surfaceWrites)))) {
		dispatch_semaphore_t writtenBack = dispatch_semaphore_create(0);
		_writtenBack = writtenBack;
		RgfxCmdBuffer *strongSelf = self;
		dispatch_async([_queue rgfxWriteBackQueue], ^{
			[strongSelf rgfxWriteBackCopies];
			dispatch_semaphore_signal(writtenBack);
		});
	}
	// With no copy to write back, its results are where the CPU sees them: the resources it
	// kept are out of flight here, as Metal's are once the GPU is done, not behind the queue's
	// earlier handlers; else once the copies are written back (rgfxWriteBackCopies).
	if (_writtenBack == nil)
		_kept.land();
	[self rgfxLeaveHeapHomes];
	[self rgfxNoteGPUTimes:msg];
	if (_whole != nil) {
		// Told as its record is taken, before the whole's own.
		const NSInteger code = msg->error_code != 0 ? static_cast<NSInteger>(msg->error_code)
		                                            : MTLCommandBufferErrorInternal;
		[_whole rgfxPartDoneFrom:_gpuStart.load()
		                   error:msg->status != RGFX_CB_OK ? code
		                         : _uploadsFailed          ? MTLCommandBufferErrorOutOfMemory
		                                                   : 0];
	}
	if (_countedUnfinished.exchange(false))
		[_queue rgfxCountUnfinished:-1];
	if (RgfxQueueWaits *waits = [_queue rgfxWaits])
		waits->completes(RgfxQueueWaits::wall());
	// The host is done with it, a failure included: what destroys asked for while it was in
	// flight lay over may go to new objects.
	[self rgfxLeaveFlight];
}

// Names its writes to the kext, where neither its post nor its scheduling has. Under `_namedLock`.
- (void)rgfxNameWrites:(uint64_t)seqno
{
	if (_surfaceWritesRegion != nullptr && !_writesNamed.exchange(true, std::memory_order_acq_rel))
		rgfxIOSurfaceWritesPosted(_surfaceWritesRegion, _surfaceWrites, [_queue rgfxObjId], seqno);
}

// Its scheduled handlers are next to run, and may run before its post has gone on to name its
// accesses: its writes are named to the kext here then, so a CPU lock such a handler takes, or
// tells another thread to take, waits for them, as Metal's does once the buffer is submitted.
- (void)rgfxScheduledNamesWrites:(uint64_t)seqno
{
	if (_writesNamed.load(std::memory_order_acquire))
		return;
	std::lock_guard<std::mutex> g(_namedLock);
	// Once its completion was taken, or the device stopped, its writes are not this thread's.
	if (!_namedGone)
		[self rgfxNameWrites:seqno];
}

// On the queue's write-back queue, behind the buffers taken before it there: writes back the
// copies this buffer wrote, then retires the queue's writes up to its `seqno`, so the CPU locks
// waiting for them go on, and lets its delivery go on. Its writes not yet named by then (a held
// buffer whose CB_SCHEDULED did not come; one the host finished before its post named them) are
// named to the kext here, before the retire: a surface in place may have its pixels in the
// host's device cache alone, and the kext's count of the writes named is what tells a CPU lock to
// ask for them (rgfxCacheNoteWrite), so a write named to no one would leave the lock the pages as
// they were before it. A naming already under way holds `_namedLock`, which this waits for. Its
// slots in the surfaces' blocks stay unnamed: a buffer that named it would wait for nothing.
- (void)rgfxWriteBackAndRetire:(uint64_t)seqno
{
	{
		std::lock_guard<std::mutex> g(_namedLock);
		[self rgfxNameWrites:seqno];
		// Its accesses named from here would reach the kext after its retire: none are.
		_namedWrites.clear();
		_namedReads.clear();
		_namedOrder.clear();
		_namedRegion = nullptr;
		_namedGone = true;
	}
	[self rgfxWriteBackCopies];
	rgfxIOSurfaceRetire(_surfaceWritesRegion, [_queue rgfxObjId], seqno);
	_surfaceWritesRegion = nullptr;
	[_queue rgfxRetiredLate];
	dispatch_semaphore_signal(_writtenBack);
}

// Writes back what this buffer wrote of its copies, on its queue's write-back queue: its
// surfaces' copies, then the app memory under its no-copy buffers, and under those of the buffers
// in flight where it waited for an event; the resources it kept are then out of flight.
- (void)rgfxWriteBackCopies
{
	rgfxIOSurfaceWriteBack(_surfaceWrites);
	_surfaceWrites.clear();
	if (_writesBackInFlight)
		rgfxShadowsWriteBackInFlight();
	rgfxShadowsWriteBack(_shadowWrites);
	_kept.land();
}

// Delivers the host's completion for this command buffer, on its queue's completion queue (or on
// the thread that took it off the ring, where no thread drives it), after rgfxHostDone: and
// behind the queue's earlier records: writes back what it wrote, flips the status (recording any
// error), fires the completed handlers in the order added with this buffer, and lets the waiters
// go. Its scheduled handlers run first where its CB_SCHEDULED did not come.
- (void)rgfxDeliverCompletion:(const RgfxCbComplete *)msg
{
	// A completed buffer was scheduled: where its CB_SCHEDULED did not come first (the host
	// could not carry it out), it is scheduled here, its scheduled handlers run before anything
	// of its completion.
	[self rgfxReachScheduled];
	// The surfaces and the app memory this buffer wrote hold its results before anyone sees it
	// complete: written back on the queue's write-back queue as its completion was taken, or
	// here where no take did.
	if (_writtenBack != nil)
		dispatch_semaphore_wait(_writtenBack, DISPATCH_TIME_FOREVER);
	rgfxIOSurfaceWriteBack(_surfaceWrites);
	_surfaceWrites.clear();
	_surfaceReads.clear();
	{
		std::lock_guard<std::mutex> g(_namedLock);
		_namedWrites.clear();
		_namedReads.clear();
		_namedOrder.clear();
		_namedRegion = nullptr;
		_namedGone = true;
	}
	// So does the app memory it may have written under no-copy buffers.
	rgfxShadowsWriteBack(_shadowWrites);
	// The resources it kept are out of flight before it is seen complete, where its take did
	// not do it.
	_kept.land();
	// One with a part that failed fails as the part did, whatever became of the rest.
	const NSInteger partError = _partError.load();
	if (partError != 0) {
		_cbError = [self rgfxNamingEncoders:rgfxCommandBufferError(partError)];
		_status.store(MTLCommandBufferStatusError);
	} else
	// A buffer some of whose inline bytes found no chunk ran without those bindings, so it fails;
	// so does one with a scheduled signal of a nil event, as Metal's does.
#if defined(__arm64__)
	if (msg->status == RGFX_CB_OK && _invalidInput) {
		_cbError = [self rgfxNamingEncoders:rgfxInvalidInputError()];
		_status.store(MTLCommandBufferStatusError);
	} else
#endif
	if (msg->status == RGFX_CB_OK && _uploadsFailed) {
		// It ran without some of its bindings, so it fails as Metal's does when memory runs out.
		static char site;
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: a command buffer's inline bytes (set*Bytes:) found no room in the "
			            @"device's memory; it fails as out of memory");
		_cbError = [self rgfxNamingEncoders:rgfxCommandBufferError(MTLCommandBufferErrorOutOfMemory)];
		_status.store(MTLCommandBufferStatusError);
	} else if (msg->status == RGFX_CB_OK) {
		_status.store(MTLCommandBufferStatusCompleted);
	} else {
		// The host preserved the raw MTLCommandBufferError code behind the status; it
		// travels back as the error Metal gives for it.
		_cbError = [self rgfxNamingEncoders:rgfxCommandBufferError(static_cast<NSInteger>(msg->error_code))];
		_status.store(MTLCommandBufferStatusError);
	}
	[self rgfxNoteStage:kRgfxStageCompletionHandlerEnqueue];
	[self rgfxNoteStage:kRgfxStageCompletionHandlerExecution];
	_completedHandlers.run(self);
	// Its handlers have run: its queue's slot goes back, so the buffers whose handlers are still to
	// run, and what they keep, are never more than maxCommandBufferCount (rgfxTakeSlot). Then the
	// blocks __waitUntilCompletedAsync: was given run, then its waits return, whose threads may
	// make the next buffer.
	[self rgfxGiveSlotBack];
	[self rgfxRunWaiters:&_completedWaiters done:&_completedWaitersDone];
	if (_done != nil && !_left.exchange(true)) {
		dispatch_group_leave(_done);
		dispatch_group_leave(_queueCommitted);
	}
	// What it kept goes last, as its handlers may still name it and a wait does not stand for the
	// releases, as Metal's does not (measured on the M3 Max, oracle_released: a buffer of 2000
	// resources lets the last go about 1 ms after the wait returned). It goes here, before the
	// queue's next record runs, so an app that waits for each buffer has no more than one buffer's
	// objects still to go.
	_kept.clear();
	[self rgfxLetResidencySetsGo];
}

// The buffer is scheduled (its CB_SCHEDULED, or its completion where none came first), once:
// on its queue's completion queue, behind the queue's earlier records, it is submitted where it
// was not yet, becomes Scheduled where it was Committed, runs its scheduled handlers in the order
// added, then lets waitUntilScheduled return. The thread that took the record off the ring made
// it submitted already (commitAndWaitUntilSubmitted returns whatever handlers run). Metal's commitAndWaitUntilSubmitted returns before
// the scheduled handlers run, and Metal makes the buffer Scheduled only once every wait of it is
// satisfied, which the host's platform does too before it posts CB_SCHEDULED (measured on the
// M3 Max, macOS 27: on an idle queue the call returns with the buffer Committed and its
// scheduled handler about 10 us from running; one behind a long buffer returns in 0.1 ms,
// Scheduled; waitUntilScheduled behind a long buffer returns in 0.1 ms; a buffer that waits for
// an event nothing signals is neither submitted nor scheduled until the event is signalled).
- (void)rgfxReachScheduled
{
	if (_scheduledReached.exchange(true))
		return;
	[self rgfxReachSubmitted];
	[self rgfxScheduledNamesAccesses];
#if defined(__arm64__)
	// Its scheduled signals its post did not set, before its scheduled handlers run.
	while (_scheduledSignalsSet < _scheduledSignals.size())
		[self rgfxSetScheduledSignal:_scheduledSignals[_scheduledSignalsSet++]];
#endif
	MTLCommandBufferStatus committed = MTLCommandBufferStatusCommitted;
	_status.compare_exchange_strong(committed, MTLCommandBufferStatusScheduled);
	[self rgfxNoteStage:kRgfxStageSubmitToHW];
	_scheduledHandlers.run(self);
	[self rgfxRunWaiters:&_scheduledWaiters done:&_scheduledWaitersDone];
	_scheduledRan.store(true);
	if (_scheduled != nil && !_scheduledLeft.exchange(true))
		dispatch_group_leave(_scheduled);
}

// The buffer is submitted (its CB_SUBMITTED, or its scheduling where none came first), once:
// commitAndWaitUntilSubmitted returns, where it did not at the post (_returnsAtPost). Its status
// stays Committed until it is scheduled, as Metal's may at that return (measured on the M3 Max, an
// AMD 5300M and an Intel 630, docs/graphics-kext/dgpu-oracle.md, Q7). The resources it keeps are in flight from here
// (RgfxKept::begin), counted before anyone sees it submitted: a caller that finds it not yet
// submitted waits, in begin, for one counting them.
- (void)rgfxReachSubmitted
{
	[self rgfxLetSubmittedGo];
	if (!_returnsAtPost.load() || _taken.exchange(true))
		return;
	if (RgfxSerializer *serializer = [self serializer])
		serializer->owedTakes().taken([self rgfxObjId]);
	dispatch_group_leave(_take);
}

- (void)rgfxLetSubmittedGo
{
	if (!_submittedReached.load(std::memory_order_acquire)) {
		_kept.begin();
		_submittedReached.store(true, std::memory_order_release);
	}
	if (_submitted != nil && !_submittedLeft.exchange(true))
		dispatch_group_leave(_submitted);
}

// The GPU's times, in the guest's host time. The device's clock is the host's, not the
// guest's, so the guest's own time anchors them: the run ends when the completion is
// delivered (later than the GPU finished by the delivery's latency), and starts the run's
// length as the device measured it (gpu_end_ns - gpu_start_ns) before that, never before the
// CPU posted the buffer. With no length known (a failed buffer), the run starts as it ends.
- (void)rgfxNoteGPUTimes:(const RgfxCbComplete *)msg
{
	CFTimeInterval end = rgfxHostTime();
	CFTimeInterval unset = 0;
	_kernelEnd.compare_exchange_strong(unset, end);
	CFTimeInterval start = end;
	if (msg->gpu_start_ns != 0 && msg->gpu_end_ns >= msg->gpu_start_ns) {
		// The process's GPU time, which the completion thread's wait hands to the kext
		// (gRgfxGpuNsPending, RgfxMetalDevice.mm).
		gRgfxGpuNsPending.fetch_add(msg->gpu_end_ns - msg->gpu_start_ns, std::memory_order_relaxed);
		start = end - static_cast<CFTimeInterval>(msg->gpu_end_ns - msg->gpu_start_ns) / 1e9;
		start = std::max(start, _kernelEnd.load());
	}
	// It ran from its first part's start (rgfxPartDoneFrom:error:).
	const CFTimeInterval partStart = _partStart.load();
	_gpuStart.store(partStart != 0 ? partStart : start);
	_gpuEnd.store(end);
}

- (BOOL)rgfxFinished
{
	MTLCommandBufferStatus status = _status.load();
	return status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
}

// Invoked with this command buffer when its completion is delivered, in the order added
// (rgfxDeliverCompletion:). A handler added after the commit, before or after the buffer
// completes, ends the process with Metal's words, as Metal does on the M3 Max, an AMD 5300M and
// an Intel 630: so does presentDrawable: after the commit, which adds a scheduled handler.
- (void)addCompletedHandler:(__unsafe_unretained MTLCommandBufferHandler)block
{
	if (block == nil)
		return;
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer addCompletedHandler:]",
		                         @"Completed handler provided after commit call");
	_completedHandlers.add(block);
}

- (void)addScheduledHandler:(__unsafe_unretained MTLCommandBufferHandler)block
{
	if (block == nil)
		return;
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer addScheduledHandler:]",
		                         @"Scheduled handler provided after commit call");
	_scheduledHandlers.add(block);
}

// The command-buffer SPI SkyLight's compositor, VideoToolbox and Apple's OpenGL renderer call:
// commits, then waits until the buffer is submitted: on its queue's ring where nothing holds it
// (rgfxPost), else at its CB_SUBMITTED, or its CB_SCHEDULED where that comes first
// (rgfxReachSubmitted); not until it runs, as Metal's does; YES unless it failed by then. A CPU
// lock of a surface the buffer writes, in any process, waits for the GPU's writes from the
// commit on (the kext's surface locks, RgfxIOSurface.h).
- (BOOL)commitAndWaitUntilSubmitted
{
	if (!_committed)
		_waitsSubmitted = YES;
	[self commit];
	[self rgfxWaitFor:_submitted reached:&_submittedReached];
	[self rgfxNoteCommitReturns];
	return self.status != MTLCommandBufferStatusError;
}

- (void)rgfxWaitTaken
{
	[self rgfxAskScheduled];
	[self rgfxWaitFor:_take reached:&_taken];
}

- (void)waitUntilScheduled
{
	// Blocks until the buffer is scheduled and its scheduled handlers have run
	// (rgfxReachScheduled), as Metal's does, asking the host for its scheduling first.
	[self rgfxAskScheduled];
	[self rgfxWaitFor:_scheduled reached:&_scheduledRan];
}

// A thread waits for the committed buffer to be scheduled: where the buffer did not ask for its
// submission, whose records the host posts at its take where it may, and is not yet scheduled, the
// host is asked for its CB_SCHEDULED (RGFX_CMD_SCHEDULED_ASK), once, after its message: here where the message is on its ring, else by
// its post (rgfxPost), whichever comes second. Metal makes a buffer that waits for nothing
// Scheduled within a fraction of a millisecond of its commit (measured on the M3 Max, an AMD
// 5300M and Apple's paravirtualized device: 0.05 to 0.2 ms, behind a 120 ms buffer too); the host
// posts the record at the ask where the buffer waits for nothing, not once its platform has
// submitted the buffer's work, which took 1.3 to 1.5 ms of each of the GPU process's waits during
// a window's resize on a 780M host (11-09).
//
// On a quiet queue (RgfxCommandQueue's quiet) the host raises a buffer's CB_SCHEDULED only where
// it is asked for, so every waiter asks, a buffer that asked for its submission too: the host
// then raises the record once posted, or at the ask where it is posted already.
- (void)rgfxAskScheduled
{
	if (_reader == nullptr || (_asksSubmitted && !_queue.quiet) || _scheduledReached.load())
		return;
	const uint32_t prior = _scheduledAsk.fetch_or(kRgfxAskWanted, std::memory_order_acq_rel);
	if ((prior & (kRgfxAskWanted | kRgfxAskPosted)) == kRgfxAskPosted)
		[self rgfxPostScheduledAsk];
}

// Posts the buffer's RGFX_CMD_SCHEDULED_ASK on its queue's ring, after its message, waiting for
// room as a commit does.
- (void)rgfxPostScheduledAsk
{
	RgfxScheduledAsk ask = {};
	ask.cb_obj_id = [self rgfxObjId];
	ask.cb_seqno = _seqno;
	RgfxReplyReader *reader = _reader;
	std::function<void()> whileWaiting;
	if (!reader->driven())
		whileWaiting = [reader] { reader->pump(); };
	_ring->post(RGFX_CMD_SCHEDULED_ASK, &ask, sizeof(ask), nullptr, whileWaiting);
}

- (void)waitUntilCompleted
{
	// Blocks until this buffer's RGFX_EVT_CB_COMPLETE has been delivered: its status
	// flipped and its handlers run, as Metal's does.
	[self rgfxWaitFor:_done reached:nullptr];
}

// Blocks until `group` is left, which the buffer's record does on its queue's completion queue
// once `*reached` holds (the buffer's completion, for a null `reached`) and its handlers have run,
// as Metal's waits return only after the handlers (measured on the M3 Max, an AMD 5300M and an
// Intel 630). So a wait on the queue's completion queue for a buffer of that queue, a handler's
// for a later buffer of its queue or for its own buffer, waits for good, as Metal's does on all
// three. Where no thread drives the ring (a unit test, or its thread was destroyed), the ring is
// taken here meanwhile. At the device's stop the buffer fails, its handlers run and the wait returns
// (RgfxReplyReader::stop). Without a reader (a unit test without one, or before commit) there is
// nothing to wait on, so this returns at once.
- (void)rgfxWaitFor:(dispatch_group_t)group reached:(const std::atomic<bool> *)reached
{
	if (_reader == nullptr || group == nil) {
		return;
	}
	// The buffer's submission, which the host answers with a record of its own: looked for here
	// first, from the kext's wait (rgfxWaitSubmittedInKext).
	if (reached == &_submittedReached && _asksSubmitted)
		[self rgfxWaitSubmittedInKext];
	auto done = [self, reached] { return reached != nullptr ? reached->load() : [self rgfxFinished]; };
	while (!done()) {
		if (_reader->driven()) {
			// The completion thread takes the ring. A thread that ends leaves the reader
			// undriven, so look again each second.
			if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0)
				return;
			continue;
		}
		_reader->pump();
	}
	// There, perhaps on the completion queue that is still running the handlers.
	dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
}

// The wait for the buffer's submission, where the completion thread drives its ring, from the
// kext's wait as the thread's own (RgfxReplyReader::KextWait): asleep there beside the thread,
// both are woken by the vector the host raises for the buffer's record, and this one looks for
// the record on the ring (RgfxReplyReader::lookSubmitted). Found there, the buffer is submitted
// from here (rgfxReachSubmitted, whose work runs once whichever thread comes first), and the
// record stays for the completion thread, whose take of it in ring order finds the buffer
// submitted, as for a record found at the post (rgfxPost). So the wait returns at its own
// record, not behind the completion thread's run and the records it takes first. It sleeps
// only beside the thread asleep at the count it knows, every ring armed and drained, as read
// before its look (rgfxWaitSubmitted): any record from there wakes both, and none goes to the
// thread unseen; and only for a buffer on its ring,
// whose fate comes as records or the kext's close. While the reader is driven nothing else takes
// its records: every other pump of a ring is of an undriven reader (rgfxWaitFor, finish,
// rgfxTakeSlot, the waits for room, a shared event's wait), and a reader leaves driven only at
// its thread's end, after the kext's close (which wakes every waiter at the count) or where the
// thread never ran. Otherwise, and where the record was taken already (its handler has run or
// runs on the thread that took it), where no thread drives the reader, and where the kext's wait
// ends for good (the device's stop: the completion thread stops the reader), it returns to the
// group's wait, as before.
- (void)rgfxWaitSubmittedInKext
{
	// Not yet on its ring (its post waits for a buffer enqueued before it, and goes on the thread
	// that commits that one, rgfxPostReady): that post may fail it with no record and no wake
	// (rgfxFailUnposted), so the wait is the group's.
	if (!_onRing.load(std::memory_order_acquire) || !_reader->driven())
		return;
	const RgfxReplyReader::KextWait kext = _reader->kextWait();
	if (kext.wait == nullptr || kext.asleepAt == nullptr)
		return;
	// The loop reads where the thread sleeps before each look, never after it
	// (rgfxWaitSubmitted): read after, it can sleep with the buffer submitted already.
	RgfxReplyReader *const reader = _reader;
	const std::atomic<bool> &reached = _submittedReached;
	const uint64_t seqno = _seqno;
	const bool found = rgfxWaitSubmitted(
	    *kext.asleepAt, RgfxCompletionThread::kAwake,
	    [&] { return reached.load(std::memory_order_acquire) || !reader->driven(); },
	    [&] {
		    switch (reader->lookSubmitted(seqno)) {
		    case RgfxReplyReader::kSubmittedOnRing:
			    return RgfxSubmittedSeen::kOnRing;
		    case RgfxReplyReader::kSubmittedTaken:
			    return RgfxSubmittedSeen::kTaken;
		    case RgfxReplyReader::kSubmittedToCome:
			    break;
		    }
		    return RgfxSubmittedSeen::kToCome;
	    },
	    [&](uint64_t last, uint64_t *now) {
		    switch (kext.wait(kext.context, last, now)) {
		    case RgfxCompletionThread::kWoke:
			    return RgfxSubmittedWoke::kWoke;
		    case RgfxCompletionThread::kRetry:
			    return RgfxSubmittedWoke::kRetry;
		    case RgfxCompletionThread::kStop:
			    break;
		    }
		    return RgfxSubmittedWoke::kStop;
	    });
	if (found)
		[self rgfxReachSubmitted];
}

// The event of a command buffer's event op, which the buffer keeps while it runs: its id, or 0
// for an event no device of ours made (said in the log; the op is not carried).
- (uint64_t)rgfxEventOf:(id<MTLEvent>)event op:(const char *)op value:(uint64_t)value
{
	if ([(id)event isKindOfClass:[RgfxEvent class]] ||
	    [(id)event isKindOfClass:[RgfxSharedEvent class]])
		return rgfxNamed(_encoder, event);
	uint64_t n = 0;
	if (logEventOp(g_foreignEvents, &n)) {
		rgfxLogLine(@"RGFX: command buffer 0x%llx: %s an event %@ that no device of ours made, value "
		            @"%llu: not carried",
		            (unsigned long long)[self rgfxObjId], op, event, (unsigned long long)value);
	}
	return 0;
}

// An event call with an encoder of this buffer open ends the process with Metal's words, before
// anything of the event is read, as Metal does on the M3 Max, the AMD 5300M and the Intel 630 for
// a blit, compute, render or parallel render encoder, with an event or a shared event (measured:
// oracle_cmdbuf evsig_open_*, evwait_open_* and schedsig_open; docs/graphics-kext/dgpu-oracle.md,
// Q53). The words name the reference GPU's class: the M3's IOGPUMetalCommandBuffer, the x86
// Macs' MTLIOAccelCommandBuffer.
- (void)rgfxEndAtOpenEncoder:(const char *)call
{
	if (_encoder == nullptr || !_encoder->encoderOpen())
		return;
	const char *cls =
	    rgfxAppleGPU(self.device) ? "IOGPUMetalCommandBuffer" : "MTLIOAccelCommandBuffer";
	NSString *where = [NSString stringWithFormat:@"-[%s %s]", cls, call];
	RgfxMetalAssertionFailed(where.UTF8String,
	                         [NSString stringWithFormat:@"%s with uncommitted encoder", call]);
}

// Neither member sends the buffer the other. Metal's GPU capture layer, which a process that can
// capture loads (MTL_CAPTURE_ENABLED, or Xcode's), puts a method of its own in place of the
// device's command buffer class's encodeWaitForEvent:value:, one that sends the buffer
// encodeWaitForEvent:value:timeout: (observed under macOS 27.0.1, tests/metal_tools_tests.mm).
// Where that sent encodeWaitForEvent:value: back, the two sent each other for ever: at an app's
// first wait, and in a capture at the wait the layer itself encodes in each command buffer. The
// timeout, in the SPI's, bounds the wait, which this one's does not.
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEncodeWaitForEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)timeout
{
	[self rgfxEncodeWaitForEvent:event value:value];
}

- (void)rgfxEncodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeWaitForEvent:value:"];
	// The work encoded after this waits, on the host's GPU, until the event reaches `value`:
	// signalled by another command buffer, or, for a shared event, set by the CPU.
	uint64_t obj = [self rgfxEventOf:event op:"encodeWaitForEvent" value:value];
	if (obj != 0 && _encoder != nullptr) {
		_encoder->put(RGFX_OP_WAIT_EVENT, RgfxOpEvent{.event_obj_id = obj, .value = value});
		_eventWaits.emplace_back(event, value);
	}
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeSignalEvent:value:"];
	// The host signals it once the work encoded before this is done; a shared event's value
	// reaches this process as the host's event reaches it, where the buffer has work after this,
	// else once the buffer finishes, and always ahead of its completion (RGFX_EVT_EVENT_SIGNALLED,
	// which its queue's reader hands to the device's).
	uint64_t obj = [self rgfxEventOf:event op:"encodeSignalEvent" value:value];
	if (obj != 0 && _encoder != nullptr) {
		_encoder->put(RGFX_OP_SIGNAL_EVENT, RgfxOpEvent{.event_obj_id = obj, .value = value});
		_signalsEvent = true;
		if ([(id)event isKindOfClass:[RgfxEvent class]])
			_plainSignals.emplace_back((RgfxEvent *)event, value);
	}
}

// A drawable's present, as MTLCommandBuffer.h describes it: `present` runs once this buffer is
// scheduled, from a scheduled handler added now, and only where the buffer has not failed by
// then, so the window server takes the frame as its work goes to the GPU. The drawable (a
// CAMetalLayer's) is then the layer's next frame: its presented handlers report the refresh that
// showed it, or 0 where a later frame took its place, and the layer gives it back to
// nextDrawable once the display is done with it. The block keeps the drawable until it runs.
// As Metal's base buffer does (macOS 27 Metal.framework), the buffer then owes
// its queue one present-scheduled signal, which the drawable gives once its present is scheduled
// (addPresentScheduledHandler:, asked of every drawable as Metal asks it): the queue posts
// nothing after the buffer until then, and the buffer, as each the queue commits from now on, asks
// for its submission (PRESENT HOLD). Where the buffer has failed by its
// scheduling, the scheduled handler gives the signal instead, as Metal's does; the bundle's
// buffers learn a failure at their completion, after their scheduled handlers, so they present.
- (void)rgfxPresent:(id<MTLDrawable>)drawable with:(void (^)(id<MTLDrawable>))present
{
	if (drawable == nil)
		return;
	RgfxCommandQueue *queue = _queue;
	[queue rgfxNotePresents];
	[self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
		if (cb.error == nil)
			present(drawable);
		else
			[queue rgfxPresentScheduled];
	}];
	_presentWaits.fetch_add(1, std::memory_order_acq_rel);
	[(id<RgfxDrawablePresentScheduled>)drawable addPresentScheduledHandler:^(id<MTLDrawable> d) {
		(void)d;
		[queue rgfxPresentScheduled];
	}];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d present];
	             }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d presentAtTime:presentationTime];
	             }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d presentAfterMinimumDuration:duration];
	             }];
}

// --- MTLCommandBuffer state --------------------------------------------------

RGFX_ANSWERS(id<MTLCommandQueue>, commandQueue, _queue)
RGFX_ANSWERS(BOOL, retainedReferences, _retained)
// On a quiet queue, a committed buffer whose CB_SCHEDULED is on its ring, not yet taken, reads
// Scheduled: the record raised nothing, and reaches the process at the next that does.
- (MTLCommandBufferStatus)status
{
	const MTLCommandBufferStatus status = _status.load();
	if (status == MTLCommandBufferStatusCommitted && _queue.quiet && _reader != nullptr &&
	    _reader->holdsScheduled(_seqno))
		return MTLCommandBufferStatusScheduled;
	return status;
}
RGFX_ANSWERS(NSError *, error, _cbError)
RGFX_ANSWERS(MTLCommandBufferErrorOption, errorOptions, _errorOptions)
- (void)rgfxSetErrorOptions:(MTLCommandBufferErrorOption)options
{
	_errorOptions = options;
	_encoderInfos = (options & MTLCommandBufferErrorOptionEncoderExecutionStatus) != 0 ? [NSMutableArray array] : nil;
}
- (RgfxEncoderInfo *)rgfxNewEncoderInfo
{
	if (_encoderInfos == nil)
		return nil;
	RgfxEncoderInfo *info = [RgfxEncoderInfo new];
	[_encoderInfos addObject:info];
	return info;
}
// `error` with the buffer's encoders where they were asked for. The host reports no status per
// encoder, so of several each is Unknown, which MTLCommandBuffer.h has for that; a buffer's only
// encoder is Affected, as the AMD 5300M and the Intel 630 answer one past the watchdog
// (docs/graphics-kext/dgpu-oracle.md, Q8).
- (NSError *)rgfxNamingEncoders:(NSError *)error
{
	if (_encoderInfos == nil)
		return error;
	if (_encoderInfos.count == 1)
		_encoderInfos[0].errorState = MTLCommandEncoderErrorStateAffected;
	NSMutableDictionary *info = [NSMutableDictionary dictionaryWithDictionary:error.userInfo];
	info[MTLCommandBufferEncoderInfoErrorKey] = [_encoderInfos copy];
	return [NSError errorWithDomain:error.domain code:error.code userInfo:info];
}
// What setLogs: gave, else an empty container.
RGFX_ANSWERS(id<MTLLogContainer>, logs, _logs != nil ? _logs : [[RgfxLogContainer alloc] init])
// The times (rgfxNoteGPUTimes:), 0 until the buffer has them.
RGFX_ANSWERS(CFTimeInterval, kernelStartTime, _kernelStart.load())
RGFX_ANSWERS(CFTimeInterval, kernelEndTime, _kernelEnd.load())
RGFX_ANSWERS(CFTimeInterval, GPUStartTime, _gpuStart.load())
RGFX_ANSWERS(CFTimeInterval, GPUEndTime, _gpuEnd.load())
// Its trace id (RgfxInterop.h), taken as it was made.
RGFX_ANSWERS(uint64_t, globalTraceObjectID, _traceId)
RGFX_ANSWERS(NSString *, label, _cbLabel)
- (void)setLabel:(NSString *)label
{
	_cbLabel = [label copy];
}

// What the client asked of the buffer's content protection, as set.
RGFX_ANSWERS(uint64_t, protectionOptions, _protectionOptions)

// The command-buffer SPI WindowServer's CoreDisplay calls before it fills a display surface.
// The device protects no content, so the options are kept and change nothing; options asking
// for protection are logged once.
- (void)setProtectionOptions:(uint64_t)options
{
	_protectionOptions = options;
	static std::atomic<bool> logged{false};
	if (options != 0 && !logged.exchange(true)) {
		rgfxLogLine(@"RGFX: a command buffer asks for protection options 0x%llx; the device protects "
		            @"no content",
		            static_cast<unsigned long long>(options));
	}
}

- (void)pushDebugGroup:(NSString *)string
{
}
- (void)popDebugGroup
{
}

// --- unsupported: the device answers NO for these features -----------------------
// No encoder of these kinds can be made: nil, as Metal answers a device without them.

- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder
{
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor *)descriptor
{
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}
- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder
{
	RGFX_UNSUPPORTED("sparse textures");
	return nil;
}
- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:
    (MTLResourceStatePassDescriptor *)resourceStatePassDescriptor
{
	RGFX_UNSUPPORTED("sparse textures");
	return nil;
}
// The arm64 device's buffer holds the residency sets it uses, each as many times as it was used,
// from the use until it completes, as Metal's buffer counts them in an NSCountedSet and lets
// them go at its completion (measured: the M3 Max, macOS 27.0.1, tools/oracle/oracle_residency's
// cb, retain and hold cases): the device keeps every allocation resident, so holding them is all
// a buffer does, but that it names at its commit the IOSurfaces they hold
// (rgfxNoteResidentSurfaces). A nil set raises the counted set's NSInvalidArgumentException, as Metal's
// buffer does, and a use after the commit is taken. The x86 device makes no set
// (RgfxMakesResidencySets), and its buffer logs one it is given.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(YES);
		return;
	}
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		if (_residencySets == nil)
			_residencySets = [NSCountedSet set];
		[_residencySets addObject:residencySet];
		if (_encoder != nullptr)
			_encoder->sendNoMorePieces(); // as rgfxSendsPieces
	}
	[self rgfxDeclareLate:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		if (_residencySets == nil)
			_residencySets = [NSCountedSet set];
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets addObject:residencySets[i]];
		if (_encoder != nullptr)
			_encoder->sendNoMorePieces(); // as rgfxSendsPieces
	}
	for (NSUInteger k = 0; k < i; k++)
		[self rgfxDeclareLate:residencySets[k]];
	if (i < count)
		rgfxRaiseAtNilSet(YES); // the sets before the nil one are used, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

#if RgfxMakesResidencySets
// At its commit: names each texture over an IOSurface, or view of one, committed to a residency
// set it uses or its queue holds (RgfxResidencySet's rgfxSurfaces), as a resource it uses
// (rgfxIOSurfaceNoteUse): a cached surface is named to the host, and a copy synced, where the GPU
// may read it through the set with nothing it encodes naming it. A set says nothing of how the
// GPU uses its members: one a shader may write is named written too (rgfxIOSurfaceNoteWrite)
// where a draw or dispatch of the buffer may write a texture through an argument buffer
// (RgfxEncoder::indirectTextureWrites), so a CPU lock waits for the buffer and the host takes the
// write; any other, read only.
- (void)rgfxNoteResidentSurfaces:(const std::vector<RgfxResidencySet *> &)sets
{
	// A function reaches a set's texture through an argument buffer, with no use named: one whose
	// usage lets a shader write it (rgfxShadersMayWrite) is named written where a draw or dispatch
	// of the buffer may write a texture through an argument buffer, as a texture made resident for
	// reading is (RgfxSurfaceBindings::noteWrites).
	const bool indirect = _encoder->indirectTextureWrites();
	for (RgfxResidencySet *set : sets) {
		for (id surface in [set rgfxSurfaces]) {
			if (indirect && rgfxShadersMayWrite(surface))
				rgfxIOSurfaceNoteWrite(_encoder, surface);
			rgfxIOSurfaceNoteUse(_encoder, surface);
		}
	}
}

// Declares to the open encoder each texture over a buffer that `sets` hold (rgfxOverBuffers): the
// host copies between the buffer and the image it may keep the texels in only for an encoder that
// declares the texture, as useResource: does, and a shader reaches a set's texture through a handle
// with nothing else naming it. A set says nothing of how a shader uses its members: one a shader may
// write is declared written too, which the host takes for the functions that may write a texture
// through a handle. An attachment of `pass`, the render pass the encoder began, is the pass's.
- (void)rgfxDeclareOverBuffers:(const std::vector<RgfxResidencySet *> &)sets
                          pass:(nullable MTLRenderPassDescriptor *)pass
{
	_encodersDeclare = true;
	if (sets.empty())
		return;
	std::vector<std::pair<uint64_t, uint32_t>> read, written; // id and kind
	auto rootOf = [](__unsafe_unretained id<MTLTexture> texture) {
		__unsafe_unretained id<MTLTexture> root = texture;
		while (root.parentTexture != nil)
			root = root.parentTexture;
		return (__bridge const void *)root;
	};
	std::vector<const void *> attached; // the pass's attachments over buffers, by their roots
	auto attach = [&](id<MTLTexture> texture) {
		if (texture.buffer != nil)
			attached.push_back(rootOf(texture));
	};
	bool looked = pass == nil;
	for (RgfxResidencySet *set : sets) {
		uint64_t mark = 0;
		NSArray *overs = [set rgfxOverBuffers:&mark];
		if (overs == nil)
			continue;
		if (std::find(_declaredMarks.begin(), _declaredMarks.end(), mark) == _declaredMarks.end())
			_declaredMarks.push_back(mark);
		for (uint32_t i = 0; !looked && i < kRgfxPassColors; i++) {
			attach(pass.colorAttachments[i].texture);
			attach(pass.colorAttachments[i].resolveTexture);
		}
		looked = true;
		for (id texture in overs) {
			if (!attached.empty() &&
			    std::find(attached.begin(), attached.end(), rootOf(texture)) != attached.end())
				continue;
			const bool writes = rgfxShadersMayWrite(texture);
			const uint64_t name = rgfxUses(_encoder, texture,
			                               writes ? MTLResourceUsageRead | MTLResourceUsageWrite
			                                      : MTLResourceUsageRead);
			(writes ? written : read).emplace_back(name, rgfxResourceKind(texture));
		}
	}
	const bool renders = _encoder->openEncoderOp() == RGFX_OP_ENCODER_BEGIN_RENDER;
	auto declare = [&](const auto &named, MTLResourceUsage usage) {
		std::vector<RgfxResourceBinding> toRender;
		std::vector<RgfxComputeResourceRef> toCompute;
		for (size_t at = 0; at < named.size(); at += kResidentsPerOp) {
			const uint32_t count =
			    static_cast<uint32_t>(std::min(named.size() - at, kResidentsPerOp));
			toRender.assign(renders ? count : 0, {});
			toCompute.assign(renders ? 0 : count, {});
			for (uint32_t i = 0; i < count; i++) {
				const auto &[name, kind] = named[at + i];
				if (renders) {
					toRender[i].obj_id = name;
					toRender[i].kind = kind;
				} else {
					toCompute[i].obj_id = name;
					toCompute[i].kind = kind;
				}
			}
			if (renders)
				_encoder->renderUseResources(toRender.data(), count, static_cast<uint64_t>(usage));
			else
				_encoder->computeUseResources(toCompute.data(), count,
				                              static_cast<uint64_t>(usage));
		}
	};
	declare(read, MTLResourceUsageRead);
	declare(written, MTLResourceUsageRead | MTLResourceUsageWrite);
}

// `set`, given to the buffer or its open encoder after the encoder began, holds textures over
// buffers it hasn't declared: the encoder declares them, for the commands after this.
- (void)rgfxDeclareLate:(id)set
{
	const uint32_t open = _encoder != nullptr ? _encoder->openEncoderOp() : 0;
	if ((open == RGFX_OP_ENCODER_BEGIN_RENDER || open == RGFX_OP_ENCODER_BEGIN_COMPUTE) &&
	    [set isKindOfClass:[RgfxResidencySet class]])
		[self rgfxDeclareOverBuffers:{set} pass:nil];
}

// At its commit: a texture over a buffer that came into its sets after its encoders were made (a set
// its queue was given since, or one committed since) was declared by none of them, and its texels may
// be old ones. Logs the first.
- (void)rgfxNoteUndeclared:(const std::vector<RgfxResidencySet *> &)sets
{
	static char site;
	if (!_encodersDeclare)
		return;
	for (RgfxResidencySet *set : sets) {
		uint64_t mark = 0;
		if ([set rgfxOverBuffers:&mark] != nil &&
		    std::find(_declaredMarks.begin(), _declaredMarks.end(), mark) == _declaredMarks.end() &&
		    rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: a texture over a buffer joined a residency set after a command "
			            @"buffer's encoders were made: a GPU that keeps its texels apart from the "
			            @"buffer may read old ones in it");
	}
}

// The residency sets of ours that it uses and its queue holds, each once.
- (std::vector<RgfxResidencySet *>)rgfxSetsInUse
{
	std::vector<RgfxResidencySet *> sets;
	[_queue rgfxAddResidencySets:sets];
	const size_t queues = sets.size();
	std::lock_guard<std::mutex> hold(_stateLock);
	for (id set in _residencySets) {
		if ([set isKindOfClass:[RgfxResidencySet class]] &&
		    std::find(sets.begin(), sets.begin() + static_cast<ptrdiff_t>(queues), set) ==
		        sets.begin() + static_cast<ptrdiff_t>(queues))
			sets.push_back(set);
	}
	return sets;
}

// At its commit: names, in a pass of its own ahead of its first encoder, what its residency sets hold
// whose bytes the host brings to the GPU only for a command buffer whose encoders name it, ahead of
// all that buffer's work (RgfxResidentChanges.hpp): each Managed buffer that joined a set or was
// told changed (didModifyRange:) since a buffer named it. First, as the host may carry out a long
// buffer in parts, each a buffer of its own to the runtime: named in the last one, the bytes came
// after what read them, and over what the GPU wrote. It is named written, so that from then on
// the host brings over the ranges told alone: a whole buffer in their place would undo what the GPU
// wrote beside them. The copies of app memory the sets hold sync with it, as those it names do.
- (void)rgfxNameResidentBytes:(const std::vector<RgfxResidencySet *> &)sets
{
	// With no encoder, nothing of it reads them; a read or an upload of the bundle's own names all
	// it uses.
	if (_isCpuRead || _isUpload || _encoder->streamBytes() == 0)
		return;
	std::vector<id> changed;
	for (RgfxResidencySet *set : sets) {
		const std::shared_ptr<RgfxResidentChanges> &changes = [set rgfxChanges];
		if (const uint64_t mark = changes->take(_queue.rgfxObjId, changed))
			_namedChanges.emplace_back(changes, mark);
		for (id copy in [set rgfxShadowed])
			rgfxNoteShadowUse(_encoder, copy, true);
	}
	if (changed.empty())
		return;
	const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
	std::vector<RgfxComputeResourceRef> named(changed.size());
	for (size_t i = 0; i < changed.size(); i++) {
		named[i].obj_id = rgfxUses(_encoder, changed[i], usage);
		named[i].kind = rgfxResourceKind(changed[i]);
	}
	// Its queue held no set as the buffer was made, and none came to it before the pieces went.
	static char site;
	if (_encoder->piecedBytes() != 0 && rgfxLogFirst(&site))
		rgfxLogLine(@"RGFX: a residency set came to a command buffer whose first passes had gone to "
		            @"the host: they may read what a Managed buffer of the set held before");
	_encoder->prependPassNaming(named.data(), named.size(), static_cast<uint64_t>(usage));
}
#endif

// At its completion: the residency sets it used go, after the lock.
- (void)rgfxLetResidencySetsGo
{
	NS_VALID_UNTIL_END_OF_SCOPE NSCountedSet *used = nil;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		used = _residencySets;
		_residencySets = nil;
	}
}

// --- what Core Image and MPS send a command buffer beyond MTLCommandBuffer ------------
// Each as Metal's command buffer answers it, measured on the M3 Max (macOS 27).

// A mutable dictionary of the caller's, the same one each time.
- (NSMutableDictionary *)userDictionary
{
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_userDictionary == nil)
		_userDictionary = [NSMutableDictionary dictionary];
	return _userDictionary;
}

// Metal signals the event for every agent mask tried (0, 1, 2, all ones): as
// encodeSignalEvent:value:.
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)agentMask
{
	[self encodeSignalEvent:event value:value];
}

#if defined(__arm64__)
// An Apple GPU's command buffer's SPI, which MPSGraph's Neural Engine region op sends with no
// respondsToSelector: check (macOS 27.0.1; dgpu-oracle.md, Q45); neither x86
// Mac's buffers answer it (%spi-neither), so an x86-64 guest's do not. The shared event takes `value` as its queue's submission reaches the
// call, where its GPU work has not begun (rgfxSetScheduledSignalsAtPost), and its value only
// rises, as Metal's (measured on the M3 Max, macOS 27.0.1, oracle_cmdbuf schedsig: an event at 5
// stays 5 after a scheduled signal of 3; of two, 6 and 8 in either order, 8). After the commit
// the call sets nothing; with an encoder open it ends the process (rgfxEndAtOpenEncoder:). A plain
// event ends the process with Metal's words, as Metal does; a nil event raises Metal's exception
// on a buffer that retains its references, and fails a buffer that retains none with Metal's error
// (measured, schedsig_plain, schedsig_late, schedsig_nil, schedsig_nil_unretained). An event no
// device of ours made is not carried (rgfxEventOf:).
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeSignalEventScheduled:value:"];
	if ([(id)event isKindOfClass:[RgfxEvent class]]) {
		rgfxLogDeathLine(@"MTLEvent passed to API expecting MTLSharedEvent");
		abort();
	}
	if (event == nil && _retained)
		@throw [NSException
		    exceptionWithName:NSInvalidArgumentException
		               reason:@"*** -[__NSArrayM insertObject:atIndex:]: object cannot be nil"
		             userInfo:nil];
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		return;
	if (event == nil) {
		_invalidInput = true;
		return;
	}
	if (![(id)event isKindOfClass:[RgfxSharedEvent class]]) {
		[self rgfxEventOf:event op:"encodeSignalEventScheduled" value:value];
		return;
	}
	_scheduledSignals.push_back({(RgfxSharedEvent *)event, value, _eventWaits.size()});
}
#endif

// Whether the buffer has been committed, whatever became of it since: a member of Metal's base
// command buffer that no protocol names, which Metal's validation layer asks as the app waits for
// the buffer (measured on the M3 Max under macOS 27.0.1: NO for a fresh buffer and an enqueued
// one, YES once committed).
RGFX_ANSWERS(BOOL, isCommitted, _status.load() >= MTLCommandBufferStatusCommitted)

// Whether the buffer gathers statistics: NO, as the device gathers none. A member of Metal's base
// command buffer too, which the validation layer's command queue asks of each buffer the device's
// queue makes (measured on the M3 Max under macOS 27.0.1: NO for a fresh buffer).
RGFX_ANSWERS(BOOL, isStatEnabled, NO)

// Statistics, as the queue's.
- (void)setStatEnabled:(BOOL)enabled
{
	if (enabled)
		RGFX_UNSUPPORTED("command statistics");
}
- (void)setStatLocations:(NSUInteger)locations
{
}
- (void)setStatOptions:(NSUInteger)options
{
}

// Returns with nothing changed, before commit and after completion.
- (void)validate
{
}

// --- MTLCommandBufferSPI ---------------------------------------------------------------------
// The members of Metal's command-buffer SPI that the AMD 5300M's and the Intel 630's buffers both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m),
// answered as Metal's base command buffer answers them (_MTLCommandBuffer and
// MTLIOAccelCommandBuffer, macOS 27.0.1); the getters of a fresh buffer answer what those two
// GPUs' buffers answer (measured: oracle_spi_members answers).

// When the buffer reached `stage`: profilingResults' times, kept while profiling is enabled.
- (void)rgfxNoteStage:(RgfxStage)stage
{
	if (_profilingEnabled.load(std::memory_order_relaxed))
		_stageTimes[stage].store(mach_absolute_time(), std::memory_order_relaxed);
}

// Runs the blocks `waiters` holds with the buffer, after its handlers of the stage, as Metal
// runs its Swift waiters after its callbacks and before its waits return, and marks them run, so
// a block given later runs at once (__waitUntilScheduledAsync:, __waitUntilCompletedAsync:). A record runs on the
// completion thread only where it runs nothing of the app's (rgfxDeliver:here:), so there the
// blocks go to the queue's completion queue instead.
- (void)rgfxRunWaiters:(NSMutableArray *__strong *)waiters done:(bool *)done
{
	NSArray *blocks = nil;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		*done = true;
		if (*waiters == nil)
			return;
		blocks = *waiters;
		*waiters = nil;
	}
	RgfxCmdBuffer *buffer = self;
	dispatch_block_t run = ^{
		for (void (^block)(id<MTLCommandBuffer>) in blocks)
			block(buffer);
	};
	if (RgfxCompletionThread::onCurrentThread())
		[_queue rgfxDeliver:run here:NO];
	else
		run();
}

// The wait Metal's Swift overlay awaits (scheduled()): `block` runs with the buffer once it is
// scheduled and its scheduled handlers have run, at once where they have.
- (void)__waitUntilScheduledAsync:(void (^)(id<MTLCommandBuffer>))block
{
	if (block == nil)
		return;
	bool waits = false;
	bool committed = false;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (!_scheduledWaitersDone) {
			if (_scheduledWaiters == nil)
				_scheduledWaiters = [NSMutableArray array];
			[_scheduledWaiters addObject:[block copy]];
			waits = true;
			committed = _committed;
		}
	}
	// Committed already, it is asked for as a waiting thread asks (rgfxAskScheduled); before its
	// commit, the commit asks with its op (RGFX_OP_SCHEDULED_WANTED, on a quiet queue).
	if (waits) {
		if (committed)
			[self rgfxAskScheduled];
		return;
	}
	block(self);
}

// The same, once it has completed and its completed handlers have run (completed()).
- (void)__waitUntilCompletedAsync:(void (^)(id<MTLCommandBuffer>))block
{
	if (block == nil)
		return;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (!_completedWaitersDone) {
			if (_completedWaiters == nil)
				_completedWaiters = [NSMutableArray array];
			[_completedWaiters addObject:[block copy]];
			return;
		}
	}
	block(self);
}

// Metal's IOAccel buffer hands the resources and heaps named here to its kernel to purge as the
// buffer runs; the device has no such command.
- (void)addPurgedResource:(id)resource
{
	RGFX_UNSUPPORTED("purging a resource as a command buffer runs");
}

- (void)addPurgedHeap:(id)heap
{
	RGFX_UNSUPPORTED("purging a heap as a command buffer runs");
}

// Metal's base buffer raises an unrecognized selector for a commit with a deadline (it sends
// itself doesNotRecognizeSelector:), and so does its wait for the submission, which commits so.
- (void)commitWithDeadline:(uint64_t)deadline
{
	[self doesNotRecognizeSelector:_cmd];
}

- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline
{
	[self commitWithDeadline:deadline];
	return NO;
}

// Metal takes only the descriptor's log state here, and a descriptor of the device's has none:
// the device makes no log state (newLogStateWithDescriptor:error:).
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor *)descriptor
{
}

RGFX_ANSWERS(id, deadlineProfile, nil)

// No debug buffer: Metal's base answers none, of length 0.
- (void *)debugBufferContentsWithLength:(NSUInteger *)length
{
	if (length != nullptr)
		*length = 0;
	return nullptr;
}

// A tool's hook that corrupts the buffer's kernel commands on purpose.
- (void)doCorruptCBSPI:(NSUInteger)how
{
	RGFX_UNSUPPORTED("corrupting a command buffer on purpose");
}

// Metal's IOAccel buffer encodes a kernel command that aborts it where the event is signalled.
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event
{
	RGFX_UNSUPPORTED("aborting a command buffer on an event");
}

// Resource-group dashboards: Metal's base buffer fails each as unsupported on the device, with
// its words.
- (void)encodeDashboardTagForResourceGroup:(id)group
{
	RgfxMetalAssertionFailed("-[_MTLCommandBuffer encodeDashboardTagForResourceGroup:]",
	                         @"-[_MTLCommandBuffer encodeDashboardTagForResourceGroup:] not "
	                         @"supported on this device");
}

- (void)encodeDashboardFinalizeForResourceGroup:(id)group
                                      dashboard:(NSUInteger)dashboard
                                          value:(uint64_t)value
                                       forIndex:(NSUInteger)index
{
	RgfxMetalAssertionFailed(
	    "-[_MTLCommandBuffer encodeDashboardFinalizeForResourceGroup:dashboard:value:forIndex:]",
	    @"-[_MTLCommandBuffer encodeDashboardFinalizeForResourceGroup:dashboard:value:forIndex:] "
	    @"not supported on this device");
}

- (void)encodeDashboardFinalizeForResourceGroup:(id)group
                                      dashboard:(NSUInteger)dashboard
                                         values:(const uint64_t *)values
                                        indices:(const NSUInteger *)indices
                                          count:(NSUInteger)count
{
	RgfxMetalAssertionFailed("-[_MTLCommandBuffer "
	                         "encodeDashboardFinalizeForResourceGroup:dashboard:values:indices:count:]",
	                         @"-[_MTLCommandBuffer "
	                         @"encodeDashboardFinalizeForResourceGroup:dashboard:values:indices:count:] "
	                         @"not supported on this device");
}

RGFX_ANSWERS(NSUInteger, getListIndex, 0)
RGFX_ANSWERS(BOOL, isProfilingEnabled, _profilingEnabled.load())

- (void)setProfilingEnabled:(BOOL)enabled
{
	_profilingEnabled.store(enabled);
}

// With profiling enabled, when the buffer reached each stage, in mach_absolute_time's units under
// Metal's keys, 0 for one it has not reached; nil without. The device's stages: its creation,
// enqueue and commit; its post to the device (submitted to the kernel, and done scheduling
// there); its scheduling (submitted to the hardware); the completion's record taken off the ring
// (the interrupt, and the kernel's completion); its delivery (its handlers' enqueue and run).
- (NSDictionary *)profilingResults
{
	if (!_profilingEnabled.load())
		return nil;
	static NSString *const keys[kRgfxStageCount] = {
	    @"MTLCommandBufferCreationTime",
	    @"MTLCommandBufferEnqueueTime",
	    @"MTLCommandBufferCommitTime",
	    @"MTLCommandBufferSubmitToKernelTime",
	    @"MTLCommandBufferKernelScheduledTime",
	    @"MTLCommandBufferSubmitToHWTime",
	    @"MTLCommandBufferCompletionInterruptTime",
	    @"MTLCommandBufferKernelCompleteTime",
	    @"MTLCommandBufferCompletionHandlerEnqueueTime",
	    @"MTLCommandBufferCompletionHandlerExecutionTime",
	};
	NSMutableDictionary *results = [NSMutableDictionary dictionaryWithCapacity:kRgfxStageCount];
	for (unsigned i = 0; i < kRgfxStageCount; i++) {
		uint64_t at = _stageTimes[i].load(std::memory_order_relaxed);
		if (i == kRgfxStageKernelScheduled)
			at = _stageTimes[kRgfxStageSubmitToKernel].load(std::memory_order_relaxed);
		results[keys[i]] = @(at);
	}
	return [results copy];
}

RGFX_ANSWERS(id, privateData, _privateData)

- (void)setPrivateData:(id)privateData
{
	_privateData = privateData;
}

RGFX_ANSWERS(NSUInteger, privateDataOffset, _privateDataOffset)

- (void)setPrivateDataOffset:(NSUInteger)offset
{
	_privateDataOffset = offset;
}

// Not retained, as Metal's base keeps it.
RGFX_ANSWERS(id, privateLoggingBuffer, _privateLoggingBuffer)

- (void)setPrivateLoggingBuffer:(id)buffer
{
	_privateLoggingBuffer = buffer;
}

- (void)setLogs:(id)logs
{
	_logs = logs;
}

// Which tasks the buffer's work is for, which Metal's IOAccel buffer takes and does nothing with.
- (void)setResponsibleTaskIDs:(const int *)taskIDs count:(NSUInteger)count
{
}

RGFX_ANSWERS(BOOL, sharedIndirectionTable, _sharedIndirectionTable)

- (void)setSharedIndirectionTable:(BOOL)shared
{
	_sharedIndirectionTable = shared;
}

// Encoders that sample counters into a program-info buffer: Metal's base buffer answers nil for
// each, and the device samples no counters.
- (id)sampledBlitCommandEncoder:(uintptr_t)programInfoBuffer capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledBlitCommandEncoderWithDescriptor:(uintptr_t)descriptor
                            programInfoBuffer:(uintptr_t)programInfoBuffer
                                     capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledComputeCommandEncoderWithProgramInfoBuffer:(uintptr_t)programInfoBuffer
                                               capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledComputeCommandEncoderWithDescriptor:(uintptr_t)descriptor
                               programInfoBuffer:(uintptr_t)programInfoBuffer
                                        capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledComputeCommandEncoderWithDispatchType:(NSUInteger)dispatchType
                                 programInfoBuffer:(uintptr_t)programInfoBuffer
                                          capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledRenderCommandEncoderWithDescriptor:(uintptr_t)descriptor
                              programInfoBuffer:(uintptr_t)programInfoBuffer
                                       capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledAccelerationStructureCommandEncoder:(uintptr_t)programInfoBuffer
                                        capacity:(NSUInteger)capacity
{
	return nil;
}

- (id)sampledAccelerationStructureCommandEncoderWithDescriptor:(uintptr_t)descriptor
                                             programInfoBuffer:(uintptr_t)programInfoBuffer
                                                      capacity:(NSUInteger)capacity
{
	return nil;
}

// A residency set of Metal's own: Metal's base buffer uses it as one of the caller's
// (useResidencySet:, useResidencySets:count:; _MTLCommandBuffer, macOS 27.0.1),
// which both x86 Macs' buffers answer (measured with respondsToSelector:, macOS 26.7.1,
// tools/oracle/oracle_spi_members.m ask), and so does this.
- (void)useInternalResidencySet:(id<MTLResidencySet>)residencySet
{
	[self useResidencySet:residencySet];
}

- (void)useInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count
{
	[self useResidencySets:residencySets count:count];
}

@end

// =============================================================================
// RgfxCommandEncoder
// =============================================================================

// The encoders' methods take the objects they are given unretained, as Metal's do: the caller
// holds each for the call, which only names it (the command buffer keeps what it names), so no
// retain and release of each argument is spent on every call.
#pragma clang attribute push(__attribute__((objc_externally_retained)), apply_to = objc_method)

@implementation RgfxCommandEncoder {
	os_unfair_lock _commandBufferLock;
}

RGFX_LOG_UNRECOGNIZED

- (instancetype)initWithEncoder:(RgfxEncoder *)enc device:(id<MTLDevice>)device
{
	self = [super init];
	if (self) {
		_enc = enc;
		_commandBufferLock = OS_UNFAIR_LOCK_INIT;
		_device = device;
		_traceId = RgfxNextTraceObjectId();
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	[self rgfxHoldCommandBuffer:commandBuffer];
	_info = [(RgfxCmdBuffer *)commandBuffer rgfxNewEncoderInfo];
}

// An encoder let go without its end ends the process with Metal's words, as Metal does on the M3
// Max, the AMD 5300M and the Intel 630 for a blit, compute and render encoder (measured:
// oracle_cmdbuf open_release_*; docs/graphics-kext/dgpu-oracle.md, Q53): the hold of its command
// buffer, taken as the buffer makes it, goes only at its end. A parallel pass's sub-encoder is held
// by its pass to the pass's end, so one let go without its end ends the process there, as on the
// M3 (open_release_sub; the x86 Macs end it at its release).
- (void)dealloc
{
	if (_commandBufferHold != nil)
		RgfxMetalAssertionFailed("-[_MTLCommandEncoder dealloc]",
		                         @"Command encoder released without endEncoding");
}

// The buffer that made the encoder, until its endEncoding, then nil, as Metal's encoders answer it
// (SPI, sent by MPS and SkyLight; measured on the M3 Max under macOS 27.0.1, each kind of encoder).
// Metal's validation layer asks it of the last encoder a buffer made as the buffer makes the next,
// and ends the process where it is not nil: "encoding in progress". A parallel pass's sub-encoder
// answers its pass's buffer: Metal's answers a buffer of its own on the same queue (measured on the
// M3 Max), which the bundle does not make.
- (id<MTLCommandBuffer>)commandBuffer
{
	os_unfair_lock_lock(&_commandBufferLock);
	id<MTLCommandBuffer> buffer = _commandBufferHold;
	os_unfair_lock_unlock(&_commandBufferLock);
	return buffer;
}

- (void)rgfxHoldCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	os_unfair_lock_lock(&_commandBufferLock);
	// Releasing the last reference can run the buffer's dealloc. Keep it until after unlocking.
	__attribute__((objc_precise_lifetime)) id<MTLCommandBuffer> prior = _commandBufferHold;
	_commandBufferHold = commandBuffer;
	os_unfair_lock_unlock(&_commandBufferLock);
	(void)prior;
}

// The encoder's trace id (RgfxInterop.h).
RGFX_ANSWERS(uint64_t, globalTraceObjectID, _traceId)
RGFX_ANSWERS(id<MTLDevice>, device, _device)
RGFX_ANSWERS(NSString *, label, _encLabel)

- (void)setLabel:(NSString *)label
{
	_encLabel = [label copy];
	_info.label = _encLabel;
}

- (void)insertDebugSignpost:(NSString *)string
{
	[_info rgfxAddSignpost:string];
}

- (void)pushDebugGroup:(NSString *)string
{
}

- (void)popDebugGroup
{
}

// The op at each call (QUEUE BARRIERS). A parallel pass writes it into its own stream, before every
// sub-encoder's commands, and a sub-encoder of one into its segment, at its place among its
// commands.
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages
{
	_enc->put(RGFX_OP_QUEUE_BARRIER,
	          RgfxOpQueueBarrier{.after_stages = static_cast<uint64_t>(afterQueueStages),
	                             .before_stages = static_cast<uint64_t>(beforeStages)});
}

// Each kind of encoder ends its own pass.
- (void)endEncoding
{
}

- (void)rgfxEndUploads
{
}

- (void)rgfxGoesOnIn:(RgfxEncoder *)enc uploads:(const std::shared_ptr<RgfxUploadArena> &)uploads
{
	_enc = enc;
}

// Ends the encoding and answers no program address table, as Metal's base encoders do (read
// from code, _MTLCommandEncoder and _MTLParallelRenderCommandEncoder, macOS 27.0.1).
- (nullable id)endEncodingAndRetrieveProgramAddressTable
{
	[self endEncoding];
	return nil;
}

// Metal's base encoders raise an unrecognized selector for this (they send themselves
// doesNotRecognizeSelector:; _MTLCommandEncoder and _MTLParallelRenderCommandEncoder, macOS
// 27.0.1), and so does this.
- (void)insertSplit
{
	[self doesNotRecognizeSelector:_cmd];
}

@end

// =============================================================================
// RgfxRenderCommandEncoder
// =============================================================================

// A render pass's store actions, which a render encoder and a parallel pass each set.
#define RGFX_STORE_ACTIONS                                                                         \
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex   \
{                                                                                                  \
	_enc->put(RGFX_OP_RENDER_SET_COLOR_STORE_ACTION,                                               \
	          RgfxOpSetColorStoreAction{.store_action = static_cast<uint64_t>(storeAction),        \
	                                    .color_attachment_index = colorAttachmentIndex});          \
}                                                                                                  \
- (void)setDepthStoreAction:(MTLStoreAction)storeAction                                            \
{                                                                                                  \
	_enc->put(RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION,                                               \
	          RgfxOpSetStoreAction{.store_action = static_cast<uint64_t>(storeAction)});           \
}                                                                                                  \
- (void)setStencilStoreAction:(MTLStoreAction)storeAction                                          \
{                                                                                                  \
	_enc->put(RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION,                                             \
	          RgfxOpSetStoreAction{.store_action = static_cast<uint64_t>(storeAction)});           \
}                                                                                                  \
/* The host's stores have no options, so nothing of them is sent. */                               \
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions                       \
                           atIndex:(NSUInteger)colorAttachmentIndex                                \
{                                                                                                  \
}                                                                                                  \
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions                     \
{                                                                                                  \
}                                                                                                  \
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions                       \
{                                                                                                  \
}

// The bindings the vertex, fragment and tile stages set alike, by the ops of `STAGE`: buffers,
// textures and samplers by range, a sampler, and a buffer's new offset. A stage's textures over
// IOSurfaces are noted in `surfaces` (null: none is, as the tile stage's never draw). The object and
// mesh stages, which the host may not make, have their own.
#define RGFX_STAGE_BINDINGS(Stage, STAGE, surfaces)                                                \
- (void)set##Stage##BufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index                      \
{                                                                                                  \
	_enc->put(RGFX_OP_RENDER_SET_##STAGE##_BUFFER_OFFSET,                                          \
	          RgfxOpSetBufferOffset{.offset = offset, .index = index});                            \
}                                                                                                  \
- (void)set##Stage##Buffers:(const id<MTLBuffer> __nullable [__nonnull])buffers                    \
                    offsets:(const NSUInteger *)offsets                                            \
                  withRange:(NSRange)range                                                         \
{                                                                                                  \
	rgfxSetBuffers(_enc, RGFX_OP_RENDER_SET_##STAGE##_BUFFERS, buffers, offsets, range);           \
}                                                                                                  \
- (void)set##Stage##Textures:(const id<MTLTexture> __nullable [__nonnull])textures                 \
                   withRange:(NSRange)range                                                        \
{                                                                                                  \
	rgfxSetTextures(_enc, RGFX_OP_RENDER_SET_##STAGE##_TEXTURES, surfaces, textures, range);       \
}                                                                                                  \
- (void)set##Stage##SamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index            \
{                                                                                                  \
	rgfxSetSampler(_enc, RGFX_OP_RENDER_SET_##STAGE##_SAMPLER_STATES, sampler, index);             \
}                                                                                                  \
- (void)set##Stage##SamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers       \
                        withRange:(NSRange)range                                                   \
{                                                                                                  \
	rgfxSetSamplers(_enc, RGFX_OP_RENDER_SET_##STAGE##_SAMPLER_STATES, samplers, range);           \
}                                                                                                  \
- (void)set##Stage##SamplerState:(id<MTLSamplerState>)sampler                                      \
                     lodMinClamp:(float)lodMinClamp                                                \
                     lodMaxClamp:(float)lodMaxClamp                                                \
                         atIndex:(NSUInteger)index                                                 \
{                                                                                                  \
	rgfxSetClampedSampler(_enc, RGFX_OP_RENDER_SET_##STAGE##_SAMPLER_STATES_LOD_CLAMPS, sampler,   \
	                      lodMinClamp, lodMaxClamp, index);                                        \
}                                                                                                  \
- (void)set##Stage##SamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers       \
                     lodMinClamps:(const float *)lodMinClamps                                      \
                     lodMaxClamps:(const float *)lodMaxClamps                                      \
                        withRange:(NSRange)range                                                   \
{                                                                                                  \
	rgfxSetClampedSamplers(_enc, RGFX_OP_RENDER_SET_##STAGE##_SAMPLER_STATES_LOD_CLAMPS, samplers, \
	                       lodMinClamps, lodMaxClamps, range);                                     \
}

// Ends a member of the object or mesh stage where the host makes no mesh pipeline (`_meshes`):
// it does nothing, and logs that it is unsupported where `asks`.
#define RGFX_UNSUPPORTED_WITHOUT_MESHES(asks)                                                      \
	do {                                                                                           \
		if (!_meshes) {                                                                            \
			if (asks)                                                                              \
				RGFX_UNSUPPORTED(kNoMeshes);                                                       \
			return;                                                                                \
		}                                                                                          \
	} while (0)

@implementation RgfxRenderCommandEncoder {
	// A parallel pass's sub-encoder's own stream, which the pass joins into its command buffer's
	// at its end (RgfxEncoder::SegmentOf); null for an encoder of its own pass.
	std::unique_ptr<RgfxEncoder> _segment;
	BOOL _emitEnd;
	id _pipeline; // the last pipeline set, whose functions' arguments are below
	std::shared_ptr<RgfxUploadArena> _uploads; // the command buffer's, for inline bytes
	RgfxUploadCursor _uploadCursor;              // the run of it this encoder fills
	NSUInteger _tileWidth, _tileHeight;          // the pass descriptor's tile size
	RgfxSurfaceBindings _vertexSurfaces;         // the textures over IOSurfaces bound, by stage
	RgfxSurfaceBindings _fragmentSurfaces;
	RgfxSurfaceBindings _objectSurfaces;
	RgfxSurfaceBindings _meshSurfaces;
	// The pipeline's functions' arguments, by stage, borrowed from `_pipeline`, which holds them.
	RgfxStageArguments _air;
	// The vertex buffers bound that may be drawn from a copy (RgfxMayDrawCopy), borrowed, and a bit
	// for each one's index.
	uint32_t _drawnSlots;
	__unsafe_unretained RgfxBuffer *_drawn[32];
	// Whether the host makes mesh pipelines, so the object and mesh stages' commands are sent.
	BOOL _meshes;
	// Whether its pass is in OpenGL's mode, where a restart that is not enabled is off.
	BOOL _openGLPass;
	// The restart the encoder's indexed draws have: the op last sent, or a new encoder's.
	BOOL _restartEnabled;
	NSUInteger _restartIndex;
	// PASSES IN PARTS: the bytes of its buffer's stream from which a draw looks whether to cut the
	// pass, the last value where none is to, and the surfaces the pass draws to, borrowed, as its
	// buffer keeps their textures.
	uint64_t _cutAt;
	IOSurfaceRef _drawnSurfaces[kRgfxPassColors + 2];
	size_t _drawnSurfaceCount;
}

// The ops a part has at the least, and how many more a pass that may not be cut yet gathers before
// it looks again. A long OpenGL frame has some hundred KB of them, a short one is under the first.
static constexpr uint64_t kCutOps = 32 * 1024;
static constexpr uint64_t kCutLook = 8 * 1024;

- (nullable const char *)rgfxCutsPass:(MTLRenderPassDescriptor *)d
{
	const auto refuses = [self](MTLRenderPassAttachmentDescriptor *a) -> const char * {
		const id<MTLTexture> t = a.texture;
		if (t == nil)
			return nullptr;
		if (a.resolveTexture != nil)
			return "an attachment resolves";
		if (t.storageMode == MTLStorageModeMemoryless)
			return "an attachment is in no memory";
		if ([(id)t respondsToSelector:@selector(canGenerateMipmapLevels)] &&
		    [(id<RgfxMipmapLevels>)t canGenerateMipmapLevels])
			return "the CPU may fill an attachment's levels";
		if (const IOSurfaceRef surface = t.iosurface)
			_drawnSurfaces[_drawnSurfaceCount++] = surface;
		return nullptr;
	};
	const auto colors = RgfxEntriesOf(d.colorAttachments);
	for (uint32_t i = 0; i < kRgfxPassColors; i++) {
		if (const char *why = refuses(colors[i]))
			return why;
	}
	if (const char *why = refuses(d.depthAttachment))
		return why;
	if (const char *why = refuses(d.stencilAttachment))
		return why;
	_cutAt = std::max(kCutOps, _enc->streamBytes() + kCutLook);
	return nullptr;
}

// Before a draw, from `_cutAt` on: the ops so far go to the host where they may.
- (void)rgfxCutPass
{
	_cutAt = _enc->streamBytes() + kCutLook;
	RgfxCmdBuffer *cb = (RgfxCmdBuffer *)_commandBufferHold;
	if (![cb rgfxPartRunsNow])
		return;
	for (size_t i = 0; i < _drawnSurfaceCount; i++) {
		if (IOSurfaceIsInUse(_drawnSurfaces[i]))
			return;
	}
	[self rgfxEndUploads];
	if (const char *why = [cb rgfxCutPass]) {
		_cutAt = UINT64_MAX;
		[cb rgfxCutsNoPassFor:why];
		return;
	}
	[self rgfxGoesOnIn:[cb rgfxBuilder] uploads:[cb rgfxUploads]];
	_cutAt = _enc->streamBytes() + kCutOps;
	static char site;
	if (rgfxLogFirst(&site))
		rgfxLogLine(@"RGFX: an OpenGL pass goes to the host in parts");
}

- (void)rgfxEndUploads
{
	_uploads->release(_uploadCursor);
}

- (void)rgfxGoesOnIn:(RgfxEncoder *)enc uploads:(const std::shared_ptr<RgfxUploadArena> &)uploads
{
	_enc = enc;
	_uploads = uploads;
}

// The vertex buffers of `slots` that may be drawn from a copy, no more: their draws may write them.
- (void)rgfxEndDrawCopiesAt:(uint32_t)slots
{
	for (uint32_t left = slots & _drawnSlots; left != 0; left &= left - 1)
		RgfxEndDrawCopies(_drawn[__builtin_ctz(left)]);
	_drawnSlots &= ~slots;
}

- (void)rgfxNoteDrawWrites
{
	if (__builtin_expect(_enc->streamBytes() >= _cutAt, 0))
		[self rgfxCutPass];
	if (__builtin_expect((_drawnSlots & _air.vertexMayWrite) != 0, 0))
		[self rgfxEndDrawCopiesAt:_air.vertexMayWrite];
	_vertexSurfaces.noteWrites(_enc, _air.vertex);
	_fragmentSurfaces.noteWrites(_enc, _air.fragment);
	_objectSurfaces.noteWrites(_enc, _air.object);
	_meshSurfaces.noteWrites(_enc, _air.mesh);
}

- (void)rgfxNoteIndirectWrites
{
	// The commands of an indirect command buffer have pipelines of their own.
	if (__builtin_expect(_drawnSlots != 0, 0))
		[self rgfxEndDrawCopiesAt:UINT32_MAX];
	_vertexSurfaces.noteIndirectWrites(_enc);
	_fragmentSurfaces.noteIndirectWrites(_enc);
	_objectSurfaces.noteIndirectWrites(_enc);
	_meshSurfaces.noteIndirectWrites(_enc);
}

- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads
{
	_uploads = std::move(uploads);
}

- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height
{
	_tileWidth = width;
	_tileHeight = height;
}

- (void)rgfxSetOpenGLPass:(BOOL)openGL
{
	_openGLPass = openGL;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                        emitEnd:(BOOL)emitEnd
                         device:(id<MTLDevice>)device
{
	self = [super initWithEncoder:enc device:device];
	if (self) {
		_emitEnd = emitEnd;
		_meshes = [(id)device respondsToSelector:@selector(rgfxMakesMeshPipelines)] &&
		          [(id<RgfxMeshPipelineDevice>)device rgfxMakesMeshPipelines];
		_restartIndex = kRgfxRestartAtAllOnes;
		_cutAt = UINT64_MAX;
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	[self rgfxHoldCommandBuffer:commandBuffer];
	// A parallel pass's sub-encoder is of its pass, which is the buffer's encoder.
	if (_emitEnd)
		_info = [(RgfxCmdBuffer *)commandBuffer rgfxNewEncoderInfo];
}

- (void)rgfxAdoptSegment:(std::unique_ptr<RgfxEncoder>)segment
{
	_segment = std::move(segment);
	_enc = _segment.get();
}

RGFX_ANSWERS(RgfxEncoder *, rgfxSegment, _segment.get())

- (void)endEncoding
{
	if (_emitEnd) {
		_enc->endEncoder();
	}
	_vertexSurfaces.clear();
	_fragmentSurfaces.clear();
	_objectSurfaces.clear();
	_meshSurfaces.clear();
	// What is left of its run of the inline bytes' chunk, for the buffer's next encoder.
	if (_uploads != nullptr)
		_uploads->release(_uploadCursor);
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	[self rgfxHoldCommandBuffer:nil];
}

// --- state -------------------------------------------------------------------

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState
{
	if (pipelineState != _pipeline) {
		_pipeline = pipelineState;
		rgfxNoteCompile(_enc, pipelineState);
		if ([(id)pipelineState isKindOfClass:[RgfxRenderPipelineState class]])
			_air = [(RgfxRenderPipelineState *)pipelineState rgfxStageArguments];
		else
			_air = {};
		_vertexSurfaces.pipelineChanged();
		_fragmentSurfaces.pipelineChanged();
		_objectSurfaces.pipelineChanged();
		_meshSurfaces.pipelineChanged();
	}
	_enc->put(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
	          RgfxOpSetPipelineState{.pipeline_obj_id = rgfxNamed(_enc, pipelineState)});
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState
{
	_enc->put(RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE,
	          RgfxOpSetDepthStencilState{
	              .depth_stencil_state_obj_id = rgfxNamed(_enc, depthStencilState)});
}
- (void)setViewport:(MTLViewport)viewport
{
	_enc->renderSetViewport(viewport.originX, viewport.originY, viewport.width, viewport.height,
	                        viewport.znear, viewport.zfar);
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count
{
	RgfxBindingScratch<RgfxOpViewport> scratch;
	auto *elems = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		elems[i].origin_x_bits = f64bits(viewports[i].originX);
		elems[i].origin_y_bits = f64bits(viewports[i].originY);
		elems[i].width_bits = f64bits(viewports[i].width);
		elems[i].height_bits = f64bits(viewports[i].height);
		elems[i].znear_bits = f64bits(viewports[i].znear);
		elems[i].zfar_bits = f64bits(viewports[i].zfar);
	}
	_enc->renderSetViewports(elems, static_cast<uint32_t>(count));
}
- (void)setScissorRect:(MTLScissorRect)rect
{
	_enc->put(RGFX_OP_RENDER_SET_SCISSOR_RECT,
	          RgfxOpScissorRect{.x = rect.x, .y = rect.y, .width = rect.width,
	                            .height = rect.height});
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count
{
	RgfxBindingScratch<RgfxOpScissorRect> scratch;
	auto *elems = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		elems[i].x = scissorRects[i].x;
		elems[i].y = scissorRects[i].y;
		elems[i].width = scissorRects[i].width;
		elems[i].height = scissorRects[i].height;
	}
	_enc->renderSetScissorRects(elems,
	                            static_cast<uint32_t>(count));
}
- (void)setCullMode:(MTLCullMode)cullMode
{
	_enc->put(RGFX_OP_RENDER_SET_CULL_MODE,
	          RgfxOpSetCullMode{.cull_mode = static_cast<uint64_t>(cullMode)});
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding
{
	_enc->put(RGFX_OP_RENDER_SET_FRONT_FACING_WINDING,
	          RgfxOpSetFrontFacingWinding{
	              .front_facing_winding = static_cast<uint64_t>(frontFacingWinding)});
}
- (void)setDepthCleared
{
}
- (void)setStencilCleared
{
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode
{
	_enc->put(RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE,
	          RgfxOpSetTriangleFillMode{.fill_mode = static_cast<uint64_t>(fillMode)});
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode
{
	_enc->put(RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI,
	          RgfxOpSetMode{.mode = static_cast<uint64_t>(depthClipMode)});
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
	_enc->renderSetDepthBias(depthBias, slopeScale, clamp);
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha
{
	_enc->renderSetBlendColor(red, green, blue, alpha);
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue
{
	_enc->put(RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE,
	          RgfxOpSetStencilFrontReferenceValue{.front_reference_value = referenceValue,
	                                              .back_reference_value = referenceValue});
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue
{
	_enc->put(RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE,
	          RgfxOpSetStencilFrontReferenceValue{.front_reference_value = frontReferenceValue,
	                                              .back_reference_value = backReferenceValue});
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset
{
	_enc->put(RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
	          RgfxOpSetVisibilityResultMode{.mode = static_cast<uint64_t>(mode), .offset = offset});
}
- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings
{
	uint32_t n = viewMappings != nullptr ? static_cast<uint32_t>(count) : 0;
	RgfxBindingScratch<RgfxViewMapping> scratch;
	auto *elems = scratch.forCount(n);
	for (uint32_t i = 0; i < n; i++) {
		elems[i].viewport_array_index_offset = viewMappings[i].viewportArrayIndexOffset;
		elems[i].render_target_array_index_offset = viewMappings[i].renderTargetArrayIndexOffset;
	}
	_enc->renderSetVertexAmplificationCount(elems, n);
}

// --- store actions -----------------------------------------------------------

RGFX_STORE_ACTIONS

// --- vertex bindings ---------------------------------------------------------

RGFX_STAGE_BINDINGS(Vertex, VERTEX, &_vertexSurfaces)
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	// A buffer that may be drawn from a copy is read here, and its draws tell which write it
	// (rgfxNoteDrawWrites). An index past the 32 draws from no copy.
	const bool copies = RgfxMayDrawCopy(buffer) && index < 32;
	const uint64_t at = copies ? _enc->streamBytes() : 0;
	_enc->put(RGFX_OP_RENDER_SET_VERTEX_BUFFER,
	          RgfxOpSetBuffer{.buffer_obj_id = copies ? rgfxReads(_enc, buffer) : rgfxBinds(_enc, buffer),
	                          .offset = offset, .index = index});
	if (copies) {
		_drawnSlots |= 1u << index;
		_drawn[index] = (RgfxBuffer *)buffer;
		RgfxNoteDrawn(*_enc, _drawn[index],
		              at + RGFX_OP_BODY_OFFSET + offsetof(RgfxOpSetBuffer, buffer_obj_id));
	} else if (index < 32) {
		_drawnSlots &= ~(1u << index);
	}
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	RgfxBufferStrideBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	e.stride = stride;
	_enc->setBindings(RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES, index, &e, 1);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                 offsets:(const NSUInteger *)offsets
        attributeStrides:(const NSUInteger *)strides
               withRange:(NSRange)range
{
	rgfxSetStridedBuffers(_enc, RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES, buffers,
	                      offsets, strides, range);
}
- (void)setVertexBufferOffset:(NSUInteger)offset
              attributeStride:(NSUInteger)stride
                      atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE,
	          RgfxOpSetBufferOffsetStride{.offset = offset, .stride = stride, .index = index});
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	rgfxSetTexture(_enc, RGFX_OP_RENDER_SET_VERTEX_TEXTURES, &_vertexSurfaces, texture, index);
}

// --- fragment bindings -------------------------------------------------------

RGFX_STAGE_BINDINGS(Fragment, FRAGMENT, &_fragmentSurfaces)
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_RENDER_SET_FRAGMENT_BUFFER,
	          RgfxOpSetBuffer{.buffer_obj_id = rgfxBinds(_enc, buffer), .offset = offset,
	                          .index = index});
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	bool overSurface = false;
	const uint64_t obj = rgfxBinds(_enc, texture, &overSurface);
	_fragmentSurfaces.bind(index, texture, overSurface);
	_enc->put(RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
	          RgfxOpSetTexture{.texture_obj_id = obj, .index = index});
}

// --- tile bindings -----------------------------------------------------------

RGFX_STAGE_BINDINGS(Tile, TILE, nullptr)
- (void)setTileBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	rgfxSetBuffer(_enc, RGFX_OP_RENDER_SET_TILE_BUFFERS, buffer, offset, index);
}
- (void)setTileTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	rgfxSetTexture(_enc, RGFX_OP_RENDER_SET_TILE_TEXTURES, nullptr, texture, index);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length
                            offset:(NSUInteger)offset
                           atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH,
	          RgfxOpSetThreadgroupMemoryLength{.length = length, .offset = offset, .index = index});
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile
{
	_enc->put(RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE,
	          RgfxOpDispatchThreadsPerTile{.width = threadsPerTile.width,
	                                       .height = threadsPerTile.height,
	                                       .depth = threadsPerTile.depth});
}

// --- tessellation ------------------------------------------------------------

- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride
{
	_enc->put(RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER,
	          RgfxOpSetTessellationFactorBuffer{.buffer_obj_id = rgfxReads(_enc, buffer),
	                                            .offset = offset,
	                                            .instance_stride = instanceStride});
}
- (void)setTessellationFactorScale:(float)scale
{
	_enc->renderSetTessellationFactorScale(scale);
}

// --- draws -------------------------------------------------------------------

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PRIMITIVES,
	          RgfxOpDrawPrimitives{.primitive_type = static_cast<uint64_t>(primitiveType),
	                               .vertex_start = vertexStart, .vertex_count = vertexCount});
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES,
	          RgfxOpDrawPrimitivesInstances{.primitive_type = static_cast<uint64_t>(primitiveType),
	                                        .vertex_start = vertexStart,
	                                        .vertex_count = vertexCount,
	                                        .instance_count = instanceCount});
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE,
	          RgfxOpDrawPrimitivesBase{.primitive_type = static_cast<uint64_t>(primitiveType),
	                                   .vertex_start = vertexStart, .vertex_count = vertexCount,
	                                   .instance_count = instanceCount,
	                                   .base_instance = baseInstance});
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT,
	          RgfxOpDrawPrimitivesIndirect{
	              .primitive_type = static_cast<uint64_t>(primitiveType),
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
{
	[self rgfxNoteDrawWrites];
	rgfxNoteIndices(_enc, indexBuffer, offsetof(RgfxOpDrawIndexedPrimitives, index_buffer_obj_id));
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
	          RgfxOpDrawIndexedPrimitives{.primitive_type = static_cast<uint64_t>(primitiveType),
	                                      .index_count = indexCount,
	                                      .index_type = static_cast<uint64_t>(indexType),
	                                      .index_buffer_obj_id = rgfxReads(_enc, indexBuffer),
	                                      .index_buffer_offset = indexBufferOffset});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
{
	[self rgfxNoteDrawWrites];
	rgfxNoteIndices(_enc, indexBuffer, offsetof(RgfxOpDrawIndexedPrimitivesInstances, index_buffer_obj_id));
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES,
	          RgfxOpDrawIndexedPrimitivesInstances{
	              .primitive_type = static_cast<uint64_t>(primitiveType), .index_count = indexCount,
	              .index_type = static_cast<uint64_t>(indexType),
	              .index_buffer_obj_id = rgfxReads(_enc, indexBuffer),
	              .index_buffer_offset = indexBufferOffset, .instance_count = instanceCount});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	rgfxNoteIndices(_enc, indexBuffer, offsetof(RgfxOpDrawIndexedPrimitivesBase, index_buffer_obj_id));
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE,
	          RgfxOpDrawIndexedPrimitivesBase{
	              .primitive_type = static_cast<uint64_t>(primitiveType), .index_count = indexCount,
	              .index_type = static_cast<uint64_t>(indexType),
	              .index_buffer_obj_id = rgfxReads(_enc, indexBuffer),
	              .index_buffer_offset = indexBufferOffset, .instance_count = instanceCount,
	              .base_vertex = static_cast<int64_t>(baseVertex), .base_instance = baseInstance});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT,
	          RgfxOpDrawIndexedPrimitivesIndirect{
	              .primitive_type = static_cast<uint64_t>(primitiveType),
	              .index_type = static_cast<uint64_t>(indexType),
	              .index_buffer_obj_id = rgfxReads(_enc, indexBuffer),
	              .index_buffer_offset = indexBufferOffset,
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}

// --- patches -----------------------------------------------------------------

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PATCHES,
	          RgfxOpDrawPatches{.number_of_patch_control_points = numberOfPatchControlPoints,
	                            .patch_start = patchStart, .patch_count = patchCount,
	                            .patch_index_buffer_obj_id = rgfxReads(_enc, patchIndexBuffer),
	                            .patch_index_buffer_offset = patchIndexBufferOffset,
	                            .instance_count = instanceCount, .base_instance = baseInstance});
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
            indirectBuffer:(id<MTLBuffer>)indirectBuffer
      indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT,
	          RgfxOpDrawPatchesIndirect{
	              .number_of_patch_control_points = numberOfPatchControlPoints,
	              .patch_index_buffer_obj_id = rgfxReads(_enc, patchIndexBuffer),
	              .patch_index_buffer_offset = patchIndexBufferOffset,
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                     patchStart:(NSUInteger)patchStart
                     patchCount:(NSUInteger)patchCount
               patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
         patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
  controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                  instanceCount:(NSUInteger)instanceCount
                   baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PATCHES,
	          RgfxOpDrawIndexedPatches{
	              .number_of_patch_control_points = numberOfPatchControlPoints,
	              .patch_start = patchStart, .patch_count = patchCount,
	              .patch_index_buffer_obj_id = rgfxReads(_enc, patchIndexBuffer),
	              .patch_index_buffer_offset = patchIndexBufferOffset,
	              .control_point_index_buffer_obj_id = rgfxReads(_enc, controlPointIndexBuffer),
	              .control_point_index_buffer_offset = controlPointIndexBufferOffset,
	              .instance_count = instanceCount, .base_instance = baseInstance});
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
               patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
         patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
  controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                 indirectBuffer:(id<MTLBuffer>)indirectBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->put(RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT,
	          RgfxOpDrawIndexedPatchesIndirect{
	              .number_of_patch_control_points = numberOfPatchControlPoints,
	              .patch_index_buffer_obj_id = rgfxReads(_enc, patchIndexBuffer),
	              .patch_index_buffer_offset = patchIndexBufferOffset,
	              .control_point_index_buffer_obj_id = rgfxReads(_enc, controlPointIndexBuffer),
	              .control_point_index_buffer_offset = controlPointIndexBufferOffset,
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}

// --- fences / residency / ICB ------------------------------------------------

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages
{
	_enc->put(RGFX_OP_RENDER_UPDATE_FENCE,
	          RgfxOpFenceStages{.fence_obj_id = rgfxNamed(_enc, fence),
	                            .stages = static_cast<uint64_t>(stages)});
}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages
{
	_enc->put(RGFX_OP_RENDER_WAIT_FOR_FENCE,
	          RgfxOpFenceStages{.fence_obj_id = rgfxNamed(_enc, fence),
	                            .stages = static_cast<uint64_t>(stages)});
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
	RgfxResourceBinding e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	if (auto kind = rgfxResidency(_enc, resource, usage);
	    kind != RgfxSurfaceBindings::Residency::None) {
		_vertexSurfaces.resident(resource, kind);
		_fragmentSurfaces.resident(resource, kind);
		_objectSurfaces.resident(resource, kind);
		_meshSurfaces.resident(resource, kind);
	}
	_enc->renderUseResources(&e, 1, static_cast<uint64_t>(usage));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
	RgfxBindingScratch<RgfxResourceBinding> scratch;
	auto *r = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		if (auto kind = rgfxResidency(_enc, resources[i], usage);
		    kind != RgfxSurfaceBindings::Residency::None) {
			_vertexSurfaces.resident(resources[i], kind);
			_fragmentSurfaces.resident(resources[i], kind);
			_objectSurfaces.resident(resources[i], kind);
			_meshSurfaces.resident(resources[i], kind);
		}
	}
	_enc->renderUseResources(r, static_cast<uint32_t>(count),
	                         static_cast<uint64_t>(usage));
}
- (void)useResource:(id<MTLResource>)resource
              usage:(MTLResourceUsage)usage
             stages:(MTLRenderStages)stages
{
	RgfxResourceBinding e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	if (auto kind = rgfxResidency(_enc, resource, usage);
	    kind != RgfxSurfaceBindings::Residency::None) {
		if (stages & MTLRenderStageVertex)
			_vertexSurfaces.resident(resource, kind);
		if (stages & MTLRenderStageFragment)
			_fragmentSurfaces.resident(resource, kind);
		if (stages & MTLRenderStageObject)
			_objectSurfaces.resident(resource, kind);
		if (stages & MTLRenderStageMesh)
			_meshSurfaces.resident(resource, kind);
	}
	_enc->renderUseResourcesStages(&e, 1, static_cast<uint64_t>(usage),
	                               static_cast<uint64_t>(stages));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages
{
	RgfxBindingScratch<RgfxResourceBinding> scratch;
	auto *r = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		if (auto kind = rgfxResidency(_enc, resources[i], usage);
		    kind != RgfxSurfaceBindings::Residency::None) {
			if (stages & MTLRenderStageVertex)
				_vertexSurfaces.resident(resources[i], kind);
			if (stages & MTLRenderStageFragment)
				_fragmentSurfaces.resident(resources[i], kind);
			if (stages & MTLRenderStageObject)
				_objectSurfaces.resident(resources[i], kind);
			if (stages & MTLRenderStageMesh)
				_meshSurfaces.resident(resources[i], kind);
		}
	}
	_enc->renderUseResourcesStages(r, static_cast<uint32_t>(count),
	                               static_cast<uint64_t>(usage), static_cast<uint64_t>(stages));
}
- (void)useHeap:(id<MTLHeap>)heap
{
	RgfxHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->renderUseHeaps(&e, 1);
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps count:(NSUInteger)count
{
	RgfxBindingScratch<RgfxHeapBinding> scratch;
	auto *h = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->renderUseHeaps(h, static_cast<uint32_t>(count));
}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages
{
	RgfxHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->renderUseHeapsStages(&e, 1, static_cast<uint64_t>(stages));
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps
           count:(NSUInteger)count
          stages:(MTLRenderStages)stages
{
	RgfxBindingScratch<RgfxHeapBinding> scratch;
	auto *h = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->renderUseHeapsStages(h, static_cast<uint32_t>(count),
	                           static_cast<uint64_t>(stages));
}
// The range within the buffer's commands (RgfxIcbClamp): past its size a Mac draws part of it,
// faults or draws nothing, and the lane draws the commands it has.
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange
{
	executionRange = RgfxIcbClamp(indirectCommandBuffer, executionRange);
	[self rgfxNoteIndirectWrites];
	_enc->noteCompile(nullptr);
	_enc->put(RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
	          RgfxOpExecuteCommandsInBuffer{
	              .indirect_command_buffer_obj_id = rgfxNamed(_enc, indirectCommandBuffer),
	              .range_location = executionRange.location,
	              .range_length = executionRange.length});
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteIndirectWrites];
	_enc->noteCompile(nullptr);
	_enc->put(RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
	          RgfxOpExecuteCommandsIndirect{
	              .indirect_command_buffer_obj_id = rgfxNamed(_enc, indirectCommandbuffer),
	              .indirect_range_buffer_obj_id = rgfxReads(_enc, indirectRangeBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}

// --- inline bytes ------------------------------------------------------------
// The wire carries no inline constant data: the bytes go to an upload chunk of the command
// buffer's (RgfxUploads.h), which is bound as a buffer at their offset there.

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		_enc->put(RGFX_OP_RENDER_SET_VERTEX_BUFFER,
		          RgfxOpSetBuffer{.buffer_obj_id = rgfxBinds(_enc, buffer), .offset = offset,
		                          .index = index});
}
- (void)setVertexBytes:(const void *)bytes
                length:(NSUInteger)length
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		[self setVertexBuffer:buffer offset:offset attributeStride:stride atIndex:index];
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		_enc->put(RGFX_OP_RENDER_SET_FRAGMENT_BUFFER,
		          RgfxOpSetBuffer{.buffer_obj_id = rgfxBinds(_enc, buffer), .offset = offset,
		                          .index = index});
}
- (void)setTileBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		[self setTileBuffer:buffer offset:offset atIndex:index];
}

// --- barriers ------------------------------------------------------------------

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before
{
	_enc->put(RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE,
	          RgfxOpMemoryBarrierWithScope{.scope = static_cast<uint64_t>(scope),
	                                       .after = static_cast<uint64_t>(after),
	                                       .before = static_cast<uint64_t>(before)});
}

// The resources by name, where the host takes them so. Elsewhere the barrier covers the scope of
// every kind among `resources` (buffers; textures, which also covers them as render targets), a
// superset of the resources, so everything that waited on them still waits; but a draw behind it
// that reads what its pass renders through a copy is refused, whichever texture was named.
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull[__nonnull])resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before
{
	if (_enc->barrierResources()) {
		RgfxBindingScratch<RgfxResourceBinding> scratch;
		auto *r = scratch.forCount(count);
		for (NSUInteger i = 0; i < count; i++) {
			r[i].obj_id = rgfxNamed(_enc, resources[i]);
			r[i].kind = rgfxResourceKind(resources[i]);
		}
		if (count != 0)
			_enc->renderMemoryBarrierResources(r, static_cast<uint32_t>(count),
			                                   static_cast<uint64_t>(after),
			                                   static_cast<uint64_t>(before));
		return;
	}
	MTLBarrierScope scope = 0;
	for (NSUInteger i = 0; i < count; i++) {
		if (rgfxResourceKind(resources[i]) == RGFX_RESOURCE_KIND_TEXTURE)
			scope |= MTLBarrierScopeTextures | MTLBarrierScopeRenderTargets;
		else
			scope |= MTLBarrierScopeBuffers;
	}
	if (scope != 0)
		[self memoryBarrierWithScope:scope afterStages:after beforeStages:before];
}

// What the deprecated texture barrier is: the render targets' writes before later fragment reads.
- (void)textureBarrier
{
	[self memoryBarrierWithScope:MTLBarrierScopeRenderTargets
	                 afterStages:MTLRenderStageFragment
	                beforeStages:MTLRenderStageFragment];
}

// --- the pass's tile size --------------------------------------------------------
// The pass descriptor's, where it named one; where it left the choice to the device, which
// size the host GPU picks is not on the wire: answered 0 and logged.

- (NSUInteger)tileWidth
{
	if (_tileWidth == 0)
		RGFX_UNSUPPORTED("the device's own tile size (no host query on the wire)");
	return _tileWidth;
}
- (NSUInteger)tileHeight
{
	if (_tileHeight == 0)
		RGFX_UNSUPPORTED("the device's own tile size (no host query on the wire)");
	return _tileHeight;
}

// --- unsupported: the device answers NO for these features -----------------------
// A nil or default argument asks for nothing, so it is exact; any other is logged and dropped.

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound
{
	if (minBound != 0.0f || maxBound != 1.0f)
		RGFX_UNSUPPORTED("depth bounds testing (no op on the wire)");
}
- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping
{
	if (mapping != nil)
		RGFX_UNSUPPORTED("color attachment mapping (no op on the wire)");
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}

// --- mesh shading ----------------------------------------------------------------------------
// The object and mesh stages' bindings and the mesh draws, where the host makes mesh pipelines
// (RGFX_FEATURE_MESH_PIPELINES; `_meshes`). Where it makes none, no mesh pipeline can be made
// (newRenderPipelineStateWithMeshDescriptor: refuses), so these draw nothing, and a host without
// the feature is sent none of them. A mesh draw notes the writes of the object, mesh and fragment
// stages' bound IOSurface textures, as a vertex draw notes its stages' (rgfxNoteDrawWrites).

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	[self rgfxNoteDrawWrites];
	const uint64_t grid[3] = {threadgroupsPerGrid.width, threadgroupsPerGrid.height,
	                          threadgroupsPerGrid.depth};
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreadgroups(grid, object, mesh);
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	[self rgfxNoteDrawWrites];
	const uint64_t grid[3] = {threadsPerGrid.width, threadsPerGrid.height, threadsPerGrid.depth};
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreads(grid, object, mesh);
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	[self rgfxNoteDrawWrites];
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreadgroupsIndirect(rgfxReads(_enc, indirectBuffer), indirectBufferOffset,
	                                         object, mesh);
}

- (void)setObjectBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(buffer != nil);
	rgfxSetBuffer(_enc, RGFX_OP_RENDER_SET_OBJECT_BUFFERS, buffer, offset, index);
}
- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	_enc->put(RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET,
	          RgfxOpSetBufferOffset{.offset = offset, .index = index});
}
- (void)setObjectBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
                offsets:(const NSUInteger[__nonnull])offsets
              withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetBuffers(_enc, RGFX_OP_RENDER_SET_OBJECT_BUFFERS, buffers, offsets, range);
}
- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		[self setObjectBuffer:buffer offset:offset atIndex:index];
}
- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(sampler != nil);
	rgfxSetSampler(_enc, RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES, sampler, index);
}
- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(sampler != nil);
	rgfxSetClampedSampler(_enc, RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS, sampler,
	                      lodMinClamp, lodMaxClamp, index);
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                  lodMinClamps:(const float[__nonnull])lodMinClamps
                  lodMaxClamps:(const float[__nonnull])lodMaxClamps
                     withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetClampedSamplers(_enc, RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS, samplers,
	                       lodMinClamps, lodMaxClamps, range);
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                     withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetSamplers(_enc, RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES, samplers, range);
}
- (void)setObjectTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(texture != nil);
	rgfxSetTexture(_enc, RGFX_OP_RENDER_SET_OBJECT_TEXTURES, &_objectSurfaces, texture, index);
}
- (void)setObjectTextures:(const id<MTLTexture> __nullable[__nonnull])textures withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetTextures(_enc, RGFX_OP_RENDER_SET_OBJECT_TEXTURES, &_objectSurfaces, textures, range);
}
- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(buffer != nil);
	rgfxSetBuffer(_enc, RGFX_OP_RENDER_SET_MESH_BUFFERS, buffer, offset, index);
}
- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	_enc->put(RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET,
	          RgfxOpSetBufferOffset{.offset = offset, .index = index});
}
- (void)setMeshBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
                offsets:(const NSUInteger[__nonnull])offsets
              withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetBuffers(_enc, RGFX_OP_RENDER_SET_MESH_BUFFERS, buffers, offsets, range);
}
- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		[self setMeshBuffer:buffer offset:offset atIndex:index];
}
- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(sampler != nil);
	rgfxSetSampler(_enc, RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES, sampler, index);
}
- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(sampler != nil);
	rgfxSetClampedSampler(_enc, RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS, sampler,
	                      lodMinClamp, lodMaxClamp, index);
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                  lodMinClamps:(const float[__nonnull])lodMinClamps
                  lodMaxClamps:(const float[__nonnull])lodMaxClamps
                     withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetClampedSamplers(_enc, RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS, samplers,
	                       lodMinClamps, lodMaxClamps, range);
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                     withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetSamplers(_enc, RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES, samplers, range);
}
- (void)setMeshTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(texture != nil);
	rgfxSetTexture(_enc, RGFX_OP_RENDER_SET_MESH_TEXTURES, &_meshSurfaces, texture, index);
}
- (void)setMeshTextures:(const id<MTLTexture> __nullable[__nonnull])textures withRange:(NSRange)range
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(range.length != 0);
	rgfxSetTextures(_enc, RGFX_OP_RENDER_SET_MESH_TEXTURES, &_meshSurfaces, textures, range);
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	RGFX_UNSUPPORTED_WITHOUT_MESHES(true);
	_enc->put(RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH,
	          RgfxOpSetThreadgroupLength{.length = length, .index = index});
}

- (void)rgfxSetMeshPipelines:(BOOL)meshes
{
	_meshes = meshes;
}

// Ray tracing and function tables: the device makes no acceleration structure or intersection
// function table, so only nil reaches those, and carries no visible function table for a render
// stage (a compute pipeline's are RgfxFunctionTable.h's).
- (void)setVertexAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setFragmentAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setTileAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setTileVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}

// --- MTLRenderCommandEncoderSPI -----------------------------------------------------------
// The members of Metal's render-encoder SPI that the AMD 5300M's and the Intel 630's encoders both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// The object and mesh stages' acceleration structures and function tables, as the vertex,
// fragment and tile stages' (above): none bound is nothing to carry out.
- (void)setObjectAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                         atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                            withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                       withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setMeshAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}

// The depth clip mode, as setDepthClipMode: sets it: Metal's IOAccel encoder sends itself that
// (MTLIOAccelRenderCommandEncoder, macOS 27.0.1).
- (void)setDepthClipModeSPI:(MTLDepthClipMode)depthClipMode
{
	[self setDepthClipMode:depthClipMode];
}

// NO, as Metal's IOAccel encoder answers (MTLIOAccelRenderCommandEncoder, macOS
// 27.0.1).
RGFX_ANSWERS(BOOL, isMemorylessRender, NO)

// Metal's base encoder raises an unrecognized selector for this (it sends itself
// doesNotRecognizeSelector:; _MTLCommandEncoder and MTLIOAccelRenderCommandEncoder,
// macOS 27.0.1), and so does this.
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer
                          atIndex:(NSUInteger)index
                           stages:(NSUInteger)stages
{
	[self doesNotRecognizeSelector:_cmd];
}

// A mode of vertex amplification beyond setVertexAmplificationCount:viewMappings:'s: none on the
// wire, so it is refused, and the draws amplify as that set them.
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value
{
	RGFX_UNSUPPORTED("a vertex amplification mode");
}

// A handler to call where the encoder's pass is split into several on the GPU: the device sends
// the pass to the host whole, so it reports no split and never calls one.
- (void)addSplitHandler:(void (^)(void))handler
{
}

// --- what QuartzCore, SkyLight and MPS send a render encoder beyond its protocol -----

// A fragment texture and its sampler, set together.
- (void)setFragmentTexture:(id<MTLTexture>)texture
            atTextureIndex:(NSUInteger)textureIndex
              samplerState:(id<MTLSamplerState>)sampler
            atSamplerIndex:(NSUInteger)samplerIndex
{
	[self setFragmentTexture:texture atIndex:textureIndex];
	[self setFragmentSamplerState:sampler atIndex:samplerIndex];
}

// The width of the lines drawn from here on, which the host's encoder sets. Metal draws a line
// whose width is not 1 as a band that many pixels wide along its minor axis (measured on the
// M3 Max: nothing at 0.5 along a pixel edge, 4 rows at 3.5).
- (void)setLineWidth:(float)width
{
	_enc->renderSetLineWidth(width);
}

// --- what the GL renderer (AppleMetalOpenGLRenderer) sends a render encoder beyond its protocol

// The index the encoder's indexed line and triangle strips restart at, as the Intel UHD 630's
// encoder answers it (measured, macOS 26.7.1; the AMD Radeon Pro 5300M's answers neither this nor
// setProvokingVertexMode:). Enabled, a strip drawn after it restarts at `index` alone, 16- and
// 32-bit alike, and draws its index type's all-ones index as a vertex; not enabled, at that
// all-ones index again, as with no call, whatever `index` is. The GL renderer sends this before
// its draws. With the settings the 630 is given it is not enabled whatever GL's restart state, and
// the renderer restarts GL's strips itself; where an encoder answers neither, it writes
// "setPrimitiveRestartEnabled:index: unsupported!" to stderr once a process.
//
// An odd behaviour: in a pass in OpenGL's mode (openGLPass, above), which the GL renderer sets on
// each of its passes, a restart is OpenGL's, as the M3 Max's encoder has it (measured, macOS
// 27.0.1): an enabled one is of lists too, which the host draws (RGFX_PASS_FLAG_OPENGL_MODE), and
// one that is not enabled is off, so the all-ones index is a vertex. Held by
// test_restart_in_opengl_pass (tests/protocol_tests.mm) and by gl_cases' restart-list and
// restart-off.
//
// A call that leaves the encoder's restart as it is posts nothing.
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index
{
	if (!enabled)
		index = _openGLPass ? kRgfxRestartNever : kRgfxRestartAtAllOnes;
	if (_restartEnabled == !!enabled && _restartIndex == index)
		return;
	_enc->renderSetPrimitiveRestartEnabled(index, enabled);
	_restartEnabled = !!enabled;
	_restartIndex = index;
}

// The vertex a primitive's flat inputs come from, which the host's encoder draws: mode 0 the
// first, as without a call, 1 the last (a triangle's third, strip triangle i's vertex i + 2, a
// line's second), as the Intel UHD 630's encoder answers it (measured, macOS 26.7.1).
- (void)setProvokingVertexMode:(NSUInteger)mode
{
	_enc->put(RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE, RgfxOpSetMode{.mode = mode});
}

// A tile dispatch over part of the tiles. The wire has its op
// (DISPATCH_THREADS_PER_TILE_IN_REGION), but the bundle makes no tile pipeline to run one (a tile
// pipeline create is refused: the wire has none), and the host's runtime has no tile dispatch, so
// the bundle refuses it and sends nothing.
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile inRegion:(MTLRegion)region
{
	RGFX_UNSUPPORTED("tile dispatches over a region");
}

// Metal's render and compute encoders take a residency set and nil (measured: the M3 Max, macOS
// 27.0.1, tools/oracle/oracle_residency's render-use and compute-use cases). The arm64 device's
// encoder has its command buffer hold a set it is given until the buffer completes (useResidencySet:
// there), which is all the device needs, as it keeps every allocation resident, and passes over
// nil. The x86 device makes no set (RgfxMakesResidencySets), and its encoder logs one it is given.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet != nil)
		[self.commandBuffer useResidencySet:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	for (NSUInteger i = 0; i < count; i++) {
		if (residencySets[i] != nil)
			[self.commandBuffer useResidencySet:residencySets[i]];
	}
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

@end

// =============================================================================
// RgfxComputeCommandEncoder
// =============================================================================

@implementation RgfxComputeCommandEncoder {
	std::shared_ptr<RgfxUploadArena> _uploads; // the command buffer's, for inline bytes
	RgfxUploadCursor _uploadCursor;             // the run of it this encoder fills
	MTLDispatchType _dispatchType;              // the pass's; Serial, Metal's default, unless set
	RgfxSurfaceBindings _surfaces;              // the textures over IOSurfaces bound
	id _pipeline;                                // the last pipeline set, whose arguments are _air
	std::shared_ptr<const RgfxAirFunction> _air; // the pipeline's function's arguments
}

- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads
{
	_uploads = std::move(uploads);
}

- (void)rgfxSetDispatchType:(MTLDispatchType)dispatchType
{
	_dispatchType = dispatchType;
}

RGFX_ANSWERS(MTLDispatchType, dispatchType, _dispatchType)

- (void)rgfxEndUploads
{
	_uploads->release(_uploadCursor);
}

- (void)rgfxGoesOnIn:(RgfxEncoder *)enc uploads:(const std::shared_ptr<RgfxUploadArena> &)uploads
{
	_enc = enc;
	_uploads = uploads;
}

- (void)endEncoding
{
	_enc->endEncoder();
	_surfaces.clear();
	// What is left of its run of the inline bytes' chunk, for the buffer's next encoder.
	if (_uploads != nullptr)
		_uploads->release(_uploadCursor);
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	[self rgfxHoldCommandBuffer:nil];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state
{
	if (state != _pipeline) {
		_pipeline = state;
		rgfxNoteCompile(_enc, state);
		_air = [(id)state isKindOfClass:[RgfxComputePipelineState class]]
		           ? [(RgfxComputePipelineState *)state rgfxAirFunction]
		           : nullptr;
		_surfaces.pipelineChanged();
	}
	_enc->put(RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
	          RgfxOpSetPipelineState{.pipeline_obj_id = rgfxNamed(_enc, state)});
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	rgfxSetBuffer(_enc, RGFX_OP_COMPUTE_SET_BUFFERS, buffer, offset, index);
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_COMPUTE_SET_BUFFER_OFFSET,
	          RgfxOpSetBufferOffset{.offset = offset, .index = index});
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger *)offsets
         withRange:(NSRange)range
{
	rgfxSetBuffers(_enc, RGFX_OP_COMPUTE_SET_BUFFERS, buffers, offsets, range);
}
- (void)setBuffer:(id<MTLBuffer>)buffer
          offset:(NSUInteger)offset
 attributeStride:(NSUInteger)stride
         atIndex:(NSUInteger)index
{
	RgfxBufferStrideBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	e.stride = stride;
	_enc->setBindings(RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES, index, &e, 1);
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger *)offsets
  attributeStrides:(const NSUInteger *)strides
         withRange:(NSRange)range
{
	rgfxSetStridedBuffers(_enc, RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES, buffers, offsets,
	                      strides, range);
}
- (void)setBufferOffset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE,
	          RgfxOpSetBufferOffsetStride{.offset = offset, .stride = stride, .index = index});
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	bool overSurface = false;
	const uint64_t obj = rgfxBinds(_enc, texture, &overSurface);
	_surfaces.bind(index, texture, overSurface);
	_enc->put(RGFX_OP_COMPUTE_SET_TEXTURE, RgfxOpSetTexture{.texture_obj_id = obj, .index = index});
}
- (void)setTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range
{
	rgfxSetTextures(_enc, RGFX_OP_COMPUTE_SET_TEXTURES, &_surfaces, textures, range);
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	rgfxSetSampler(_enc, RGFX_OP_COMPUTE_SET_SAMPLER_STATES, sampler, index);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range
{
	rgfxSetSamplers(_enc, RGFX_OP_COMPUTE_SET_SAMPLER_STATES, samplers, range);
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler
            lodMinClamp:(float)lodMinClamp
            lodMaxClamp:(float)lodMaxClamp
                atIndex:(NSUInteger)index
{
	rgfxSetClampedSampler(_enc, RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS, sampler, lodMinClamp,
	                      lodMaxClamp, index);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
            lodMinClamps:(const float *)lodMinClamps
            lodMaxClamps:(const float *)lodMaxClamps
               withRange:(NSRange)range
{
	rgfxSetClampedSamplers(_enc, RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS, samplers,
	                       lodMinClamps, lodMaxClamps, range);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	_enc->put(RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH,
	          RgfxOpSetThreadgroupLength{.length = length, .index = index});
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height
{
	_enc->put(RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH,
	          RgfxComputeOpSetImageblockWidth{.width = width, .height = height});
}
- (void)setStageInRegion:(MTLRegion)region
{
	_enc->put(RGFX_OP_COMPUTE_SET_STAGE_IN_REGION,
	          RgfxComputeOpSetStageInRegion{.origin_x = region.origin.x,
	                                        .origin_y = region.origin.y,
	                                        .origin_z = region.origin.z, .width = region.size.width,
	                                        .height = region.size.height,
	                                        .depth = region.size.depth});
}
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                      indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	_enc->put(RGFX_OP_COMPUTE_SET_STAGE_IN_REGION_INDIRECT,
	          RgfxComputeOpSetStageInRegionIndirect{
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->put(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS,
	          RgfxComputeOpDispatchThreadgroups{.threadgroups_width = threadgroupsPerGrid.width,
	                                            .threadgroups_height = threadgroupsPerGrid.height,
	                                            .threadgroups_depth = threadgroupsPerGrid.depth,
	                                            .threads_width = threadsPerThreadgroup.width,
	                                            .threads_height = threadsPerThreadgroup.height,
	                                            .threads_depth = threadsPerThreadgroup.depth});
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->put(RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT,
	          RgfxComputeOpDispatchThreadgroupsIndirect{
	              .indirect_buffer_obj_id = rgfxReads(_enc, indirectBuffer),
	              .indirect_buffer_offset = indirectBufferOffset,
	              .threads_width = threadsPerThreadgroup.width,
	              .threads_height = threadsPerThreadgroup.height,
	              .threads_depth = threadsPerThreadgroup.depth});
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->put(RGFX_OP_COMPUTE_DISPATCH_THREADS,
	          RgfxComputeOpDispatchThreads{.grid_width = threadsPerGrid.width,
	                                       .grid_height = threadsPerGrid.height,
	                                       .grid_depth = threadsPerGrid.depth,
	                                       .threads_width = threadsPerThreadgroup.width,
	                                       .threads_height = threadsPerThreadgroup.height,
	                                       .threads_depth = threadsPerThreadgroup.depth});
}
- (void)updateFence:(id<MTLFence>)fence
{
	_enc->put(RGFX_OP_COMPUTE_UPDATE_FENCE, RgfxOpFence{.fence_obj_id = rgfxNamed(_enc, fence)});
}
- (void)waitForFence:(id<MTLFence>)fence
{
	_enc->put(RGFX_OP_COMPUTE_WAIT_FOR_FENCE, RgfxOpFence{.fence_obj_id = rgfxNamed(_enc, fence)});
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
	RgfxComputeResourceRef e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	if (auto kind = rgfxResidency(_enc, resource, usage);
	    kind != RgfxSurfaceBindings::Residency::None) {
		_surfaces.resident(resource, kind);
	}
	_enc->computeUseResources(&e, 1, static_cast<uint64_t>(usage));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
	RgfxBindingScratch<RgfxComputeResourceRef> scratch;
	auto *r = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		if (auto kind = rgfxResidency(_enc, resources[i], usage);
		    kind != RgfxSurfaceBindings::Residency::None) {
			_surfaces.resident(resources[i], kind);
		}
	}
	_enc->computeUseResources(r, static_cast<uint32_t>(count),
	                          static_cast<uint64_t>(usage));
}
- (void)useHeap:(id<MTLHeap>)heap
{
	RgfxHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->computeUseHeaps(&e, 1);
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps count:(NSUInteger)count
{
	RgfxBindingScratch<RgfxHeapBinding> scratch;
	auto *h = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->computeUseHeaps(h, static_cast<uint32_t>(count));
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
	_enc->put(RGFX_OP_COMPUTE_MEMORY_BARRIER_SCOPE,
	          RgfxComputeOpMemoryBarrierScope{.scope = static_cast<uint64_t>(scope)});
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull[__nonnull])resources
                             count:(NSUInteger)count
{
	RgfxBindingScratch<RgfxComputeResourceRef> scratch;
	auto *r = scratch.forCount(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxNamed(_enc, resources[i]);
		r[i].kind = rgfxResourceKind(resources[i]);
	}
	_enc->computeMemoryBarrierResources(r,
	                                    static_cast<uint32_t>(count));
}
// As the render encoder's.
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange
{
	executionRange = RgfxIcbClamp(indirectCommandBuffer, executionRange);
	_surfaces.noteIndirectWrites(_enc);
	_enc->noteCompile(nullptr);
	_enc->put(RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER,
	          RgfxComputeOpExecuteCommandsInBuffer{
	              .indirect_command_buffer_obj_id = rgfxNamed(_enc, indirectCommandBuffer),
	              .location = executionRange.location, .length = executionRange.length});
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	_surfaces.noteIndirectWrites(_enc);
	_enc->noteCompile(nullptr);
	_enc->put(RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT,
	          RgfxComputeOpExecuteCommandsIndirect{
	              .indirect_commandbuffer_obj_id = rgfxNamed(_enc, indirectCommandbuffer),
	              .indirect_range_buffer_obj_id = rgfxReads(_enc, indirectRangeBuffer),
	              .indirect_buffer_offset = indirectBufferOffset});
}

// --- inline bytes ------------------------------------------------------------
// As the render encoder's: an upload chunk of the command buffer's, bound at its offset.

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset)) {
		rgfxSetBuffer(_enc, RGFX_OP_COMPUTE_SET_BUFFERS, buffer, offset, index);
	}
}
- (void)setBytes:(const void *)bytes
             length:(NSUInteger)length
    attributeStride:(NSUInteger)stride
            atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes(_uploads.get(), _uploadCursor, bytes, length, &buffer, &offset))
		[self setBuffer:buffer offset:offset attributeStride:stride atIndex:index];
}

// --- unsupported: the device answers NO for these features -----------------------
// The device makes no acceleration structure or intersection function table, so only nil
// reaches these.

- (void)setAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                   atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                      withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}

// --- function pointers ---------------------------------------------------------------
// A table of the pipeline's (RgfxVisibleFunctionTable) at a buffer index, which the command
// buffer keeps while it runs; nil unbinds the index. The host's table is read as the dispatch
// runs, so its entries are those set before the command buffer's commit.
- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)bufferIndex
{
	_enc->put(RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLE,
	          RgfxComputeOpSetVisibleFunctionTable{
	              .table_obj_id = rgfxNamed(_enc, visibleFunctionTable), .index = bufferIndex});
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])visibleFunctionTables
                 withBufferRange:(NSRange)range
{
	if (range.length == 0)
		return;
	RgfxBindingScratch<RgfxComputeVisibleFunctionTableBinding> scratch;
	auto *t = scratch.forCount(range.length);
	for (NSUInteger i = 0; i < range.length; i++)
		t[i].table_obj_id = rgfxNamed(_enc, visibleFunctionTables[i]);
	_enc->setBindings(RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES, range.location, t,
	                  static_cast<uint32_t>(range.length));
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}

// --- what MPS sends a compute encoder beyond its protocol ----------------------------

// As the render encoder's.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet != nil)
		[self.commandBuffer useResidencySet:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	for (NSUInteger i = 0; i < count; i++) {
		if (residencySets[i] != nil)
			[self.commandBuffer useResidencySet:residencySets[i]];
	}
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

// A loop the GPU runs while a value in `buffer` compares true. The wire has its op
// (ENCODE_START_WHILE), but the host's runtime has no command predication (the Vulkan platform
// encodes none of the ENCODE_START_* ops), so the bundle refuses it and sends nothing, and the
// encoder's work after it runs once.
- (void)encodeStartWhile:(id<MTLBuffer>)buffer
                  offset:(NSUInteger)offset
              comparison:(MTLCompareFunction)comparison
          referenceValue:(uint32_t)referenceValue
{
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
}

// Metal answers YES closing a loop encodeStartWhile: opened, and NO with none open; no loop is
// ever open here.
RGFX_ANSWERS(BOOL, encodeEndWhile, NO)

// --- MTLComputeCommandEncoderSPI ----------------------------------------------------------
// The members of Metal's compute-encoder SPI that the AMD 5300M's and the Intel 630's encoders
// both answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A conditional the GPU evaluates on a value in `buffer`, and a loop that runs again while one
// compares true: the bundle refuses them and sends nothing, as for encodeStartWhile:, since the
// host's runtime has no command predication. The wire has ENCODE_START_IF, ENCODE_START_ELSE and
// ENCODE_START_DO_WHILE, and no op for a conditional's or a loop's end. The work of both branches
// runs, and a loop's once.
- (void)encodeStartIf:(id<MTLBuffer>)buffer
                offset:(NSUInteger)offset
            comparison:(MTLCompareFunction)comparison
        referenceValue:(uint32_t)referenceValue
{
	RGFX_UNSUPPORTED("GPU-side conditionals (the host's runtime has no command predication)");
}
- (void)encodeStartElse
{
	RGFX_UNSUPPORTED("GPU-side conditionals (the host's runtime has no command predication)");
}
- (void)encodeStartDoWhile
{
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
}
- (BOOL)encodeEndDoWhile:(id<MTLBuffer>)buffer
                  offset:(NSUInteger)offset
              comparison:(MTLCompareFunction)comparison
          referenceValue:(uint32_t)referenceValue
{
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
	return NO;
}
// NO, as for encodeEndWhile: no conditional is ever open here.
RGFX_ANSWERS(BOOL, encodeEndIf, NO)

// How the GPU spreads a dispatch's threadgroups over its cores: Metal's base encoder does
// nothing with either (_MTLCommandEncoder, macOS 27.0.1), and nor does this; the
// host's GPU spreads them.
- (void)setThreadgroupDistributionMode:(NSInteger)mode
{
}
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)index
{
}

// Metal's base encoder raises an unrecognized selector for these (it sends itself
// doesNotRecognizeSelector:; _MTLCommandEncoder and MTLIOAccelComputeCommandEncoder,
// macOS 27.0.1), and so does this.
- (void)setThreadgroupPackingDisabled:(BOOL)disabled
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index
{
	[self doesNotRecognizeSelector:_cmd];
}

// The debug info of the encoder's kernels: the device keeps none, so it answers nil.
- (nullable id)newKernelDebugInfo
{
	RGFX_UNSUPPORTED("a shader's debug info");
	return nil;
}

@end

// =============================================================================
// RgfxBlitCommandEncoder
// =============================================================================

// Metal's tensor slice (MTLBlitCommandEncoderSPI's copyFromTensor:sourceSlice:toTensor:
// destinationSlice:), which the device never reads: two objects, by its type encoding.
struct RgfxTensorSlice {
	__unsafe_unretained id field_00;
	__unsafe_unretained id field_08;
};

@implementation RgfxBlitCommandEncoder

- (void)endEncoding
{
	_enc->endEncoder();
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	[self rgfxHoldCommandBuffer:nil];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size
{
	_enc->put(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER,
	          RgfxBlitOpCopyBufferToBuffer{
	              .source_buffer_obj_id = rgfxReads(_enc, sourceBuffer),
	              .destination_buffer_obj_id = rgfxWrites(_enc, destinationBuffer),
	              .source_offset = sourceOffset, .destination_offset = destinationOffset,
	              .size = size});
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->put(RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE,
	          RgfxBlitOpCopyBufferToTexture{
	              .source_buffer_obj_id = rgfxReads(_enc, sourceBuffer),
	              .destination_texture_obj_id = rgfxWrites(_enc, destinationTexture),
	              .source_offset = sourceOffset, .source_bytes_per_row = sourceBytesPerRow,
	              .source_bytes_per_image = sourceBytesPerImage,
	              .source_size_width = sourceSize.width, .source_size_height = sourceSize.height,
	              .source_size_depth = sourceSize.depth, .destination_slice = destinationSlice,
	              .destination_level = destinationLevel,
	              .destination_origin_x = destinationOrigin.x,
	              .destination_origin_y = destinationOrigin.y,
	              .destination_origin_z = destinationOrigin.z});
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->put(RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE_OPTIONS,
	          RgfxBlitOpCopyBufferToTextureOptions{
	              .source_buffer_obj_id = rgfxReads(_enc, sourceBuffer),
	              .destination_texture_obj_id = rgfxWrites(_enc, destinationTexture),
	              .source_offset = sourceOffset, .source_bytes_per_row = sourceBytesPerRow,
	              .source_bytes_per_image = sourceBytesPerImage,
	              .source_size_width = sourceSize.width, .source_size_height = sourceSize.height,
	              .source_size_depth = sourceSize.depth, .destination_slice = destinationSlice,
	              .destination_level = destinationLevel,
	              .destination_origin_x = destinationOrigin.x,
	              .destination_origin_y = destinationOrigin.y,
	              .destination_origin_z = destinationOrigin.z,
	              .options = static_cast<uint64_t>(options)});
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
{
	_enc->put(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER,
	          RgfxBlitOpCopyTextureToBuffer{
	              .source_texture_obj_id = rgfxReads(_enc, sourceTexture),
	              .destination_buffer_obj_id = rgfxWrites(_enc, destinationBuffer),
	              .source_slice = sourceSlice, .source_level = sourceLevel,
	              .source_origin_x = sourceOrigin.x, .source_origin_y = sourceOrigin.y,
	              .source_origin_z = sourceOrigin.z, .source_size_width = sourceSize.width,
	              .source_size_height = sourceSize.height, .source_size_depth = sourceSize.depth,
	              .destination_offset = destinationOffset,
	              .destination_bytes_per_row = destinationBytesPerRow,
	              .destination_bytes_per_image = destinationBytesPerImage});
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options
{
	_enc->put(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER_OPTIONS,
	          RgfxBlitOpCopyTextureToBufferOptions{
	              .source_texture_obj_id = rgfxReads(_enc, sourceTexture),
	              .destination_buffer_obj_id = rgfxWrites(_enc, destinationBuffer),
	              .source_slice = sourceSlice, .source_level = sourceLevel,
	              .source_origin_x = sourceOrigin.x, .source_origin_y = sourceOrigin.y,
	              .source_origin_z = sourceOrigin.z, .source_size_width = sourceSize.width,
	              .source_size_height = sourceSize.height, .source_size_depth = sourceSize.depth,
	              .destination_offset = destinationOffset,
	              .destination_bytes_per_row = destinationBytesPerRow,
	              .destination_bytes_per_image = destinationBytesPerImage,
	              .options = static_cast<uint64_t>(options)});
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->put(RGFX_OP_BLIT_COPY_TEXTURE_REGION,
	          RgfxBlitOpCopyTextureRegion{
	              .source_texture_obj_id = rgfxReads(_enc, sourceTexture),
	              .destination_texture_obj_id = rgfxWrites(_enc, destinationTexture),
	              .source_slice = sourceSlice, .source_level = sourceLevel,
	              .source_origin_x = sourceOrigin.x, .source_origin_y = sourceOrigin.y,
	              .source_origin_z = sourceOrigin.z, .source_size_width = sourceSize.width,
	              .source_size_height = sourceSize.height, .source_size_depth = sourceSize.depth,
	              .destination_slice = destinationSlice, .destination_level = destinationLevel,
	              .destination_origin_x = destinationOrigin.x,
	              .destination_origin_y = destinationOrigin.y,
	              .destination_origin_z = destinationOrigin.z});
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->put(RGFX_OP_BLIT_COPY_TEXTURE_SLICES,
	          RgfxBlitOpCopyTextureSlices{
	              .source_texture_obj_id = rgfxReads(_enc, sourceTexture),
	              .destination_texture_obj_id = rgfxWrites(_enc, destinationTexture),
	              .source_slice = sourceSlice, .source_level = sourceLevel,
	              .destination_slice = destinationSlice, .destination_level = destinationLevel,
	              .slice_count = sliceCount, .level_count = levelCount});
}
// As many whole surfaces as both textures have, as Metal computes them: the level of one
// texture whose size is the other's first level's lines the two up; then the levels both have
// from there, and the slices both have (a cube's six faces each).
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture
{
	NSUInteger sourceLevel = 0, destinationLevel = 0;
	if (!rgfxLevelMatching(sourceTexture, destinationTexture, &sourceLevel)) {
		if (!rgfxLevelMatching(destinationTexture, sourceTexture, &destinationLevel))
			return; // no level of one is the other's size: Metal's validation refuses the copy
	}
	NSUInteger levels = std::min(sourceTexture.mipmapLevelCount - sourceLevel,
	                             destinationTexture.mipmapLevelCount - destinationLevel);
	NSUInteger slices = std::min(rgfxSurfaceSlices(sourceTexture), rgfxSurfaceSlices(destinationTexture));
	[self copyFromTexture:sourceTexture
	          sourceSlice:0
	          sourceLevel:sourceLevel
	            toTexture:destinationTexture
	     destinationSlice:0
	     destinationLevel:destinationLevel
	           sliceCount:slices
	           levelCount:levels];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture
{
	rgfxIOSurfaceNoteWrite(_enc, texture);
	_enc->put(RGFX_OP_BLIT_GENERATE_MIPMAPS,
	          RgfxBlitOpGenerateMipmaps{.texture_obj_id = rgfxWrites(_enc, texture)});
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value
{
	_enc->put(RGFX_OP_BLIT_FILL_BUFFER,
	          RgfxBlitOpFillBuffer{.buffer_obj_id = rgfxWrites(_enc, buffer),
	                               .range_location = range.location, .range_length = range.length,
	                               .value = value});
}
- (void)updateFence:(id<MTLFence>)fence
{
	_enc->put(RGFX_OP_BLIT_UPDATE_FENCE, RgfxOpFence{.fence_obj_id = rgfxNamed(_enc, fence)});
}
- (void)waitForFence:(id<MTLFence>)fence
{
	_enc->put(RGFX_OP_BLIT_WAIT_FOR_FENCE, RgfxOpFence{.fence_obj_id = rgfxNamed(_enc, fence)});
}
// The host lays a texture out one way, and Metal's optimize changes no texel: nothing is sent.
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
{
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level
{
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
{
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level
{
}
// Each range within its buffer's commands (RgfxIcbClamp), as the encoders' executes; a copy
// takes no more commands than the destination has from its index.
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range
{
	range = RgfxIcbClamp(buffer, range);
	_enc->put(RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER,
	          RgfxBlitOpIcbRange{.icb_obj_id = rgfxNamed(_enc, buffer),
	                             .range_location = range.location, .range_length = range.length});
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex
{
	sourceRange = RgfxIcbClamp(source, sourceRange);
	const NSRange into = RgfxIcbClamp(destination, NSMakeRange(destinationIndex, sourceRange.length));
	_enc->put(RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER,
	          RgfxBlitOpCopyIndirectCommandBuffer{
	              .source_obj_id = rgfxNamed(_enc, source),
	              .destination_obj_id = rgfxNamed(_enc, destination),
	              .source_range_location = sourceRange.location, .source_range_length = into.length,
	              .destination_index = into.location});
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range
{
	range = RgfxIcbClamp(indirectCommandBuffer, range);
	_enc->put(RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER,
	          RgfxBlitOpIcbRange{.icb_obj_id = rgfxNamed(_enc, indirectCommandBuffer),
	                             .range_location = range.location, .range_length = range.length});
}
- (void)synchronizeResource:(id<MTLResource>)resource
{
	_enc->put(RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE,
	          RgfxBlitOpSynchronizeResource{.resource_obj_id = rgfxWrites(_enc, resource),
	                                        .resource_kind = rgfxResourceKind(resource)});
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
	_enc->put(RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE,
	          RgfxBlitOpSynchronizeTexture{.texture_obj_id = rgfxWrites(_enc, texture),
	                                       .slice = slice, .level = level});
}

// --- unsupported: the device answers NO for these features -----------------------

- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer
                inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
{
	RGFX_UNSUPPORTED("counter sampling");
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}
// The device makes no tensor (newTensorWithDescriptor:error:), so these copy nothing.
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
              sourceOrigin:(MTLTensorExtents *)sourceOrigin
          sourceDimensions:(MTLTensorExtents *)sourceDimensions
                  toTensor:(id<MTLTensor>)destinationTensor
         destinationOrigin:(MTLTensorExtents *)destinationOrigin
     destinationDimensions:(MTLTensorExtents *)destinationDimensions
{
	RGFX_UNSUPPORTED("tensors");
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
              sourceOrigin:(MTLTensorExtents *)sourceOrigin
          sourceDimensions:(MTLTensorExtents *)sourceDimensions
               sourcePlane:(MTLTensorPlaneType)sourcePlane
                  toTensor:(id<MTLTensor>)destinationTensor
         destinationOrigin:(MTLTensorExtents *)destinationOrigin
     destinationDimensions:(MTLTensorExtents *)destinationDimensions
          destinationPlane:(MTLTensorPlaneType)destinationPlane
{
	RGFX_UNSUPPORTED("tensors");
}

// --- MTLBlitCommandEncoderSPI -------------------------------------------------------------
// The members of Metal's blit-encoder SPI that the AMD 5300M's and the Intel 630's encoders both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A copy between slices of tensors: the device makes no tensor, as for the copies above.
- (void)copyFromTensor:(id)sourceTensor
           sourceSlice:(RgfxTensorSlice)sourceSlice
              toTensor:(id)destinationTensor
      destinationSlice:(RgfxTensorSlice)destinationSlice
{
	RGFX_UNSUPPORTED("tensors");
}

// Metal's base encoder raises an unrecognized selector for these (it sends itself
// doesNotRecognizeSelector:; _MTLCommandEncoder, macOS 27.0.1), and so does this.
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
                              slice:(NSUInteger)slice
                              level:(NSUInteger)level
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor
                             slice:(NSUInteger)slice
                             level:(NSUInteger)level
{
	[self doesNotRecognizeSelector:_cmd];
}
// The fills of Metal's IOAccel blit encoder, which both x86 Macs' encoders are
// (MTLIOAccelBlitCommandEncoder, macOS 27.0.1): a buffer's and a texture's from bytes raise an
// unrecognized selector (it sends itself doesNotRecognizeSelector:), and a texture's from a color
// fills it from the color packed in the texture's own format, or in `pixelFormat`, which then
// raises. So do these; the bytes passed on are never read.
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              bytes:(const void *)bytes
             length:(NSUInteger)length
{
	[self doesNotRecognizeSelector:_cmd];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color
{
	[self fillTexture:texture
	            level:level
	            slice:slice
	           region:region
	            color:color
	      pixelFormat:texture.pixelFormat];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color
        pixelFormat:(MTLPixelFormat)pixelFormat
{
	const uint8_t packed[16] = {};
	[self fillTexture:texture level:level slice:slice region:region bytes:packed length:sizeof packed];
}

@end

// =============================================================================
// RgfxParallelRenderCommandEncoder
// =============================================================================

@implementation RgfxParallelRenderCommandEncoder {
	BOOL _ended;
	std::shared_ptr<RgfxUploadArena> _uploads; // the command buffer's, for its sub-encoders
	NSUInteger _tileWidth, _tileHeight;
	MTLRenderPassDescriptor *_pass; // a copy of the pass's descriptor
	// Its sub-encoders, in the order they were made, which is the order they run in; any
	// thread may make one.
	os_unfair_lock _subsLock;
	NSMutableArray<RgfxRenderCommandEncoder *> *_subs;
}

- (void)rgfxSetPass:(MTLRenderPassDescriptor *)pass
{
	_pass = [pass copy];
}

- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads
{
	_uploads = std::move(uploads);
}

- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height
{
	_tileWidth = width;
	_tileHeight = height;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc device:(id<MTLDevice>)device
{
	self = [super initWithEncoder:enc device:device];
	if (self) {
		_subsLock = OS_UNFAIR_LOCK_INIT;
		_subs = [NSMutableArray array];
	}
	return self;
}

// A pass let go without its end ends no process, unlike the other encoders (what Metal does there
// is not measured).
- (void)dealloc
{
	_commandBufferHold = nil;
}

// Sub-encoders of a parallel pass share the one open render pass, and write no framing of their
// own: the pass writes the one RGFX_OP_ENCODER_END. Each writes a stream of its own (a segment
// of the command buffer's), so threads encode them at once, as Metal allows; the pass joins them
// at its end in the order they were made, which is the order Metal runs them in, each from
// Metal's default state (measured on the M3 Max, an AMD 5300M and an Intel 630: the second made,
// encoded first, draws last).
- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder
{
	RgfxRenderCommandEncoder *sub = [[RgfxRenderCommandEncoder alloc] initWithEncoder:_enc
	                                                                          emitEnd:NO
	                                                                           device:_device];
	[sub rgfxAdoptSegment:std::make_unique<RgfxEncoder>(RgfxEncoder::SegmentOf{*_enc})];
	[sub rgfxSetCommandBuffer:self.commandBuffer];
	[sub rgfxSetUploads:_uploads];
	[sub rgfxSetTileWidth:_tileWidth height:_tileHeight];
	[sub rgfxSetOpenGLPass:openGLPass(_pass)];
	os_unfair_lock_lock(&_subsLock);
	[_subs addObject:sub];
	os_unfair_lock_unlock(&_subsLock);
	return sub;
}

- (void)endEncoding
{
	if (!_ended) {
		_ended = YES;
		os_unfair_lock_lock(&_subsLock);
		NSArray<RgfxRenderCommandEncoder *> *subs = [_subs copy];
		[_subs removeAllObjects];
		os_unfair_lock_unlock(&_subsLock);
		// Each sub-encoder's ops in turn, the render state the one before set back to Metal's
		// defaults first.
		uint32_t reset = 0;
		RgfxRenderTargetSize target = {};
		bool sized = false;
		for (RgfxRenderCommandEncoder *sub in subs) {
			RgfxEncoder *segment = [sub rgfxSegment];
			const uint32_t set = segment->renderStateSet();
			if (!sized && (reset & (kRgfxRenderStateViewport | kRgfxRenderStateScissor))) {
				target = rgfxTargetSize(_pass);
				sized = true;
			}
			_enc->appendSegment(*segment, reset, target);
			reset = set;
		}
		_enc->endEncoder();
	}
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	[self rgfxHoldCommandBuffer:nil];
}

RGFX_STORE_ACTIONS

// --- MTLParallelRenderCommandEncoderSPI ---------------------------------------------------
// The members of Metal's parallel-encoder SPI that the AMD 5300M's and the Intel 630's encoders
// both answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A sub-encoder that samples the GPU's counters into `programInfoBuffer`: Metal's base parallel
// encoder asks its command buffer's sampledRenderCommandEncoderWithDescriptor:programInfoBuffer:
// capacity: for it (_MTLParallelRenderCommandEncoder, macOS 27.0.1), which
// answers nil on the device, which samples no counters; so does this.
- (nullable id)sampledRenderCommandEncoderWithProgramInfoBuffer:(void *)programInfoBuffer
                                                        capacity:(NSUInteger)capacity
{
	return nil;
}

// Whether each sub-encoder's work is committed on its own: NO, and a set does nothing, as Metal's
// IOAccel parallel encoder answers (MTLIOAccelParallelRenderCommandEncoder, macOS
// 27.0.1). The sub-encoders' work goes to the host in the command buffer's.
RGFX_ANSWERS(BOOL, separateCommits, NO)
- (void)setSeparateCommits:(BOOL)separateCommits
{
}

@end

#pragma clang attribute pop
