/*
 * RgfxBuffer: the reims-graphics bundle's MTLBuffer wrapper, and the worked
 * example of the wrapper convention (RgfxResource.h), which RgfxTexture, RgfxSampler,
 * RgfxHeap and the rest follow.
 *
 * A buffer is created by `+bufferWithLength:options:device:serializer:`, which
 * routes an `RGFX_CMD_BUFFER_CREATE` through the serialiser (picking the objId and
 * GPU address) and wraps the result. The device category `newBufferWithLength:
 * options:` (resource slice) is a thin forwarder to this factory. The getters
 * answer from local state: `contents` hands back the buffer's CPU-visible backing,
 * `length`/`gpuAddress`/`resourceOptions` the stored values.
 *
 * Our own ObjC++: it conforms to the real `MTLBuffer` protocol but subclasses only
 * NSObject (via RgfxResource), so it instantiates and is unit-tested on the Mac.
 */

#ifndef RGFX_BUFFER_H_
#define RGFX_BUFFER_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include <memory>

class RgfxMemoryShadow;
class RgfxRegion;
class RgfxResidentChanges;
class RgfxSerializer;
class RgfxSlabs;
#endif

NS_ASSUME_NONNULL_BEGIN

/// Bit 18 of MTLResourceOptions (0x40000), whose meaning nothing states. Both x86 Macs make no
/// buffer of a length or of bytes, nor a texture of a descriptor, whose options hold it: nil in
/// each storage mode, where they make one with bit 17 or 19 instead (measured: macOS 26.7.1 on the
/// AMD 5300M and the Intel 630). They make a no-copy buffer and a heap's buffer with it, and
/// diverge on a Private heap (the AMD's is nil, the Intel's is made).
static const MTLResourceOptions kRgfxOptionBit18 = (MTLResourceOptions)1 << 18;

/// Whether the device makes no buffer of a length or of bytes, nor a texture, of `options`
/// (kRgfxOptionBit18).
static inline BOOL RgfxMakesNoResourceOf(MTLResourceOptions options)
{
	return (options & kRgfxOptionBit18) != 0;
}

@interface RgfxBuffer : RgfxResource <MTLBuffer>

/// Creates a device buffer of `length` bytes with `options`, serialising an
/// `RGFX_CMD_BUFFER_CREATE` through `serializer` (which picks the objId and GPU
/// address). `device` is the owning shell (nil in a unit test). A Shared or Managed
/// one has contents of its own, zeroed; a Private one has none (`contents` answers
/// NULL). Where the control ring batches, the create is held to go with the messages
/// around it (RgfxSerializer::createBuffer). Returns nil if `serializer` is null (a
/// buffer must have a route), no GPU address is left for it, the route refused its
/// create, the host refused one it had no Private block for, or the backing cannot be allocated.
+ (nullable instancetype)bufferWithLength:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                                   device:(nullable id<MTLDevice>)device
                               serializer:(nullable RgfxSerializer *)serializer;

/// Creates a buffer backed by a block of the device region at `regionOffset`,
/// serialising an `RGFX_CMD_BUFFER_OVER_HOST_MEMORY` through `serializer` (which picks
/// the objId and GPU address). `contents` is the CPU pointer the buffer vends (the
/// region block, or the caller's pages for a no-copy buffer); it is NOT owned here —
/// `deallocator` (may be nil) is called on dealloc instead of freeing it. The host
/// sees the bytes in place, so no copy is made. Returns nil if `serializer` is null.
+ (nullable instancetype)bufferOverHostMemoryWithContents:(void *)contents
                                             regionOffset:(uint64_t)regionOffset
                                                   length:(NSUInteger)length
                                                  options:(MTLResourceOptions)options
                                              deallocator:(nullable void (^)(void))deallocator
                                                   device:(nullable id<MTLDevice>)device
                                               serializer:(nullable RgfxSerializer *)serializer;

/// As bufferOverHostMemoryWithContents:..., for the bundle's own buffer over a region block that
/// only its own blits name by id (RgfxCopyReserve, whose block stays its maker's: no
/// `deallocator`) or that an IOSurface's copy lies in (RgfxIOSurface.mm): at the host's own GPU
/// address, so it picks none of the context's addresses
/// (RgfxSerializer::createBufferOverHostMemoryAtHostAddress), and its gpuAddress answers 0.
+ (nullable instancetype)bufferOverRegionAtHostAddress:(void *)contents
                                          regionOffset:(uint64_t)regionOffset
                                                length:(NSUInteger)length
                                               options:(MTLResourceOptions)options
                                           deallocator:(nullable void (^)(void))deallocator
                                                device:(nullable id<MTLDevice>)device
                                            serializer:(nullable RgfxSerializer *)serializer;

/// Creates a Shared buffer of `length` bytes over an IOSurface's own pages, those the shared
/// block at `blockOffset` (its holders' part `blockSize` bytes) has the host use in place,
/// serialising an `RGFX_CMD_BUFFER_OVER_SURFACE_PAGES` through `serializer`. `contents` is the
/// surface's base in this process; it is NOT owned here, and `deallocator` (may be nil) is
/// called on dealloc. The buffer has no GPU address: the create names none. Returns nil if
/// `serializer` is null.
+ (nullable instancetype)bufferOverSurfacePagesWithContents:(void *)contents
                                               blockOffset:(uint64_t)blockOffset
                                                 blockSize:(uint64_t)blockSize
                                                    length:(NSUInteger)length
                                                   options:(MTLResourceOptions)options
                                               deallocator:(nullable void (^)(void))deallocator
                                                    device:(nullable id<MTLDevice>)device
                                                serializer:(nullable RgfxSerializer *)serializer;

/// Lets command buffers draw the buffer, a Shared one ANGLE made (RgfxAngleCaller.hpp) on a GPU
/// with memory of its own, from a copy of it there (RgfxChooseDrawCopies), while the process's
/// copies take at most `mostBytes` together.
- (void)rgfxLetDrawCopy:(uint64_t)mostBytes;

#ifdef __cplusplus
/// The buffer `newBufferWithLength:options:` (`bytes` null) and
/// `newBufferWithBytes:length:options:` make: a Shared one in a range of a slab of `slabs`, which
/// the host sees in place, a Managed one with its CPU copy there (RgfxSlabs.hpp), and a Private
/// one the GPU's alone, its contents NULL. The range is whole 4 KiB pages, which allocatedSize
/// answers, as both x86-64 Macs' GPUs do; its bytes are `length` bytes from `bytes`, then zeros.
///
/// Nil where Metal makes none (measured on the M3 Max, macOS 27, in every storage mode, with
/// bytes and without): for a length of 0 and for one past `maxLength` (the device's
/// maxBufferLength; 0 holds none back). Nil too where `slabs` has no room for a Shared or
/// Managed one, as Metal answers a buffer it cannot place, never memory the GPU does not see;
/// and for bytes with a mode whose contents the CPU never reaches (Private), which Metal's
/// validation refuses; and for options with bit 18, as the x86 Macs (RgfxMakesNoResourceOf).
+ (nullable instancetype)bufferForDeviceWithLength:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                             bytes:(nullable const void *)bytes
                                         maxLength:(NSUInteger)maxLength
                                             slabs:(nullable RgfxSlabs *)slabs
                                            device:(nullable id<MTLDevice>)device
                                        serializer:(nullable RgfxSerializer *)serializer;

/// The same, and with `writeOnly` a Shared buffer the caller only writes, which lies in
/// write-combined memory where the kext maps it (RgfxSlabSource::kWriteOnly).
+ (nullable instancetype)bufferForDeviceWithLength:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                             bytes:(nullable const void *)bytes
                                         maxLength:(NSUInteger)maxLength
                                         writeOnly:(BOOL)writeOnly
                                             slabs:(nullable RgfxSlabs *)slabs
                                            device:(nullable id<MTLDevice>)device
                                        serializer:(nullable RgfxSerializer *)serializer;

/// The buffer `newBufferWithBytesNoCopy:length:options:deallocator:` makes over the caller's
/// `length` bytes at `pointer`, whose `contents` is `pointer`, with `deallocator` (may be nil)
/// called with them once the buffer is gone from the host. Bytes in `region` (a block of the
/// process's) the host sees in place. Shared or Managed bytes the process may write, where
/// `region` has pages blocks (RgfxRegion::acquirePages), the host sees in place too: the kext
/// wires their pages for the buffer's life, the buffer's GPU address keeps the pointer's offset
/// in its page, and a Managed one's CPU copy is a Shared buffer over them; but not those that
/// share a line of memory with other bytes of the process's, which a GPU's writes could put back
/// (rgfxSharesALine). Shared bytes the process maps read-only the host sees in place where the kext
/// makes a pages block of them (RGFX_FEATURE_READ_ONLY_PAGES), a buffer of Metal's private bit 24,
/// whose GPU writes the host drops. Bytes that share a line, read-only Managed ones, and those the
/// kext or the host makes no pages block of, get a range of a slab of `slabs` as a device buffer of
/// their options does (RgfxSlabs.hpp), the GPU's copy, synced with them at the command buffers that
/// use the buffer (RgfxMemoryShadow.hpp), and read-only Managed ones at its didModifyRange: alone
/// where the GPU has memory of its own. A null `pointer` is a buffer with contents of its own,
/// zeroed, in such a range, whose deallocator gets null.
///
/// What Metal makes, as measured (M3 Max, macOS 27, 16 KiB and, under Rosetta, 4 KiB pages):
/// any pointer and length, at any alignment, over memory the process maps readable: malloc'd,
/// vm_allocate'd, read-only, or a shared or private file mapping, and two buffers over the same
/// or overlapping bytes. Nil for a length of 0 and for a range not wholly mapped; Private
/// storage fails an assertion, where this answers nil. Nil also where no slab has room.
///
/// Nil for a length past `maxLength` (the device's maxBufferLength; 0 holds none back), sending
/// nothing, as the Intel 630 under macOS 26.7.1 answers: made at its maxBufferLength, nil one byte
/// and one page past it, its process going on (oracle_errors bounds, nocopy.L+1 and nocopy.L+P;
/// the AMD 5300M makes both). The host refuses such a buffer (BUFFER_OVER_PAGES), so the app
/// would hold one whose command buffers' uses the host drops.
+ (nullable instancetype)bufferWithBytesNoCopy:(nullable void *)pointer
                                        length:(NSUInteger)length
                                       options:(MTLResourceOptions)options
                                   deallocator:(nullable void (^)(void *_Nullable, NSUInteger))deallocator
                                     maxLength:(NSUInteger)maxLength
                                        region:(nullable RgfxRegion *)region
                                         slabs:(nullable RgfxSlabs *)slabs
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

/// The GPU's copy of app memory the buffer lies over (a no-copy buffer's outside the device
/// region), null for any other.
- (std::shared_ptr<RgfxMemoryShadow>)rgfxShadow;
#endif

/// Whether the buffer lies over the caller's bytes (bufferWithBytesNoCopy), whose memory past
/// the length is the caller's own.
- (BOOL)rgfxOverCallerBytes;

/// The id a didModifyRange: of the buffer names to the host where it names one with nothing to
/// do first: a Managed buffer whose CPU copy is the device's memory, neither pages of its own
/// (the host holds none of it) nor app memory a shadow copies in. 0 for any other, whose
/// didModifyRange: tells the host what it must, or nothing.
- (uint64_t)rgfxRangeObjId;

#ifdef __cplusplus
/// Whether the GPU reads a copy of its own of the buffer, which takes the CPU's bytes at a command
/// buffer that names it: a Managed one on a GPU with memory of its own.
- (BOOL)rgfxHasGPUCopy;

/// A residency set whose changes `set` lists holds the buffer, one with a GPU copy, from its commit
/// on, until rgfxLeave: of it: the buffer is listed there now, and at each didModifyRange: of it.
- (void)rgfxJoin:(const std::shared_ptr<RgfxResidentChanges> &)set;
- (void)rgfxLeave:(const std::shared_ptr<RgfxResidentChanges> &)set;
#endif

/// Whether the buffer is one a BUFFER_OVER_PAGES made over the app's own pages
/// (bufferOverPagesOf), a Shared one: a texture over it is posted answered
/// (RgfxSerializer::createTextureFromBuffer). NO for any other, a Managed one over pages among
/// them, whose own object is the Managed buffer over its copy.
- (BOOL)rgfxOverPagesItself;

/// Whether a texture over the buffer is posted as any, and its create then asks whether the host
/// made it (RgfxSerializer::createTextureFromBuffer), as its make may copy the buffer's bytes out
/// and back: a Shared or Managed buffer, whose bytes the CPU writes, but for one whose textures'
/// creates are answered (rgfxOverPagesItself). NO for a Private one.
- (BOOL)rgfxAsksOfTextures;

/// Designated initialiser: wraps an already-created host buffer. `objId` and
/// `gpuAddress` are the guest-picked values the create returned; `length` and
/// `options` are the buffer's. Allocates the CPU-visible backing `contents` vends,
/// which this owns and frees, for a Shared or Managed buffer; a Private one has none.
- (nullable instancetype)initWithObjId:(uint64_t)objId
                            gpuAddress:(uint64_t)gpuAddress
                                length:(NSUInteger)length
                               options:(MTLResourceOptions)options
                                device:(nullable id<MTLDevice>)device
                            serializer:(nullable RgfxSerializer *)serializer
    NS_DESIGNATED_INITIALIZER;

/// Designated initialiser for a region-backed buffer: `contents` is the CPU pointer
/// the buffer vends, not owned here; `deallocator` (may be nil) is called on dealloc.
- (nullable instancetype)initWithObjId:(uint64_t)objId
                            gpuAddress:(uint64_t)gpuAddress
                                length:(NSUInteger)length
                               options:(MTLResourceOptions)options
                              contents:(nullable void *)contents
                           deallocator:(nullable void (^)(void))deallocator
                                device:(nullable id<MTLDevice>)device
                            serializer:(nullable RgfxSerializer *)serializer
    NS_DESIGNATED_INITIALIZER;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

/// The CPU's address of `buffer`'s memory, as its `contents` answers, for the bundle's own reads: a
/// function, which ARC does not extend. Metal's -contents returns a pointer into its receiver
/// (NS_RETURNS_INNER_POINTER), and ARC keeps a receiver read from a local variable or a parameter
/// alive for that pointer by retaining and autoreleasing it before the message: the buffer, and the
/// slab or pool memory it holds, then lives until the calling thread's autorelease pool drains,
/// which on an app's thread with no pool of its own is when the thread ends: a loop there making
/// and freeing Managed textures kept every texture's CPU copy (tests/bundle_autorelease_check.py
/// fails such a send). The caller keeps the buffer while it uses the pointer, in an object that
/// holds it or in a variable of precise lifetime (NS_VALID_UNTIL_END_OF_SCOPE). NULL for nil and
/// for a Private buffer; another class's buffer (a test's) answers its own -contents.
void *_Nullable RgfxBufferContents(__unsafe_unretained id<MTLBuffer> _Nullable buffer);

#ifdef __cplusplus
/// The copy of app memory `resource` reaches: a no-copy buffer's, or that of the buffer under
/// a texture, through its views; null for any other (or nil).
std::shared_ptr<RgfxMemoryShadow> rgfxShadowOf(id _Nullable resource);

class RgfxEncoder;

/// How many command buffers draw a buffer, none written since, before the next draws its copy.
constexpr uint32_t kRgfxDrawsBeforeCopy = 8;

/// Records on `enc` that its command buffer draws from `buffer` (RgfxMayDrawCopy), as its vertices
/// or its indices, the naming `at` in the op stream (RgfxEncoder::noteDrawn): the buffer's own id
/// lies there, which stays unless the commit writes the copy's over it.
void RgfxNoteDrawn(RgfxEncoder &enc, __unsafe_unretained RgfxBuffer *_Nonnull buffer, uint64_t at);

/// The commit's choice for each buffer a command buffer draws from (RgfxNoteDrawn), before anything
/// of the buffer is posted: the namings of one whose copy it draws are the copy's from here, which
/// the command buffer keeps. Chosen here, not as the draw is encoded, as the CPU may write a Shared
/// buffer until the commit, and the GPU sees it.
///
/// A buffer is drawn from its copy, a Managed buffer over the same bytes, by the command buffers
/// after the kRgfxDrawsBeforeCopy that drew it with no question asked of it: its `contents`, its
/// `virtualAddress`, its `storageMode` or didModifyRange:, each a sign of a write (RgfxAngleCaller.hpp
/// says why each write comes with one). A question before there is a copy counts from none again. One
/// after there is ends the copies for good (RgfxEndDrawCopies), so a buffer written now and then is
/// copied once in its life. One lock of the buffer's orders a question against a commit: a commit
/// that takes it after the question draws the buffer in place, and one that took it before draws
/// what the bytes held at the commit, as the write came after it. A buffer whose copy would take the
/// process's copies past their bound (rgfxLetDrawCopy:) stays in place for good.
void RgfxChooseDrawCopies(RgfxEncoder &enc);
#endif

#endif // RGFX_BUFFER_H_
