/*
 * RgfxCommandObjects: the reims-graphics bundle's command-submission object graph —
 * the command queue, the command buffer, and the render/compute/blit (and parallel
 * render) command encoders — slice 3 of the Metal shell.
 *
 * THE OBJECT GRAPH (Metal app -> op stream):
 *   RgfxCommandQueue        vends command buffers; its create routes an
 *                           RGFX_CMD_QUEUE_CREATE through the serialiser, and it
 *                           owns the submission ring its command buffers post on.
 *   RgfxCmdBuffer       owns ONE RgfxEncoder (RgfxEncoder.hpp), the workhorse
 *                           that serialises the whole command-buffer op stream; it
 *                           vends the encoders, which all drive that one RgfxEncoder,
 *                           and on `commit` it posts the built command buffer on the
 *                           queue's submission ring.
 *   RgfxRenderCommandEncoder / RgfxComputeCommandEncoder / RgfxBlitCommandEncoder /
 *   RgfxParallelRenderCommandEncoder  translate each Metal encoder selector into the
 *                           matching RgfxEncoder op, extracting each argument's host
 *                           handle with `[(RgfxResource *)x rgfxObjId]` (0 for nil).
 *                           They never serialise wire themselves — RgfxEncoder does.
 *
 * WHY THESE WRAPPERS ARE HERE (and the device category is in
 * RgfxMetalDevice+CommandBuffer.mm): like RgfxBuffer, every class here subclasses
 * only NSObject (the queue and buffer through RgfxResource, the encoders directly),
 * so they instantiate and are unit-tested on the Mac in user space, driven by a test
 * serialiser + submission ring and a nil device. The `RgfxMetalDevice (CommandBuffer)`
 * category that vends a queue from the real device needs the Apple-private device
 * base and so lives in its own bundle-only file; these wrappers do not, and are built
 * into both the unit test and the bundle.
 *
 * COMPLETION. `commit` registers the buffer's submission seqno with its queue's
 * completion-ring reader (RgfxReplyReader). The process's completion thread
 * (RgfxCompletionThread) takes the host's RGFX_EVT_CB_SCHEDULED and RGFX_EVT_CB_COMPLETE
 * off the ring, whether or not anything waits for the buffer: there the buffer is
 * submitted, and at its completion what the host is done with goes back (the queue's
 * slot, its message's block, its inline bytes' chunks). Its record then runs on the
 * queue's completion queue, the dispatch queue setCompletionQueue: gave or a serial queue
 * of the queue's own, behind the queue's earlier records, as Metal runs its handlers:
 * the write-backs, the status, the scheduled then completed handlers, the waiters. A buffer
 * with no handler and nothing to write back, behind none of its queue's records still to
 * run, has its records run on the thread that took them off instead, which wakes its waiters.
 * `waitUntilCompleted` blocks until the record has run the handlers, as Metal's does, and
 * takes the ring itself only where no thread drives it (a unit test, or its thread has
 * ended), where the taker runs the record too.
 * `presentDrawable:` and its variants present the drawable from a scheduled handler,
 * unless the buffer failed by then, and the queue posts none of its later buffers until the
 * drawable reports its present scheduled, as Metal's queue submits none (PRESENT HOLD, the .mm);
 * from then on each buffer the queue commits asks for its submission, so the host schedules it
 * at its take where it waits for nothing.
 *
 * Our own ObjC++; the only Apple names are the real Metal protocols these conform to.
 */

#ifndef RGFX_COMMAND_OBJECTS_H_
#define RGFX_COMMAND_OBJECTS_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include <functional>
#include <memory>

class RgfxSerializer;
class RgfxRingWriter;
class RgfxIdSpace;
class RgfxEncoder;
class RgfxReplyReader;
class RgfxRegion;
class RgfxSlabs;
class RgfxTextureUploads;
#endif

NS_ASSUME_NONNULL_BEGIN

@class RgfxCmdBuffer;
@class RgfxEncoderInfo;

// --- the command queue -------------------------------------------------------

/// A command queue: an RGFX_CMD_QUEUE_CREATE routed through the serialiser, plus the
/// submission ring its command buffers post on. Vends RgfxCmdBuffer.
@interface RgfxCommandQueue : RgfxResource <MTLCommandQueue>

/// Creates a queue, serialising an RGFX_CMD_QUEUE_CREATE through `serializer` (which
/// picks the objId). `submitRing` is the queue's submission ring (guest -> host),
/// borrowed; `submitOffset`, `completeOffset` and `completeDataSize` are the ring
/// placement the region allocator (RgfxRegion) picked, carried in the QUEUE_CREATE so
/// the host can map the rings (the submission ring's data size is `submitRing`'s);
/// `ids` is the device's id space, borrowed, from which command-buffer ids are minted;
/// `maxCount` is `maxCommandBufferCount` (0 means unbounded). `device` is the owning
/// shell (nil in a unit test). Returns nil if `serializer`, `ids` or `submitRing` is
/// null (a queue must have a route and a ring).
+ (nullable instancetype)queueWithSubmitRing:(nullable RgfxRingWriter *)submitRing
                                submitOffset:(uint64_t)submitOffset
                              completeOffset:(uint64_t)completeOffset
                            completeDataSize:(uint32_t)completeDataSize
                                         ids:(nullable RgfxIdSpace *)ids
                                    maxCount:(NSUInteger)maxCount
                                      device:(nullable id<MTLDevice>)device
                                  serializer:(nullable RgfxSerializer *)serializer;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

/// Takes what `descriptor`, the one the queue was made with, names beyond its command buffer
/// count, as Metal's base queue does as it starts: its quality of service, its commit and
/// completion queues, and its switches, each where the guest's descriptor answers it.
- (void)rgfxTakeDescriptor:(MTLCommandQueueDescriptor *)descriptor;

/// The reader of the completion ring this queue's command buffers wait on (borrowed by
/// default). The queue's command buffers register their submission seqno with it on
/// commit so their completion handlers fire and waitUntilCompleted wakes. Null in a unit
/// test that drives the queue without a reader (the command buffer then holds its seqno,
/// as before the reader landed). For a queue with its own per-queue completion ring, the
/// device hands it an owned reader with -adoptReplyReader: (below).
@property(nonatomic, nullable) RgfxReplyReader *replyReader;

/// The device region (borrowed) a command buffer too large for the queue's submission ring
/// puts its message in, a block of the process's own the ring then names
/// (COMMAND_BUFFER_IN_REGION), kept until the buffer completes. Null in a unit test without
/// one: such a buffer then completes with an out-of-memory error.
@property(nonatomic, nullable) RgfxRegion *region;

/// The device's slabs (borrowed) the queue's upload chunks are buffers of (RgfxUploads.h).
/// Null in a unit test without them: the chunks are then blocks of the region.
@property(nonatomic, nullable) RgfxSlabs *slabs;

/// Whether the queue's upload chunks are Managed buffers, whose bytes each commit tells the host
/// (RgfxUploads.h): where the device keeps a GPU copy of a Managed buffer, which it answers
/// hasUnifiedMemory NO for. Set before the queue's first command buffer; NO by default, Shared
/// chunks.
@property(nonatomic) BOOL uploadsManaged;

/// Whether its command buffers name the bytes their encoders wrote in its Managed upload chunks
/// in their own streams (RGFX_OP_UPLOADS_WRITTEN), which the host carries out as it begins each,
/// where the device's word holds RGFX_FEATURE_UPLOADS_WRITTEN; else each commit tells them with a
/// didModifyRange: of each chunk, a range message on the control ring (RgfxUploads.h). Meaningful
/// only with uploadsManaged; NO by default.
@property(nonatomic) BOOL uploadsWritten;

/// Whether a command buffer of it that commitAndWaitUntilSubmitted commits, or that it commits
/// once one of its buffers has presented a drawable, asks the host for its submission
/// (RGFX_OP_SUBMITTED), where the device has RGFX_FEATURE_CB_SUBMITTED: the call then returns at
/// the host's RGFX_EVT_CB_SUBMITTED, else at the buffer's CB_SCHEDULED. NO by default.
@property(nonatomic) BOOL asksSubmitted;

/// Whether a thread that waits for a command buffer of it to be scheduled (waitUntilScheduled) asks
/// the host for the buffer's CB_SCHEDULED (RGFX_CMD_SCHEDULED_ASK on the queue's ring), where the
/// device's word holds RGFX_FEATURE_SCHEDULED_ASK: the host then posts it at once where the
/// buffer waits for nothing, not at its platform's submission. NO by default.
@property(nonatomic) BOOL asksScheduled;

/// Whether the kext granted it RGFX_QUEUE_QUIET_SCHEDULED at its create: a CB_SCHEDULED of its
/// raises the queue's vector only where its buffer asks for it (RGFX_OP_SCHEDULED_WANTED, written
/// where the buffer has a scheduled handler or waiter at its commit) or a thread asks for it
/// (RGFX_CMD_SCHEDULED_ASK, posted where a thread waits for its scheduling); the others reach
/// the process at the next record that raises, and a buffer's status reads them off the ring
/// meanwhile. NO by default.
@property(nonatomic) BOOL quiet;

/// Whether its command buffers start their streams with the guest's times
/// (RGFX_OP_GUEST_TIMES: made, committed and posted, on the guest's clock), where the device's
/// word holds RGFX_FEATURE_GUEST_TIMES, a diagnostic the host splits the time before it takes
/// each buffer by. NO by default.
@property(nonatomic) BOOL stampsGuestTimes;

/// The bytes the queue guesses a new command buffer's message takes (RgfxEncoder): the
/// largest of the queue's recent messages, as its command buffers committed them. Each smaller
/// one takes an eighth off, so one large buffer does not hold it. A message has room for it
/// before it grows, up to the size its ring takes; past that, the block of the queue's pool it
/// moves to has room for it. 0 before the first commit.
@property(nonatomic, readonly) uint32_t rgfxMessageReserve;

/// The most command buffers of this queue alive and not completed at once:
/// `maxCommandBufferCount`, 64 where the queue was made with 0, as Metal's default.
/// -commandBuffer blocks while that many are, as Metal's does, where the queue has a reader
/// whose completions free them.
@property(nonatomic, readonly) NSUInteger maxCommandBufferCount;

/// Adopts `reader` as this queue's completion-ring reader and takes ownership of it: the
/// queue shares it with its in-flight command buffers and the completion thread
/// (sharedReplyReader), and sets `replyReader` to it. The host posts a queue's
/// command-buffer completions on the queue's own completion ring (the ring loop), so the
/// device creates a reader over that ring and hands it here.
- (void)adoptReplyReader:(nullable RgfxReplyReader *)reader;

#ifdef __cplusplus
/// The reader adoptReplyReader: took, shared: the completion thread drives it, and each
/// command buffer committed on the queue holds it until its completion. Empty for a
/// borrowed reader (the `replyReader` a unit test sets).
- (std::shared_ptr<RgfxReplyReader>)sharedReplyReader;

/// What the queue's end gives back once the device has ended the queue (its rings' blocks,
/// the writer over its submission ring). The queue ends as it goes, once its command
/// buffers have: each keeps it alive, as Metal's do. The device
/// stops reading its completion ring, then the serialiser ends it (destroyQueue), then this
/// runs.
- (void)rgfxSetRelease:(std::function<void()>)release;

/// The queue takes part in its process's commit order `order` (RGFX_FEATURE_COMMIT_ORDER;
/// RgfxCommitOrder.hpp): each of its buffers names, as it goes on the ring, the latest buffer
/// each other queue in `order` put on its ring since, and the queue's slot goes as it does.
/// Once, before its first commit.
- (void)rgfxJoinCommitOrder:(std::shared_ptr<class RgfxCommitOrder>)order;

/// The queue's buffers run after the process's texture uploads in `uploads`, null for none
/// (RgfxTextureUploads.hpp). Once, before its first commit.
- (void)rgfxSetTextureUploads:(std::shared_ptr<RgfxTextureUploads>)uploads;
#endif

@end

// --- the command buffer ------------------------------------------------------

/// A command buffer: owns one RgfxEncoder building the op stream, vends the encoders,
/// and on `commit` posts the command buffer on its queue's submission ring. Its objId
/// is the cb_obj_id the op-stream header and the completion carry.
///
/// Named RgfxCmdBuffer, not RgfxCommandBuffer, because the wire header already defines
/// a C struct `RgfxCommandBuffer` (the command-buffer submission message RgfxEncoder
/// builds); the two names would collide in ObjC++.
@interface RgfxCmdBuffer : RgfxResource <MTLCommandBuffer>

/// MTLCommandBufferSPI's `commitAndHold`, which the system's GL renderer sends for the buffers of
/// its preprocessing encoders: Metal's x86 devices commit the buffer and hold its submission until
/// the queue's next commit (measured: macOS 26.7.1, an AMD 5300M and an Intel 630: Committed for
/// 2 s, then Completed with the next buffer). The buffer commits as `commit` commits it: it
/// runs in the same order, only no later than Metal's.
- (void)commitAndHold;

/// Made by the queue (see RgfxCommandQueue): binds the buffer to its queue, its
/// guest-picked `cbObjId`, the queue's submission `ring`, and whether it retains its
/// references. Constructs the RgfxEncoder over `ring` for (queue, cb).
+ (instancetype)commandBufferForQueue:(RgfxCommandQueue *)queue
                                 ring:(RgfxRingWriter *)ring
                              cbObjId:(uint64_t)cbObjId
                             retained:(BOOL)retained
                               device:(nullable id<MTLDevice>)device
                           serializer:(nullable RgfxSerializer *)serializer;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

#ifdef __cplusplus
/// Room for `length` bytes in the buffer's own upload chunks, which go back as it completes: the
/// bytes to write, with the buffer and the offset they lie at. Null where no chunk is had, and
/// the buffer is then of no more use.
- (nullable uint8_t *)rgfxStageUpload:(uint64_t)length
                               buffer:(id<MTLBuffer> _Nullable __strong *_Nonnull)buffer
                               offset:(uint64_t *_Nonnull)offset;

/// Commits the buffer as an upload into a texture that no call waits for, counted in `uploads`:
/// its op stream has it signal its end, and the buffers posted from here on name it.
- (void)rgfxCommitUpload:(RgfxTextureUploads &)uploads;
#endif

/// The error options the buffer's descriptor asked for (errorOptions answers them).
- (void)rgfxSetErrorOptions:(MTLCommandBufferErrorOption)options;

/// Encodes the buffer's one encoder, a video encoder on the session `session`, of `codec`
/// (RGFX_VIDEO_CODEC_*), holding one decode (RGFX_OP_VIDEO_DECODE_H264 or _H265): the access unit
/// that is `bitstream`'s first `bytes` bytes, after the `size` bytes of parameter sets at
/// `parameterSets`, into the surface `luma` and `chroma` lie over, which the buffer writes, and
/// whose planes hold `outputRows` luma rows (the op's output_rows; 0 for the textures' own). The
/// video driver's (RgfxVideoChannel.hpp).
- (void)rgfxEncodeVideoSession:(uint64_t)session
                         codec:(uint32_t)codec
                 parameterSets:(nullable const uint8_t *)parameterSets
                          size:(uint32_t)size
                     bitstream:(id<MTLBuffer>)bitstream
                       ofBytes:(uint64_t)bytes
                          luma:(id<MTLTexture>)luma
                        chroma:(id<MTLTexture>)chroma
                    outputRows:(uint32_t)outputRows;

/// Encodes the buffer's one encoder, a video encoder on the encode session `session`, of `codec`
/// (RGFX_VIDEO_CODEC_*), holding one encode (RGFX_OP_VIDEO_ENCODE_H264 or _H265, `body`, its
/// texture and buffer ids filled here): of the source surface `luma` and `chroma` lie over, which
/// the buffer reads, into `output`, which it writes, the access unit at `body`'s bitstream_offset
/// and the result at its result_offset; after the settings at `settings` where they changed (null
/// for none). The video driver's (RgfxVideoChannel.hpp).
- (void)rgfxEncodeVideoSession:(uint64_t)session
                         codec:(uint32_t)codec
                        encode:(RgfxVideoOpEncode)body
                      settings:(nullable const RgfxVideoEncodeSettings *)settings
                          luma:(id<MTLTexture>)luma
                        chroma:(id<MTLTexture>)chroma
                        output:(id<MTLBuffer>)output;

@end

// --- the encoders ------------------------------------------------------------

/// A device that says whether its host makes mesh pipelines (RGFX_FEATURE_MESH_PIPELINES), and so
/// takes the object and mesh stages' commands.
@protocol RgfxMeshPipelineDevice
- (BOOL)rgfxMakesMeshPipelines;
@end

/// What the four command encoders share: the stream they write, the command buffer that made them,
/// and the members every encoder of Metal's has (MTLCommandEncoder and its SPI).
@interface RgfxCommandEncoder : NSObject {
@protected
	RgfxEncoder *_enc; // borrowed: the command buffer's encoder, or a sub-encoder's segment
	__weak id<MTLDevice> _device;
	// Its command buffer, held from the encoder's making until its endEncoding, as Metal's encoders
	// hold theirs (measured on the M3 Max, an AMD 5300M and an Intel 630): `_enc` is the buffer's.
	// `_commandBuffer` answers commandBuffer, nil from the encoder's end.
	__weak id<MTLCommandBuffer> _commandBuffer;
	id<MTLCommandBuffer> _Nullable _commandBufferHold;
	uint64_t _traceId;
	NSString *_Nullable _encLabel;
	// Nil unless its command buffer was asked for its encoders' status.
	RgfxEncoderInfo *_Nullable _info;
}
/// `enc` is the command buffer's RgfxEncoder (borrowed).
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
@property(nonatomic, readonly, nullable) id<MTLDevice> device;
@property(nonatomic, copy, nullable) NSString *label;
- (void)insertDebugSignpost:(NSString *)string;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages;
- (void)endEncoding;
@end

/// A render command encoder: each selector forwards to the matching RgfxEncoder
/// render op. The pass framing (RGFX_OP_ENCODER_BEGIN_RENDER) is written by the
/// command buffer when it vends the encoder; `endEncoding` writes RGFX_OP_ENCODER_END
/// — unless this encoder belongs to a parallel render encoder, which owns the framing.
@interface RgfxRenderCommandEncoder : RgfxCommandEncoder <MTLRenderCommandEncoder>
/// The render encoder SPI the system's GL renderer sends after it clears the depth or the stencil
/// attachment with a draw, which Metal's x86 encoders answer (measured: macOS 26.7.1, an AMD 5300M
/// and an Intel 630, with no change to the pass): marks for the driver's own clear state, which the
/// device does not keep. Each posts nothing.
- (void)setDepthCleared;
- (void)setStencilCleared;
/// `enc` is the command buffer's RgfxEncoder (borrowed); `emitEnd` is NO for a
/// sub-encoder of a parallel render encoder (the parallel encoder writes the END). The object
/// and mesh stages' commands are sent where `device` makes mesh pipelines
/// (RgfxMeshPipelineDevice), and dropped elsewhere.
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                        emitEnd:(BOOL)emitEnd
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                         device:(nullable id<MTLDevice>)device NS_UNAVAILABLE;
/// Whether the object and mesh stages' commands are sent, as the device answers at the encoder's
/// making (a unit test's encoder has no device).
- (void)rgfxSetMeshPipelines:(BOOL)meshes;
@end

/// A compute command encoder: each selector forwards to the matching RgfxEncoder
/// compute op.
@interface RgfxComputeCommandEncoder : RgfxCommandEncoder <MTLComputeCommandEncoder>
@end

/// A blit command encoder: each selector forwards to the matching RgfxEncoder blit op.
@interface RgfxBlitCommandEncoder : RgfxCommandEncoder <MTLBlitCommandEncoder>
@end

/// A parallel render command encoder: one render pass whose sub-encoders encode into
/// the same RgfxEncoder. It writes the pass framing; each `renderCommandEncoder` it
/// vends forwards ops to the shared RgfxEncoder without its own begin/end, and this
/// encoder's `endEncoding` writes the single RGFX_OP_ENCODER_END.
@interface RgfxParallelRenderCommandEncoder : RgfxCommandEncoder <MTLParallelRenderCommandEncoder>
@end

NS_ASSUME_NONNULL_END

#endif // RGFX_COMMAND_OBJECTS_H_
