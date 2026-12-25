/*
 * RgfxPipelineState: what a render and a compute pipeline state share
 * (RgfxRenderPipelineState, RgfxComputePipelineState). Each is posted with the seqno its answer
 * comes back by, an RgfxPipelineReflection on the completion ring, which the reply reader hands to
 * the state registered for it; and each answers the same members of Metal's pipeline protocols
 * and their SPI from it.
 */

#ifndef RGFX_PIPELINE_STATE_H_
#define RGFX_PIPELINE_STATE_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#include <memory>

#include "RgfxKnownPipelines.hpp"
#include "reims_graphics_wire.h"

class RgfxReplyReader;
class RgfxSerializer;
struct RgfxPipelinePost;
struct RgfxPipelineReply;

NS_ASSUME_NONNULL_BEGIN

@interface RgfxPipelineState : RgfxResource {
@protected
	// The host's reflection, filled once the create's answer arrives through the reply reader;
	// until then `_haveReflection` is NO and the getters answer documented placeholders.
	RgfxPipelineReflection _reflection;
	BOOL _haveReflection;
	// What the descriptor asked, answered until the reflection says it.
	BOOL _supportIndirectCommandBuffers;
}

/// Designated initialiser: wraps an already-posted create. `objId` and `seqno` are
/// the create's; `label` is kept locally (diagnostics).
- (instancetype)initWithObjId:(uint64_t)objId
                        seqno:(uint64_t)seqno
                        label:(nullable NSString *)label
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_DESIGNATED_INITIALIZER;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

/// Keeps how the create was posted (`post`, against `known`): one posted without waiting takes the
/// equal create's reflection at once and later its own answer, and a keyed one's answer is kept
/// in `known` once the device accepted it. Before the state registers.
- (void)rgfxTakePost:(const RgfxPipelinePost &)post known:(const std::shared_ptr<RgfxKnownPipelines> &)known;

/// Keeps how the pipeline's texture writes round floats, which every pipeline descriptor of
/// Metal's says (0, its default, where the guest's Metal has no such member). The host rounds as
/// its default.
- (void)rgfxTakeRoundingOf:(id)descriptor;

/// Stores the create's answer; the getters then report it.
- (void)rgfxFillReflection:(const RgfxPipelineReply *)r;

/// The create's ring seqno, the key the host's RgfxPipelineReflection reply is
/// matched by.
@property(nonatomic, readonly) uint64_t rgfxSeqno;

/// Registers with `reader` for the RgfxPipelineReflection the host posts for this
/// create's seqno: when it arrives, the reflection getters below stop answering
/// placeholders and report the host's values. The device's Pipelines category calls this
/// after the create; a unit test calls it directly before feeding the reply.
- (void)rgfxRegisterWithReplyReader:(RgfxReplyReader *)reader;

/// Whether the host is known to have compiled the pipeline, shared with the states of equal
/// creates: a completed command buffer that names it sets it. Never null.
@property(nonatomic, readonly) const RgfxPipelineCompiled &rgfxCompiled;

/// Whether the host answered the create with a refusal (RGFX_PIPELINE_REFUSED): it made no
/// pipeline, so the device's creators answer nil and an NSError, as Metal's do. NO for a create
/// posted without waiting (rgfxDeferred), whose answer comes after.
@property(nonatomic, readonly) BOOL rgfxRefused;

/// Whether the create was posted without waiting for its answer, its descriptor equal to one the
/// device accepted for this process.
@property(nonatomic, readonly) BOOL rgfxDeferred;

// The members of MTLRenderPipelineState and MTLComputePipelineState the two answer alike.
@property(nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property(nonatomic, readonly) MTLResourceID gpuResourceID;
@property(nonatomic, readonly) BOOL supportIndirectCommandBuffers;
@property(nonatomic, readonly) MTLShaderValidation shaderValidation;
@property(nonatomic, readonly, nullable) id reflection;
@property(nonatomic, readonly) NSUInteger allocatedSize;
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions;
- (uint64_t)uniqueIdentifier;

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_PIPELINE_STATE_H_
