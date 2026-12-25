/*
 * RgfxPipelineState: see RgfxPipelineState.h. Our own ObjC++; no Apple private SPI.
 */

#import "RgfxPipelineState.h"
#include "RgfxLogOnce.hpp"
#import "RgfxInterop.h"
#import "RgfxUnsupported.h"

#import <objc/message.h>

#include <utility>

#include "RgfxLog.hpp"
#include "RgfxReplyReader.hpp"
#include "RgfxSerializer.hpp"

@implementation RgfxPipelineState {
	uint64_t _seqno;
	// A keyed create's key, and the known pipelines its answer is kept in once accepted, until
	// it registers; a create posted without waiting has its own answer to wait for.
	std::shared_ptr<RgfxKnownPipelines> _known;
	RgfxPipelineKey _key;
	BOOL _deferred;
	RgfxPipelineAnswer _answer;
	RgfxPipelineCompiled _compiled;
	NSInteger _textureWriteRoundingMode; // the descriptor's (its SPI)
}

- (instancetype)initWithObjId:(uint64_t)objId
                        seqno:(uint64_t)seqno
                        label:(NSString *)label
                       device:(id<MTLDevice>)device
                   serializer:(RgfxSerializer *)serializer
{
	self = [super initWithObjId:objId device:device serializer:serializer];
	if (self) {
		_seqno = seqno;
		_compiled = std::make_shared<std::atomic<bool>>(false);
		self.label = label;
	}
	return self;
}

// The host drops the pipeline as the app lets it go, after any command buffer that names it (each
// keeps it while it runs).
- (void)dealloc
{
	[self rgfxRetireThen:nullptr];
}

- (void)rgfxTakePost:(const RgfxPipelinePost &)post known:(const std::shared_ptr<RgfxKnownPipelines> &)known
{
	if (post.compiled != nullptr)
		_compiled = post.compiled;
	if (post.deferred) {
		_reflection = post.reflection;
		_reflection.header.seqno = _seqno;
		_reflection.obj_id = self.rgfxObjId;
		_reflection.gpu_resource_id = 0; // its own, which gpuResourceID waits for
		_haveReflection = YES;
		_deferred = YES;
	} else if (post.keyed) {
		_known = known;
		_key = post.key;
	}
}

- (void)rgfxTakeRoundingOf:(id)descriptor
{
	SEL rounding = sel_registerName("textureWriteRoundingMode");
	if ([descriptor respondsToSelector:rounding])
		_textureWriteRoundingMode = ((NSInteger (*)(id, SEL))objc_msgSend)(descriptor, rounding);
	if (_textureWriteRoundingMode != 0)
		RgfxLogUnsupported([self class], rounding,
		                   "a texture write rounding mode other than the default (the bundle sends "
		                   "none: the host's pipeline rounds as its default)");
}

RGFX_ANSWERS(uint64_t, rgfxSeqno, _seqno)
RGFX_ANSWERS(BOOL, rgfxDeferred, _deferred)

- (const RgfxPipelineCompiled &)rgfxCompiled
{
	return _compiled;
}

- (void)rgfxRegisterWithReplyReader:(RgfxReplyReader *)reader
{
	if (reader == nullptr) {
		return;
	}
	// Weak capture: if the caller releases this state before its reflection arrives,
	// the one-shot handler is a no-op (the reflection is then moot).
	__weak RgfxPipelineState *weakSelf = self;
	if (_deferred) {
		// Its own answer: the resource ID gpuResourceID waits for.
		reader->expectReflection(_seqno, [weakSelf](const RgfxPipelineReply &r) {
			RgfxPipelineState *strongSelf = weakSelf;
			if (strongSelf != nil)
				[strongSelf rgfxTakeAnswer:&r];
		});
		return;
	}
	// A keyed create's answer is kept once the device accepted it, so equal creates need not wait.
	std::shared_ptr<RgfxKnownPipelines> known = std::move(_known);
	const RgfxPipelineKey key = _key;
	const RgfxPipelineCompiled compiled = _compiled;
	reader->expectReflection(_seqno, [weakSelf, known, key, compiled](const RgfxPipelineReply &r) {
		if (known)
			known->learn(key, r, compiled);
		RgfxPipelineState *strongSelf = weakSelf;
		if (strongSelf != nil)
			[strongSelf rgfxFillReflection:&r];
	});
}

// A create posted without waiting: its own answer, whose resource ID gpuResourceID answers. A
// refusal (the platform could not make the pipeline, its descriptor though equal to an accepted
// one's) shows only there, as 0, and in the command buffers that name it.
- (void)rgfxTakeAnswer:(const RgfxPipelineReflection *)r
{
	_answer.take(*r);
	if (r->status != RGFX_PIPELINE_OK && rgfxLogFirst((__bridge const void *)[self class], r->status))
		rgfxLogLine(@"RGFX: the device refused %@ %llu, made as an equal one it accepted",
		            NSStringFromClass([self class]), static_cast<unsigned long long>(self.rgfxObjId));
}

- (void)rgfxFillReflection:(const RgfxPipelineReply *)r
{
	_reflection = *r;
	_haveReflection = YES;
}

RGFX_ANSWERS(BOOL, rgfxRefused, _haveReflection && _reflection.status == RGFX_PIPELINE_REFUSED)

// --- what the host's reflection answers ---------------------------------------------

- (NSUInteger)maxTotalThreadsPerThreadgroup
{
	if (_haveReflection) {
		return static_cast<NSUInteger>(_reflection.max_total_threads_per_threadgroup);
	}
	return 1024; // Metal's common threadgroup floor until reflection is read
}

- (MTLResourceID)gpuResourceID
{
	if (_deferred) {
		RgfxSerializer *serializer = [self serializer];
		const uint64_t seqno = _seqno;
		return (MTLResourceID){ _answer.resourceId([serializer, seqno] {
			if (serializer != nullptr)
				serializer->awaitAnswer(seqno);
		}) };
	}
	if (_haveReflection) {
		return (MTLResourceID){ _reflection.gpu_resource_id };
	}
	return (MTLResourceID){0}; // 0 until the reflection reply carries the real id
}

- (BOOL)supportIndirectCommandBuffers
{
	if (_haveReflection)
		return (_reflection.flags & RGFX_PIPELINE_REFLECT_SUPPORT_ICB) != 0;
	return _supportIndirectCommandBuffers;
}

// The device validates no shader, so no pipeline of it runs with validation.
RGFX_ANSWERS(MTLShaderValidation, shaderValidation, MTLShaderValidationDisabled)

// Metal's answer for every pipeline a device (not a Metal 4 compiler) makes.
RGFX_ANSWERS(id, reflection, nil)

// --- Metal's private members, as its pipelines answer them (measured: macOS 27, M3 Max) ---

// 0 for every pipeline, one that supports indirect command buffers too.
RGFX_ANSWERS(uint64_t, gpuAddress, 0)

// Unique and stable for the object while it lives: Metal's is an address inside its pipeline
// object, ours the object's address.
RGFX_ANSWERS(uint64_t, uniqueIdentifier,
             static_cast<uint64_t>(reinterpret_cast<uintptr_t>((__bridge void *)self)))

// --- the members both pipelines' SPI has --------------------------------------------
// As Metal's base pipelines, _MTLRenderPipelineState and _MTLComputePipelineState, answer them
// (macOS 27.0.1).

// Metal's base pipeline answers gpuResourceID with gpuHandle, and gpuHandle with resourceIndex: so
// these answer gpuResourceID's value, the one the host numbered the pipeline by.
RGFX_ANSWERS(uint64_t, resourceIndex, [self gpuResourceID]._impl)
RGFX_ANSWERS(uint64_t, gpuHandle, [self resourceIndex])

// No binaries: the base answers so for every pipeline.
RGFX_ANSWERS(NSDictionary *, pipelineBinaries, @{})

// MTLShaderValidationDisabled, as shaderValidation answers.
RGFX_ANSWERS(NSInteger, shaderValidationState, MTLShaderValidationDisabled)

// The descriptor's rounding of floats on texture writes, as the base keeps it.
RGFX_ANSWERS(NSInteger, textureWriteRoundingMode, _textureWriteRoundingMode)

// --- not on the wire ------------------------------------------------------------------
// The host answers no pipeline's memory or imageblock queries yet (RgfxPipelineReflection
// carries none): 0, logged.

- (NSUInteger)allocatedSize
{
	RGFX_UNSUPPORTED("a pipeline's allocated size (not in the host's reflection)");
	return 0;
}

- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions
{
	RGFX_UNSUPPORTED("imageblock memory queries (not in the host's reflection)");
	return 0;
}

@end
