/*
 * descriptor_tests: the bundle leaves an app's descriptors as it found them (RgfxDescriptorRead.h),
 * part of the Metal shell's check (shell_tests.mm calls rgfxDescriptorTests; guest/bundle/Makefile
 * `test`). Every create and encoder that reads a descriptor of the app's is given one here, and
 * after it the descriptor equals a fresh one, has its hash, and holds no entry it did not hold.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <objc/message.h>

#import "RgfxBinaryArchive.h"
#import "RgfxCommandObjects.h"
#import "RgfxComputePipelineState.h"
#import "RgfxDescriptorRead.h"
#import "RgfxFunction.h"
#import "RgfxPipelineReflection.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxStateCache.h"

#include "RgfxObjectModel.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"
#include "reims_graphics_wire.h"
#include "rgfx_test_ring.hpp" // CHECK, g_checks

void rgfxDescriptorTests();

namespace {

// A device that takes every message, and a queue over plain memory. Never freed: objects let go
// post their destroys through it after the test.
struct Taking {
	uint64_t seqno = 0;
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxRingWriter &control = *new RgfxRingWriter(&Taking::forward, this, 0x1000);
	RgfxSerializer &ser = *new RgfxSerializer(control, ids);
	TestRing &submit = *new TestRing(0x8000);
	RgfxRingWriter &submitWriter =
	    *new RgfxRingWriter(submit.base(), submit.dataSize, 1, TestRing::doorbell, nullptr);
	RgfxCommandQueue *queue = nil;

	Taking()
	{
		submit.setConsumerIdle(1);
		queue = [RgfxCommandQueue queueWithSubmitRing:&submitWriter
		                                 submitOffset:0
		                               completeOffset:0
		                             completeDataSize:0
		                                          ids:&ids
		                                     maxCount:0
		                                       device:nil
		                                   serializer:&ser];
	}

	static bool forward(void *context, const void *, uint32_t, uint64_t *seqno, uint32_t *status)
	{
		*seqno = ++static_cast<Taking *>(context)->seqno;
		if (status != nullptr)
			*status = RGFX_STATUS_OK;
		return true;
	}

	RgfxFunction *function(NSString *name)
	{
		return [RgfxFunction functionWithLibrary:nil
		                                    name:name
		                               constants:nullptr
		                                   count:0
		                                  device:nil
		                              serializer:&ser];
	}
};

// How many entries of `array` were made, of the first 4, which every array has: 0 for one that does
// not tell.
int made(id array)
{
	const SEL peek = sel_registerName("_descriptorAtIndex:");
	int n = 0;
	for (NSUInteger i = 0; [array respondsToSelector:peek] && i < 4; i++)
		n += reinterpret_cast<id (*)(id, SEL, NSUInteger)>(objc_msgSend)(array, peek, i) != nil;
	return n;
}

// Gives `use` a descriptor of `make`'s, and checks it against a fresh one after; `arrays` answers
// the descriptor's arrays whose entries are counted.
void leaves(const char *what, id (^make)(void), void (^use)(id), NSArray *(^arrays)(id) = nil)
{
	@autoreleasepool {
		id used = make(), fresh = make();
		CHECK([used isEqual:fresh] && [used hash] == [fresh hash]);
		use(used);
		int entries = 0, freshEntries = 0;
		if (arrays != nil) {
			for (id array in arrays(used))
				entries += made(array);
			for (id array in arrays(fresh))
				freshEntries += made(array);
		}
		const bool same = [used isEqual:fresh] && [fresh isEqual:used] &&
		                  [used hash] == [fresh hash] && entries == freshEntries;
		if (!same)
			std::printf("descriptor_tests: %s changes its descriptor\n", what);
		CHECK(same);
	}
}

void test_descriptors_are_left_as_they_were()
{
	Taking t;
	RgfxSerializer *ser = &t.ser;
	RgfxFunction *vertex = t.function(@"v"), *fragment = t.function(@"f"), *kernel = t.function(@"k");
	RgfxFunction *mesh = t.function(@"m");
	NSError *e = nil;
	MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
	RgfxBinaryArchive *archive = [RgfxBinaryArchive archiveWithDescriptor:ad
	                                                               device:nil
	                                                         architecture:@"arch"
	                                                                error:&e];
	CHECK(archive != nil);
	// The arrays that tell which entries were made: what RgfxEntries reads by.
	CHECK([[[MTLRenderPipelineDescriptor alloc] init].colorAttachments
	    respondsToSelector:sel_registerName("_descriptorAtIndex:")]);
	CHECK([[[MTLRenderPassDescriptor alloc] init].colorAttachments
	    respondsToSelector:sel_registerName("_descriptorAtIndex:")]);

	id (^render)(void) = ^id {
		MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
		d.vertexFunction = vertex;
		d.fragmentFunction = fragment;
		d.colorAttachments[1].pixelFormat = MTLPixelFormatBGRA8Unorm;
		MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
		vd.attributes[1].format = MTLVertexFormatFloat2;
		vd.attributes[1].bufferIndex = 2;
		vd.layouts[2].stride = 8;
		d.vertexDescriptor = vd;
		return d;
	};
	NSArray *(^renderArrays)(id) = ^NSArray *(MTLRenderPipelineDescriptor *d) {
		return @[ d.colorAttachments, d.vertexBuffers, d.fragmentBuffers ];
	};
	leaves("a render pipeline", render, ^(id d) {
		NSError *err = nil;
		CHECK([RgfxRenderPipelineState renderPipelineStateWithDescriptor:d device:nil serializer:ser
		                                                          error:&err] != nil);
	}, renderArrays);
	leaves("a render pipeline without a vertex descriptor", ^id {
		MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
		d.vertexFunction = vertex;
		return d;
	}, ^(id d) {
		NSError *err = nil;
		CHECK([RgfxRenderPipelineState renderPipelineStateWithDescriptor:d device:nil serializer:ser
		                                                          error:&err] != nil);
		CHECK([archive addRenderPipelineFunctionsWithDescriptor:d error:&err]);
	}, renderArrays);
	leaves("a render pipeline's reflection", render, ^(MTLRenderPipelineDescriptor *d) {
		(void)RgfxRenderPipelineReflectionOf(d.vertexFunction, RgfxVertexInputOf(d), d.fragmentFunction,
		                                     MTLPipelineOptionArgumentInfo);
	}, renderArrays);
	leaves("a binary archive's render pipeline", render, ^(id d) {
		NSError *err = nil;
		CHECK([archive addRenderPipelineFunctionsWithDescriptor:d error:&err]);
	}, renderArrays);
	leaves("a tile pipeline", ^id {
		MTLTileRenderPipelineDescriptor *d = [[MTLTileRenderPipelineDescriptor alloc] init];
		d.tileFunction = kernel;
		return d;
	}, ^(id d) {
		NSError *err = nil;
		CHECK([archive addTileRenderPipelineFunctionsWithDescriptor:d error:&err]);
	}, ^NSArray *(MTLTileRenderPipelineDescriptor *d) {
		return @[ d.colorAttachments, d.tileBuffers ];
	});
	leaves("a mesh pipeline", ^id {
		MTLMeshRenderPipelineDescriptor *d = [[MTLMeshRenderPipelineDescriptor alloc] init];
		d.meshFunction = mesh;
		d.fragmentFunction = fragment;
		d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
		return d;
	}, ^(id d) {
		NSError *err = nil;
		CHECK([RgfxRenderPipelineState meshRenderPipelineStateWithDescriptor:d device:nil serializer:ser
		                                                    maxTotalThreads:1024 error:&err] != nil);
	}, ^NSArray *(MTLMeshRenderPipelineDescriptor *d) {
		return @[ d.colorAttachments, d.objectBuffers, d.meshBuffers, d.fragmentBuffers ];
	});

	void (^compute)(id) = ^(MTLComputePipelineDescriptor *d) {
		NSError *err = nil;
		CHECK([RgfxComputePipelineState computePipelineStateWithDescriptor:d device:nil serializer:ser
		                                                            error:&err] != nil);
		CHECK([archive addComputePipelineFunctionsWithDescriptor:d error:&err]);
	};
	// Its stage input descriptor, set by none here, is one the getter makes: asked of no descriptor
	// that is compared.
	leaves("a compute pipeline", ^id {
		MTLComputePipelineDescriptor *d = [[MTLComputePipelineDescriptor alloc] init];
		d.computeFunction = kernel;
		return d;
	}, compute, ^NSArray *(MTLComputePipelineDescriptor *d) { return @[ d.buffers ]; });
	leaves("a compute pipeline with a stage input", ^id {
		MTLComputePipelineDescriptor *d = [[MTLComputePipelineDescriptor alloc] init];
		d.computeFunction = kernel;
		MTLStageInputOutputDescriptor *in = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		in.attributes[1].format = MTLAttributeFormatFloat2;
		in.attributes[1].bufferIndex = 2;
		in.layouts[2].stride = 8;
		d.stageInputDescriptor = in;
		return d;
	}, compute, ^NSArray *(MTLComputePipelineDescriptor *d) { return @[ d.buffers ]; });

	RgfxStateCache *states = [[RgfxStateCache alloc] initWithDevice:nil serializer:ser];
	// One face set: the making of both would leave the hash as it was.
	leaves("a depth-stencil state", ^id {
		MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
		d.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionEqual;
		return d;
	}, ^(id d) { CHECK([states depthStencilStateWithDescriptor:d] != nil); });

	id (^pass)(void) = ^id {
		MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
		d.colorAttachments[1].loadAction = MTLLoadActionClear;
		d.renderTargetWidth = d.renderTargetHeight = 4;
		return d;
	};
	NSArray *(^passArrays)(id) = ^NSArray *(MTLRenderPassDescriptor *d) {
		return @[ d.colorAttachments, d.sampleBufferAttachments ];
	};
	id<MTLCommandBuffer> cb = [t.queue commandBuffer];
	leaves("a render pass", pass, ^(id d) {
		[[cb renderCommandEncoderWithDescriptor:d] endEncoding];
	}, passArrays);
	leaves("a parallel render pass", pass, ^(id d) {
		id<MTLParallelRenderCommandEncoder> parallel = [cb parallelRenderCommandEncoderWithDescriptor:d];
		[[parallel renderCommandEncoder] endEncoding];
		[parallel endEncoding];
	}, passArrays);
	leaves("a compute pass", ^id { return [MTLComputePassDescriptor computePassDescriptor]; }, ^(id d) {
		[[cb computeCommandEncoderWithDescriptor:d] endEncoding];
	}, ^NSArray *(MTLComputePassDescriptor *d) { return @[ d.sampleBufferAttachments ]; });
	leaves("a blit pass", ^id { return [MTLBlitPassDescriptor blitPassDescriptor]; }, ^(id d) {
		[[cb blitCommandEncoderWithDescriptor:d] endEncoding];
	}, ^NSArray *(MTLBlitPassDescriptor *d) { return @[ d.sampleBufferAttachments ]; });
}

} // namespace

void rgfxDescriptorTests()
{
	@autoreleasepool {
		test_descriptors_are_left_as_they_were();
	}
}
