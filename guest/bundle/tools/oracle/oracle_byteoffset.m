// oracle_byteoffset: what a buffer-offset call reads on a slot last set with bytes. An encoder
// sets kWords 32-bit words with set*Bytes:length:atIndex: at one slot, after other bytes at
// another slot (so the words don't start whatever memory the encoder lays them in), then sends
// set*BufferOffset:atIndex: to the first slot, and its shader copies the slot's first word out.
//   oracle_byteoffset DEVICE
// DEVICE is a substring of the device's name (`AMD`, `Intel`, `Apple`). Word i of the slot's bytes
// is 0xB0000000 + i, of the other slot's 0xA0000000 + i. For each of a compute encoder, a render
// encoder's vertex slots and its fragment slots, one line a case:
//   none        no offset call: word 0
//   0, 16, 256  that offset
//   after       offset 256, then other bytes set at the other slot
//   again       offset 256 twice
//   rebound     a buffer of words 0xC0000000 + i set at the slot at offset 32, then offset 16
//   STAGE CASE: 0xWORD (the bytes' word N | the other slot's | the buffer's | ?), status S
// Metal's header asks for a buffer at the slot before an offset call, and its validation layer
// aborts on one with none; this measures what an app without that layer sees.
// What it found: docs/graphics-kext/dgpu-oracle.md, Q56.
// Build: see README.md.
#import "oracle_common.h"

enum { kWords = 512, kSlot = 3, kOther = 4, kOut = 0 };

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void c(device uint *out [[buffer(0)]], constant uint *in [[buffer(3)]],\n"
     "              constant uint *other [[buffer(4)]])\n"
     "{ out[0] = in[0]; out[1] = other[0]; }\n"
     "vertex void v(device uint *out [[buffer(0)]], constant uint *in [[buffer(3)]],\n"
     "              constant uint *other [[buffer(4)]], uint i [[vertex_id]])\n"
     "{ if (i == 0) { out[0] = in[0]; out[1] = other[0]; } }\n"
     "vertex float4 full(uint i [[vertex_id]])\n"
     "{ return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0); }\n"
     "fragment float4 f(device uint *out [[buffer(0)]], constant uint *in [[buffer(3)]],\n"
     "                  constant uint *other [[buffer(4)]])\n"
     "{ out[0] = in[0]; out[1] = other[0]; return float4(1.0); }\n";

static const char *kStages[] = {"compute", "vertex", "fragment"};
static const char *kCases[] = {"none", "0", "16", "256", "after", "again", "rebound"};

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> compute;
static id<MTLRenderPipelineState> vertexOnly, shaded;

static void bytes(id enc, int stage, uint32_t first, NSUInteger slot)
{
	uint32_t w[kWords];
	for (uint32_t i = 0; i < kWords; i++)
		w[i] = first + i;
	if (stage == 0)
		[(id<MTLComputeCommandEncoder>)enc setBytes:w length:sizeof(w) atIndex:slot];
	else if (stage == 1)
		[(id<MTLRenderCommandEncoder>)enc setVertexBytes:w length:sizeof(w) atIndex:slot];
	else
		[(id<MTLRenderCommandEncoder>)enc setFragmentBytes:w length:sizeof(w) atIndex:slot];
}

static void buffer(id enc, int stage, id<MTLBuffer> b, NSUInteger offset, NSUInteger slot)
{
	if (stage == 0)
		[(id<MTLComputeCommandEncoder>)enc setBuffer:b offset:offset atIndex:slot];
	else if (stage == 1)
		[(id<MTLRenderCommandEncoder>)enc setVertexBuffer:b offset:offset atIndex:slot];
	else
		[(id<MTLRenderCommandEncoder>)enc setFragmentBuffer:b offset:offset atIndex:slot];
}

static void offset(id enc, int stage, NSUInteger offset, NSUInteger slot)
{
	if (stage == 0)
		[(id<MTLComputeCommandEncoder>)enc setBufferOffset:offset atIndex:slot];
	else if (stage == 1)
		[(id<MTLRenderCommandEncoder>)enc setVertexBufferOffset:offset atIndex:slot];
	else
		[(id<MTLRenderCommandEncoder>)enc setFragmentBufferOffset:offset atIndex:slot];
}

static void name(uint32_t word, char *out, size_t size)
{
	uint32_t at = word & 0x0FFFFFFFu;
	const char *whose = word >> 28 == 0xB   ? "the bytes'"
	                    : word >> 28 == 0xA ? "the other slot's"
	                    : word >> 28 == 0xC ? "the buffer's"
	                                        : NULL;
	if (whose != NULL && at < kWords)
		snprintf(out, size, "%s word %u", whose, at);
	else
		snprintf(out, size, "?");
}

static void run(int stage, int which, id<MTLBuffer> own, id<MTLTexture> target)
{
	id<MTLBuffer> out = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
	memset(out.contents, 0xEE, 16);
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id enc;
	if (stage == 0) {
		enc = [cb computeCommandEncoder];
		[enc setComputePipelineState:compute];
	} else {
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = target;
		pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		enc = [cb renderCommandEncoderWithDescriptor:pass];
		[enc setRenderPipelineState:stage == 1 ? vertexOnly : shaded];
	}
	buffer(enc, stage, out, 0, kOut);
	bytes(enc, stage, 0xA0000000u, kOther);
	bytes(enc, stage, 0xB0000000u, kSlot);
	switch (which) {
	case 1:
		offset(enc, stage, 0, kSlot);
		break;
	case 2:
		offset(enc, stage, 16, kSlot);
		break;
	case 3:
		offset(enc, stage, 256, kSlot);
		break;
	case 4:
		offset(enc, stage, 256, kSlot);
		bytes(enc, stage, 0xA0000000u, kOther);
		break;
	case 5:
		offset(enc, stage, 256, kSlot);
		offset(enc, stage, 256, kSlot);
		break;
	case 6:
		buffer(enc, stage, own, 32, kSlot);
		offset(enc, stage, 16, kSlot);
		break;
	default:
		break;
	}
	if (stage == 0)
		[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	else
		[enc drawPrimitives:stage == 1 ? MTLPrimitiveTypePoint : MTLPrimitiveTypeTriangle
		        vertexStart:0
		        vertexCount:stage == 1 ? 1 : 3];
	[enc endEncoding];
	oracle_commit_wait(cb, NULL, NULL);
	const uint32_t *words = out.contents;
	char in[64], other[64];
	name(words[0], in, sizeof in);
	name(words[1], other, sizeof other);
	printf("%s %s: 0x%08x (%s); the other slot reads %s; status %ld\n", kStages[stage],
	       kCases[which], words[0], in, other, (long)cb.status);
	fflush(stdout);
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		dev = oracle_device(argc > 1 ? argv[1] : "Apple");
		oracle_header("oracle_byteoffset", dev);
		queue = [dev newCommandQueue];
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&err];
		if (lib == nil) {
			fprintf(stderr, "library: %s\n", err.description.UTF8String);
			return 3;
		}
		compute = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"c"]
		                                             error:&err];
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		d.vertexFunction = [lib newFunctionWithName:@"full"];
		d.fragmentFunction = [lib newFunctionWithName:@"f"];
		shaded = [dev newRenderPipelineStateWithDescriptor:d error:&err];
		d.vertexFunction = [lib newFunctionWithName:@"v"];
		d.fragmentFunction = nil;
		d.rasterizationEnabled = NO;
		d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
		vertexOnly = [dev newRenderPipelineStateWithDescriptor:d error:&err];
		if (compute == nil || shaded == nil || vertexOnly == nil) {
			fprintf(stderr, "pipeline: %s\n", err.description.UTF8String);
			return 3;
		}
		MTLTextureDescriptor *t = [MTLTextureDescriptor
		    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                 width:1
		                                height:1
		                             mipmapped:NO];
		t.usage = MTLTextureUsageRenderTarget;
		t.storageMode = MTLStorageModePrivate;
		id<MTLTexture> target = [dev newTextureWithDescriptor:t];
		id<MTLBuffer> own = [dev newBufferWithLength:kWords * 4
		                                     options:MTLResourceStorageModeShared];
		for (uint32_t i = 0; i < kWords; i++)
			((uint32_t *)own.contents)[i] = 0xC0000000u + i;
		for (int stage = 0; stage < 3; stage++)
			for (int which = 0; which < 7; which++)
				run(stage, which, own, target);
	}
	return 0;
}
