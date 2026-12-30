/*
 * residency_probe: what a kernel reads and writes through a residency set alone, in a guest or on
 * a Mac. A shader reaches the set's allocations by the addresses and resource ids an argument
 * buffer holds, and no encoder names them, so each case fails where the driver does its work only
 * for a resource an encoder names. A line a case, PASS or FAIL with the words that were wrong and
 * the first of them, or KNOWN for one that fails for a reason written down; exits 1 where one failed.
 *
 *   residency_probe        the cases
 *   residency_probe cost   what a commit takes beside sets of many allocations, none changed
 *   residency_probe joins  what 10,000 buffers take to join a set, five times
 *
 * Needs macOS 15 (built by `make -C guest/bundle residency-probe`).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Words { device uint *at; };\n"
     "struct Outer { constant Words *inner; };\n"
     "struct Read { texture2d<uint, access::read> t; };\n"
     "struct Sampled { texture2d<float> t; };\n"
     "struct Write { texture2d<uint, access::write> t; };\n"
     "struct Both { texture2d<uint, access::write> t; device uint *at; };\n"
     "kernel void copy(constant Words &a [[buffer(0)]], device uint *b [[buffer(1)]],\n"
     "                 uint i [[thread_position_in_grid]]) { b[i] = a.at[i]; }\n"
     "kernel void nested(constant Outer &a [[buffer(0)]], device uint *b [[buffer(1)]],\n"
     "                   uint i [[thread_position_in_grid]]) { b[i] = a.inner->at[i]; }\n"
     "kernel void put(constant Words &a [[buffer(0)]], constant uint &v [[buffer(1)]],\n"
     "                uint i [[thread_position_in_grid]]) { a.at[i] = v; }\n"
     "kernel void bound(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]],\n"
     "                  uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n"
     "kernel void texels(constant Read &a [[buffer(0)]], device uint *b [[buffer(1)]],\n"
     "                   uint i [[thread_position_in_grid]])\n"
     "{ b[i] = a.t.read(uint2(i % 64, i / 64)).x; }\n"
     "kernel void samples(constant Sampled &a [[buffer(0)]], device uint *b [[buffer(1)]],\n"
     "                    uint i [[thread_position_in_grid]])\n"
     "{ constexpr sampler s(coord::pixel); b[i] = pack_float_to_unorm4x8(a.t.sample(s, \n"
     "  float2(i % 64, i / 64) + 0.5)); }\n"
     "kernel void texput(constant Write &a [[buffer(0)]], constant uint &v [[buffer(1)]],\n"
     "                   uint i [[thread_position_in_grid]])\n"
     "{ a.t.write(uint4(v), uint2(i % 64, i / 64)); }\n"
     "kernel void aside(constant Both &a [[buffer(0)]], constant uint &v [[buffer(1)]],\n"
     "                  uint i [[thread_position_in_grid]])\n"
     "{ if (v == 0) a.t.write(uint4(v), uint2(i % 64, i / 64)); else a.at[i] = v; }\n";

static id<MTLDevice> dev;
static id<MTLLibrary> library;
static int failed;

static id<MTLComputePipelineState> pipeline(NSString *name)
{
	static NSMutableDictionary *made;
	if (made == nil)
		made = [NSMutableDictionary new];
	if (made[name] == nil) {
		NSError *error = nil;
		MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
		d.computeFunction = [library newFunctionWithName:name];
		d.supportIndirectCommandBuffers = [name isEqual:@"bound"];
		made[name] = [dev newComputePipelineStateWithDescriptor:d
		                                                options:MTLPipelineOptionNone
		                                             reflection:nil
		                                                  error:&error];
		if (made[name] == nil) {
			printf("residency: no pipeline of %s: %s\n", name.UTF8String,
			       error.localizedDescription.UTF8String);
			exit(2);
		}
	}
	return made[name];
}

static id<MTLBuffer> shared(NSUInteger bytes)
{
	return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> managed(NSUInteger bytes)
{
	return [dev newBufferWithLength:bytes options:MTLResourceStorageModeManaged];
}

static id<MTLResidencySet> setOf(NSArray *allocations)
{
	id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
	                                                       error:nil];
	if (set == nil) {
		printf("residency: the device makes no residency set\n");
		exit(2);
	}
	for (id allocation in allocations)
		[set addAllocation:allocation];
	[set commit];
	return set;
}

// A Shared buffer that holds `buffer`'s address, and one that holds `texture`'s id.
static id<MTLBuffer> addressOf(id<MTLBuffer> buffer)
{
	id<MTLBuffer> args = shared(16);
	*(uint64_t *)args.contents = buffer.gpuAddress;
	return args;
}

static id<MTLBuffer> idOf(id<MTLTexture> texture)
{
	id<MTLBuffer> args = shared(16);
	*(MTLResourceID *)args.contents = texture.gpuResourceID;
	return args;
}

static void fill(id<MTLBuffer> buffer, NSUInteger from, NSUInteger words, uint32_t value)
{
	uint32_t *at = buffer.contents;
	for (NSUInteger i = from; i < from + words; i++)
		at[i] = value;
}

static void changed(id<MTLBuffer> buffer, NSUInteger from, NSUInteger words)
{
	[buffer didModifyRange:NSMakeRange(from * 4, words * 4)];
}

static void run(id<MTLCommandBuffer> cb, NSString *kernel, id<MTLBuffer> args, id<MTLBuffer> out,
                uint32_t value, NSUInteger words)
{
	if (out != nil)
		memset(out.contents, 0x33, out.length); // what a kernel that never ran leaves
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:pipeline(kernel)];
	[e setBuffer:args offset:0 atIndex:0];
	if (out != nil)
		[e setBuffer:out offset:0 atIndex:1];
	else
		[e setBytes:&value length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
}

static void ends(id<MTLCommandBuffer> cb)
{
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.error != nil) {
		printf("residency: a command buffer failed: %s\n",
		       cb.error.localizedDescription.UTF8String);
		failed = 1;
	}
}

// The case's line: each of the `words` words at `got` is `value`, but those from `odd` on, `odds`
// of them, `other`.
static void judge(const char *name, const uint32_t *got, NSUInteger words, uint32_t value,
                  NSUInteger odd, NSUInteger odds, uint32_t other)
{
	NSUInteger wrong = 0, at = 0;
	for (NSUInteger i = 0; i < words; i++) {
		const uint32_t want = i >= odd && i < odd + odds ? other : value;
		if (got[i] != want && wrong++ == 0)
			at = i;
	}
	if (wrong == 0) {
		printf("residency: %s: PASS\n", name);
		return;
	}
	failed = 1;
	printf("residency: %s: FAIL: %lu of %lu words wrong, the first, word %lu, %08x\n", name,
	       (unsigned long)wrong, (unsigned long)words, (unsigned long)at, got[at]);
}

static void judgeAll(const char *name, id<MTLBuffer> got, NSUInteger words, uint32_t value)
{
	judge(name, got.contents, words, value, 0, 0, 0);
}

// A case known to fail, for the reason `why`: as judgeAll, but its failure is none of the run's, and
// its pass is said, as the reason may be gone.
static void judgeKnown(const char *name, id<MTLBuffer> got, NSUInteger words, uint32_t value,
                       const char *why)
{
	const uint32_t *at = got.contents;
	NSUInteger wrong = 0;
	for (NSUInteger i = 0; i < words; i++)
		wrong += at[i] != value;
	if (wrong != 0) {
		printf("residency: %s: KNOWN: %lu of %lu words wrong: %s\n", name, (unsigned long)wrong,
		       (unsigned long)words, why);
		return;
	}
	printf("residency: %s: NOW RIGHT, on a GPU that reads such rows in the buffer or for good: judge "
	       "it as the others where it is for good. It was known as: %s\n",
	       name, why);
}

static const char *titled(const char *what, NSUInteger bytes)
{
	return [NSString stringWithFormat:@"%s (%lu KiB)", what, (unsigned long)(bytes >> 10)].UTF8String;
}

// Managed buffers, of a size the whole of which goes over with a changed range, and of larger ones.
static void buffers(NSUInteger bytes)
{
	const NSUInteger words = bytes / 4;
	id<MTLBuffer> out = shared(bytes);
	id<MTLCommandQueue> held = [dev newCommandQueue], plain = [dev newCommandQueue];
	id<MTLBuffer> data = managed(bytes), args = addressOf(data);
	id<MTLResidencySet> set = setOf(@[ data ]);
	[held addResidencySet:set];

	id<MTLCommandBuffer> cb = [held commandBuffer];
	fill(data, 0, words, 0x11111111);
	changed(data, 0, words);
	run(cb, @"copy", args, out, 0, words);
	ends(cb);
	judgeAll(titled("a set the queue holds", bytes), out, words, 0x11111111);

	fill(data, 0, words, 0x12121212);
	changed(data, 0, words);
	cb = [held commandBuffer];
	run(cb, @"copy", args, out, 0, words);
	ends(cb);
	judgeAll(titled("a second change", bytes), out, words, 0x12121212);

	id<MTLBuffer> other = managed(bytes), otherArgs = addressOf(other);
	fill(other, 0, words, 0x13131313);
	changed(other, 0, words);
	cb = [plain commandBuffer];
	[cb useResidencySet:setOf(@[ other ])];
	run(cb, @"copy", otherArgs, out, 0, words);
	ends(cb);
	judgeAll(titled("a set the command buffer uses", bytes), out, words, 0x13131313);

	id<MTLBuffer> late = managed(bytes), lateArgs = addressOf(late);
	fill(late, 0, words, 0x14141414);
	changed(late, 0, words);
	cb = [held commandBuffer];
	run(cb, @"copy", lateArgs, out, 0, words);
	[set addAllocation:late];
	[set commit];
	ends(cb);
	judgeAll(titled("a member the set took between the write and the commit", bytes), out, words,
	         0x14141414);

	// The reader on another queue may run ahead of the first buffer that named the change, which
	// waits for an event.
	id<MTLEvent> event = [dev newEvent];
	id<MTLCommandQueue> beside = [dev newCommandQueue];
	[beside addResidencySet:set];
	id<MTLBuffer> waits = shared(bytes);
	fill(data, 0, words, 0x15151515);
	changed(data, 0, words);
	id<MTLCommandBuffer> first = [held commandBuffer];
	[first encodeWaitForEvent:event value:1];
	run(first, @"copy", args, waits, 0, words);
	[first commit];
	cb = [beside commandBuffer];
	run(cb, @"copy", args, out, 0, words);
	ends(cb);
	judgeAll(titled("another queue, ahead of the first reader", bytes), out, words, 0x15151515);
	cb = [plain commandBuffer];
	[cb encodeSignalEvent:event value:1];
	ends(cb);
	[first waitUntilCompleted];
	judgeAll(titled("the first reader, let go", bytes), waits, words, 0x15151515);

	// A kernel writes all of it, then the CPU changes a few words of its copy, which is older: the
	// GPU's other words stay.
	cb = [held commandBuffer];
	run(cb, @"put", args, nil, 0x22222222, words);
	ends(cb);
	fill(data, 1024, 16, 0x44444444);
	changed(data, 1024, 16);
	cb = [held commandBuffer];
	run(cb, @"copy", args, out, 0, words);
	ends(cb);
	judge(titled("a small change after the GPU wrote the buffer", bytes), out.contents, words,
	      0x22222222, 1024, 16, 0x44444444);

	// So with a command buffer that names the buffer itself: only the words told go over.
	cb = [held commandBuffer];
	run(cb, @"put", args, nil, 0x23232323, words);
	ends(cb);
	fill(data, 2048, 16, 0x45454545);
	changed(data, 2048, 16);
	cb = [plain commandBuffer];
	run(cb, @"bound", data, out, 0, words);
	ends(cb);
	judge(titled("the same, read by a command buffer that binds it", bytes), out.contents, words,
	      0x23232323, 2048, 16, 0x45454545);

	// What the GPU wrote reaches the CPU's copy at a synchronize.
	cb = [held commandBuffer];
	run(cb, @"put", args, nil, 0x33333333, words);
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit synchronizeResource:data];
	[blit endEncoding];
	ends(cb);
	judgeAll(titled("the GPU's write, synchronized", bytes), data, words, 0x33333333);
}

// Command buffers long enough to be carried out in parts: what the CPU changed is there for the first
// part, and what a kernel wrote in it stays, though the CPU changed the same bytes before.
static void parts(NSUInteger bytes)
{
	const NSUInteger words = bytes / 4, half = words / 2;
	id<MTLBuffer> out = shared(bytes), data = managed(bytes), args = addressOf(data);
	id<MTLBuffer> aside = shared(4096), asideArgs = addressOf(aside);
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	[queue addResidencySet:setOf(@[ data, aside ])];
	for (uint32_t turn = 0; turn < 4; turn++) {
		const bool writes = turn % 2 != 0;
		fill(data, 0, words, 0x91919191 + turn);
		changed(data, 0, words);
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		if (writes)
			run(cb, @"put", args, nil, 0xa1a1a1a1 + turn, half);
		else
			run(cb, @"copy", args, out, 0, words);
		for (int i = 0; i < 2000; i++)
			run(cb, @"put", asideArgs, nil, (uint32_t)i, 64);
		if (writes)
			run(cb, @"copy", args, out, 0, words);
		ends(cb);
		judge([NSString stringWithFormat:@"%s, turn %u (%lu KiB)",
		                                 writes ? "a long command buffer whose kernel writes what the CPU did"
		                                        : "a long command buffer that reads first",
		                                 turn + 1, (unsigned long)(bytes >> 10)]
		          .UTF8String,
		      out.contents, words, 0x91919191 + turn, 0, writes ? half : 0, 0xa1a1a1a1 + turn);
	}
}

static void indirect(void)
{
	const NSUInteger words = 16384;
	id<MTLBuffer> out = shared(words * 4), data = managed(words * 4);
	id<MTLCommandQueue> queue = [dev newCommandQueue];

	// An argument buffer that is itself Managed, reached by an address.
	id<MTLBuffer> inner = managed(16);
	[queue addResidencySet:setOf(@[ inner, data ])];
	*(uint64_t *)inner.contents = data.gpuAddress;
	[inner didModifyRange:NSMakeRange(0, 8)];
	fill(data, 0, words, 0x51515151);
	changed(data, 0, words);
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	run(cb, @"nested", addressOf(inner), out, 0, words);
	ends(cb);
	judgeAll("a Managed argument buffer", out, words, 0x51515151);

	// A buffer an indirect command buffer's command binds.
	MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
	d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
	d.inheritBuffers = NO;
	d.inheritPipelineState = NO;
	d.maxKernelBufferBindCount = 2;
	id<MTLIndirectCommandBuffer> icb =
	    [dev newIndirectCommandBufferWithDescriptor:d
	                                maxCommandCount:1
	                                        options:MTLResourceStorageModeShared];
	if (icb == nil)
		printf("residency: an indirect command buffer's buffer: not made here\n");
	// Its buffer named by the encoder first, so that a red set case is the set's.
	for (uint32_t turn = 0; icb != nil && turn < 3; turn++) {
		const uint32_t value = 0x52525252 + turn;
		id<MTLIndirectComputeCommand> command = [icb indirectComputeCommandAtIndex:0];
		[command setComputePipelineState:pipeline(@"bound")];
		[command setKernelBuffer:data offset:0 atIndex:0];
		[command setKernelBuffer:out offset:0 atIndex:1];
		[command concurrentDispatchThreadgroups:MTLSizeMake(words / 64, 1, 1)
		                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		fill(data, 0, words, value);
		changed(data, 0, words);
		memset(out.contents, 0x33, out.length);
		cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e useResource:out usage:MTLResourceUsageWrite];
		if (turn == 0)
			[e useResource:data usage:MTLResourceUsageRead];
		[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
		[e endEncoding];
		ends(cb);
		judgeAll([NSString stringWithFormat:@"an indirect command buffer's buffer, %s, change %u",
		                                    turn == 0 ? "named by the encoder" : "in the set", turn + 1]
		             .UTF8String,
		         out, words, value);
	}

	// Shared memory in place: a buffer, one of a heap the set holds, and an app's own pages, which
	// the process may write or not. Managed over the latter too.
	id<MTLBuffer> plain = shared(words * 4);
	[queue addResidencySet:setOf(@[ plain ])];
	fill(plain, 0, words, 0x53535353);
	cb = [queue commandBuffer];
	run(cb, @"copy", addressOf(plain), out, 0, words);
	ends(cb);
	judgeAll("a Shared buffer", out, words, 0x53535353);
	MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
	hd.size = 1 << 20;
	hd.storageMode = MTLStorageModeShared;
	id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
	id<MTLBuffer> placed = [heap newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
	[queue addResidencySet:setOf(@[ heap ])];
	fill(placed, 0, words, 0x54545454);
	cb = [queue commandBuffer];
	run(cb, @"copy", addressOf(placed), out, 0, words);
	ends(cb);
	judgeAll("a buffer of a Shared heap, the heap in the set", out, words, 0x54545454);
	for (int readOnly = 0; readOnly < 2; readOnly++) {
		for (int copied = 0; copied < 2; copied++) {
			uint32_t *app = mmap(NULL, words * 4, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
			                     -1, 0);
			for (NSUInteger i = 0; i < words; i++)
				app[i] = 0x55555555;
			if (readOnly)
				mprotect(app, words * 4, PROT_READ);
			id<MTLBuffer> over =
			    [dev newBufferWithBytesNoCopy:app
			                           length:words * 4
			                          options:copied ? MTLResourceStorageModeManaged
			                                         : MTLResourceStorageModeShared
			                      deallocator:nil];
			[queue addResidencySet:setOf(@[ over ])];
			for (int turn = 0; turn < 2; turn++) {
				const uint32_t value = 0x56565656 + (uint32_t)turn;
				if (readOnly)
					mprotect(app, words * 4, PROT_READ | PROT_WRITE);
				for (NSUInteger i = 0; i < words; i++)
					app[i] = value;
				if (readOnly)
					mprotect(app, words * 4, PROT_READ);
				if (copied)
					changed(over, 0, words);
				cb = [queue commandBuffer];
				run(cb, @"copy", addressOf(over), out, 0, words);
				ends(cb);
				judgeAll([NSString stringWithFormat:@"a %s buffer over %s pages, change %d",
				                                    copied ? "Managed" : "Shared",
				                                    readOnly ? "read-only" : "the app's", turn + 1]
				             .UTF8String,
				         out, words, value);
			}
		}
	}
}

// A Managed texture of 64 x 64 words of its own.
static void ownTexture(void)
{
	const NSUInteger words = 4096;
	id<MTLBuffer> out = shared(words * 4);
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead;
	d.storageMode = MTLStorageModeManaged;
	id<MTLTexture> own = [dev newTextureWithDescriptor:d];
	[queue addResidencySet:setOf(@[ own ])];
	uint32_t *bytes = malloc(words * 4);
	for (uint32_t turn = 0; turn < 2; turn++) {
		for (NSUInteger i = 0; i < words; i++)
			bytes[i] = 0x61616161 + turn;
		[own replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:bytes bytesPerRow:256];
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		run(cb, @"texels", idOf(own), out, 0, words);
		ends(cb);
		judgeAll(turn ? "a Managed texture, replaced again" : "a Managed texture, replaced", out, words,
		         0x61616161 + turn);
	}
	free(bytes);
}

// Textures of 64 x 64 words over a buffer, rows of `pitch` bytes. Every GPU reads rows of 256 bytes
// in the buffer, and most copy those of 320 into an image first.
static void overBuffers(NSUInteger pitch)
{
	const NSUInteger row = pitch / 4, words = row * 64;
	id<MTLBuffer> out = shared(4096 * 4);
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	for (int copied = 0; copied < 2; copied++) {
		const char *mode =
		    [NSString stringWithFormat:@"%s buffer of %lu bytes a row", copied ? "Managed" : "Shared",
		                               (unsigned long)pitch]
		        .UTF8String;
		id<MTLBuffer> under = copied ? managed(words * 4) : shared(words * 4);
		d.storageMode = copied ? MTLStorageModeManaged : MTLStorageModeShared;
		d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
		d.pixelFormat = MTLPixelFormatR32Uint;
		id<MTLTexture> over = [under newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
		d.usage = MTLTextureUsageShaderRead;
		d.pixelFormat = MTLPixelFormatRGBA8Unorm;
		id<MTLTexture> colour = [under newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
		if (over == nil || colour == nil) {
			printf("residency: textures over a %s: not made here\n", mode);
			continue;
		}
		// The textures alone in the set: a texture over a buffer holds its memory resident.
		[queue addResidencySet:setOf(@[ over, colour ])];
		for (uint32_t turn = 0; turn < 3; turn++) {
			fill(under, 0, words, 0x71717171 + turn);
			if (copied)
				changed(under, 0, words);
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			run(cb, turn == 1 ? @"samples" : @"texels", idOf(turn == 1 ? colour : over), out, 0, 4096);
			ends(cb);
			judgeAll([NSString stringWithFormat:@"a texture over a %s, %s, change %u", mode,
			                                    turn == 1 ? "sampled" : "read", turn + 1]
			             .UTF8String,
			         out, 4096, 0x71717171 + turn);
		}
		id<MTLCommandBuffer> cb = [queue commandBuffer];
		run(cb, @"texput", idOf(over), nil, 0x81818181, 4096);
		if (copied) {
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit synchronizeResource:under];
			[blit endEncoding];
		}
		ends(cb);
		// The bytes past each row's texels stay.
		const uint32_t *got = under.contents;
		uint32_t *texels = malloc(4096 * 4);
		for (NSUInteger i = 0; i < 4096; i++)
			texels[i] = got[i / 64 * row + i % 64];
		judge([NSString stringWithFormat:@"a %s a kernel wrote through a texture over it", mode]
		          .UTF8String,
		      texels, 4096, 0x81818181, 0, 0, 0);
		free(texels);
		cb = [queue commandBuffer];
		run(cb, @"samples", idOf(colour), out, 0, 4096);
		ends(cb);
		judgeAll([NSString stringWithFormat:@"another texture over that %s", mode].UTF8String, out,
		         4096, 0x81818181);
		// A kernel that writes no texture at all writes the buffer by its address.
		cb = [queue commandBuffer];
		run(cb, @"put", addressOf(under), nil, 0x84848484, words);
		run(cb, @"copy", addressOf(under), out, 0, 4096);
		ends(cb);
		judgeAll([NSString stringWithFormat:@"a %s written by a kernel of no texture", mode].UTF8String,
		         out, 4096, 0x84848484);
		// A kernel that could write the texture writes the buffer by its address instead.
		id<MTLBuffer> both = idOf(over);
		((uint64_t *)both.contents)[1] = under.gpuAddress;
		cb = [queue commandBuffer];
		run(cb, @"aside", both, nil, 0x82828282, words);
		run(cb, @"copy", addressOf(under), out, 0, 4096);
		ends(cb);
		// Known where the texels lie apart from the buffer, on a GPU that doesn't read rows of 320.
		NSString *aside = [NSString stringWithFormat:@"a %s written by its address", mode];
		if (pitch == 256)
			judgeAll(aside.UTF8String, out, 4096, 0x82828282);
		else
			judgeKnown(aside.UTF8String, out, 4096, 0x82828282,
			           "the runtime can't tell that a kernel wrote the buffer and not the texture, and "
			           "copies the texture's texels back over it (docs/accuracy-ledger.md)");
		// The set comes to the command buffer once its encoder began.
		id<MTLBuffer> late = shared(words * 4);
		d.storageMode = MTLStorageModeShared;
		id<MTLTexture> lately = [late newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
		fill(late, 0, words, 0x83838383);
		cb = [[dev newCommandQueue] commandBuffer];
		memset(out.contents, 0x33, out.length);
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:pipeline(@"samples")];
		[e setBuffer:idOf(lately) offset:0 atIndex:0];
		[e setBuffer:out offset:0 atIndex:1];
		[cb useResidencySet:setOf(@[ lately ])];
		[e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		ends(cb);
		judgeAll([NSString stringWithFormat:@"a texture of %lu bytes a row, its set given late",
		                                    (unsigned long)pitch]
		             .UTF8String,
		         out, 4096, 0x83838383);
	}
}

static double micros(uint64_t ticks)
{
	static mach_timebase_info_data_t base;
	if (base.denom == 0)
		mach_timebase_info(&base);
	return (double)ticks * base.numer / base.denom / 1000.0;
}

static int byTime(const void *a, const void *b)
{
	const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return x < y ? -1 : x > y;
}

// The medians, over 1,000 command buffers of one small dispatch each, of the commit and of the time
// from it to the buffer's end, with `set` held by the queue and without, in turn.
static void cost(const char *name, id<MTLResidencySet> set)
{
	enum { TURNS = 1000 };
	static uint64_t encode[2][TURNS], commit[2][TURNS], whole[2][TURNS];
	id<MTLCommandQueue> queues[2] = {[dev newCommandQueue], [dev newCommandQueue]};
	[queues[1] addResidencySet:set];
	id<MTLBuffer> in = shared(4096), args = addressOf(in), out = shared(4096);
	for (int warm = 0; warm < 20; warm++) {
		id<MTLCommandBuffer> cb = [queues[warm & 1] commandBuffer];
		run(cb, @"copy", args, out, 0, 64);
		ends(cb);
	}
	for (int turn = 0; turn < TURNS; turn++) {
		for (int with = 0; with < 2; with++) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queues[with] commandBuffer];
				const uint64_t begun = mach_absolute_time();
				run(cb, @"copy", args, out, 0, 64);
				const uint64_t from = mach_absolute_time();
				[cb commit];
				const uint64_t back = mach_absolute_time();
				[cb waitUntilCompleted];
				encode[with][turn] = from - begun;
				commit[with][turn] = back - from;
				whole[with][turn] = mach_absolute_time() - from;
			}
		}
	}
	double at[6];
	for (int with = 0; with < 2; with++) {
		qsort(encode[with], TURNS, sizeof(uint64_t), byTime);
		at[4 + with] = micros(encode[with][TURNS / 2]);
		qsort(commit[with], TURNS, sizeof(uint64_t), byTime);
		qsort(whole[with], TURNS, sizeof(uint64_t), byTime);
		at[with] = micros(commit[with][TURNS / 2]);
		at[2 + with] = micros(whole[with][TURNS / 2]);
	}
	printf("residency: cost, %s: an encoder %.1f us, without the set %.1f; the commit %.1f us, "
	       "without %.1f; to the end %.1f us, without %.1f\n",
	       name, at[5], at[4], at[1], at[0], at[3], at[2]);
}

static void costs(bool joinsAlone)
{
	cost("an empty set", setOf(@[]));
	NSMutableArray *many = nil;
	id<MTLResidencySet> set = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLBuffer> in = shared(4096), out = shared(4096);
	id<MTLCommandBuffer> cb = nil;
	for (int join = 0; join < 5; join++) {
		@autoreleasepool {
			many = [NSMutableArray new];
			for (int i = 0; i < 10000; i++)
				[many addObject:managed(4096)];
			const uint64_t from = mach_absolute_time();
			set = setOf(many);
			const double joins = micros(mach_absolute_time() - from);
			queue = [dev newCommandQueue];
			[queue addResidencySet:set];
			cb = [queue commandBuffer];
			run(cb, @"copy", addressOf(in), out, 0, 64);
			const uint64_t first = mach_absolute_time();
			ends(cb);
			const double named = micros(mach_absolute_time() - first);
			cb = [queue commandBuffer];
			run(cb, @"copy", addressOf(in), out, 0, 64);
			const uint64_t second = mach_absolute_time();
			ends(cb);
			printf("residency: cost, 10,000 Managed buffers join a set: its commit %.0f us, the first "
			       "command buffer after it %.0f, the second %.0f\n",
			       joins, named, micros(mach_absolute_time() - second));
		}
	}
	if (joinsAlone)
		return;
	cost("a set of 10,000 Managed buffers, none changed", set);
	uint64_t told = mach_absolute_time();
	for (int i = 0; i < 500; i++)
		[many[(NSUInteger)i] didModifyRange:NSMakeRange(0, 64)];
	told = mach_absolute_time() - told;
	cb = [queue commandBuffer];
	run(cb, @"copy", addressOf(in), out, 0, 64);
	const uint64_t some = mach_absolute_time();
	ends(cb);
	printf("residency: cost, 500 of them changed: each didModifyRange: %.2f us, the command buffer "
	       "after them %.0f\n",
	       micros(told) / 500, micros(mach_absolute_time() - some));
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead;
	d.storageMode = MTLStorageModeShared;
	for (int count = 10; count <= 1000; count *= 100) {
		for (NSUInteger pitch = 256; pitch <= 320; pitch += 64) {
			NSMutableArray *overs = [NSMutableArray new];
			for (int i = 0; i < count; i++)
				[overs addObject:[shared(pitch * 64) newTextureWithDescriptor:d
				                                                       offset:0
				                                                  bytesPerRow:pitch]];
			cost([NSString stringWithFormat:@"a set of %d textures over Shared buffers, %lu bytes a row",
			                                count, (unsigned long)pitch]
			         .UTF8String,
			     setOf(overs));
		}
	}
	for (int round = 0; round < 3; round++) {
		cost("an empty set", setOf(@[]));
		cost("the set of 10,000 Managed buffers, none changed", set);
	}
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		NSError *error = nil;
		dev = MTLCreateSystemDefaultDevice();
		MTLCompileOptions *options = [MTLCompileOptions new];
		options.languageVersion = MTLLanguageVersion3_1;
		library = [dev newLibraryWithSource:kSource options:options error:&error];
		printf("residency: on %s, hasUnifiedMemory %s\n", dev.name.UTF8String ?: "no device",
		       dev.hasUnifiedMemory ? "YES" : "NO");
		if (library == nil) {
			printf("residency: %s\n", error.localizedDescription.UTF8String);
			return 2;
		}
		if (argc > 1) {
			costs(strcmp(argv[1], "joins") == 0);
			return failed;
		}
		buffers(64 << 10);
		buffers(16 << 20);
		parts(64 << 10);
		parts(16 << 20);
		indirect();
		ownTexture();
		overBuffers(256);
		overBuffers(320);
		printf("residency: %s\n", failed ? "FAIL" : "PASS");
		return failed;
	}
}
