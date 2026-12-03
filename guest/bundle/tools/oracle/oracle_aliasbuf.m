// oracle_aliasbuf: whether Metal orders a GPU write through one no-copy buffer before a read
// through another no-copy buffer over the same pages. Two Shared buffers, A and B, made by
// newBufferWithBytesNoCopy: over one page-aligned allocation of kWords 32-bit words, both with
// the device's hazard tracking (tracked, or Untracked where the case says), are two resources
// over one memory; Metal tracks hazards per resource.
//   oracle_aliasbuf DEVICE [RUNS]
// DEVICE is a substring of the device's name (`AMD`, `Intel`, `Apple`); RUNS 16 by default. Each
// run, the CPU sets every word to 0x11111111, then the GPU writes word i the value run * 0x10000
// + i through the writer's buffer (a kernel that spins kSpins rounds a thread first, so the write
// lands late), and reads every word through the reader's buffer into a buffer of its own, which
// the CPU then compares with the written values. Cases:
//   same          write through A, read through A, the next compute encoder (the control)
//   alias         write through A, read through B, the next compute encoder
//   alias-blit    write through A, read through B by a blit's copy, the next encoder
//   alias-cb      write through A in one command buffer, read through B in the next on the
//                 same queue, both committed before either is waited for
//   same-untr     write and read through one Untracked buffer with no fence, the next compute
//                 encoder: what a read the device does not order after the write reads here
//   alias-untr    write through A, read through B, both Untracked, no fence
// One line a case: CASE: N of RUNS runs read every write (or, for a run that did not, how many
// words read the old value and how many another), with the command buffers' status.
// What it found: docs/graphics-kext/dgpu-oracle.md, Q51.
// Build (on a Mac with the command line tools; build.sh builds it with the others):
//   clang -arch x86_64 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -framework Metal \
//     -framework Foundation -o oracle_aliasbuf oracle_aliasbuf.m
#import "oracle_common.h"
#include <mach/mach.h>

static const NSUInteger kWords = 1 << 16;
static const uint32_t kSpins = 1 << 16;
static const uint32_t kOld = 0x11111111u;

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void slow_write(device uint *out [[buffer(0)]], constant uint &value [[buffer(1)]],\n"
     "                       constant uint &spins [[buffer(2)]], uint i [[thread_position_in_grid]])\n"
     "{\n"
     "    uint x = i;\n"
     "    for (uint k = 0; k < spins; k++)\n"
     "        x = x * 1664525u + 1013904223u;\n"
     "    out[i] = (x == 0xFFFFFFFFu && spins == 7u) ? 0u : value + i;\n"
     "}\n"
     "kernel void read_copy(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],\n"
     "                      uint i [[thread_position_in_grid]])\n"
     "{\n"
     "    out[i] = in[i];\n"
     "}\n";

static id<MTLDevice> gDevice;
static id<MTLComputePipelineState> gWrite, gRead;

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name)
{
	NSError *e = nil;
	id<MTLComputePipelineState> p =
	    [gDevice newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
	if (p == nil) {
		fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String);
		exit(3);
	}
	return p;
}

static void dispatch(id<MTLComputeCommandEncoder> c, NSUInteger n)
{
	NSUInteger tg = 64;
	[c dispatchThreadgroups:MTLSizeMake(n / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void encodeWrite(id<MTLCommandBuffer> cb, id<MTLBuffer> to, uint32_t value)
{
	uint32_t spins = kSpins;
	id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
	[c setComputePipelineState:gWrite];
	[c setBuffer:to offset:0 atIndex:0];
	[c setBytes:&value length:sizeof(value) atIndex:1];
	[c setBytes:&spins length:sizeof(spins) atIndex:2];
	dispatch(c, kWords);
	[c endEncoding];
}

static void encodeRead(id<MTLCommandBuffer> cb, id<MTLBuffer> from, id<MTLBuffer> into, bool blit)
{
	if (blit) {
		id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
		[b copyFromBuffer:from sourceOffset:0 toBuffer:into destinationOffset:0 size:kWords * 4];
		[b endEncoding];
		return;
	}
	id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
	[c setComputePipelineState:gRead];
	[c setBuffer:from offset:0 atIndex:0];
	[c setBuffer:into offset:0 atIndex:1];
	dispatch(c, kWords);
	[c endEncoding];
}

static const char *status(id<MTLCommandBuffer> cb)
{
	switch (cb.status) {
	case MTLCommandBufferStatusCompleted:
		return "completed";
	case MTLCommandBufferStatusError:
		return "error";
	default:
		return "other";
	}
}

static void runCase(const char *name, void *memory, int runs)
{
	const bool untracked = strstr(name, "untr") != NULL;
	const bool alias = strncmp(name, "alias", 5) == 0;
	const bool blit = strcmp(name, "alias-blit") == 0;
	const bool twoBuffers = strcmp(name, "alias-cb") == 0;
	MTLResourceOptions options = MTLResourceStorageModeShared |
	                             (untracked ? MTLResourceHazardTrackingModeUntracked
	                                        : MTLResourceHazardTrackingModeTracked);
	id<MTLBuffer> a = [gDevice newBufferWithBytesNoCopy:memory
	                                             length:kWords * 4
	                                            options:options
	                                        deallocator:nil];
	id<MTLBuffer> b = alias ? [gDevice newBufferWithBytesNoCopy:memory
	                                                    length:kWords * 4
	                                                   options:options
	                                               deallocator:nil]
	                        : a;
	id<MTLBuffer> out = [gDevice newBufferWithLength:kWords * 4 options:MTLResourceStorageModeShared];
	if (a == nil || b == nil || out == nil) {
		printf("%s: no buffer made\n", name);
		return;
	}
	id<MTLCommandQueue> q = [gDevice newCommandQueue];
	int whole = 0;
	char detail[4096] = "";
	size_t used = 0;
	const char *statuses = "completed";
	for (int run = 1; run <= runs; run++) {
		uint32_t *words = memory;
		for (NSUInteger i = 0; i < kWords; i++)
			words[i] = kOld;
		memset(out.contents, 0, kWords * 4);
		const uint32_t value = (uint32_t)run << 16;
		id<MTLCommandBuffer> first = [q commandBuffer];
		encodeWrite(first, a, value);
		id<MTLCommandBuffer> second = first;
		if (twoBuffers) {
			[first commit];
			second = [q commandBuffer];
		}
		encodeRead(second, b, out, blit);
		[second commit];
		[second waitUntilCompleted];
		[first waitUntilCompleted];
		if (first.status != MTLCommandBufferStatusCompleted)
			statuses = status(first);
		if (second.status != MTLCommandBufferStatusCompleted)
			statuses = status(second);
		const uint32_t *read = out.contents;
		NSUInteger old = 0, other = 0;
		for (NSUInteger i = 0; i < kWords; i++) {
			if (read[i] == value + (uint32_t)i)
				continue;
			if (read[i] == kOld)
				old++;
			else
				other++;
		}
		if (old == 0 && other == 0) {
			whole++;
		} else if (used < sizeof(detail) - 64) {
			used += (size_t)snprintf(detail + used, sizeof(detail) - used,
			                         " run%d:old=%lu,other=%lu", run, (unsigned long)old,
			                         (unsigned long)other);
		}
	}
	printf("%s: %d of %d runs read every write; buffers %s;%s\n", name, whole, runs, statuses,
	       detail);
	fflush(stdout);
}

int main(int argc, const char **argv)
{
	@autoreleasepool {
		if (argc < 2) {
			fprintf(stderr, "usage: oracle_aliasbuf DEVICE [RUNS]\n");
			return 1;
		}
		gDevice = oracle_device(argv[1]);
		const int runs = argc > 2 ? atoi(argv[2]) : 16;
		oracle_header("oracle_aliasbuf", gDevice);
		NSError *e = nil;
		id<MTLLibrary> lib = [gDevice newLibraryWithSource:kSource options:nil error:&e];
		if (lib == nil) {
			fprintf(stderr, "library: %s\n", e.localizedDescription.UTF8String);
			return 3;
		}
		gWrite = pipeline(lib, @"slow_write");
		gRead = pipeline(lib, @"read_copy");
		vm_address_t memory = 0;
		if (vm_allocate(mach_task_self(), &memory, kWords * 4, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) {
			fprintf(stderr, "vm_allocate failed\n");
			return 3;
		}
		const char *cases[] = {"same", "alias", "alias-blit", "alias-cb", "same-untr", "alias-untr"};
		for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
			@autoreleasepool {
				runCase(cases[i], (void *)memory, runs);
			}
		}
		printf("=== all done\n");
	}
	return 0;
}
