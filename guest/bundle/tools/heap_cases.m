// heap_cases: what an app may do with a Shared MTLHeap, a case at a time, each checked byte by
// byte against what Metal gives for it. A device may keep a Shared heap's bytes in the GPU's own
// memory until the CPU first asks for them (RgfxHeapHome.hpp): an app must see nothing of it but
// speed. The same cases on a Mac's own GPU say whether a case asks for what Metal gives.
//   heap_cases [-t SECONDS] [-s STATE] [CASE...]   runs the cases (default all but those below)
//   heap_cases -l                                  lists them
// Each runs with its heaps in each of three STATEs before it starts:
//   fresh  nothing named the heap yet;
//   used   a command buffer that names it has run, and the CPU asked for none of its bytes;
//   asked  the CPU asked for the contents of a buffer in it.
// Each is a process of its own, ended after SECONDS (default 60) and then a HANG. One line a case
// and state: "heap: NAME STATE PASS", "FAIL why", "SKIP why", "HANG" or "DIED signal"; behind it,
// where the device counts them, the heaps that went to the GPU's memory and those that came back.
// The last line counts the results, and the exit code is 0 where nothing failed, hung or died.
// Two cases run only by name:
//   suspend      makes heaps of all three states, says READY, waits for the file
//                /tmp/heap_cases.go, for which a VM is suspended to disk and started again, and
//                then checks every byte (give it a long -t);
//   over-budget  makes heaps past the device's recommendedMaxWorkingSetSize, or as far as Metal
//                makes them, and checks what the GPU wrote into each.
// Build: xcrun clang -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -framework Foundation
//        -framework Metal heap_cases.m -o heap_cases
// Our own code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// What the device counts of its heaps, where it does (RgfxMetalDevice).
@protocol HeapCounts
- (uint64_t)rgfxSharedHeapsToGpu;
- (uint64_t)rgfxSharedHeapsBack;
@end

enum { FRESH, USED, ASKED };
static const char *const kStates[] = {"fresh", "used", "asked"};
enum { N = 16384, BYTES = N * 4 }; // the words of a case's buffers
static const uint32_t kMul = 1664525, kAdd = 1013904223;

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;
static id<MTLComputePipelineState> g_step, g_copy, g_chase, g_texwrite, g_icb;
static id<MTLFunction> g_chaseFn;
static int g_state;
static uint32_t g_rounds; // the rounds of a dispatch that takes a while

static NSString *const kSource =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
     "kernel void step(device uint *v [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
     "  uint x = v[i]; for (uint k = 0; k < n; k++) x = x * 1664525u + 1013904223u; v[i] = x; }\n"
     "kernel void copy(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n"
     "struct Args { device uint *to [[id(0)]]; };\n"
     "kernel void chase(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.to[i] = a.to[i] * 1664525u + 1013904223u; }\n"
     "kernel void texwrite(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) {\n"
     "  t.write(float4(float(p.x & 255u), float(p.y & 255u), 51.0, 255.0) / 255.0, p); }\n"
     "kernel void icbstep(device uint *v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] = v[i] * 1664525u + 1013904223u; }\n";

// --- what is expected ---

static uint32_t first(uint32_t salt, uint32_t i) { return (i ^ salt * 0x9e3779b9u) * 2654435761u + salt; }

// x after `n` rounds of step, in as many doublings as n has bits.
static uint32_t stepped(uint32_t x, uint32_t n)
{
	uint32_t a = 1, c = 0, pa = kMul, pc = kAdd;
	for (; n; n >>= 1) {
		if (n & 1) { c = c * pa + pc; a *= pa; }
		pc = pc * pa + pc;
		pa *= pa;
	}
	return x * a + c;
}

#define FAIL(...) return [NSString stringWithFormat:@"FAIL " __VA_ARGS__]
#define SKIP(...) return [NSString stringWithFormat:@"SKIP " __VA_ARGS__]
#define TRY(what) do { NSString *w_ = (what); if (w_) return w_; } while (0)

// Words from..to of `p` against first(salt) after `n` rounds.
static NSString *are(const char *name, const void *p, uint32_t salt, uint32_t n, uint32_t from, uint32_t to)
{
	const uint32_t *v = p;
	for (uint32_t i = from; i < to; i++)
		if (v[i] != stepped(first(salt, i), n))
			FAIL(@"%s: word %u is %08x, not %08x", name, i, v[i], stepped(first(salt, i), n));
	return nil;
}
static NSString *all(const char *name, const void *p, uint32_t salt, uint32_t n) { return are(name, p, salt, n, 0, N); }
static void fill(void *p, uint32_t salt)
{
	uint32_t *v = p;
	for (uint32_t i = 0; i < N; i++) v[i] = first(salt, i);
}

// --- making things ---

static id<MTLBuffer> plain(NSUInteger length) { return [g_dev newBufferWithLength:length options:MTLResourceStorageModeShared]; }
static id<MTLBuffer> filled(uint32_t salt) { id<MTLBuffer> b = plain(BYTES); fill(b.contents, salt); return b; }

static MTLHeapDescriptor *shape(NSUInteger size, MTLHeapType type)
{
	MTLHeapDescriptor *d = [MTLHeapDescriptor new];
	d.size = size;
	d.type = type;
	d.storageMode = MTLStorageModeShared;
	d.hazardTrackingMode = MTLHazardTrackingModeTracked;
	return d;
}

static id<MTLBuffer> in(id<MTLHeap> h) { return [h newBufferWithLength:BYTES options:h.resourceOptions]; }
static id<MTLBuffer> at(id<MTLHeap> h, NSUInteger offset) { return [h newBufferWithLength:BYTES options:h.resourceOptions offset:offset]; }

static NSString *ended(const char *name, id<MTLCommandBuffer> cb)
{
	[cb waitUntilCompleted];
	if (cb.status != MTLCommandBufferStatusCompleted)
		FAIL(@"%s: status %ld, %@", name, (long)cb.status, cb.error.localizedDescription);
	return nil;
}

static void blit(id<MTLCommandBuffer> cb, id<MTLBuffer> from, id<MTLBuffer> to)
{
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	[e copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:BYTES];
	[e endEncoding];
}

static void step(id<MTLCommandBuffer> cb, id<MTLBuffer> b, uint32_t rounds)
{
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:g_step];
	[e setBuffer:b offset:0 atIndex:0];
	[e setBytes:&rounds length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
}

// Puts the heap in the case's state, by a buffer or a command buffer that then goes.
static NSString *ready(id<MTLHeap> h)
{
	if (g_state == USED) {
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e useHeap:h];
		[e endEncoding];
		[cb commit];
		return ended("the heap's first command buffer", cb);
	}
	if (g_state == ASKED) {
		@autoreleasepool {
			id<MTLBuffer> b = h.type == MTLHeapTypePlacement ? [h newBufferWithLength:256 options:h.resourceOptions offset:0]
			                                                 : [h newBufferWithLength:256 options:h.resourceOptions];
			if (!b || !b.contents) FAIL(@"a buffer of 256 bytes has no contents");
		}
	}
	return nil;
}

#define HEAP_OF(h, type, size) \
	id<MTLHeap> h = [g_dev newHeapWithDescriptor:shape((size), (type))]; \
	if (!h) FAIL(@"no Shared heap of %lu bytes", (unsigned long)(size)); \
	TRY(ready(h))
#define HEAP(h, buffers) HEAP_OF(h, MTLHeapTypeAutomatic, (NSUInteger)(buffers) * 2 * BYTES)
#define PLACED(h, buffers) HEAP_OF(h, MTLHeapTypePlacement, (NSUInteger)(buffers) * 2 * BYTES)
#define BUFFER(b, h) \
	id<MTLBuffer> b = in(h); \
	if (!b) FAIL(@"no buffer " #b " in the heap")

// Runs `ask` on a thread of its own, and says once it is through.
static dispatch_semaphore_t aside(void (^ask)(void))
{
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[NSThread detachNewThreadWithBlock:^{ @autoreleasepool { ask(); } dispatch_semaphore_signal(done); }];
	return done;
}
static void await(dispatch_semaphore_t s) { dispatch_semaphore_wait(s, DISPATCH_TIME_FOREVER); }

// --- the cases ---

// The GPU alone: bytes in by a blit, a kernel, bytes out by a blit.
static NSString *gpuOnly(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLBuffer> from = filled(1), to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, from, a); step(cb, a, 3); blit(cb, a, b); step(cb, b, 2); blit(cb, b, to);
	[cb commit];
	TRY(ended("the work", cb));
	return all("the blit out", to.contents, 1, 5);
}

// The GPU writes, and the CPU reads for the first time once waitUntilCompleted returned.
static NSString *readAfter(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(2), a); blit(cb, filled(3), b); step(cb, a, 7);
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 2, 7));
	return all("b, asked second", b.contents, 3, 0);
}

// The CPU fills through contents before the first commit.
static NSString *fillBefore(void)
{
	HEAP(h, 1); BUFFER(a, h);
	fill(a.contents, 4);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	step(cb, a, 1);
	[cb commit];
	TRY(ended("the work", cb));
	return all("a", a.contents, 4, 1);
}

// Fills before, between and after commits, by one pointer asked for once, after the GPU's first work.
static NSString *fillBetween(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(5), a); step(cb, a, 1);
	[cb commit];
	TRY(ended("the first work", cb));
	uint32_t *p = a.contents;
	TRY(all("a after the first", p, 5, 1));
	for (uint32_t round = 0; round < 20; round++) {
		fill(p, 100 + round);
		cb = [g_q commandBuffer];
		step(cb, a, 1); blit(cb, a, b);
		[cb commit];
		TRY(ended("a later one", cb));
		TRY(all("a by the first pointer", p, 100 + round, 1));
		TRY(all("b", b.contents, 100 + round, 1));
		if (a.contents != p) FAIL(@"contents moved from %p to %p", p, a.contents);
	}
	return nil;
}

// While a command buffer works on one buffer the CPU asks for another in the heap and fills it.
static NSString *askWhileRunning(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLBuffer> to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(6), a); step(cb, a, g_rounds);
	[cb commit];
	uint32_t *p = b.contents;
	fill(p, 7);
	id<MTLCommandBuffer> next = [g_q commandBuffer];
	step(next, b, 4); blit(next, b, to);
	[next commit];
	TRY(ended("the running work", cb));
	TRY(ended("the next", next));
	TRY(all("a", a.contents, 6, g_rounds));
	TRY(all("b", p, 7, 4));
	return all("b's copy", to.contents, 7, 4);
}

// Four threads ask for four buffers while the main one goes on committing work on a fifth.
static NSString *askFromThreads(void)
{
	HEAP(h, 5);
	NSMutableArray<id<MTLBuffer>> *all4 = [NSMutableArray array];
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	for (uint32_t i = 0; i < 4; i++) {
		BUFFER(b, h);
		[all4 addObject:b];
		blit(cb, filled(20 + i), b);
	}
	BUFFER(busy, h);
	blit(cb, filled(8), busy);
	[cb commit];
	NSString *__strong said[4] = {nil};
	NSString *__strong *says = said;
	dispatch_semaphore_t done[4];
	for (uint32_t i = 0; i < 4; i++) {
		id<MTLBuffer> b = all4[i];
		done[i] = aside(^{
			[NSThread sleepForTimeInterval:0.004 * i];
			void *p = b.contents;
			uint64_t g = b.gpuAddress;
			[cb waitUntilCompleted];
			says[i] = all("a thread's buffer", p, 20 + i, 0);
			for (int k = 0; k < 2000 && !says[i]; k++)
				if (b.contents != p || b.gpuAddress != g) says[i] = @"FAIL a thread's pointer or address moved";
		});
	}
	uint32_t rounds = 0;
	id<MTLCommandBuffer> last = nil;
	for (int k = 0; k < 60; k++, rounds += 50) {
		last = [g_q commandBuffer];
		step(last, busy, 50);
		[last commit];
	}
	for (int i = 0; i < 4; i++) await(done[i]);
	TRY(ended("the last work", last));
	for (int i = 0; i < 4; i++) TRY(said[i]);
	return all("the busy buffer", busy.contents, 8, rounds);
}

// The first ask comes from the command buffer's own completion handler.
static NSString *handlerReads(void)
{
	HEAP(h, 1); BUFFER(a, h);
	__block NSString *said = nil;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(9), a); step(cb, a, 6);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
		said = c.status == MTLCommandBufferStatusCompleted ? all("a in the handler", a.contents, 9, 6) : @"FAIL the work failed";
		dispatch_semaphore_signal(done);
	}];
	[cb commit];
	await(done);
	return said;
}

// A completion handler asks while later command buffers, of its queue and of another, still use the heap.
static NSString *handlerAsksLaterRuns(void)
{
	HEAP(h, 3); BUFFER(a, h); BUFFER(b, h); BUFFER(c, h);
	__block NSString *said = nil;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	id<MTLCommandQueue> other = [g_dev newCommandQueue];
	id<MTLCommandBuffer> cb = [g_q commandBuffer], later = [g_q commandBuffer], elsewhere = [other commandBuffer];
	blit(cb, filled(10), a); step(cb, a, 2);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> x) {
		said = all("a in the handler", a.contents, 10, 2);
		dispatch_semaphore_signal(done);
	}];
	blit(later, filled(11), b); step(later, b, g_rounds);
	blit(elsewhere, filled(12), c); step(elsewhere, c, g_rounds);
	dispatch_semaphore_t laterDone = dispatch_semaphore_create(0);
	[later addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(laterDone); }];
	[cb commit]; [later commit]; [elsewhere commit];
	await(done); await(laterDone);
	TRY(said);
	TRY(ended("the later", later));
	TRY(ended("the other queue's", elsewhere));
	TRY(all("b", b.contents, 11, g_rounds));
	return all("c", c.contents, 12, g_rounds);
}

// A scheduled handler asks while its own command buffer runs or is about to.
static NSString *scheduledAsks(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(13), a); step(cb, a, g_rounds);
	[cb addScheduledHandler:^(id<MTLCommandBuffer> c) { fill(b.contents, 14); dispatch_semaphore_signal(done); }];
	[cb commit];
	await(done);
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 13, g_rounds));
	return all("b, written in the handler", b.contents, 14, 0);
}

// A command buffer waits for an event that the asking thread signals only after its ask.
static NSString *eventAfterAsk(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	[cb encodeWaitForEvent:e value:1];
	step(cb, a, 3); blit(cb, a, b);
	[cb commit];
	fill(a.contents, 15); // the CPU's bytes, before the signal: the kernel must see them
	e.signaledValue = 1;
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 15, 3));
	return all("b", b.contents, 15, 3);
}

// The heap's command buffer waits for nothing itself, but stands behind one of its queue that does.
static NSString *behindHeld(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLBuffer> x = filled(16);
	id<MTLCommandBuffer> held = [g_q commandBuffer], cb = [g_q commandBuffer];
	[held encodeWaitForEvent:e value:1];
	step(held, x, 1);
	step(cb, a, 5);
	[held commit]; [cb commit];
	fill(a.contents, 17);
	e.signaledValue = 1;
	TRY(ended("the held", held));
	TRY(ended("the one behind it", cb));
	return all("a", a.contents, 17, 5);
}

// A command buffer that waits for the CPU writes the heap and ends; then, while nothing waits, later ones
// on two queues go on with what it wrote; then one waits again, and the CPU asks while it does.
static NSString *goesOnAfterHeld(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLCommandBuffer> held = [g_q commandBuffer], later = [g_q commandBuffer], last = [g_q commandBuffer];
	id<MTLCommandBuffer> other = [[g_dev newCommandQueue] commandBuffer];
	[held encodeWaitForEvent:e value:1];
	blit(held, filled(70), a); step(held, a, 1);
	[held commit];
	e.signaledValue = 1;
	TRY(ended("the held", held));
	step(later, a, 2); blit(later, a, b);
	[later commit];
	TRY(ended("the later", later));
	step(other, b, 4);
	[last encodeWaitForEvent:e value:2];
	step(last, a, 5);
	[other commit]; [last commit];
	void *p = a.contents;
	TRY(are("a while one waits", p, 70, 3, 0, 1));
	e.signaledValue = 2;
	TRY(ended("the other queue's", other));
	TRY(ended("the last", last));
	TRY(all("a", p, 70, 8));
	return all("b", b.contents, 70, 7);
}

// It stands behind one that is enqueued and committed only after the ask.
static NSString *behindEnqueued(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLBuffer> x = filled(18);
	id<MTLCommandBuffer> ahead = [g_q commandBuffer], cb = [g_q commandBuffer];
	[ahead enqueue];
	step(ahead, x, 1);
	step(cb, a, 5);
	[cb commit];
	fill(a.contents, 19);
	[ahead commit];
	TRY(ended("the one ahead", ahead));
	TRY(ended("the one behind it", cb));
	return all("a", a.contents, 19, 5);
}

// It waits for a GPU event that another queue's command buffer signals once the CPU's event came.
static NSString *heldByOtherQueue(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLEvent> between = [g_dev newEvent];
	id<MTLBuffer> x = filled(20);
	id<MTLCommandBuffer> held = [[g_dev newCommandQueue] commandBuffer], cb = [g_q commandBuffer];
	[held encodeWaitForEvent:e value:1];
	step(held, x, 1);
	[held encodeSignalEvent:between value:1];
	[cb encodeWaitForEvent:between value:1];
	step(cb, a, 5);
	[held commit]; [cb commit];
	fill(a.contents, 21);
	e.signaledValue = 1;
	TRY(ended("the other queue's", held));
	TRY(ended("the work", cb));
	return all("a", a.contents, 21, 5);
}

// As above, where the wait is committed before the signal's command buffer is even made.
static NSString *signalNotYetCommitted(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLEvent> between = [g_dev newEvent];
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	[cb encodeWaitForEvent:between value:1];
	step(cb, a, 5);
	[cb commit];
	fill(a.contents, 22);
	id<MTLCommandBuffer> signals = [[g_dev newCommandQueue] commandBuffer];
	[signals encodeSignalEvent:between value:1];
	[signals commit];
	TRY(ended("the work", cb));
	return all("a", a.contents, 22, 5);
}

// Another queue's held command buffer writes a buffer that the heap's one reads too: no order between
// queues is promised, but the ask must end.
static NSString *sharedWithHeldQueue(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLBuffer> x = filled(23);
	id<MTLCommandBuffer> held = [[g_dev newCommandQueue] commandBuffer], cb = [g_q commandBuffer];
	[held encodeWaitForEvent:e value:1];
	step(held, x, 1);
	blit(cb, x, b); blit(cb, filled(24), a); step(cb, a, 5);
	[held commit]; [cb commit];
	void *p = a.contents;
	e.signaledValue = 1;
	TRY(ended("the held", held));
	TRY(ended("the work", cb));
	return all("a", p, 24, 5);
}

// As above, both committed at the same moment by two threads, many times over: whichever the device
// takes first, the ask must end before the event that lets the held one go.
static NSString *racedByHeld(void)
{
	id<MTLCommandQueue> other = [g_dev newCommandQueue];
	id<MTLBuffer> x = filled(58), from = filled(59);
	for (int round = 0; round < 150; round++) @autoreleasepool {
		// One more heap that nobody asks for each time: a process that asks for most of its heaps' bytes
		// may be taken for one that always does.
		id<MTLHeap> spare = [g_dev newHeapWithDescriptor:shape(2 * BYTES, MTLHeapTypeAutomatic)];
		id<MTLCommandBuffer> first = [g_q commandBuffer];
		blit(first, from, in(spare));
		[first commit];
		TRY(ended("the spare heap's", first));
		HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
		id<MTLSharedEvent> e = [g_dev newSharedEvent];
		id<MTLCommandBuffer> held = [other commandBuffer], cb = [g_q commandBuffer];
		[held encodeWaitForEvent:e value:1];
		step(held, x, 1);
		blit(cb, x, b); blit(cb, from, a); step(cb, a, 2);
		__block atomic_int there = 0;
		dispatch_semaphore_t committed = aside(^{
			atomic_fetch_add(&there, 1);
			while (atomic_load(&there) != 2) { }
			for (volatile int i = 0; i < (round % 15) * 400; i++) { }
			[held commit];
		});
		atomic_fetch_add(&there, 1);
		while (atomic_load(&there) != 2) { }
		for (volatile int i = 0; i < (round / 15) * 400; i++) { }
		[cb commit];
		await(committed);
		void *p = a.contents;
		e.signaledValue = 1;
		TRY(ended("the held", held));
		TRY(ended("the work", cb));
		TRY(all("a", p, 59, 2));
	}
	return nil;
}

// A command buffer signals half way and waits: the CPU reads what the first half wrote, fills, and
// lets it go on.
static NSString *halfWay(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLSharedEvent> e = [g_dev newSharedEvent];
	id<MTLBuffer> to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(25), a); step(cb, a, 2);
	[cb encodeSignalEvent:e value:1];
	[cb encodeWaitForEvent:e value:2];
	step(cb, b, 3); blit(cb, b, to);
	[cb commit];
	while (e.signaledValue < 1) usleep(200);
	NSString *half = all("a half way", a.contents, 25, 2);
	fill(b.contents, 26);
	e.signaledValue = 2;
	TRY(ended("the work", cb));
	TRY(half);
	TRY(all("b", b.contents, 26, 3));
	return all("b's copy", to.contents, 26, 3);
}

// Encoded while nothing had named the heap, committed after another command buffer did; `between`
// asks in the middle, so that the first one's bindings are older than both moves.
static NSString *encodedEarlier(BOOL between)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLCommandBuffer> early = [g_q commandBuffer], cb = [g_q commandBuffer];
	step(early, a, 2); blit(early, a, b);
	blit(cb, filled(27), a); step(cb, a, 1);
	[cb commit];
	if (between) {
		TRY(ended("the first work", cb));
		TRY(all("a between", a.contents, 27, 1));
		fill(a.contents, 28);
	}
	[early commit];
	TRY(ended("the one encoded first", early));
	TRY(all("a", a.contents, between ? 28 : 27, between ? 2 : 3));
	return all("b", b.contents, between ? 28 : 27, between ? 2 : 3);
}
static NSString *encodedFirst(void) { return encodedEarlier(NO); }
static NSString *encodedFirstAsked(void) { return encodedEarlier(YES); }

// Half of a command buffer's encoders are recorded before the ask and half after it.
static NSString *askWhileEncoding(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLCommandBuffer> before = [g_q commandBuffer];
	blit(before, filled(29), a); blit(before, filled(30), b);
	[before commit];
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	uint32_t one = 1;
	[e setComputePipelineState:g_step];
	[e setBuffer:a offset:0 atIndex:0];
	[e setBytes:&one length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	uint32_t *p = b.contents;
	[before waitUntilCompleted];
	TRY(all("b in the middle of an encoder", p, 30, 0));
	fill(p, 31);
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e setBuffer:b offset:0 atIndex:0];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 29, 2));
	return all("b", p, 31, 1);
}

// A command buffer that names the heap and is never committed holds no ask up.
static NSString *neverCommitted(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLCommandBuffer> kept = [g_q commandBuffer];
	step(kept, a, 9);
	@autoreleasepool { step([g_q commandBuffer], b, 9); }
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(32), a); blit(cb, filled(33), b);
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 32, 0));
	TRY(all("b", b.contents, 33, 0));
	return kept ? nil : @"FAIL no command buffer";
}

// Two buffers of a Placement heap on the same bytes, half of each: written by the GPU through one and
// read through the other, then by the CPU's pointers.
static NSString *overlapPlaced(void)
{
	PLACED(h, 2);
	id<MTLBuffer> a = at(h, 0), b = at(h, BYTES / 2);
	if (!a || !b) FAIL(@"no overlapping buffers");
	id<MTLBuffer> to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(34), a);
	[cb commit];
	TRY(ended("the first work", cb));
	cb = [g_q commandBuffer];
	blit(cb, b, to);
	[cb commit];
	TRY(ended("the second", cb));
	const uint32_t *out = to.contents;
	for (uint32_t i = 0; i < N / 2; i++)
		if (out[i] != first(34, i + N / 2)) FAIL(@"b's word %u by the GPU is %08x", i, out[i]);
	uint32_t *p = b.contents, *q = a.contents;
	for (uint32_t i = 0; i < N / 2; i++) p[i] = first(35, i);
	for (uint32_t i = 0; i < N / 2; i++)
		if (q[i + N / 2] != first(35, i)) FAIL(@"a's word %u by the CPU is %08x", i + N / 2, q[i + N / 2]);
	cb = [g_q commandBuffer];
	step(cb, a, 1);
	[cb commit];
	TRY(ended("the third", cb));
	for (uint32_t i = 0; i < N / 2; i++)
		if (p[i] != stepped(first(35, i), 1)) FAIL(@"b's word %u after the kernel is %08x", i, p[i]);
	return are("a's first half", q, 34, 1, 0, N / 2);
}

// A buffer of an Automatic heap made aliasable, and the next one on its bytes, before and after an ask.
static NSString *aliasable(void)
{
	HEAP_OF(h, MTLHeapTypeAutomatic, 2 * BYTES);
	id<MTLBuffer> a = in(h);
	if (!a) FAIL(@"no buffer");
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(36), a);
	[cb commit];
	TRY(ended("the first work", cb));
	[a makeAliasable];
	id<MTLBuffer> b = in(h);
	if (!b) FAIL(@"no second buffer over an aliasable one");
	cb = [g_q commandBuffer];
	blit(cb, filled(37), b); step(cb, b, 1);
	[cb commit];
	TRY(ended("the second", cb));
	TRY(all("b", b.contents, 37, 1));
	[b makeAliasable];
	id<MTLBuffer> d = in(h);
	if (!d) FAIL(@"no third buffer over an aliasable one");
	fill(d.contents, 38);
	cb = [g_q commandBuffer];
	step(cb, d, 1);
	[cb commit];
	TRY(ended("the third", cb));
	TRY(all("d", d.contents, 38, 1));
	return a.isAliasable && b.isAliasable ? nil : @"FAIL isAliasable answers no";
}

// After the ask, new buffers in the heap, by the CPU and by the GPU.
static NSString *newAfterAsk(void)
{
	HEAP(h, 4); BUFFER(a, h);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(39), a);
	[cb commit];
	const void *p = a.contents;
	TRY(ended("the first work", cb));
	TRY(all("a", p, 39, 0));
	BUFFER(b, h); BUFFER(c, h);
	fill(b.contents, 40);
	cb = [g_q commandBuffer];
	blit(cb, b, c); step(cb, c, 2);
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a at the end", a.contents, 39, 0));
	return all("c", c.contents, 40, 2);
}

// Buffers of the heap are made and let go on other threads while asks and commits move it.
static NSString *freedWhileMoving(void)
{
	for (uint32_t round = 0; round < 40; round++) @autoreleasepool {
		HEAP(h, 6); BUFFER(a, h);
		id<MTLBuffer> to = plain(BYTES);
		__block id<MTLBuffer> goes = in(h), alsoGoes = in(h);
		if (!goes || !alsoGoes) FAIL(@"no buffers to let go");
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		blit(cb, filled(41), a); step(cb, a, 40); blit(cb, a, to);
		dispatch_semaphore_t one = aside(^{ goes = nil; }), two = aside(^{ usleep(round * 50); alsoGoes = nil; for (int i = 0; i < 8; i++) (void)in(h); });
		[cb commit];
		__block void *p = NULL;
		dispatch_semaphore_t three = aside(^{ usleep(round * 40); p = a.contents; });
		await(one); await(two); await(three);
		TRY(ended("the work", cb));
		TRY(all("a", p, 41, 40));
		TRY(all("the copy", to.contents, 41, 40));
	}
	return nil;
}

// A texture and a buffer in one heap: written by a kernel, copied to the buffer and out, then read and
// written by the CPU.
static NSString *textures(void)
{
	enum { W = 128, H = 64 };
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
	HEAP_OF(h, MTLHeapTypeAutomatic, 1 << 20);
	id<MTLTexture> t = [h newTextureWithDescriptor:d], u = [h newTextureWithDescriptor:d];
	BUFFER(b, h);
	if (!t || !u) FAIL(@"no texture in the heap");
	id<MTLBuffer> to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:g_texwrite];
	[e setTexture:t atIndex:0];
	[e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[e endEncoding];
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	[l copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
	[l copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:W * H * 4 sourceSize:MTLSizeMake(W, H, 1) toTexture:u destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[l copyFromBuffer:b sourceOffset:0 toBuffer:to destinationOffset:0 size:W * H * 4];
	[l endEncoding];
	[cb commit];
	TRY(ended("the work", cb));
	uint8_t got[W * H * 4];
	for (int pass = 0; pass < 4; pass++) {
		const uint8_t *v = pass == 0 ? to.contents : pass == 3 ? b.contents : got;
		if (pass == 1 || pass == 2) [pass == 1 ? t : u getBytes:got bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
		for (int i = 0; i < W * H; i++)
			if (v[4 * i] != i % W || v[4 * i + 1] != i / W || v[4 * i + 2] != 51 || v[4 * i + 3] != 255) FAIL(@"read %d, texel %d is %d %d %d %d", pass, i, v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
	}
	for (int i = 0; i < W * H * 4; i++) got[i] = (uint8_t)(i * 7);
	[u replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:got bytesPerRow:W * 4];
	cb = [g_q commandBuffer];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = t;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 1, 0);
	[[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
	l = [cb blitCommandEncoder];
	[l copyFromTexture:u sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:to destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
	[l endEncoding];
	[cb commit];
	TRY(ended("the second work", cb));
	const uint8_t *v = to.contents;
	for (int i = 0; i < W * H * 4; i++)
		if (v[i] != (uint8_t)(i * 7)) FAIL(@"byte %d of what the CPU put is %d", i, v[i]);
	[t getBytes:got bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
	for (int i = 0; i < W * H; i++)
		if (got[4 * i] != 255 || got[4 * i + 1] || got[4 * i + 2] != 255 || got[4 * i + 3]) FAIL(@"cleared texel %d is %d %d %d %d", i, got[4 * i], got[4 * i + 1], got[4 * i + 2], got[4 * i + 3]);
	return nil;
}

// A texture laid over a buffer of the heap, after the GPU's work on it.
static NSString *textureOverBuffer(void)
{
	enum { W = 64, H = 64 }; // rows of 256 bytes, all N words but the rest
	HEAP(h, 2); BUFFER(a, h);
	id<MTLBuffer> to = plain(BYTES);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(42), a); step(cb, a, g_rounds);
	[cb commit];
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	id<MTLTexture> t = [a newTextureWithDescriptor:d offset:0 bytesPerRow:W * 4];
	if (!t) FAIL(@"no texture over the buffer");
	id<MTLCommandBuffer> next = [g_q commandBuffer];
	id<MTLBlitCommandEncoder> l = [next blitCommandEncoder];
	[l copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:to destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
	[l endEncoding];
	id<MTLComputeCommandEncoder> e = [next computeCommandEncoder];
	[e setComputePipelineState:g_texwrite];
	[e setTexture:t atIndex:0];
	[e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	[e endEncoding];
	[next commit];
	TRY(ended("the first work", cb));
	TRY(ended("the texture's", next));
	TRY(are("the texture's copy", to.contents, 42, g_rounds, 0, W * H));
	const uint8_t *v = a.contents;
	for (int i = 0; i < W * H; i++)
		if (v[4 * i] != i % W || v[4 * i + 1] != i / W || v[4 * i + 2] != 51) FAIL(@"texel %d in the buffer is %d %d %d", i, v[4 * i], v[4 * i + 1], v[4 * i + 2]);
	return are("the rest of the buffer", v, 42, g_rounds, W * H, N);
}

static id<MTLCommandBuffer> chase(id<MTLHeap> h, id<MTLBuffer> args, id<MTLResource> named)
{
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:g_chase];
	[e setBuffer:args offset:0 atIndex:0];
	if (named) [e useResource:named usage:MTLResourceUsageRead | MTLResourceUsageWrite]; else [e useHeap:h];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	return cb;
}

// A kernel reaches a buffer by its gpuAddress in an argument buffer, asked for after the GPU's work.
static NSString *gpuAddress(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	id<MTLBuffer> args = plain(256);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(43), a); blit(cb, filled(44), b); step(cb, a, g_rounds);
	[cb commit];
	const uint64_t was = a.gpuAddress;
	*(uint64_t *)args.contents = was;
	id<MTLCommandBuffer> one = chase(h, args, nil), two = chase(h, args, a);
	TRY(ended("the first work", cb));
	TRY(ended("by useHeap", one));
	TRY(ended("by useResource", two));
	TRY(all("a", a.contents, 43, g_rounds + 2));
	if (a.gpuAddress != was) FAIL(@"the address moved from %llx to %llx", was, a.gpuAddress);
	*(uint64_t *)args.contents = b.gpuAddress;
	TRY(ended("the second buffer's", chase(h, args, nil)));
	return all("b", b.contents, 44, 1);
}

// The same by an argument encoder, whose setBuffer writes the address before the heap's first commit.
static NSString *argumentEncoder(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLArgumentEncoder> enc = [g_chaseFn newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> args = plain(enc.encodedLength);
	[enc setArgumentBuffer:args offset:0];
	[enc setBuffer:a offset:0 atIndex:0];
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(45), a);
	[cb commit];
	for (int i = 0; i < 3; i++) TRY(ended("the kernel", chase(h, args, i & 1 ? a : nil)));
	return all("a", a.contents, 45, 3);
}

// Commands of an indirect command buffer that bind the heap's buffers, encoded before the heap's first
// commit and, a second time, after it.
static NSString *indirect(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
	d.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
	d.inheritBuffers = NO;
	d.inheritPipelineState = NO;
	d.maxKernelBufferBindCount = 1;
	id<MTLIndirectCommandBuffer> icb = [g_dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:MTLResourceStorageModeShared];
	if (!icb) FAIL(@"no indirect command buffer");
	void (^encode)(NSUInteger, id<MTLBuffer>) = ^(NSUInteger i, id<MTLBuffer> v) {
		id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:i];
		[c setComputePipelineState:g_icb];
		[c setKernelBuffer:v offset:0 atIndex:0];
		[c concurrentDispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	};
	encode(0, a);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(46), a); blit(cb, filled(47), b);
	[cb commit];
	encode(1, b);
	cb = [g_q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e useHeap:h];
	[e useResource:a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 2)];
	[e endEncoding];
	[cb commit];
	TRY(ended("the commands", cb));
	TRY(all("a", a.contents, 46, 1));
	return all("b", b.contents, 47, 1);
}

// Blits between two heaps and a fill, the source asked for and the destination not, then the reverse.
static NSString *betweenHeaps(void)
{
	HEAP(h, 2); BUFFER(a, h);
	id<MTLHeap> other = [g_dev newHeapWithDescriptor:shape(4 * BYTES, MTLHeapTypeAutomatic)];
	BUFFER(b, other); BUFFER(c, other);
	fill(a.contents, 48);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, a, b); step(cb, b, 1); blit(cb, b, a);
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	[l fillBuffer:c range:NSMakeRange(0, BYTES) value:0x5a];
	[l copyFromBuffer:b sourceOffset:0 toBuffer:c destinationOffset:0 size:BYTES / 2];
	[l endEncoding];
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 48, 1));
	TRY(all("b", b.contents, 48, 1));
	TRY(are("c's first half", c.contents, 48, 1, 0, N / 2));
	const uint32_t *v = c.contents;
	for (uint32_t i = N / 2; i < N; i++) if (v[i] != 0x5a5a5a5a) FAIL(@"c's word %u is %08x", i, v[i]);
	return nil;
}

// Heaps made, used and let go at once, none waited for, while others are asked for as they run.
static NSString *quick(void)
{
	enum { ROUNDS = 300 };
	id<MTLBuffer> to = plain((NSUInteger)ROUNDS * 256), from = filled(49);
	id<MTLCommandBuffer> last = nil;
	__block NSString *said = nil;
	for (uint32_t i = 0; i < ROUNDS; i++) @autoreleasepool {
		id<MTLHeap> h = [g_dev newHeapWithDescriptor:shape(4 * BYTES, MTLHeapTypeAutomatic)];
		if (!h) FAIL(@"no heap in round %u", i);
		TRY(ready(h));
		id<MTLBuffer> a = in(h);
		h = nil;
		uint32_t rounds = 1 + i % 5;
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		blit(cb, from, a); step(cb, a, rounds);
		id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
		[l copyFromBuffer:a sourceOffset:256 * (i % 256) toBuffer:to destinationOffset:256 * i size:256];
		[l endEncoding];
		if (i % 3 == 0) [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { NSString *w = all("a in a handler", a.contents, 49, rounds); if (w) said = w; }];
		[cb commit];
		if (i % 7 == 0 && !a.contents) FAIL(@"no contents in round %u", i);
		last = cb;
	}
	TRY(ended("the last", last));
	id<MTLCommandBuffer> after = [g_q commandBuffer];
	[after commit];
	TRY(ended("an empty one", after));
	TRY(said);
	const uint32_t *v = to.contents;
	for (uint32_t i = 0; i < ROUNDS; i++)
		for (uint32_t k = 0; k < 64; k++)
			if (v[64 * i + k] != stepped(first(49, 64 * (i % 256) + k), 1 + i % 5)) FAIL(@"round %u, word %u is %08x", i, k, v[64 * i + k]);
	return nil;
}

// The app keeps the resources itself (commandBufferWithUnretainedReferences).
static NSString *unretained(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLBuffer> from = filled(50);
	id<MTLCommandBuffer> cb = [g_q commandBufferWithUnretainedReferences];
	blit(cb, from, a); step(cb, a, g_rounds);
	[cb commit];
	void *p = a.contents;
	TRY(ended("the work", cb));
	return all("a", p, 50, g_rounds);
}

// Two queues take turns on one buffer by an event, and the CPU asks half way.
static NSString *twoQueues(void)
{
	HEAP(h, 1); BUFFER(a, h);
	id<MTLCommandQueue> other = [g_dev newCommandQueue];
	id<MTLEvent> turn = [g_dev newEvent];
	id<MTLCommandBuffer> cb = [g_q commandBuffer], last = nil;
	blit(cb, filled(51), a);
	[cb encodeSignalEvent:turn value:1];
	[cb commit];
	void *p = NULL;
	for (uint32_t i = 1; i <= 40; i++) {
		last = [(i & 1 ? other : g_q) commandBuffer];
		[last encodeWaitForEvent:turn value:i];
		step(last, a, 20);
		[last encodeSignalEvent:turn value:i + 1];
		[last commit];
		if (i == 20) p = a.contents;
	}
	TRY(ended("the last", last));
	TRY(all("a", p, 51, 800));
	return nil;
}

// A heap whose resources the app orders itself, by a fence and by a barrier.
static NSString *untracked(void)
{
	MTLHeapDescriptor *d = shape(4 * BYTES, MTLHeapTypeAutomatic);
	d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
	id<MTLHeap> h = [g_dev newHeapWithDescriptor:d];
	if (!h) FAIL(@"no untracked heap");
	TRY(ready(h));
	BUFFER(a, h); BUFFER(b, h);
	id<MTLFence> f = [g_dev newFence];
	uint32_t n = g_rounds;
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	[l copyFromBuffer:filled(52) sourceOffset:0 toBuffer:a destinationOffset:0 size:BYTES];
	[l updateFence:f];
	[l endEncoding];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e waitForFence:f];
	[e setComputePipelineState:g_step];
	[e setBuffer:a offset:0 atIndex:0];
	[e setBytes:&n length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
	[e setComputePipelineState:g_copy];
	[e setBuffer:b offset:0 atIndex:1];
	[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	[cb commit];
	void *p = b.contents;
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 52, n));
	return all("b", p, 52, n);
}

// The heap is made resident by a residency set of its queue, and reached by address alone.
static NSString *residencySet(void)
{
	if (@available(macOS 15.0, *)) {
		HEAP(h, 1); BUFFER(a, h);
		NSError *error = nil;
		id<MTLResidencySet> set = [g_dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
		if (!set) SKIP(@"no residency set: %@", error.localizedDescription);
		[set addAllocation:h];
		[set commit];
		id<MTLCommandQueue> q = [g_dev newCommandQueue];
		[q addResidencySet:set];
		id<MTLBuffer> args = plain(256);
		id<MTLCommandBuffer> cb = [q commandBuffer];
		blit(cb, filled(53), a);
		[cb commit];
		*(uint64_t *)args.contents = a.gpuAddress;
		TRY(ended("the first work", cb));
		cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		[e setComputePipelineState:g_chase];
		[e setBuffer:args offset:0 atIndex:0];
		[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[cb commit];
		TRY(ended("the kernel", cb));
		return all("a", a.contents, 53, 1);
	}
	SKIP(@"macOS 15 has the first residency sets");
}

// A file read into the heap's buffer by an IO command queue, after the GPU's work on the heap.
static NSString *fileIO(void)
{
	HEAP(h, 2); BUFFER(a, h); BUFFER(b, h);
	NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"heap_cases-%d", getpid()]];
	[[NSData dataWithBytes:filled(54).contents length:BYTES] writeToFile:path atomically:NO];
	NSError *error = nil;
	id<MTLIOFileHandle> file = [g_dev newIOFileHandleWithURL:[NSURL fileURLWithPath:path] error:&error];
	id<MTLIOCommandQueue> q = [g_dev newIOCommandQueueWithDescriptor:[MTLIOCommandQueueDescriptor new] error:&error];
	unlink(path.fileSystemRepresentation);
	if (!file || !q) SKIP(@"no IO command queue: %@", error.localizedDescription);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(55), a); blit(cb, filled(56), b);
	[cb commit];
	TRY(ended("the first work", cb));
	id<MTLIOCommandBuffer> io = [q commandBuffer];
	[io loadBuffer:a offset:0 size:BYTES sourceHandle:file sourceHandleOffset:0];
	[io commit];
	[io waitUntilCompleted];
	if (io.status != MTLIOStatusComplete) FAIL(@"the load's status is %ld, %@", (long)io.status, io.error.localizedDescription);
	cb = [g_q commandBuffer];
	step(cb, a, 1);
	[cb commit];
	TRY(ended("the work", cb));
	TRY(all("a", a.contents, 54, 1));
	return all("b", b.contents, 56, 0);
}

// A heap of a size that is no whole number of pages, and a buffer at its very end.
static NSString *oddSize(void)
{
	HEAP_OF(h, MTLHeapTypePlacement, 2 * BYTES + 100);
	const NSUInteger align = [g_dev heapBufferSizeAndAlignWithLength:BYTES options:h.resourceOptions].align;
	id<MTLBuffer> b = at(h, (h.size - BYTES) / align * align);
	if (!b) FAIL(@"no buffer at the end of a heap of %lu bytes", (unsigned long)h.size);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	blit(cb, filled(57), b);
	step(cb, b, 1);
	[cb commit];
	TRY(ended("the work", cb));
	return all("the heap's end", b.contents, 57, 1);
}

// Bytes nobody wrote in a new heap, after a heap full of a pattern went: never another heap's.
static NSString *unwritten(void)
{
	for (int round = 0; round < 6; round++) @autoreleasepool {
		id<MTLHeap> old = [g_dev newHeapWithDescriptor:shape(4 * BYTES, MTLHeapTypeAutomatic)];
		id<MTLBuffer> a = in(old);
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
		[l fillBuffer:a range:NSMakeRange(0, BYTES) value:0xa5];
		[l endEncoding];
		[cb commit];
		TRY(ended("the old heap's", cb));
	}
	HEAP(h, 2); BUFFER(a, h);
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	[l fillBuffer:a range:NSMakeRange(0, BYTES / 2) value:0x11];
	[l endEncoding];
	[cb commit];
	TRY(ended("the work", cb));
	const uint32_t *v = a.contents;
	for (uint32_t i = 0; i < N; i++) if (v[i] != (i < N / 2 ? 0x11111111u : 0)) FAIL(@"word %u is %08x", i, v[i]);
	return nil;
}

// Private memory, for a look beside the Shared heaps: private-fill fills every kind below with 0x5a and
// ends; private-look, run after it, reads what new ones hold that nobody wrote, then fills as much with
// 0xa6 itself, lets it go and reads new ones again.
enum { PRIVATE_KINDS = 9 };
static const char *const kPrivate[PRIVATE_KINDS] = {
	"buffer of 32 MiB", "buffer of 64 KiB", "heap's only buffer, 32 MiB", "heap's buffers of 1 MiB",
	"texture of 32 MiB", "texture of 256 KiB", "heap's texture, 32 MiB",
	"heaps of 1 MiB, a buffer each", "heaps of 1 MiB, a texture each",
};
static const int kPrivateCount[PRIVATE_KINDS] = {4, 256, 4, 128, 4, 128, 4, 128, 128};
static MTLTextureDescriptor *privateTexture(NSUInteger width, NSUInteger height)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width height:height mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	return d;
}
static NSArray<id<MTLResource>> *privates(int kind)
{
	NSMutableArray *all = [NSMutableArray new];
	id<MTLHeap> h = nil;
	for (int i = 0; i < kPrivateCount[kind]; i++) {
		if (kind == 2 || kind >= 6 || (kind == 3 && i % 32 == 0)) {
			MTLHeapDescriptor *d = shape(kind >= 7 ? 1 << 20 : kind == 6 ? 40 << 20 : 32 << 20, MTLHeapTypeAutomatic);
			d.storageMode = MTLStorageModePrivate;
			h = [g_dev newHeapWithDescriptor:d];
		}
		id<MTLResource> r = nil;
		switch (kind) {
		case 0: r = [g_dev newBufferWithLength:32 << 20 options:MTLResourceStorageModePrivate]; break;
		case 1: r = [g_dev newBufferWithLength:64 << 10 options:MTLResourceStorageModePrivate]; break;
		case 2: r = [h newBufferWithLength:32 << 20 options:h.resourceOptions]; break;
		case 3: r = [h newBufferWithLength:1 << 20 options:h.resourceOptions]; break;
		case 4: r = [g_dev newTextureWithDescriptor:privateTexture(4096, 2048)]; break;
		case 5: r = [g_dev newTextureWithDescriptor:privateTexture(256, 256)]; break;
		case 6: r = [h newTextureWithDescriptor:privateTexture(4096, 2048)]; break;
		case 7: r = [h newBufferWithLength:1 << 20 options:h.resourceOptions]; break;
		case 8: r = [h newTextureWithDescriptor:privateTexture(256, 512)]; break;
		}
		if (r) [all addObject:r];
	}
	return all;
}
// Copies `r` out to `b`, or `b` in to it, where `in`; how many bytes.
static NSUInteger privateCopy(id<MTLBlitCommandEncoder> l, id<MTLResource> r, id<MTLBuffer> b, bool in)
{
	if ([r conformsToProtocol:@protocol(MTLBuffer)]) {
		id<MTLBuffer> p = (id<MTLBuffer>)r;
		[l copyFromBuffer:in ? b : p sourceOffset:0 toBuffer:in ? p : b destinationOffset:0 size:p.length];
		return p.length;
	}
	id<MTLTexture> t = (id<MTLTexture>)r;
	const NSUInteger row = t.width * 4, bytes = row * t.height;
	const MTLSize size = MTLSizeMake(t.width, t.height, 1);
	if (in)
		[l copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:bytes sourceSize:size toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	else
		[l copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:size toBuffer:b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:bytes];
	return bytes;
}
static NSString *privateFills(uint8_t value)
{
	id<MTLBuffer> from = plain(32 << 20);
	memset(from.contents, value, from.length);
	NSMutableArray *kept = [NSMutableArray new]; // all at once, so each has a place of its own
	id<MTLCommandBuffer> cb = [g_q commandBuffer];
	id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
	for (int kind = 0; kind < PRIVATE_KINDS; kind++) {
		NSArray *all = privates(kind);
		if ((int)all.count != kPrivateCount[kind]) FAIL(@"no %s", kPrivate[kind]);
		[kept addObject:all];
		for (id<MTLResource> r in all) privateCopy(l, r, from, true);
	}
	[l endEncoding];
	[cb commit];
	return ended("the fills", cb);
}
static NSString *privateFill(void) { return privateFills(0x5a); }
static NSUInteger privateReads(const char *when)
{
	NSUInteger bad = 0;
	id<MTLBuffer> to = plain(32 << 20);
	for (int kind = 0; kind < PRIVATE_KINDS; kind++) @autoreleasepool {
		NSUInteger all = 0, own = 0, others = 0, odd = 0, unlike = 0;
		uint32_t word = 0; // the first that is not zero, and how many others differ from it
		for (id<MTLResource> r in privates(kind)) @autoreleasepool {
			memset(to.contents, 0x33, to.length);
			id<MTLCommandBuffer> cb = [g_q commandBuffer];
			id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
			const NSUInteger bytes = privateCopy(l, r, to, false);
			[l endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			const uint8_t *v = to.contents;
			for (NSUInteger k = 0; k < bytes; k++) { own += v[k] == 0xa6; others += v[k] == 0x5a; odd += v[k] && v[k] != 0xa6 && v[k] != 0x5a; }
			const uint32_t *w = to.contents;
			for (NSUInteger k = 0; k < bytes / 4; k++) { if (!word) word = w[k]; unlike += w[k] && w[k] != word; }
			all += bytes;
		}
		printf("heap: private %s, %s: %s; of %lu KiB, %lu another process's, %lu its own, %lu others not zero (first %08x, %lu words unlike it)\n", kPrivate[kind], when,
		       own + others + odd ? "OLD BYTES" : "zero", (unsigned long)(all >> 10), (unsigned long)(others >> 10), (unsigned long)(own >> 10), (unsigned long)(odd >> 10), word, (unsigned long)unlike);
		bad += own + others + odd;
	}
	return bad;
}
// What the GPU takes to fill a Private heap with zeros, by its own clock: the best of 9.
static NSString *privateCost(void)
{
	for (NSUInteger mib = 1; mib <= 1024; mib *= 4) @autoreleasepool {
		MTLHeapDescriptor *d = shape(mib << 20, MTLHeapTypeAutomatic);
		d.storageMode = MTLStorageModePrivate;
		id<MTLHeap> h = [g_dev newHeapWithDescriptor:d];
		id<MTLBuffer> b = [h newBufferWithLength:mib << 20 options:h.resourceOptions];
		if (!b) { printf("heap: private-cost: no heap of %lu MiB\n", (unsigned long)mib); break; }
		double best = 1e9;
		for (int i = 0; i < 9; i++) {
			id<MTLCommandBuffer> cb = [g_q commandBuffer];
			id<MTLBlitCommandEncoder> l = [cb blitCommandEncoder];
			[l fillBuffer:b range:NSMakeRange(0, mib << 20) value:0];
			[l endEncoding];
			[cb commit];
			TRY(ended("the fill", cb));
			best = MIN(best, cb.GPUEndTime - cb.GPUStartTime);
		}
		printf("heap: private-cost: %lu MiB filled in %.3f ms, %.0f GiB/s\n", (unsigned long)mib, best * 1e3, mib / 1024.0 / best);
	}
	return nil;
}
static NSString *privateLook(void)
{
	NSUInteger bad = privateReads("after another process");
	@autoreleasepool { TRY(privateFills(0xa6)); }
	usleep(500000);
	bad += privateReads("after its own");
	if (bad) FAIL(@"%lu KiB nobody wrote since they were made are not zero", (unsigned long)(bad >> 10));
	return nil;
}

// Heaps of all three states, their bytes checked after the VM was suspended and started again.
static NSString *suspend(void)
{
	id<MTLHeap> heaps[3];
	id<MTLBuffer> a[3], b[3];
	unlink("/tmp/heap_cases.go");
	for (uint32_t i = 0; i < 3; i++) {
		g_state = (int)i;
		heaps[i] = [g_dev newHeapWithDescriptor:shape(4 * BYTES, MTLHeapTypeAutomatic)];
		TRY(heaps[i] ? ready(heaps[i]) : @"FAIL no heap");
		a[i] = in(heaps[i]); b[i] = in(heaps[i]);
		if (i == FRESH) continue;
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		blit(cb, filled(60 + i), a[i]); step(cb, a[i], 5);
		[cb commit];
		TRY(ended("the work before", cb));
	}
	puts("READY");
	while (access("/tmp/heap_cases.go", F_OK)) usleep(100000);
	id<MTLBuffer> to = plain(BYTES);
	for (uint32_t i = 0; i < 3; i++) {
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		if (i == FRESH) { blit(cb, filled(60), a[i]); step(cb, a[i], 5); }
		step(cb, a[i], 1); blit(cb, a[i], b[i]); blit(cb, b[i], to);
		[cb commit];
		TRY(ended("the work after", cb));
		TRY(all("the blit out", to.contents, 60 + i, 6));
		TRY(all("a", a[i].contents, 60 + i, 6));
		TRY(all("b", b[i].contents, 60 + i, 6));
	}
	return nil;
}

// Heaps past the GPU's budget: the GPU writes a buffer at the start, the middle and the end of each,
// and every one is read back, by a blit and then by the CPU.
static NSString *overBudget(void)
{
	const uint64_t budget = g_dev.recommendedMaxWorkingSetSize, one = 512ull << 20;
	NSMutableArray<id<MTLHeap>> *heaps = [NSMutableArray array];
	NSMutableArray<id<MTLBuffer>> *parts = [NSMutableArray array];
	id<MTLBuffer> to = plain(BYTES);
	while (heaps.count * one < budget + budget / 4) {
		id<MTLHeap> h = [g_dev newHeapWithDescriptor:shape(one, MTLHeapTypePlacement)];
		if (!h) break;
		TRY(ready(h));
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		for (int k = 0; k < 3; k++) {
			id<MTLBuffer> p = at(h, k * (one - BYTES) / 2 & ~0xffffull);
			if (!p) FAIL(@"no buffer at part %d", k);
			blit(cb, filled((uint32_t)(200 + parts.count)), p); step(cb, p, 1);
			[parts addObject:p];
		}
		[cb commit];
		TRY(ended("a heap's work", cb));
		[heaps addObject:h];
	}
	printf("%lu heaps of 512 MiB, a budget of %llu MiB\n", (unsigned long)heaps.count, budget >> 20);
	if (!heaps.count) FAIL(@"no heap of 512 MiB");
	for (uint32_t i = 0; i < parts.count; i++) {
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		blit(cb, parts[i], to);
		[cb commit];
		TRY(ended("a blit out", cb));
		TRY(all("the blit out", to.contents, 200 + i, 1));
	}
	for (uint32_t i = 0; i < parts.count; i++) TRY(all("a part", parts[i].contents, 200 + i, 1));
	return nil;
}

typedef struct { const char *name; NSString *(*run)(void); bool named; } Case;
static const Case kCases[] = {
	{"gpu-only", gpuOnly}, {"read-after", readAfter}, {"fill-before", fillBefore}, {"fill-between", fillBetween},
	{"ask-while-running", askWhileRunning}, {"ask-from-threads", askFromThreads}, {"handler-reads", handlerReads},
	{"handler-asks-later-runs", handlerAsksLaterRuns}, {"scheduled-asks", scheduledAsks}, {"event-after-ask", eventAfterAsk},
	{"behind-held", behindHeld}, {"goes-on-after-held", goesOnAfterHeld}, {"behind-enqueued", behindEnqueued}, {"held-by-other-queue", heldByOtherQueue},
	{"signal-not-yet-committed", signalNotYetCommitted}, {"shared-with-held-queue", sharedWithHeldQueue}, {"raced-by-held", racedByHeld},
	{"half-way", halfWay},
	{"encoded-first", encodedFirst}, {"encoded-first-asked", encodedFirstAsked}, {"ask-while-encoding", askWhileEncoding},
	{"never-committed", neverCommitted}, {"overlap-placed", overlapPlaced}, {"odd-size", oddSize},
	{"aliasable", aliasable}, {"new-after-ask", newAfterAsk},
	{"freed-while-moving", freedWhileMoving}, {"textures", textures}, {"texture-over-buffer", textureOverBuffer},
	{"gpu-address", gpuAddress}, {"argument-encoder", argumentEncoder}, {"indirect", indirect}, {"between-heaps", betweenHeaps},
	{"quick", quick}, {"unretained", unretained}, {"two-queues", twoQueues}, {"untracked", untracked},
	{"residency-set", residencySet}, {"file-io", fileIO}, {"unwritten", unwritten},
	{"private-fill", privateFill, true}, {"private-look", privateLook, true}, {"private-cost", privateCost, true},
	{"suspend", suspend, true}, {"over-budget", overBudget, true},
};
enum { CASES = sizeof kCases / sizeof *kCases };

static NSString *start(void)
{
	g_dev = MTLCreateSystemDefaultDevice();
	if (!g_dev) FAIL(@"no Metal device");
	id<MTLHeap> probe = [g_dev supportsFamily:MTLGPUFamilyApple2] || [NSStringFromClass([g_dev class]) hasPrefix:@"Rgfx"] ? [g_dev newHeapWithDescriptor:shape(BYTES, MTLHeapTypeAutomatic)] : nil;
	if (!probe) SKIP(@"the device makes no Shared heap");
	g_q = [g_dev newCommandQueue];
	NSError *error = nil;
	id<MTLLibrary> lib = [g_dev newLibraryWithSource:kSource options:nil error:&error];
	if (!lib) FAIL(@"no library: %@", error);
	id<MTLComputePipelineState> (^pipeline)(NSString *) = ^(NSString *n) { NSError *e = nil; return [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e]; };
	g_step = pipeline(@"step"); g_copy = pipeline(@"copy"); g_chase = pipeline(@"chase"); g_texwrite = pipeline(@"texwrite");
	g_chaseFn = [lib newFunctionWithName:@"chase"];
	MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
	d.computeFunction = [lib newFunctionWithName:@"icbstep"];
	d.supportIndirectCommandBuffers = YES;
	g_icb = [g_dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
	if (!g_step || !g_copy || !g_chase || !g_texwrite || !g_icb) FAIL(@"no pipeline: %@", error);
	// As many rounds as take the GPU a fifth of a second.
	id<MTLBuffer> x = plain(BYTES);
	for (g_rounds = 1000; g_rounds < 1u << 26; g_rounds *= 2) {
		id<MTLCommandBuffer> cb = [g_q commandBuffer];
		step(cb, x, g_rounds);
		[cb commit];
		TRY(ended("the measuring one", cb));
		if (cb.GPUEndTime - cb.GPUStartTime > 0.1) break;
	}
	g_rounds *= 2;
	return nil;
}

// One case in one state, in a process of its own.
static int child(const Case *c, int state)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		NSString *said = start();
		g_state = state;
		if (!said) said = c->run();
		NSString *counts = @"";
		if ([g_dev respondsToSelector:@selector(rgfxSharedHeapsToGpu)])
			counts = [NSString stringWithFormat:@" (%llu to the GPU, %llu back)", [(id<HeapCounts>)g_dev rgfxSharedHeapsToGpu], [(id<HeapCounts>)g_dev rgfxSharedHeapsBack]];
		printf("heap: %s %s %s%s\n", c->name, kStates[state], said.UTF8String ?: "PASS", counts.UTF8String);
		fflush(stdout);
		_exit(!said ? 0 : [said hasPrefix:@"SKIP"] ? 4 : 1);
	}
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	int seconds = 60, only = -1, wanted = 0, tally[5] = {0};
	bool runs[CASES] = {false};
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--child") && i + 2 < argc) return child(&kCases[atoi(argv[i + 1])], atoi(argv[i + 2]));
		if (!strcmp(argv[i], "-l")) { for (int k = 0; k < CASES; k++) printf("%s%s\n", kCases[k].name, kCases[k].named ? " (by name only)" : ""); return 0; }
		if (!strcmp(argv[i], "-t") && i + 1 < argc) { seconds = atoi(argv[++i]); continue; }
		int found = 0;
		if (!strcmp(argv[i], "-s") && i + 1 < argc) {
			for (int s = 0; s < 3; s++) if (!strcmp(argv[i + 1], kStates[s])) { only = s; found = 1; }
			i++;
		} else {
			for (int k = 0; k < CASES; k++) if (!strcmp(argv[i], kCases[k].name)) { runs[k] = true; wanted = found = 1; }
		}
		if (!found) { fprintf(stderr, "heap_cases: no %s; -l lists the cases\n", argv[i]); return 2; }
	}
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		printf("heap: on %s, hasUnifiedMemory %s\n", dev.name.UTF8String ?: "no device", dev.hasUnifiedMemory ? "YES" : "NO");
	}
	for (int k = 0; k < CASES; k++) {
		if (wanted ? !runs[k] : kCases[k].named) continue;
		for (int s = 0; s < 3; s++) {
			if ((only >= 0 && s != only) || (kCases[k].run == suspend && s)) continue;
			char number[16], state[16];
			snprintf(number, sizeof number, "%d", k);
			snprintf(state, sizeof state, "%d", s);
			char *const args[] = {argv[0], "--child", number, state, NULL};
			pid_t pid = 0;
			if (posix_spawn(&pid, argv[0], NULL, NULL, args, environ)) { perror("heap_cases: posix_spawn"); return 2; }
			int status = 0, waited = 0;
			while (waitpid(pid, &status, WNOHANG) == 0) {
				usleep(20000);
				if (++waited < seconds * 50) continue;
				kill(pid, SIGKILL);
				waitpid(pid, &status, 0);
				waited = -1;
				break;
			}
			const char *name = kCases[k].name;
			int kind = 0; // passed, failed, hung, died, skipped
			if (waited < 0) { kind = 2; printf("heap: %s %s HANG after %d s\n", name, kStates[s], seconds); }
			else if (WIFSIGNALED(status)) { kind = 3; printf("heap: %s %s DIED signal %d\n", name, kStates[s], WTERMSIG(status)); }
			else if (WEXITSTATUS(status)) kind = WEXITSTATUS(status) == 4 ? 4 : 1;
			tally[kind]++;
		}
	}
	printf("heap: ALL %d passed, %d failed, %d hung, %d died, %d skipped\n", tally[0], tally[1], tally[2], tally[3], tally[4]);
	return tally[1] + tally[2] + tally[3] ? 1 : 0;
}
