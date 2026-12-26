// oracle_slots: when a command queue takes back the slot a buffer holds of its
// maxCommandBufferCount, against a handler of the queue's that blocks: as the GPU has done the
// buffer, or once the buffer's handlers have run, and what the buffers behind it still keep.
//   oracle_slots DEVICE [ROUNDS]
// Each buffer fills 16 bytes of a Shared buffer with its number (so the CPU sees the GPU done with
// it, whatever its status says) and names a small buffer of its own, which the program lets go of
// at the commit. An arm makes a new queue, commits a first buffer whose handler waits, then makes
// and commits buffers from a second thread, up to twice the queue's count and 8 more; 400 ms on it
// reads how many were made, done on the GPU and still kept, then lets the handler go.
//   arm none:      no handler
//   arm completed: the first buffer's completed handler waits
//   arm scheduled: the first buffer's scheduled handler waits
//   arm presents:  every buffer has a scheduled handler, and the ninth's waits, as one that
//                  presents a drawable may
//   arm inside:    on a queue of one, a completed handler makes the next buffer: whether the
//                  creator returns within 400 ms
//   arm releases:  on a queue of one, a buffer keeps something whose dealloc takes 100 ms: when
//                  that dealloc starts, when a creator that stands gets the slot and when
//                  waitUntilCompleted returns, in ms from the end of the buffer's completed handler
// On queues of 8 (newCommandQueueWithMaxCommandBufferCount:) and of newCommandQueue's count.
// Off screen, a few bytes of GPU work a buffer. Build: see README.md.
#import "oracle_common.h"
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

static _Atomic int gKept;

@interface Keep : NSObject
@end
@implementation Keep
- (instancetype)init
{
	if ((self = [super init]))
		atomic_fetch_add(&gKept, 1);
	return self;
}
- (void)dealloc
{
	atomic_fetch_sub(&gKept, 1);
}
@end

typedef enum { None, Completed, Scheduled, Presents } Arm;
static const char *const kArms[] = {"none", "completed", "scheduled", "presents"};

static void arm(id<MTLDevice> d, Arm kind, NSUInteger count)
{
	id<MTLCommandQueue> q =
	    count ? [d newCommandQueueWithMaxCommandBufferCount:count] : [d newCommandQueue];
	const int cap = count ? (int)count : 64, most = 2 * cap + 8;
	id<MTLBuffer> done = [d newBufferWithLength:16 * (NSUInteger)(most + 1)
	                                    options:MTLResourceStorageModeShared];
	memset(done.contents, 0, done.length);
	dispatch_semaphore_t go = dispatch_semaphore_create(0), over = dispatch_semaphore_create(0);
	__block _Atomic int made = 0, handler = 0;
	atomic_store(&gKept, 0);
	NSThread *t = [[NSThread alloc] initWithBlock:^{
		for (int i = 0; i < most; i++) {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [q commandBuffer];
				atomic_fetch_add(&made, 1);
				id<MTLBuffer> own = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
				static char key;
				objc_setAssociatedObject(own, &key, [Keep new], OBJC_ASSOCIATION_RETAIN);
				id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
				[e copyFromBuffer:own sourceOffset:0 toBuffer:done destinationOffset:16 * (NSUInteger)most size:16];
				[e fillBuffer:done range:NSMakeRange(16 * (NSUInteger)i, 16) value:1];
				[e endEncoding];
				if (kind == Completed && i == 0)
					[cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
						atomic_store(&handler, 1);
						dispatch_semaphore_wait(go, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
					}];
				if ((kind == Scheduled && i == 0) || kind == Presents) {
					const BOOL waits = kind == Scheduled || i == 8;
					[cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
						if (!waits)
							return;
						atomic_store(&handler, 1);
						dispatch_semaphore_wait(go, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
					}];
				}
				[cb commit];
				if (i == most - 1)
					[cb waitUntilCompleted];
			}
		}
		dispatch_semaphore_signal(over);
	}];
	[t start];
	usleep(400000);
	int gpu = 0;
	for (int i = 0; i < most; i++)
		gpu += ((const uint8_t *)done.contents)[16 * i] != 0;
	const int madeThen = atomic_load(&made), keptThen = atomic_load(&gKept);
	dispatch_semaphore_signal(go);
	const long late = dispatch_semaphore_wait(over, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
	printf("  count %2d, %-9s: with the handler %s, %d of %d made, %d done on the GPU, %d kept; let go, %s\n",
	       cap, kArms[kind], kind == None ? "none" : atomic_load(&handler) ? "waiting" : "NOT RUN", madeThen,
	       most, gpu, keptThen, late ? "NOT over in 5 s" : "all made and done");
}

static void inside(id<MTLDevice> d)
{
	id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:1];
	dispatch_semaphore_t got = dispatch_semaphore_create(0);
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		[cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
			// The creator on another thread, so that one that never returns ends the arm, not the
			// program; the handler waits for it as if it had called it itself.
			dispatch_async(dispatch_get_global_queue(0, 0), ^{
				@autoreleasepool {
					id<MTLCommandBuffer> next = [q commandBuffer];
					[next commit];
				}
				dispatch_semaphore_signal(got);
			});
			const long late = dispatch_semaphore_wait(got, dispatch_time(DISPATCH_TIME_NOW, 400 * NSEC_PER_MSEC));
			printf("  count  1, inside   : a completed handler that makes the next buffer %s\n",
			       late ? "does NOT get it while it runs" : "gets it while it runs");
		}];
		[cb commit];
		[cb waitUntilCompleted];
	}
	usleep(100000);
}

static _Atomic double gSlowStart;

@interface Slow : NSObject
@end
@implementation Slow
- (void)dealloc
{
	atomic_store(&gSlowStart, oracle_now_ms());
	usleep(100000);
}
@end

static void releases(id<MTLDevice> d)
{
	id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:1];
	dispatch_semaphore_t got = dispatch_semaphore_create(0);
	__block _Atomic double handled = 0, slot = 0;
	double wait;
	atomic_store(&gSlowStart, 0);
	@autoreleasepool {
		id<MTLCommandBuffer> cb;
		@autoreleasepool {
			cb = [q commandBuffer];
			id<MTLBuffer> own = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
			static char key;
			objc_setAssociatedObject(own, &key, [Slow new], OBJC_ASSOCIATION_RETAIN);
			id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
			[e fillBuffer:own range:NSMakeRange(0, 16) value:1];
			[e endEncoding];
			[cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
				usleep(20000); // The creator and the wait both stand by now.
				atomic_store(&handled, oracle_now_ms());
			}];
		}
		NSThread *t = [[NSThread alloc] initWithBlock:^{
			@autoreleasepool {
				id<MTLCommandBuffer> next = [q commandBuffer];
				atomic_store(&slot, oracle_now_ms());
				[next commit];
			}
			dispatch_semaphore_signal(got);
		}];
		[t start];
		[cb commit];
		[cb waitUntilCompleted];
		wait = oracle_now_ms();
		dispatch_semaphore_wait(got, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
	}
	usleep(150000);
	const double h = atomic_load(&handled);
	printf("  count  1, releases : from the handler's end, the dealloc starts at %.3f and takes 100; "
	       "the slot is back at %.3f, the wait returns at %.3f\n",
	       atomic_load(&gSlowStart) - h, atomic_load(&slot) - h, wait - h);
}

int main(int argc, char **argv)
{
	if (argc < 2) {
		fprintf(stderr, "usage: oracle_slots DEVICE [ROUNDS]\n");
		return 2;
	}
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		id<MTLDevice> d = oracle_device(argv[1]);
		oracle_header("oracle_slots", d);
		const int rounds = argc > 2 ? atoi(argv[2]) : 3;
		for (int r = 0; r < rounds; r++) {
			for (Arm a = None; a <= Presents; a++) {
				// A queue of 8 stands at its count before a ninth buffer is made.
				arm(d, a, a == Presents ? 16 : 8);
				arm(d, a, 0);
			}
			inside(d);
			for (int i = 0; i < 5; i++)
				releases(d);
		}
	}
	return 0;
}
