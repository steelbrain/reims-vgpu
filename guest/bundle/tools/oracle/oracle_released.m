// oracle_released: when a command buffer lets go of the resources only it holds, against its
// completed handler and waitUntilCompleted's return.
//   oracle_released DEVICE [RUNS]
// Each run fills N buffers of 4 KiB (1, then 2000) that the app lets go of before the commit; an
// object tied to each stamps its dealloc. The app keeps the command buffer until the run's end. A
// line for each N, without and with a completed handler: in how many runs a resource was still there
// as the wait returned, in how many one went before the commit or stayed 200 ms, and the medians, in
// ms from the wait's return, of the first and the last resource to go and of the handler.
#import "oracle_common.h"
#import <objc/runtime.h>
#include <stdatomic.h>

static _Atomic int gGone;
static _Atomic double gFirst, gLast;
@interface Tomb : NSObject
@end
@implementation Tomb
- (void)dealloc
{
	double t = oracle_now_ms();
	if (atomic_fetch_add(&gGone, 1) == 0)
		atomic_store(&gFirst, t);
	atomic_store(&gLast, t);
}
@end

static int cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;
	return x < y ? -1 : x > y;
}
static double med(double *v, int n)
{
	qsort(v, n, sizeof *v, cmp);
	return v[n / 2];
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		int runs = argc > 2 ? atoi(argv[2]) : 30;
		if (argc < 2)
			return fprintf(stderr, "usage: oracle_released DEVICE [RUNS]\n"), 2;
		if (runs < 1 || runs > 256)
			runs = 30;
		id<MTLDevice> d = oracle_device(argv[1]);
		oracle_header("oracle_released", d);
		id<MTLCommandQueue> q = [d newCommandQueue];
		static char key;
		for (int n = 1; n <= 2000; n = n == 1 ? 2000 : 2001) {
			for (int handler = 0; handler < 2; handler++) {
				double first[256], last[256], hand[256];
				int alive = 0, before = 0, never = 0;
				for (int r = 0; r < runs; r++) {
					atomic_store(&gGone, 0);
					id<MTLCommandBuffer> cb;
					__block _Atomic double handled = 0;
					@autoreleasepool {
						cb = [q commandBuffer];
						id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
						for (int i = 0; i < n; i++) {
							id<MTLBuffer> b = [d newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
							objc_setAssociatedObject(b, &key, [Tomb new], OBJC_ASSOCIATION_RETAIN);
							[e fillBuffer:b range:NSMakeRange(0, 256) value:1];
						}
						[e endEncoding];
						if (handler)
							[cb addCompletedHandler:^(id<MTLCommandBuffer> c) { atomic_store(&handled, oracle_now_ms()); }];
					}
					if (atomic_load(&gGone) != 0)
						before++;
					[cb commit];
					[cb waitUntilCompleted];
					double w = oracle_now_ms();
					int gone = atomic_load(&gGone);
					alive += gone < n;
					while (atomic_load(&gGone) < n && oracle_now_ms() < w + 200)
						;
					if (atomic_load(&gGone) < n) {
						never++;
						first[r] = last[r] = 1e9;
					} else {
						first[r] = atomic_load(&gFirst) - w;
						last[r] = atomic_load(&gLast) - w;
					}
					hand[r] = handler ? atomic_load(&handled) - w : 0;
				}
				printf("%4d resources, %s: alive at the wait's return %d of %d; let go before the commit %d; "
				       "kept to the command buffer's own end %d; from the return: first let go %.3f, last %.3f, handler %.3f\n",
				       n, handler ? "a completed handler" : "no handler         ", alive, runs, before, never,
				       med(first, runs), med(last, runs), med(hand, runs));
			}
		}
	}
	return 0;
}
