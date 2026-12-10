// refused_probe: what a command buffer that names a buffer the host refused answers, and whether a
// later buffer that waits on its event runs. The guest's Metal answers a Private buffer's create at
// the call, before the host makes it, so where the host's GPU runs out of memory the app holds a
// buffer the host never made: this program runs the host out of it with Private buffers, as an app
// that asks for more than the GPU holds does, and uses each.
//
//   refused_probe [SIZE_MIB [COUNT]] [--stop N]
//
// COUNT (default 96) Private buffers of SIZE_MIB MiB (default 256) are made one after another and
// held. Each is used by one command buffer on queue A that fills its first 4 KiB with the buffer's
// byte, copies its first 16 bytes into a Shared buffer and signals a plain event to the buffer's
// number; a command buffer on queue B waits on the event at that number and fills 16 bytes of
// another Shared buffer. Each pair is waited for, 20 s at most each: one line per buffer gives the
// first buffer's status and error (domain and code), whether its 16 bytes read back as filled, and
// the waiter's status, or HANG where it did not complete in time. The makes stop once N buffers in
// a row (--stop, default 2) were refused, that is failed or read back unfilled, or once the guest's
// Metal answers nil.
//
// The last line sums them: "REFUSED_PROBE made M ok K misread R error E(codes) waiters W hang H".
// A buffer the host made reads back filled and completes with no error. One it refused reads back
// unfilled; its command buffer completes with no error where the host says nothing of the refusal,
// and fails with Metal's out-of-memory error (MTLCommandBufferErrorOutOfMemory, 8) where it does.
// Either way its waiter must complete: a HANG is a failure, and the program exits 1.
//
// Every buffer is freed before the program ends, so the host's GPU memory goes back.
//
// Build: make refused-probe (build/refused_probe-x86_64; ARCH=arm64 for an Apple-silicon Mac).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct Options {
	unsigned sizeMib = 256;
	unsigned count = 96;
	unsigned stop = 2;
};

// Waits for `cb`, which `done` is signalled from at its completion, for 20 s at most.
bool waited(dispatch_semaphore_t done)
{
	return dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
}

const char *statusName(MTLCommandBufferStatus s)
{
	switch (s) {
	case MTLCommandBufferStatusCompleted:
		return "Completed";
	case MTLCommandBufferStatusError:
		return "Error";
	default:
		return "Other";
	}
}

} // namespace

int main(int argc, char **argv)
{
	Options o;
	std::vector<unsigned> numbers;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--stop") == 0 && i + 1 < argc)
			o.stop = static_cast<unsigned>(std::atoi(argv[++i]));
		else
			numbers.push_back(static_cast<unsigned>(std::atoi(argv[i])));
	}
	if (numbers.size() >= 1)
		o.sizeMib = numbers[0];
	if (numbers.size() >= 2)
		o.count = numbers[1];
	if (o.sizeMib == 0 || o.count == 0 || o.stop == 0) {
		std::fprintf(stderr, "usage: refused_probe [SIZE_MIB [COUNT]] [--stop N]\n");
		return 2;
	}
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			std::printf("REFUSED_PROBE FAIL: no Metal device\n");
			return 1;
		}
		std::printf("refused_probe: %s, %u Private buffers of %u MiB at most, stop after %u refused\n",
		            device.name.UTF8String, o.count, o.sizeMib, o.stop);
		std::fflush(stdout);
		id<MTLCommandQueue> a = [device newCommandQueue];
		id<MTLCommandQueue> b = [device newCommandQueue];
		id<MTLEvent> event = [device newEvent];
		id<MTLBuffer> readback = [device newBufferWithLength:16 * (o.count + 1) options:MTLResourceStorageModeShared];
		id<MTLBuffer> marks = [device newBufferWithLength:16 * (o.count + 1) options:MTLResourceStorageModeShared];
		if (a == nil || b == nil || event == nil || readback == nil || marks == nil) {
			std::printf("REFUSED_PROBE FAIL: no queue, event or Shared buffer\n");
			return 1;
		}
		std::memset(readback.contents, 0, readback.length);
		std::vector<id<MTLBuffer>> held;
		unsigned made = 0, ok = 0, misread = 0, errors = 0, waiters = 0, hangs = 0, inARow = 0;
		std::map<long, unsigned> codes;
		const NSUInteger size = static_cast<NSUInteger>(o.sizeMib) << 20;
		for (unsigned n = 1; n <= o.count && inARow < o.stop; n++) {
			id<MTLBuffer> buffer = [device newBufferWithLength:size options:MTLResourceStorageModePrivate];
			if (buffer == nil) {
				std::printf("buffer %u: nil at the create\n", n);
				break;
			}
			held.push_back(buffer);
			made++;
			const uint8_t byte = static_cast<uint8_t>(0x40 + n % 0x40);
			dispatch_semaphore_t usedDone = dispatch_semaphore_create(0);
			dispatch_semaphore_t waiterDone = dispatch_semaphore_create(0);
			id<MTLCommandBuffer> use = [a commandBuffer];
			id<MTLBlitCommandEncoder> fill = [use blitCommandEncoder];
			[fill fillBuffer:buffer range:NSMakeRange(0, 4096) value:byte];
			[fill copyFromBuffer:buffer sourceOffset:0 toBuffer:readback destinationOffset:16 * n size:16];
			[fill endEncoding];
			[use encodeSignalEvent:event value:n];
			[use addCompletedHandler:^(id<MTLCommandBuffer>) {
				dispatch_semaphore_signal(usedDone);
			}];
			id<MTLCommandBuffer> waiter = [b commandBuffer];
			[waiter encodeWaitForEvent:event value:n];
			id<MTLBlitCommandEncoder> mark = [waiter blitCommandEncoder];
			[mark fillBuffer:marks range:NSMakeRange(16 * n, 16) value:byte];
			[mark endEncoding];
			[waiter addCompletedHandler:^(id<MTLCommandBuffer>) {
				dispatch_semaphore_signal(waiterDone);
			}];
			[use commit];
			[waiter commit];
			const bool usedIn = waited(usedDone);
			const bool waiterIn = waited(waiterDone);
			bool filled = usedIn;
			for (unsigned k = 0; filled && k < 16; k++)
				filled = static_cast<const uint8_t *>(readback.contents)[16 * n + k] == byte;
			NSError *error = use.error;
			const bool failed = !usedIn || use.status != MTLCommandBufferStatusCompleted;
			std::printf("buffer %u: %s error %s/%ld read %s; waiter %s\n", n,
			            usedIn ? statusName(use.status) : "HANG",
			            error != nil ? error.domain.UTF8String : "nil", error != nil ? (long)error.code : 0L,
			            filled ? "filled" : "unfilled", waiterIn ? statusName(waiter.status) : "HANG");
			std::fflush(stdout);
			if (!usedIn)
				hangs++;
			if (waiterIn)
				waiters++;
			else
				hangs++;
			if (error != nil)
				codes[(long)error.code]++;
			if (failed)
				errors++;
			if (!filled)
				misread++;
			if (!failed && filled)
				ok++;
			inARow = (failed || !filled) ? inARow + 1 : 0;
		}
		held.clear();
		std::printf("REFUSED_PROBE made %u ok %u misread %u error %u(", made, ok, misread, errors);
		bool first = true;
		for (const auto &c : codes) {
			std::printf("%s%ld:%u", first ? "" : ",", c.first, c.second);
			first = false;
		}
		std::printf(") waiters %u hang %u\n", waiters, hangs);
		return hangs == 0 ? 0 : 1;
	}
}
