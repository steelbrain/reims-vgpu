// managed_loop: Managed textures made, written and freed in a loop on a plain C++ thread, one with
// no autorelease pool of its own, as an app's engine thread runs: each texture's CPU copy must go
// back as the texture goes, so the device's memory stays flat however long the loop runs.
//
//   managed_loop [COUNT [WIDTH HEIGHT]] [--pool] [--hold N] [--full]
//
// COUNT textures (default 600) of WIDTH x HEIGHT (default 1920 x 1080) RGBA16Float, Managed, are
// made on a std::thread one after another; each takes a replaceRegion: of all of its level 0 from
// the CPU and a getBytes: of one texel back, which must read what was written, and is freed before
// the next is made. --pool runs each pass inside an @autoreleasepool instead (the control); --hold N
// keeps the last N textures alive (default 0). Every 50 passes a line gives the pass, the seconds
// so far and the textures the device made none of (nil). Prints "MANAGED_LOOP OK" when every
// texture was made and read back, else "MANAGED_LOOP FAIL: why" and exits 1.
//
// --full runs the loop at a full Shared pool: before it, Shared buffers of 4 MiB and then of 64 KiB
// are made and held until the device makes none, so each texture's CPU copy meets the full pool,
// and nil is then the device's answer, not a failure (a Managed texture is never made without its
// CPU copy). After the loop, a 1920 x 1080 BGRA8Unorm Shared texture, made before the pool was
// filled, takes a replaceRegion: of all of it and a getBytes: of all of it back, each timed: a line
// gives both times and the bytes read back wrong, which must be none. The buffers hold the pool's
// memory, guest memory the host already holds, where held textures would add the host's copies.
//
// The device's own counts (its Shared pool's bytes and refusals) are the host's to read beside the
// run; this program prints only what the guest's Metal answers.
//
// Build: make managed-loop (build/managed_loop-x86_64; ARCH=arm64 for an Apple-silicon Mac).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

// The macOS 27 SDK deprecates Managed storage, which the x86-64 guests this runs in still have.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace {

struct Options {
	unsigned count = 600;
	unsigned width = 1920;
	unsigned height = 1080;
	bool pool = false;
	unsigned hold = 0;
	bool full = false;
};

struct Result {
	unsigned made = 0;
	unsigned nils = 0;
	unsigned misreads = 0;
	uint64_t wrongBytes = 0; // --full: the full-size copy's bytes read back wrong
	bool copied = false;     // --full: the full-size copy ran
};

// --full's fill: Shared buffers of 4 MiB and then of 64 KiB, made and held in `fill` until the
// device makes none.
void fillPool(id<MTLDevice> device, std::vector<id<MTLBuffer>> &fill)
{
	unsigned counts[2] = {};
	const NSUInteger sizes[2] = {4u << 20, 64u << 10};
	for (int k = 0; k < 2; k++) {
		while (counts[k] < 100000) {
			id<MTLBuffer> b = [device newBufferWithLength:sizes[k] options:MTLResourceStorageModeShared];
			if (b == nil)
				break;
			fill.push_back(b);
			counts[k]++;
		}
	}
	std::printf("managed_loop: the pool filled: %u Shared buffers of 4 MiB and %u of 64 KiB held\n", counts[0],
	            counts[1]);
	std::fflush(stdout);
}

// --full's copy at the full pool: a replaceRegion: and a getBytes: of all of `target`, each timed.
void copyAtFullPool(id<MTLTexture> target, Result &r)
{
	const NSUInteger w = target.width, h = target.height, rowBytes = w * 4;
	std::vector<uint8_t> pixels(rowBytes * h), back(rowBytes * h, 0);
	for (size_t p = 0; p < pixels.size(); p++)
		pixels[p] = static_cast<uint8_t>((p * 2654435761u) >> 24);
	const auto t0 = std::chrono::steady_clock::now();
	[target replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:rowBytes];
	const auto t1 = std::chrono::steady_clock::now();
	[target getBytes:back.data() bytesPerRow:rowBytes fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
	const auto t2 = std::chrono::steady_clock::now();
	for (size_t p = 0; p < pixels.size(); p++)
		r.wrongBytes += pixels[p] != back[p];
	r.copied = true;
	std::printf("managed_loop: at the full pool, a %lu x %lu BGRA8Unorm Shared texture's replaceRegion: %.1f ms, "
	            "getBytes: %.1f ms, %llu of %zu bytes read back wrong\n",
	            static_cast<unsigned long>(w), static_cast<unsigned long>(h),
	            std::chrono::duration<double, std::milli>(t1 - t0).count(),
	            std::chrono::duration<double, std::milli>(t2 - t1).count(),
	            static_cast<unsigned long long>(r.wrongBytes), pixels.size());
	std::fflush(stdout);
}

// One pass: a texture made, written whole, one texel read back, and freed unless `held` keeps it.
void pass(id<MTLDevice> device, MTLTextureDescriptor *d, const std::vector<uint16_t> &pixels,
          unsigned i, std::deque<id<MTLTexture>> &held, const Options &o, Result &r)
{
	id<MTLTexture> t = [device newTextureWithDescriptor:d];
	if (t == nil) {
		r.nils++;
		return;
	}
	r.made++;
	const NSUInteger rowBytes = static_cast<NSUInteger>(o.width) * 8;
	[t replaceRegion:MTLRegionMake2D(0, 0, o.width, o.height)
	     mipmapLevel:0
	       withBytes:pixels.data()
	     bytesPerRow:rowBytes];
	uint16_t back[4] = {};
	const unsigned x = (i * 7) % o.width, y = (i * 13) % o.height;
	[t getBytes:back bytesPerRow:8 fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0];
	if (std::memcmp(back, &pixels[(static_cast<size_t>(y) * o.width + x) * 4], 8) != 0)
		r.misreads++;
	if (o.hold > 0) {
		held.push_back(t);
		if (held.size() > o.hold)
			held.pop_front();
	}
}

void loop(id<MTLDevice> device, const Options &o, Result &r)
{
	MTLTextureDescriptor *d =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
	                                                       width:o.width
	                                                      height:o.height
	                                                   mipmapped:NO];
	d.storageMode = MTLStorageModeManaged;
	d.usage = MTLTextureUsageShaderRead;
	// A pattern of half floats, each texel its own.
	std::vector<uint16_t> pixels(static_cast<size_t>(o.width) * o.height * 4);
	for (size_t p = 0; p < pixels.size(); p++)
		pixels[p] = static_cast<uint16_t>(0x3c00 + (p * 2654435761u >> 22) % 0x0400);
	std::deque<id<MTLTexture>> held;
	id<MTLTexture> target = nil;
	if (o.full) {
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:1920
		                                                      height:1080
		                                                   mipmapped:NO];
		td.storageMode = MTLStorageModeShared;
		td.usage = MTLTextureUsageShaderRead;
		target = [device newTextureWithDescriptor:td];
	}
	std::vector<id<MTLBuffer>> fill;
	if (o.full)
		fillPool(device, fill);
	const auto start = std::chrono::steady_clock::now();
	for (unsigned i = 0; i < o.count; i++) {
		if (o.pool) {
			@autoreleasepool {
				pass(device, d, pixels, i, held, o, r);
			}
		} else {
			pass(device, d, pixels, i, held, o, r);
		}
		if ((i + 1) % 50 == 0 || i + 1 == o.count) {
			const double s =
			    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			std::printf("managed_loop: pass %u at %.1f s, %u made, %u nil, %u misread\n", i + 1, s,
			            r.made, r.nils, r.misreads);
			std::fflush(stdout);
		}
	}
	if (target != nil)
		copyAtFullPool(target, r);
	held.clear();
	fill.clear();
}

} // namespace

int main(int argc, char **argv)
{
	Options o;
	std::vector<unsigned> numbers;
	for (int a = 1; a < argc; a++) {
		if (std::strcmp(argv[a], "--pool") == 0) {
			o.pool = true;
		} else if (std::strcmp(argv[a], "--hold") == 0 && a + 1 < argc) {
			o.hold = static_cast<unsigned>(std::strtoul(argv[++a], nullptr, 10));
		} else if (std::strcmp(argv[a], "--full") == 0) {
			o.full = true;
		} else {
			numbers.push_back(static_cast<unsigned>(std::strtoul(argv[a], nullptr, 10)));
		}
	}
	if (numbers.size() >= 1)
		o.count = numbers[0];
	if (numbers.size() >= 3) {
		o.width = numbers[1];
		o.height = numbers[2];
	}
	if (o.count == 0 || o.width == 0 || o.height == 0) {
		std::printf("MANAGED_LOOP FAIL: usage: managed_loop [COUNT [WIDTH HEIGHT]] [--pool] [--hold N] "
		            "[--full]\n");
		return 1;
	}

	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	if (device == nil) {
		std::printf("MANAGED_LOOP FAIL: no Metal device\n");
		return 1;
	}
	std::printf("managed_loop: %s, %u textures of %u x %u RGBA16Float, Managed, %s, holding %u%s\n",
	            device.name.UTF8String, o.count, o.width, o.height,
	            o.pool ? "each pass in an autorelease pool" : "on a thread with no autorelease pool",
	            o.hold, o.full ? ", at a full Shared pool, then a copy there" : "");
	std::fflush(stdout);
	Result r;
	std::thread worker([&] { loop(device, o, r); });
	worker.join();
	if (o.full) {
		if (!r.copied || r.misreads != 0 || r.wrongBytes != 0) {
			std::printf("MANAGED_LOOP FAIL: %u of %u textures made none (nil), %u read back wrong; the copy at the "
			            "full pool %s, %llu bytes read back wrong\n",
			            r.nils, o.count, r.misreads, r.copied ? "ran" : "had no texture",
			            static_cast<unsigned long long>(r.wrongBytes));
			return 1;
		}
		std::printf("MANAGED_LOOP OK: %u textures made, %u nil at the full pool, 0 read back wrong; the copy at "
		            "the full pool read back right\n",
		            r.made, r.nils);
		return 0;
	}
	if (r.nils != 0 || r.misreads != 0) {
		std::printf("MANAGED_LOOP FAIL: %u of %u textures made none (nil), %u read back wrong\n",
		            r.nils, o.count, r.misreads);
		return 1;
	}
	std::printf("MANAGED_LOOP OK: %u textures made, written, read back and freed\n", r.made);
	return 0;
}
