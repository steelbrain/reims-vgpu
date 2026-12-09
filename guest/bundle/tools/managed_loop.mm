// managed_loop: Managed textures made, written and freed in a loop on a plain C++ thread, one with
// no autorelease pool of its own, as an app's engine thread runs: each texture's CPU copy must go
// back as the texture goes, so the device's memory stays flat however long the loop runs.
//
//   managed_loop [COUNT [WIDTH HEIGHT]] [--pool] [--hold N]
//
// COUNT textures (default 600) of WIDTH x HEIGHT (default 1920 x 1080) RGBA16Float, Managed, are
// made on a std::thread one after another; each takes a replaceRegion: of all of its level 0 from
// the CPU and a getBytes: of one texel back, which must read what was written, and is freed before
// the next is made. --pool runs each pass inside an @autoreleasepool instead (the control); --hold N
// keeps the last N textures alive (default 0). Every 50 passes a line gives the pass, the seconds
// so far and the textures the device made none of (nil). Prints "MANAGED_LOOP OK" when every
// texture was made and read back, else "MANAGED_LOOP FAIL: why" and exits 1.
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
};

struct Result {
	unsigned made = 0;
	unsigned nils = 0;
	unsigned misreads = 0;
};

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
	held.clear();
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
		std::printf("MANAGED_LOOP FAIL: usage: managed_loop [COUNT [WIDTH HEIGHT]] [--pool] [--hold N]\n");
		return 1;
	}
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	if (device == nil) {
		std::printf("MANAGED_LOOP FAIL: no Metal device\n");
		return 1;
	}
	std::printf("managed_loop: %s, %u textures of %u x %u RGBA16Float, Managed, %s, holding %u\n",
	            device.name.UTF8String, o.count, o.width, o.height,
	            o.pool ? "each pass in an autorelease pool" : "on a thread with no autorelease pool",
	            o.hold);
	std::fflush(stdout);
	Result r;
	std::thread worker([&] { loop(device, o, r); });
	worker.join();
	if (r.nils != 0 || r.misreads != 0) {
		std::printf("MANAGED_LOOP FAIL: %u of %u textures made none (nil), %u read back wrong\n",
		            r.nils, o.count, r.misreads);
		return 1;
	}
	std::printf("MANAGED_LOOP OK: %u textures made, written, read back and freed\n", r.made);
	return 0;
}
