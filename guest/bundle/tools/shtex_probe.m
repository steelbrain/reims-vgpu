// shtex_probe: a texture shared across processes, handed over as a guest's frameworks hand one
// (docs/graphics-kext/design.md, "Shared textures across processes"), on the device a process
// gets (the guest's, or a Mac's own):
//   one     the first process clears a shared texture (newSharedTextureWithDescriptor:) and hands
//           its handle to a second, which opens it (newSharedTextureWithHandle:), checks its
//           shape, label, shareability and texels, and clears it again; the first reads the
//           second's texels back
//   guess   a third process, given only the IOSurfaceID the handle carries, opens nothing: it
//           cannot look the surface up, a handle over a surface of its own opens no texture, and
//           on the guest's device the kext refuses an open by the guessed ID outright
//   life    the first process lets its texture go once it has the handle; the second still opens
//           it and reads its texels
//
//   shtex_probe     runs every case, spawning itself for the other processes; prints a line a
//                   case and FAIL for each check that does not hold, and exits 0 where all hold
//
// The handle crosses as an NSXPC coder carries Metal's: its IOSurface, by a mach port the first
// process hands the second, and its label; the second makes Metal's own handle of them
// (initWithIOSurface:label:, which Metal's handles answer). The first process gives the second
// a send right of its own port as the child's RPC-alert exception port (posix_spawn), the second
// takes it back out and clears it.
//
// Build on a Mac, never on the guest or the oracle: make -C guest/bundle shtex-probe [ARCH=arm64]
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;

@interface MTLSharedTextureHandle (ShtexProbe)
- (instancetype)initWithIOSurface:(IOSurfaceRef)surface label:(NSString *)label;
- (IOSurfaceRef)ioSurface;
@end

// The guest bundle's calls to the kext for shared textures, as its device hands them out
// (RgfxTexture.h, RgfxTextureShareLink, and RgfxMetalDevice's rgfxTextureShare).
struct ShtexShareLink {
	uint32_t (*exportTexture)(void *context, uint64_t texture, uint32_t surfaceId);
	uint32_t (*importTexture)(void *context, uint64_t texture, uint64_t resourceId,
	                          uint32_t surfaceId, void *desc);
	void *context;
};
static const uint32_t kShtexNoStatus = ~0u; // RgfxTexture.h, kRgfxShareNoStatus

static const NSUInteger kWidth = 256, kHeight = 128;
static const exception_mask_t kHandoverMask = EXC_MASK_RPC_ALERT;
static int g_failures;

static void check(bool ok, const char *what)
{
	if (!ok) {
		printf("FAIL: %s\n", what);
		g_failures++;
	}
}

// A colour as its bytes lie in a BGRA8Unorm texel, blue first.
static MTLClearColor clearColorOf(uint32_t bgra)
{
	return MTLClearColorMake(((bgra >> 8) & 0xff) / 255.0, ((bgra >> 16) & 0xff) / 255.0,
	                         ((bgra >> 24) & 0xff) / 255.0, (bgra & 0xff) / 255.0);
}

// The word a BGRA8Unorm texel of `bgra` reads as, in memory order.
static uint32_t wordOf(uint32_t bgra)
{
	const uint8_t b[4] = {(uint8_t)(bgra >> 24), (uint8_t)(bgra >> 16), (uint8_t)(bgra >> 8),
	                      (uint8_t)bgra};
	uint32_t w;
	memcpy(&w, b, 4);
	return w;
}

static bool clearTo(id<MTLCommandQueue> q, id<MTLTexture> t, uint32_t bgra)
{
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor = clearColorOf(bgra);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb.status == MTLCommandBufferStatusCompleted;
}

// How many of the texture's texels read as `bgra`, through a blit into a Shared buffer.
static NSUInteger texelsOf(id<MTLCommandQueue> q, id<MTLTexture> t, uint32_t bgra)
{
	id<MTLBuffer> out = [q.device newBufferWithLength:kWidth * kHeight * 4
	                                          options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromTexture:t
	             sourceSlice:0
	             sourceLevel:0
	            sourceOrigin:MTLOriginMake(0, 0, 0)
	              sourceSize:MTLSizeMake(kWidth, kHeight, 1)
	                toBuffer:out
	       destinationOffset:0
	  destinationBytesPerRow:kWidth * 4
	destinationBytesPerImage:kWidth * kHeight * 4];
	[blit endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	const uint32_t *words = (const uint32_t *)out.contents;
	const uint32_t want = wordOf(bgra);
	NSUInteger n = 0;
	for (NSUInteger i = 0; i < kWidth * kHeight; i++)
		n += words[i] == want;
	return n;
}

static id<MTLTexture> newShared(id<MTLDevice> d, NSString *label)
{
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:kWidth
	                                                      height:kHeight
	                                                   mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
	t.label = label;
	return t;
}

static IOSurfaceRef surfaceOf(MTLSharedTextureHandle *h)
{
	return [h respondsToSelector:@selector(ioSurface)] ? [h ioSurface] : NULL;
}

// --- the handover: the first process's port, the second's reply port, then the surface ---------

typedef struct {
	mach_msg_header_t header;
	mach_msg_body_t body;
	mach_msg_port_descriptor_t surface;
	char label[64];
} SurfaceMessage;

typedef struct {
	SurfaceMessage message;
	mach_msg_trailer_t trailer;
} SurfaceReceived;

// Spawns this program with `args`, its RPC-alert exception port a send right of `port` where
// that is not MACH_PORT_NULL.
static pid_t spawnSelf(mach_port_t port, NSArray<NSString *> *args)
{
	posix_spawnattr_t attr;
	posix_spawnattr_init(&attr);
	if (port != MACH_PORT_NULL)
		posix_spawnattr_setexceptionports_np(&attr, kHandoverMask, port, EXCEPTION_DEFAULT,
		                                     THREAD_STATE_NONE);
	const char *argv[8] = {NSProcessInfo.processInfo.arguments[0].fileSystemRepresentation};
	for (NSUInteger i = 0; i < args.count && i < 6; i++)
		argv[i + 1] = args[i].UTF8String;
	pid_t pid = 0;
	const int err = posix_spawn(&pid, argv[0], NULL, &attr, (char *const *)argv, environ);
	posix_spawnattr_destroy(&attr);
	return err == 0 ? pid : 0;
}

// The first process's side: waits for the second's reply port, then moves a send right of the
// surface's port and the label to it.
static bool handOver(mach_port_t port, IOSurfaceRef surface, NSString *label)
{
	struct {
		mach_msg_header_t header;
		mach_msg_trailer_t trailer;
	} hello = {};
	if (mach_msg(&hello.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof(hello), port, 30000,
	             MACH_PORT_NULL) != MACH_MSG_SUCCESS)
		return false;
	SurfaceMessage m = {};
	m.header.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_MOVE_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
	m.header.msgh_size = sizeof(m);
	m.header.msgh_remote_port = hello.header.msgh_remote_port;
	m.header.msgh_id = 2;
	m.body.msgh_descriptor_count = 1;
	m.surface.name = IOSurfaceCreateMachPort(surface);
	m.surface.disposition = MACH_MSG_TYPE_MOVE_SEND;
	m.surface.type = MACH_MSG_PORT_DESCRIPTOR;
	strlcpy(m.label, label.UTF8String, sizeof(m.label));
	return mach_msg(&m.header, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof(m), 0, MACH_PORT_NULL,
	                10000, MACH_PORT_NULL) == MACH_MSG_SUCCESS;
}

// The second process's side: the first's port from its exception port, cleared; then the
// surface and label the first moves to its own reply port. NULL where nothing came.
static IOSurfaceRef takeOver(NSString **label)
{
	exception_mask_t masks[1];
	mach_msg_type_number_t count = 1;
	mach_port_t ports[1] = {MACH_PORT_NULL};
	exception_behavior_t behaviors[1];
	thread_state_flavor_t flavors[1];
	if (task_get_exception_ports(mach_task_self(), kHandoverMask, masks, &count, ports, behaviors,
	                             flavors) != KERN_SUCCESS ||
	    count != 1 || ports[0] == MACH_PORT_NULL)
		return NULL;
	task_set_exception_ports(mach_task_self(), kHandoverMask, MACH_PORT_NULL, EXCEPTION_DEFAULT,
	                         THREAD_STATE_NONE);
	mach_port_t mine = MACH_PORT_NULL;
	mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &mine);
	mach_msg_header_t hello = {};
	hello.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_MOVE_SEND, MACH_MSG_TYPE_MAKE_SEND);
	hello.msgh_size = sizeof(hello);
	hello.msgh_remote_port = ports[0];
	hello.msgh_local_port = mine;
	hello.msgh_id = 1;
	if (mach_msg(&hello, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof(hello), 0, MACH_PORT_NULL,
	             10000, MACH_PORT_NULL) != MACH_MSG_SUCCESS)
		return NULL;
	SurfaceReceived r = {};
	if (mach_msg(&r.message.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof(r), mine, 30000,
	             MACH_PORT_NULL) != MACH_MSG_SUCCESS)
		return NULL;
	IOSurfaceRef surface = IOSurfaceLookupFromMachPort(r.message.surface.name);
	mach_port_deallocate(mach_task_self(), r.message.surface.name);
	r.message.label[sizeof(r.message.label) - 1] = 0;
	*label = @(r.message.label);
	return surface;
}

// --- the second process ------------------------------------------------------------------------

// Opens the handle the first process hands over, checks it, finds `expect` in every texel, and
// clears it to `write` where that is not 0. Its exit status is its failures.
static int runOpener(uint32_t expect, uint32_t write)
{
	id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> q = [d newCommandQueue];
	NSString *label = nil;
	IOSurfaceRef surface = takeOver(&label);
	check(surface != NULL, "opener: the surface came over");
	if (surface == NULL)
		return g_failures;
	MTLSharedTextureHandle *h = [[MTLSharedTextureHandle alloc] initWithIOSurface:surface
	                                                                         label:label];
	id<MTLTexture> t = [d newSharedTextureWithHandle:h];
	printf("opener: %s %lux%lu fmt %lu usage 0x%lx storage %lu shareable %d label %s\n",
	       t ? "opened" : "nil", (unsigned long)t.width, (unsigned long)t.height,
	       (unsigned long)t.pixelFormat, (unsigned long)t.usage, (unsigned long)t.storageMode,
	       t.isShareable, t.label.UTF8String ?: "(none)");
	check(t != nil, "opener: the handle opens");
	if (t != nil) {
		check(t.width == kWidth && t.height == kHeight &&
		          t.pixelFormat == MTLPixelFormatBGRA8Unorm &&
		          t.usage == (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget) &&
		          t.storageMode == MTLStorageModePrivate,
		      "opener: the texture's shape");
		check(t.isShareable && [t.label isEqualToString:label], "opener: shareable, labelled");
		MTLSharedTextureHandle *again = [t newSharedTextureHandle];
		check(again != nil && surfaceOf(again) != NULL &&
		          IOSurfaceGetID(surfaceOf(again)) == IOSurfaceGetID(surface),
		      "opener: its handle carries the same surface");
		const NSUInteger seen = texelsOf(q, t, expect);
		printf("opener: %lu of %lu texels are 0x%08x\n", (unsigned long)seen,
		       (unsigned long)(kWidth * kHeight), expect);
		check(seen == kWidth * kHeight, "opener: the first process's texels");
		if (write != 0)
			check(clearTo(q, t, write), "opener: its clear completes");
	}
	CFRelease(surface);
	return g_failures;
}

// --- the third process -------------------------------------------------------------------------

// Given only the surface's ID: no lookup, no texture from a handle of its own surface, and, on
// the guest's device, the kext's refusal of an open by the guessed ID.
static int runGuesser(uint32_t guessed)
{
	id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	IOSurfaceRef found = IOSurfaceLookup(guessed);
	printf("guesser: lookup of surface %u: %s\n", guessed, found ? "found" : "none");
	check(found == NULL, "guesser: the surface is not found by its ID");
	if (found != NULL)
		CFRelease(found);
	// Metal's handle asks its surface for the device's registry ID (kMetalRegistryID at its
	// creation), and ends the process without it.
	IOSurfaceRef own = IOSurfaceCreate((__bridge CFDictionaryRef) @{
		(id)kIOSurfaceBytesPerElement : @1,
		(id)kIOSurfaceAllocSize : @4096,
		@"kMetalRegistryID" : @(d.registryID),
	});
	MTLSharedTextureHandle *h = [[MTLSharedTextureHandle alloc] initWithIOSurface:own
	                                                                         label:@"guess"];
	id<MTLTexture> t = [d newSharedTextureWithHandle:h];
	printf("guesser: a handle over a surface of its own: %s\n", t ? "opened" : "nil");
	check(t == nil, "guesser: a surface named nowhere opens nothing");
	if (own != NULL)
		CFRelease(own);
	SEL shareSel = sel_registerName("rgfxTextureShare");
	if ([d respondsToSelector:shareSel]) {
		const struct ShtexShareLink *link =
		    ((const struct ShtexShareLink *(*)(id, SEL))objc_msgSend)(d, shareSel);
		MTLTextureDescriptor *td =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                                       width:1
		                                                      height:1
		                                                   mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		id<MTLTexture> mine = [d newTextureWithDescriptor:td];
		SEL objSel = sel_registerName("rgfxObjId");
		const uint64_t obj = [mine respondsToSelector:objSel]
		                         ? ((uint64_t(*)(id, SEL))objc_msgSend)(mine, objSel)
		                         : 0;
		uint8_t desc[48] = {};
		const uint32_t status =
		    link != NULL && obj != 0
		        // The host's index of the texture is the ID's low half.
		        ? link->importTexture(link->context, obj, (uint32_t)mine.gpuResourceID._impl, guessed,
		                              desc)
		        : 0;
		printf("guesser: the kext's open by the guessed ID: %s (%u)\n",
		       status == kShtexNoStatus ? "refused" : "answered", status);
		check(link != NULL && obj != 0 && status == kShtexNoStatus,
		      "guesser: the kext refuses an open by a surface the process does not hold");
	}
	return g_failures;
}

// --- the first process -------------------------------------------------------------------------

static int waitFor(pid_t pid)
{
	int st = 0;
	if (pid == 0 || waitpid(pid, &st, 0) != pid)
		return -1;
	return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

static void caseOne(id<MTLDevice> d, id<MTLCommandQueue> q, mach_port_t port)
{
	const uint32_t first = 0x112233ff, second = 0x445566ff;
	id<MTLTexture> t = newShared(d, @"shtex-one");
	check(t != nil && t.isShareable, "one: a shareable shared texture");
	if (t == nil)
		return;
	check(clearTo(q, t, first), "one: the clear completes");
	MTLSharedTextureHandle *h = [t newSharedTextureHandle];
	IOSurfaceRef surface = surfaceOf(h);
	printf("one: handle %s label %s surface %u\n", h ? "made" : "nil",
	       h.label.UTF8String ?: "(none)", surface ? IOSurfaceGetID(surface) : 0);
	check(h != nil && surface != NULL && [h.label isEqualToString:@"shtex-one"],
	      "one: a labelled handle over a surface");
	if (surface == NULL)
		return;
	char expect[16], write[16];
	snprintf(expect, sizeof(expect), "0x%08x", first);
	snprintf(write, sizeof(write), "0x%08x", second);
	const pid_t opener = spawnSelf(port, @[ @"--open", @((const char *)expect), @((const char *)write) ]);
	check(handOver(port, surface, h.label), "one: the handle went over");
	const int openerFailures = waitFor(opener);
	printf("one: the opener ended with %d\n", openerFailures);
	check(openerFailures == 0, "one: the opener's checks");
	const NSUInteger seen = texelsOf(q, t, second);
	printf("one: %lu of %lu texels are the opener's 0x%08x\n", (unsigned long)seen,
	       (unsigned long)(kWidth * kHeight), second);
	check(seen == kWidth * kHeight, "one: the opener's clear reads back here");

	char guessed[16];
	snprintf(guessed, sizeof(guessed), "%u", IOSurfaceGetID(surface));
	const int guesserFailures = waitFor(spawnSelf(MACH_PORT_NULL, @[ @"--guess", @((const char *)guessed) ]));
	printf("guess: the guesser ended with %d\n", guesserFailures);
	check(guesserFailures == 0, "guess: the guesser's checks");
}

static void caseLife(id<MTLDevice> d, id<MTLCommandQueue> q, mach_port_t port)
{
	const uint32_t colour = 0x778899ff;
	MTLSharedTextureHandle *h = nil;
	@autoreleasepool {
		id<MTLTexture> t = newShared(d, @"shtex-life");
		check(t != nil && clearTo(q, t, colour), "life: a cleared shared texture");
		h = [t newSharedTextureHandle];
	}
	// The texture is gone; the handle holds its surface.
	IOSurfaceRef surface = surfaceOf(h);
	check(h != nil && surface != NULL, "life: a handle that outlives its texture");
	if (surface == NULL)
		return;
	char expect[16];
	snprintf(expect, sizeof(expect), "0x%08x", colour);
	const pid_t opener = spawnSelf(port, @[ @"--open", @((const char *)expect), @"0" ]);
	check(handOver(port, surface, h.label), "life: the handle went over");
	const int openerFailures = waitFor(opener);
	printf("life: the opener ended with %d\n", openerFailures);
	check(openerFailures == 0, "life: the texture opens and holds its texels");
}

int main(int argc, char **argv)
{
	// A line at a time, so the processes' lines interleave as they ran where stdout is a pipe.
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		if (argc == 4 && !strcmp(argv[1], "--open"))
			return runOpener((uint32_t)strtoul(argv[2], NULL, 0),
			                 (uint32_t)strtoul(argv[3], NULL, 0));
		if (argc == 3 && !strcmp(argv[1], "--guess"))
			return runGuesser((uint32_t)strtoul(argv[2], NULL, 0));
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		if (d == nil) {
			printf("FAIL: no Metal device\n");
			return 1;
		}
		SEL supports = sel_registerName("supportsSharedTextureHandles");
		const BOOL handles = [d respondsToSelector:supports] &&
		                     ((BOOL(*)(id, SEL))objc_msgSend)(d, supports);
		printf("device %s supportsSharedTextureHandles %s\n", d.name.UTF8String,
		       handles ? "YES" : "NO");
		check(handles, "the device makes shared texture handles");
		id<MTLCommandQueue> q = [d newCommandQueue];
		mach_port_t port = MACH_PORT_NULL;
		mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port);
		mach_port_insert_right(mach_task_self(), port, port, MACH_MSG_TYPE_MAKE_SEND);
		caseOne(d, q, port);
		caseLife(d, q, port);
		printf("shtex_probe: %s (%d failures)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
	}
	return g_failures == 0 ? 0 : 1;
}
