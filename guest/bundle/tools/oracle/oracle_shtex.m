// oracle_shtex: what this Mac's Metal answers for textures shared across processes
// (newSharedTextureWithDescriptor:, newSharedTextureHandle, newSharedTextureWithHandle:), on the
// device named by the first argument (a substring of its name; the default device without one).
//
//   refuse   which descriptors give no shared texture (storage, format, type, samples, levels)
//   one      a BGRA8Unorm 256 x 128 Private render target cleared to 11 22 33 ff: the texture's
//            iosurface, its handle's class, label and device, the surface the handle names (its
//            size, format, values and whether it holds the cleared texels), the texture opened
//            from the handle in this process and from the handle sent through an in-process
//            NSXPC connection (an anonymous listener): their descriptors, iosurface, label,
//            shareable, gpuResourceID, and the texels a blit reads from them
//   life     the opened texture's texels once the creator's texture is released, and a texture
//            opened from a handle that outlived the texture
//   views    handles of a plain texture and of a view of a shared one
//   made     a handle made over an IOSurface (initWithIOSurface:label:, where the class answers
//            it): over the handle's own surface, a plain one, one of Metal's handle surfaces'
//            shape, and each with the handle surface's values set on it: whether a handle is
//            made, the device and label it answers, and what NSXPC hands back of it; and the
//            values of a handle's surface
//   formats  each public MTLPixelFormat (and the raw values SHTEX_EXTRA lists, comma separated)
//            at 1, 4 and 8 samples, Private: a plain texture's create against a shared one's,
//            each format in a child process of its own
//
// Build on a Mac (never on the oracle): xcrun clang -arch ARCH -fobjc-arc -framework Metal
// -framework IOSurface -framework Foundation oracle_shtex.m -o oracle_shtex
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <spawn.h>
#include <sys/wait.h>

extern char **environ;

// The public pixel formats (MTLPixelFormat.h).
static const struct {
	const char *name;
	unsigned long value;
} kFormats[] = {
	{"A8Unorm", 1},
	{"R8Unorm", 10},
	{"R8Unorm_sRGB", 11},
	{"R8Snorm", 12},
	{"R8Uint", 13},
	{"R8Sint", 14},
	{"R16Unorm", 20},
	{"R16Snorm", 22},
	{"R16Uint", 23},
	{"R16Sint", 24},
	{"R16Float", 25},
	{"RG8Unorm", 30},
	{"RG8Unorm_sRGB", 31},
	{"RG8Snorm", 32},
	{"RG8Uint", 33},
	{"RG8Sint", 34},
	{"B5G6R5Unorm", 40},
	{"A1BGR5Unorm", 41},
	{"ABGR4Unorm", 42},
	{"BGR5A1Unorm", 43},
	{"RGB8Unorm", 45},
	{"RGB8Snorm", 46},
	{"RGB8Uint", 47},
	{"RGB8Sint", 48},
	{"R32Uint", 53},
	{"R32Sint", 54},
	{"R32Float", 55},
	{"RG16Unorm", 60},
	{"RG16Snorm", 62},
	{"RG16Uint", 63},
	{"RG16Sint", 64},
	{"RG16Float", 65},
	{"RGBA8Unorm", 70},
	{"RGBA8Unorm_sRGB", 71},
	{"RGBA8Snorm", 72},
	{"RGBA8Uint", 73},
	{"RGBA8Sint", 74},
	{"BGRA8Unorm", 80},
	{"BGRA8Unorm_sRGB", 81},
	{"RGB10A2Unorm", 90},
	{"RGB10A2Uint", 91},
	{"RG11B10Float", 92},
	{"RGB9E5Float", 93},
	{"BGR10A2Unorm", 94},
	{"BGR10_XR", 554},
	{"BGR10_XR_sRGB", 555},
	{"RGB16Unorm", 95},
	{"RGB16Snorm", 96},
	{"RGB16Uint", 97},
	{"RGB16Sint", 98},
	{"RGB16Float", 99},
	{"RG32Uint", 103},
	{"RG32Sint", 104},
	{"RG32Float", 105},
	{"RGBA16Unorm", 110},
	{"RGBA16Snorm", 112},
	{"RGBA16Uint", 113},
	{"RGBA16Sint", 114},
	{"RGBA16Float", 115},
	{"BGRA10_XR", 552},
	{"BGRA10_XR_sRGB", 553},
	{"RGB32Uint", 120},
	{"RGB32Sint", 121},
	{"RGB32Float", 122},
	{"RGBA32Uint", 123},
	{"RGBA32Sint", 124},
	{"RGBA32Float", 125},
	{"BC1_RGBA", 130},
	{"BC1_RGBA_sRGB", 131},
	{"BC2_RGBA", 132},
	{"BC2_RGBA_sRGB", 133},
	{"BC3_RGBA", 134},
	{"BC3_RGBA_sRGB", 135},
	{"BC4_RUnorm", 140},
	{"BC4_RSnorm", 141},
	{"BC5_RGUnorm", 142},
	{"BC5_RGSnorm", 143},
	{"BC6H_RGBFloat", 150},
	{"BC6H_RGBUfloat", 151},
	{"BC7_RGBAUnorm", 152},
	{"BC7_RGBAUnorm_sRGB", 153},
	{"PVRTC_RGB_2BPP", 160},
	{"PVRTC_RGB_2BPP_sRGB", 161},
	{"PVRTC_RGB_4BPP", 162},
	{"PVRTC_RGB_4BPP_sRGB", 163},
	{"PVRTC_RGBA_2BPP", 164},
	{"PVRTC_RGBA_2BPP_sRGB", 165},
	{"PVRTC_RGBA_4BPP", 166},
	{"PVRTC_RGBA_4BPP_sRGB", 167},
	{"EAC_R11Unorm", 170},
	{"EAC_R11Snorm", 172},
	{"EAC_RG11Unorm", 174},
	{"EAC_RG11Snorm", 176},
	{"EAC_RGBA8", 178},
	{"EAC_RGBA8_sRGB", 179},
	{"ETC2_RGB8", 180},
	{"ETC2_RGB8_sRGB", 181},
	{"ETC2_RGB8A1", 182},
	{"ETC2_RGB8A1_sRGB", 183},
	{"ASTC_4x4_sRGB", 186},
	{"ASTC_5x4_sRGB", 187},
	{"ASTC_5x5_sRGB", 188},
	{"ASTC_6x5_sRGB", 189},
	{"ASTC_6x6_sRGB", 190},
	{"ASTC_8x5_sRGB", 192},
	{"ASTC_8x6_sRGB", 193},
	{"ASTC_8x8_sRGB", 194},
	{"ASTC_10x5_sRGB", 195},
	{"ASTC_10x6_sRGB", 196},
	{"ASTC_10x8_sRGB", 197},
	{"ASTC_10x10_sRGB", 198},
	{"ASTC_12x10_sRGB", 199},
	{"ASTC_12x12_sRGB", 200},
	{"ASTC_4x4_LDR", 204},
	{"ASTC_5x4_LDR", 205},
	{"ASTC_5x5_LDR", 206},
	{"ASTC_6x5_LDR", 207},
	{"ASTC_6x6_LDR", 208},
	{"ASTC_8x5_LDR", 210},
	{"ASTC_8x6_LDR", 211},
	{"ASTC_8x8_LDR", 212},
	{"ASTC_10x5_LDR", 213},
	{"ASTC_10x6_LDR", 214},
	{"ASTC_10x8_LDR", 215},
	{"ASTC_10x10_LDR", 216},
	{"ASTC_12x10_LDR", 217},
	{"ASTC_12x12_LDR", 218},
	{"ASTC_4x4_HDR", 222},
	{"ASTC_5x4_HDR", 223},
	{"ASTC_5x5_HDR", 224},
	{"ASTC_6x5_HDR", 225},
	{"ASTC_6x6_HDR", 226},
	{"ASTC_8x5_HDR", 228},
	{"ASTC_8x6_HDR", 229},
	{"ASTC_8x8_HDR", 230},
	{"ASTC_10x5_HDR", 231},
	{"ASTC_10x6_HDR", 232},
	{"ASTC_10x8_HDR", 233},
	{"ASTC_10x10_HDR", 234},
	{"ASTC_12x10_HDR", 235},
	{"ASTC_12x12_HDR", 236},
	{"GBGR422", 240},
	{"BGRG422", 241},
	{"Depth16Unorm", 250},
	{"Depth32Float", 252},
	{"Stencil8", 253},
	{"Depth24Unorm_Stencil8", 255},
	{"Depth32Float_Stencil8", 260},
	{"X32_Stencil8", 261},
	{"X24_Stencil8", 262},
	{"Unspecialized", 263},};

static const char *cls(id o) { return o ? class_getName(object_getClass(o)) : "nil"; }

static NSString *fourcc(OSType t)
{
	char s[5] = {(char)(t >> 24), (char)(t >> 16), (char)(t >> 8), (char)t, 0};
	return [NSString stringWithUTF8String:s];
}

// The surface a handle names, where the handle answers -ioSurface; NULL else.
static IOSurfaceRef handle_surface(MTLSharedTextureHandle *h)
{
	SEL sel = sel_registerName("ioSurface");
	if (!h || ![h respondsToSelector:sel])
		return NULL;
	return ((IOSurfaceRef(*)(id, SEL))objc_msgSend)(h, sel);
}

static void describe_surface(const char *what, IOSurfaceRef s, const uint8_t want[4], size_t w,
                             size_t hgt)
{
	if (!s) {
		printf("%s: surface NULL\n", what);
		return;
	}
	printf("%s: surface id %u %zux%zu fmt '%s' bpr %zu bpe %zu alloc %zu planes %zu\n", what,
	       IOSurfaceGetID(s), IOSurfaceGetWidth(s), IOSurfaceGetHeight(s),
	       fourcc(IOSurfaceGetPixelFormat(s)).UTF8String, IOSurfaceGetBytesPerRow(s),
	       IOSurfaceGetBytesPerElement(s), IOSurfaceGetAllocSize(s), IOSurfaceGetPlaneCount(s));
	NSDictionary *values = CFBridgingRelease(IOSurfaceCopyAllValues(s));
	NSArray *keys = [values.allKeys sortedArrayUsingSelector:@selector(compare:)];
	printf("%s: values %s\n", what, [keys componentsJoinedByString:@","].UTF8String);
	uint32_t seed = 0;
	if (IOSurfaceLock(s, kIOSurfaceLockReadOnly, &seed) != kIOReturnSuccess) {
		printf("%s: lock refused\n", what);
		return;
	}
	const uint8_t *p = (const uint8_t *)IOSurfaceGetBaseAddress(s);
	size_t alloc = IOSurfaceGetAllocSize(s), bpr = IOSurfaceGetBytesPerRow(s);
	size_t match = 0, words = alloc / 4;
	for (size_t i = 0; i < words; i++)
		match += memcmp(p + 4 * i, want, 4) == 0;
	size_t rowmatch = 0;
	if (bpr >= w * 4 && bpr * hgt <= alloc)
		for (size_t y = 0; y < hgt; y++)
			for (size_t x = 0; x < w; x++)
				rowmatch += memcmp(p + y * bpr + 4 * x, want, 4) == 0;
	printf("%s: locked seed %u; words equal to the clear %zu of %zu; at its rows %zu of %zu; "
	       "first 16:",
	       what, seed, match, words, rowmatch, w * hgt);
	for (int i = 0; i < 16 && (size_t)i < alloc; i++)
		printf(" %02x", p[i]);
	printf("\n");
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, &seed);
}

static void describe_texture(const char *what, id<MTLTexture> t)
{
	if (!t) {
		printf("%s: nil\n", what);
		return;
	}
	printf("%s: %s %lux%lux%lu fmt %lu type %lu levels %lu array %lu samples %lu usage 0x%lx "
	       "storage %lu cpuCache %lu hazard %lu shareable %d label %s iosurface %s plane %lu "
	       "parent %s resourceID 0x%llx\n",
	       what, cls(t), (unsigned long)t.width, (unsigned long)t.height,
	       (unsigned long)t.depth, (unsigned long)t.pixelFormat, (unsigned long)t.textureType,
	       (unsigned long)t.mipmapLevelCount, (unsigned long)t.arrayLength,
	       (unsigned long)t.sampleCount, (unsigned long)t.usage, (unsigned long)t.storageMode,
	       (unsigned long)t.cpuCacheMode, (unsigned long)t.hazardTrackingMode, (int)t.shareable,
	       t.label ? t.label.UTF8String : "nil",
	       t.iosurface ? [NSString stringWithFormat:@"%u", IOSurfaceGetID(t.iosurface)].UTF8String
	                   : "NULL",
	       (unsigned long)t.iosurfacePlane, cls(t.parentTexture), t.gpuResourceID._impl);
}

// The cleared texels a blit reads back from `t` (BGRA8Unorm, w x h): how many equal `want`.
static size_t read_back(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLTexture> t, size_t w,
                        size_t h, const uint8_t want[4])
{
	if (!t)
		return 0;
	id<MTLBuffer> out = [d newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
	memset(out.contents, 0, w * h * 4);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
	[b copyFromTexture:t
	             sourceSlice:0
	             sourceLevel:0
	            sourceOrigin:MTLOriginMake(0, 0, 0)
	              sourceSize:MTLSizeMake(w, h, 1)
	                toBuffer:out
	       destinationOffset:0
	  destinationBytesPerRow:w * 4
	destinationBytesPerImage:w * h * 4];
	[b endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	const uint8_t *p = (const uint8_t *)out.contents;
	size_t n = 0;
	for (size_t i = 0; i < w * h; i++)
		n += memcmp(p + 4 * i, want, 4) == 0;
	return n;
}

static void clear(id<MTLCommandQueue> q, id<MTLTexture> t)
{
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0x33 / 255.0, 0x22 / 255.0,
	                                                      0x11 / 255.0, 1.0);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	printf("clear: status %ld error %s\n", (long)cb.status,
	       cb.error ? cb.error.description.UTF8String : "none");
}

@protocol SHPeer
- (void)take:(MTLSharedTextureHandle *)handle reply:(void (^)(int))reply;
@end

@interface SHPeerImpl : NSObject <SHPeer, NSXPCListenerDelegate>
@property(nonatomic, strong) MTLSharedTextureHandle *got;
@property(nonatomic, strong) dispatch_semaphore_t arrived;
@end

@implementation SHPeerImpl
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)c
{
	c.exportedInterface = [NSXPCInterface interfaceWithProtocol:@protocol(SHPeer)];
	c.exportedObject = self;
	[c resume];
	return YES;
}
- (void)take:(MTLSharedTextureHandle *)handle reply:(void (^)(int))reply
{
	self.got = handle;
	dispatch_semaphore_signal(self.arrived);
	reply(1);
}
@end

// A handle sent through an in-process NSXPC connection: the one the far side decoded, or nil.
static MTLSharedTextureHandle *through_xpc(MTLSharedTextureHandle *h)
{
	static SHPeerImpl *peer;
	static NSXPCListener *listener;
	static NSXPCConnection *c;
	if (!peer) {
		peer = [SHPeerImpl new];
		peer.arrived = dispatch_semaphore_create(0);
		listener = [NSXPCListener anonymousListener];
		listener.delegate = peer;
		[listener resume];
		c = [[NSXPCConnection alloc] initWithListenerEndpoint:listener.endpoint];
		c.remoteObjectInterface = [NSXPCInterface interfaceWithProtocol:@protocol(SHPeer)];
		[c resume];
	}
	peer.got = nil;
	id<SHPeer> proxy = [c remoteObjectProxyWithErrorHandler:^(NSError *e) {
	  printf("xpc: error %s\n", e.description.UTF8String);
	  dispatch_semaphore_signal(peer.arrived);
	}];
	[proxy take:h
	      reply:^(int ok) {
		(void)ok;
	      }];
	if (dispatch_semaphore_wait(peer.arrived, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)))
		printf("xpc: nothing arrived in 5 s\n");
	return peer.got;
}

static MTLTextureDescriptor *desc(MTLPixelFormat f, MTLTextureType type, NSUInteger samples,
                                  NSUInteger levels, MTLStorageMode storage)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor new];
	d.pixelFormat = f;
	d.textureType = type;
	d.width = 64;
	d.height = type == MTLTextureType1D ? 1 : 64;
	d.depth = type == MTLTextureType3D ? 4 : 1;
	d.arrayLength = type == MTLTextureType2DArray ? 3 : 1;
	d.sampleCount = samples;
	d.mipmapLevelCount = levels;
	d.storageMode = storage;
	d.usage = MTLTextureUsageShaderRead |
	          (samples > 1 || f >= MTLPixelFormatDepth16Unorm ? MTLTextureUsageRenderTarget : 0);
	return d;
}

static void case_refuse(id<MTLDevice> d)
{
	struct {
		const char *name;
		MTLStorageMode s;
	} storages[] = {{"Private", MTLStorageModePrivate},
	                {"Shared", MTLStorageModeShared},
	                {"Managed", MTLStorageModeManaged},
	                {"Memoryless", MTLStorageModeMemoryless}};
	for (size_t i = 0; i < sizeof storages / sizeof *storages; i++) {
		MTLTextureDescriptor *td =
		    desc(MTLPixelFormatBGRA8Unorm, MTLTextureType2D, 1, 1, storages[i].s);
		id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
		printf("refuse storage %s: %s storage %lu iosurface %d\n", storages[i].name, cls(t),
		       t ? (unsigned long)t.storageMode : 0ul, t ? t.iosurface != NULL : 0);
	}
	struct {
		const char *name;
		MTLTextureType type;
		NSUInteger samples, levels;
	} shapes[] = {{"1D", MTLTextureType1D, 1, 1},
	              {"2D levels 7", MTLTextureType2D, 1, 7},
	              {"2DArray", MTLTextureType2DArray, 1, 1},
	              {"Cube", MTLTextureTypeCube, 1, 1},
	              {"3D", MTLTextureType3D, 1, 1},
	              {"2DMultisample 4", MTLTextureType2DMultisample, 4, 1}};
	for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
		MTLTextureDescriptor *td = desc(MTLPixelFormatBGRA8Unorm, shapes[i].type,
		                                shapes[i].samples, shapes[i].levels, MTLStorageModePrivate);
		id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
		printf("refuse shape %s: %s", shapes[i].name, cls(t));
		if (t) {
			MTLSharedTextureHandle *h = [t newSharedTextureHandle];
			id<MTLTexture> o = [d newSharedTextureWithHandle:h];
			printf(" handle %s opened %s type %lu levels %lu array %lu samples %lu", cls(h),
			       cls(o), o ? (unsigned long)o.textureType : 0ul,
			       o ? (unsigned long)o.mipmapLevelCount : 0ul,
			       o ? (unsigned long)o.arrayLength : 0ul, o ? (unsigned long)o.sampleCount : 0ul);
		}
		printf("\n");
	}
	MTLTextureDescriptor *usage = desc(MTLPixelFormatBGRA8Unorm, MTLTextureType2D, 1, 1,
	                                   MTLStorageModePrivate);
	usage.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
	              MTLTextureUsagePixelFormatView;
	id<MTLTexture> u = [d newSharedTextureWithDescriptor:usage];
	id<MTLTexture> uo = u ? [d newSharedTextureWithHandle:[u newSharedTextureHandle]] : nil;
	printf("refuse usage 0x%lx: %s opened usage 0x%lx\n", (unsigned long)usage.usage, cls(u),
	       uo ? (unsigned long)uo.usage : 0ul);
	// The Intel 630 ends the process here (abort); SHTEX_NIL asks for it.
	if (getenv("SHTEX_NIL")) {
		MTLSharedTextureHandle *none = nil;
		printf("refuse nil handle: %s\n", cls([d newSharedTextureWithHandle:none]));
	}
}

static void case_one(id<MTLDevice> d)
{
	const size_t W = 256, H = 128;
	const uint8_t want[4] = {0x11, 0x22, 0x33, 0xff};
	id<MTLCommandQueue> q = [d newCommandQueue];
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:W
	                                                      height:H
	                                                   mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
	t.label = @"shtex-label";
	describe_texture("one shared", t);
	if (!t)
		return;
	clear(q, t);
	MTLSharedTextureHandle *h = [t newSharedTextureHandle];
	printf("one handle: %s label %s device %s same device %d secure %d\n", cls(h),
	       h.label ? h.label.UTF8String : "nil", h.device.name.UTF8String, h.device == d,
	       (int)[[h class] supportsSecureCoding]);
	MTLSharedTextureHandle *h2 = [t newSharedTextureHandle];
	IOSurfaceRef s = handle_surface(h);
	printf("one: second handle same object %d same surface %d; texture iosurface is the "
	       "handle's %d\n",
	       h2 == h, handle_surface(h2) == s, t.iosurface == s);
	describe_surface("one handle surface", s, want, W, H);
	id<MTLTexture> o = [d newSharedTextureWithHandle:h];
	describe_texture("one opened", o);
	printf("one opened: iosurface is the handle's %d; resourceID same %d; texels %zu of %zu\n",
	       o && o.iosurface == s, o && o.gpuResourceID._impl == t.gpuResourceID._impl,
	       read_back(d, q, o, W, H, want), W * H);
	MTLSharedTextureHandle *x = through_xpc(h);
	IOSurfaceRef xs = handle_surface(x);
	printf("one xpc handle: %s label %s same device %d surface id %u (sent %u) same object %d\n",
	       cls(x), x.label ? x.label.UTF8String : "nil", x.device == d,
	       xs ? IOSurfaceGetID(xs) : 0, s ? IOSurfaceGetID(s) : 0, x == h);
	id<MTLTexture> xo = x ? [d newSharedTextureWithHandle:x] : nil;
	describe_texture("one xpc opened", xo);
	printf("one xpc opened: texels %zu of %zu\n", read_back(d, q, xo, W, H, want), W * H);
	MTLSharedTextureHandle *oh = o ? [o newSharedTextureHandle] : nil;
	printf("one opened's handle: %s surface same %d\n", cls(oh), handle_surface(oh) == s);
	NSError *err = nil;
	NSData *archived = [NSKeyedArchiver archivedDataWithRootObject:h
	                                         requiringSecureCoding:YES
	                                                         error:&err];
	printf("one keyed archive: %s %s\n", archived ? "data" : "nil",
	       err ? err.localizedDescription.UTF8String : "");
}

// A handle made over `s`, where MTLSharedTextureHandle answers initWithIOSurface:label:.
static MTLSharedTextureHandle *made_handle(IOSurfaceRef s, NSString *label)
{
	SEL sel = sel_registerName("initWithIOSurface:label:");
	if (![MTLSharedTextureHandle instancesRespondToSelector:sel])
		return nil;
	return ((id(*)(id, SEL, IOSurfaceRef, NSString *))objc_msgSend)(
	    [MTLSharedTextureHandle alloc], sel, s, label);
}

static NSString *one_line(id o)
{
	NSString *t = [o description] ?: @"(nil)";
	t = [t stringByReplacingOccurrencesOfString:@"\n" withString:@" "];
	while ([t containsString:@"  "])
		t = [t stringByReplacingOccurrencesOfString:@"  " withString:@" "];
	return t;
}

// The surfaces case_made makes handles over, by number; the handle's own surface is 0.
static const char *const kMadeOver[] = {
    "its own",
    "plain with its values",
    "raw with its values",
    "raw, the device's registry ID at creation",
    "raw, the device's registry ID and the texture's shape at creation",
    "raw, another registry ID and the texture's shape at creation",
    "plain 1x1",
    "raw 4096",
};
static const int kMadeCases = sizeof(kMadeOver) / sizeof(kMadeOver[0]);

// One case of case_made, in a process of its own: a handle made over surface `which`.
static int run_made(id<MTLDevice> d, int which)
{
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
	MTLSharedTextureHandle *h = [t newSharedTextureHandle];
	IOSurfaceRef hs = handle_surface(h);
	if (!hs) {
		printf("made: no handle surface\n");
		return 1;
	}
	NSDictionary *values = CFBridgingRelease(IOSurfaceCopyAllValues(hs));
	if (which == 0)
		for (NSString *k in [values.allKeys sortedArrayUsingSelector:@selector(compare:)])
			printf("made: handle surface value %s = %s\n", k.UTF8String,
			       one_line(values[k]).UTF8String);
	NSMutableDictionary *props = [NSMutableDictionary dictionary];
	if (which == 1 || which == 6) {
		props[(id)kIOSurfaceWidth] = @1;
		props[(id)kIOSurfaceHeight] = @1;
		props[(id)kIOSurfaceBytesPerElement] = @4;
		props[(id)kIOSurfaceAllocSize] = @4096;
	} else {
		props[(id)kIOSurfaceBytesPerElement] = @1;
		props[(id)kIOSurfaceAllocSize] = @4096;
	}
	if (which >= 3 && which <= 5)
		props[@"kMetalRegistryID"] = which == 5 ? @(d.registryID + 1) : @(d.registryID);
	if (which == 4 || which == 5) {
		props[@"kMetalTextureWidth"] = @64;
		props[@"kMetalTextureHeight"] = @64;
		props[@"kMetalTextureDepth"] = @1;
		props[@"kMetalTexturePixelFormat"] = @80;
		props[@"kMetalTextureType"] = @2;
		props[@"kMetalTextureMipmapLevelCount"] = @1;
		props[@"kMetalTextureArrayLength"] = @1;
		props[@"kMetalTextureSampleCount"] = @1;
		props[@"kMetalTextureUsage"] = @5;
		props[@"kMetalTextureResourceOptions"] = @32;
	}
	IOSurfaceRef s = which == 0 ? (IOSurfaceRef)CFRetain(hs)
	                            : IOSurfaceCreate((__bridge CFDictionaryRef)props);
	if (s && (which == 1 || which == 2))
		IOSurfaceSetValues(s, (__bridge CFDictionaryRef)values);
	if (!s) {
		printf("made: over %s: no surface\n", kMadeOver[which]);
		return 1;
	}
	printf("made: over %s: making\n", kMadeOver[which]);
	MTLSharedTextureHandle *m = made_handle(s, @"made-label");
	MTLSharedTextureHandle *x = m ? through_xpc(m) : nil;
	printf("made: over %s (%zux%zu bpe %zu alloc %zu): %s device %s label %s surface same %d; "
	       "xpc %s device %s surface same %d\n",
	       kMadeOver[which], IOSurfaceGetWidth(s), IOSurfaceGetHeight(s),
	       IOSurfaceGetBytesPerElement(s), IOSurfaceGetAllocSize(s), cls(m),
	       m.device ? m.device.name.UTF8String : "nil", m.label ? m.label.UTF8String : "nil",
	       handle_surface(m) == s, cls(x), x.device ? x.device.name.UTF8String : "nil",
	       x && handle_surface(x) && IOSurfaceGetID(handle_surface(x)) == IOSurfaceGetID(s));
	CFRelease(s);
	return 0;
}

static void case_made(const char *argv0, const char *devname)
{
	printf("made: init answered %d\n",
	       [MTLSharedTextureHandle
	           instancesRespondToSelector:sel_registerName("initWithIOSurface:label:")]);
	for (int i = 0; i < kMadeCases; i++) {
		char num[8];
		snprintf(num, sizeof(num), "%d", i);
		char *args[] = {(char *)argv0, (char *)devname, (char *)"--made-case", num, NULL};
		pid_t pid = 0;
		if (posix_spawn(&pid, argv0, NULL, NULL, args, environ) != 0) {
			printf("made: over %s: no child\n", kMadeOver[i]);
			continue;
		}
		int st = 0;
		waitpid(pid, &st, 0);
		if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
			printf("made: over %s: child %s %d\n", kMadeOver[i],
			       WIFSIGNALED(st) ? "signal" : "exit",
			       WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st));
	}
}

static void case_life(id<MTLDevice> d)
{
	const size_t W = 64, H = 64;
	const uint8_t want[4] = {0x11, 0x22, 0x33, 0xff};
	id<MTLCommandQueue> q = [d newCommandQueue];
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:W
	                                                      height:H
	                                                   mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	MTLSharedTextureHandle *h = nil;
	id<MTLTexture> o = nil;
	@autoreleasepool {
		id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
		clear(q, t);
		h = [t newSharedTextureHandle];
		o = [d newSharedTextureWithHandle:h];
		t = nil;
	}
	printf("life: opened after the creator's release: texels %zu of %zu\n",
	       read_back(d, q, o, W, H, want), W * H);
	id<MTLTexture> late = [d newSharedTextureWithHandle:h];
	printf("life: opened from the handle after the creator's release: %s texels %zu\n",
	       cls(late), read_back(d, q, late, W, H, want));
	o = nil;
	late = nil;
	id<MTLTexture> last = [d newSharedTextureWithHandle:h];
	printf("life: opened from the handle alone: %s texels %zu\n", cls(last),
	       read_back(d, q, last, W, H, want));
}

static void case_views(id<MTLDevice> d)
{
	MTLTextureDescriptor *td =
	    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                       width:64
	                                                      height:64
	                                                   mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	id<MTLTexture> plain = [d newTextureWithDescriptor:td];
	printf("views: plain shareable %d handle %s\n", (int)plain.shareable,
	       cls([plain newSharedTextureHandle]));
	id<MTLTexture> t = [d newSharedTextureWithDescriptor:td];
	id<MTLTexture> v = [t newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
	printf("views: view of shared shareable %d handle %s iosurface %d (the shared one's %d) "
	       "plane %lu parent is the shared %d\n",
	       (int)v.shareable, cls([v newSharedTextureHandle]), v.iosurface != NULL,
	       v.iosurface != NULL && v.iosurface == t.iosurface, (unsigned long)v.iosurfacePlane,
	       v.parentTexture == t);
	id<MTLTexture> o = [d newSharedTextureWithHandle:[t newSharedTextureHandle]];
	id<MTLTexture> ov = [o newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
	printf("views: view of an opened one shareable %d handle %s iosurface %d\n",
	       (int)ov.shareable, cls([ov newSharedTextureHandle]), ov.iosurface != NULL);
	if (v.iosurface)
		describe_surface("views: view's surface", v.iosurface, (const uint8_t[]){0, 0, 0, 0},
		                 64, 64);
}

// One format at 1, 4 and 8 samples, in this (child) process.
static int run_format(id<MTLDevice> d, unsigned long f, NSUInteger samples)
{
	{
		MTLTextureDescriptor *td = [MTLTextureDescriptor new];
		td.pixelFormat = (MTLPixelFormat)f;
		td.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
		td.width = 64;
		td.height = 64;
		td.sampleCount = samples;
		td.storageMode = MTLStorageModePrivate;
		td.usage = MTLTextureUsageShaderRead | (samples > 1 ? MTLTextureUsageRenderTarget : 0);
		id<MTLTexture> plain = [d newTextureWithDescriptor:td];
		id<MTLTexture> shared = [d newSharedTextureWithDescriptor:td];
		printf("format %lu samples %lu: plain %s shared %s%s\n", f, (unsigned long)samples,
		       plain ? "yes" : "nil", shared ? "yes" : "nil",
		       plain && !shared ? " SHARED-ONLY-REFUSAL" : (!plain && shared ? " SHARED-ONLY" : ""));
		fflush(stdout);
	}
	return 0;
}

static void case_formats(const char *argv0, const char *devname)
{
	NSMutableArray<NSNumber *> *values = [NSMutableArray array];
	NSMutableArray<NSString *> *names = [NSMutableArray array];
	for (size_t i = 0; i < sizeof kFormats / sizeof *kFormats; i++) {
		[values addObject:@(kFormats[i].value)];
		[names addObject:@(kFormats[i].name)];
	}
	const char *extra = getenv("SHTEX_EXTRA");
	if (extra)
		for (NSString *v in [@(extra) componentsSeparatedByString:@","])
			if (v.length) {
				[values addObject:@(strtoul(v.UTF8String, NULL, 0))];
				[names addObject:[@"raw " stringByAppendingString:v]];
			}
	for (NSUInteger i = 0; i < values.count; i++) {
		char num[32];
		snprintf(num, sizeof num, "%lu", values[i].unsignedLongValue);
		printf("format %s = %s\n", names[i].UTF8String, num);
		fflush(stdout);
		for (int samples = 1; samples <= 8; samples *= 2) {
			if (samples == 2)
				continue;
			char sc[8];
			snprintf(sc, sizeof sc, "%d", samples);
			char *args[] = {(char *)argv0, (char *)devname, (char *)"--format", num, sc, NULL};
			pid_t pid = 0;
			if (posix_spawn(&pid, argv0, NULL, NULL, args, environ) != 0) {
				printf("format %s samples %s: spawn failed\n", num, sc);
				continue;
			}
			int st = 0;
			waitpid(pid, &st, 0);
			if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
				printf("format %s samples %s: child %s %d\n", num, sc,
				       WIFSIGNALED(st) ? "signal" : "exit",
				       WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st));
			fflush(stdout);
		}
	}
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		id<MTLDevice> d = nil;
		NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
		for (id<MTLDevice> x in all)
			if (argc < 2 || strstr(x.name.UTF8String, argv[1]))
				d = x;
		if (!d) {
			printf("no device\n");
			return 1;
		}
		setvbuf(stdout, NULL, _IOLBF, 0);
		if (argc >= 3 && !strcmp(argv[2], "--made")) {
			case_made(argv[0], argv[1]);
			return 0;
		}
		if (argc >= 4 && !strcmp(argv[2], "--made-case"))
			return run_made(d, atoi(argv[3]));
		if (argc >= 5 && !strcmp(argv[2], "--format")) {
			// Validation's assertion text goes to stderr; the parent's log keeps stdout alone.
			freopen("/dev/null", "w", stderr);
			return run_format(d, strtoul(argv[3], NULL, 0), strtoul(argv[4], NULL, 0));
		}
		printf("device %s supportsSharedTextureHandles %s\n", d.name.UTF8String,
		       [d respondsToSelector:sel_registerName("supportsSharedTextureHandles")]
		           ? (((BOOL(*)(id, SEL))objc_msgSend)(d, sel_registerName(
		                  "supportsSharedTextureHandles"))
		                  ? "YES"
		                  : "NO")
		           : "n/a");
		case_refuse(d);
		case_one(d);
		case_life(d);
		case_views(d);
		case_made(argv[0], argc >= 2 ? argv[1] : "");
		case_formats(argv[0], argc >= 2 ? argv[1] : "");
	}
	return 0;
}
