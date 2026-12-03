// oracle_aborts: what Metal answers at calls where the guest bundle answers nil or refuses, and
// Metal may end the process instead, each case in a child process of its own:
//   linear.levels.N         the buffer's linear SPI
//                           (newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:), a
//                           64 x 64 RGBA8Unorm 2D texture of N levels (1, the control; 2; 7), rows
//                           256 bytes apart, over a Shared buffer of 1 MiB
//   public.rows.R           the public newTextureWithDescriptor:offset:bytesPerRow: of a 256 x 4
//                           RGBA8Unorm 2D texture, rows R bytes apart (1024, its texels' bytes, the
//                           control; 512; 0)
//   linear.rows.R           the same by the linear SPI
//   array.rows.R            the linear SPI's 256 x 4 x 2 RGBA8Unorm linear 2D array, rows R bytes
//                           apart (1024, the control; 512), slices R x 4 apart
//   tbuf.rows.R             the public form's texture buffer of 256 RGBA8Unorm texels, rows R
//                           (1024, the control; 512; 0)
//   kernel.C                a compute pipeline of a kernel made by name (newFunctionWithName:) that
//                           declares a constant, required or optional (C), none set; .values, the
//                           control: made with constant values (the required one set to 3, the
//                           optional one none)
//   linked.C                a compute pipeline of a kernel that calls a visible function of
//                           oracle_aborts_callee, linked (MTLLinkedFunctions.functions) as made by
//                           name, the function declaring a constant, required or optional (C);
//                           .values, the control, as in kernel.C
//   render.S                a render pipeline whose S function (vertex or fragment) is made by
//                           name and declares the required constant, the other stage's of none;
//                           mesh.mesh, a mesh render pipeline whose mesh function is made so
//   archive.kernel          a binary archive's addComputePipelineFunctionsWithDescriptor: of
//                           kernel_required made by name: YES or NO with its error
//   view.minlod.F           newTextureViewWithDescriptor: of a 64 x 64 RGBA8Unorm 2D texture of 7
//                           levels, Private, every level and slice, minLOD F (0, the control; 1)
//   array.view.P            newTextureViewWithPixelFormat: P (70, its own format; 71, its sRGB
//                           twin; 53, R32Uint) of a 64 x 64 x 4 RGBA8Unorm linear 2D array made
//                           by the linear SPI, rows 256 bytes apart, slices 16384
//   array.view.slice1       the control: the view of slice 1 alone, as a 2D texture
//   oracle_aborts DEVICE [CASE]   every case (or the one named), each in a child
// Its libraries lie beside it: oracle_aborts.metallib and oracle_aborts_callee.metallib.
// Columns: the case, then its answer: `made` with the texture's type, levels, slices and format
// (a view's minLOD where it answers one), or with what one thread of the pipeline writes into a
// word of 0; `nil` with the error (domain, code, description) where the call gives one; `no such
// member` where the object does not answer the call; or `ends the process` with the signal and
// every line on stderr, the assertion's words among them.
// Build: see README.md.
#import "oracle_common.h"
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#import <objc/message.h>

extern char **environ;

@protocol OracleLinearTexture
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage;
@end

static id<MTLDevice> D;
static const char *Exe; // this program's path, which its libraries lie beside

static const char *const kCases[] = {
    "linear.levels.1",     "linear.levels.2",     "linear.levels.7",   "public.rows.1024",
    "public.rows.512",     "public.rows.0",       "linear.rows.1024",  "linear.rows.512",
    "linear.rows.0",       "array.rows.1024",     "array.rows.512",    "tbuf.rows.1024",
    "tbuf.rows.512",       "tbuf.rows.0",         "kernel.required",     "kernel.required.values",
    "kernel.optional",     "kernel.optional.values", "linked.required", "linked.required.values",
    "linked.optional",     "linked.optional.values", "render.vertex",  "render.fragment",
    "mesh.mesh",           "archive.kernel",      "view.minlod.0",     "view.minlod.1",
    "array.view.70",       "array.view.71",       "array.view.53",     "array.view.slice1",
};

static void printTexture(id<MTLTexture> t)
{
	if (t == nil) {
		printf("nil\n");
		return;
	}
	printf("made %s type %lu levels %lu slices %lu format %lu", NSStringFromClass([t class]).UTF8String,
	       (unsigned long)t.textureType, (unsigned long)t.mipmapLevelCount,
	       (unsigned long)t.arrayLength, (unsigned long)t.pixelFormat);
	if ([(id)t respondsToSelector:@selector(minLOD)])
		printf(" minLOD %g", (double)((float (*)(id, SEL))objc_msgSend)(t, @selector(minLOD)));
	printf("\n");
}

static void printError(NSError *e)
{
	if (e == nil) {
		printf("nil, error nil\n");
		return;
	}
	NSString *desc = [e.localizedDescription stringByReplacingOccurrencesOfString:@"\n" withString:@" | "];
	printf("nil, %s %ld \"%s\"\n", e.domain.UTF8String, (long)e.code, desc.UTF8String);
}

static id<MTLBuffer> sharedBuffer(void)
{
	return [D newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
}

static MTLTextureDescriptor *rgba8(NSUInteger width, NSUInteger height, NSUInteger levels)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                                             width:width
	                                                                            height:height
	                                                                         mipmapped:NO];
	d.mipmapLevelCount = levels;
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	return d;
}

// The buffer's linear SPI, or `no such member`: whether the buffer answers it.
static BOOL linearOf(id<MTLBuffer> buffer, MTLTextureDescriptor *d, NSUInteger rows, NSUInteger image,
                     id<MTLTexture> *made)
{
	if (![(id)buffer respondsToSelector:@selector(newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:)]) {
		printf("no such member\n");
		return NO;
	}
	*made = [(id<OracleLinearTexture>)buffer newLinearTextureWithDescriptor:d
	                                                                 offset:0
	                                                            bytesPerRow:rows
	                                                          bytesPerImage:image];
	return YES;
}

// What one thread of `pipeline` writes into a word of 0 at buffer 0.
static void runPipeline(id<MTLComputePipelineState> pipeline)
{
	id<MTLBuffer> out = [D newBufferWithLength:16 options:MTLResourceStorageModeShared];
	memset(out.contents, 0, 16);
	id<MTLCommandQueue> q = [D newCommandQueue];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setComputePipelineState:pipeline];
	[enc setBuffer:out offset:0 atIndex:0];
	[enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	printf("made, writes %u (command buffer status %ld)\n", *(const uint32_t *)out.contents, (long)cb.status);
}

static MTLFunctionConstantValues *valuesFor(BOOL required)
{
	MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
	if (required) {
		uint32_t three = 3;
		[v setConstantValue:&three type:MTLDataTypeUInt withName:@"required_value"];
	}
	return v;
}

static id<MTLFunction> functionOf(id<MTLLibrary> lib, NSString *name, BOOL values, BOOL required)
{
	NSError *e = nil;
	id<MTLFunction> f = values ? [lib newFunctionWithName:name constantValues:valuesFor(required) error:&e]
	                           : [lib newFunctionWithName:name];
	if (f == nil) {
		printf("the function: ");
		printError(e);
	}
	return f;
}

static int runCase(const char *name)
{
	NSString *c = @(name);
	if ([c hasPrefix:@"linear.levels."]) {
		id<MTLTexture> t = nil;
		if (linearOf(sharedBuffer(), rgba8(64, 64, (NSUInteger)atoi(name + 14)), 256, 256 * 64, &t))
			printTexture(t);
		return 0;
	}
	if ([c hasPrefix:@"public.rows."] || [c hasPrefix:@"linear.rows."]) {
		const NSUInteger rows = (NSUInteger)atoi(strrchr(name, '.') + 1);
		MTLTextureDescriptor *d = rgba8(256, 4, 1);
		if ([c hasPrefix:@"public."]) {
			printTexture([sharedBuffer() newTextureWithDescriptor:d offset:0 bytesPerRow:rows]);
		} else {
			id<MTLTexture> t = nil;
			if (linearOf(sharedBuffer(), d, rows, rows * 4, &t))
				printTexture(t);
		}
		return 0;
	}
	if ([c hasPrefix:@"array.rows."] || [c hasPrefix:@"tbuf.rows."]) {
		const NSUInteger rows = (NSUInteger)atoi(strrchr(name, '.') + 1);
		MTLTextureDescriptor *d = rgba8(256, 4, 1);
		if ([c hasPrefix:@"tbuf."]) {
			d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			                                                           width:256
			                                                 resourceOptions:MTLResourceStorageModeShared
			                                                           usage:MTLTextureUsageShaderRead];
			printTexture([sharedBuffer() newTextureWithDescriptor:d offset:0 bytesPerRow:rows]);
			return 0;
		}
		d.textureType = MTLTextureType2DArray;
		d.arrayLength = 2;
		id<MTLTexture> t = nil;
		if (linearOf(sharedBuffer(), d, rows, rows * 4, &t))
			printTexture(t);
		return 0;
	}
	if ([c hasPrefix:@"kernel."] || [c hasPrefix:@"linked."]) {
		const BOOL required = [c containsString:@".required"];
		const BOOL values = [c hasSuffix:@".values"];
		id<MTLLibrary> lib = oracle_library(D, Exe, "oracle_aborts");
		if (lib == nil)
			return 3;
		NSError *e = nil;
		id<MTLComputePipelineState> p = nil;
		if ([c hasPrefix:@"kernel."]) {
			id<MTLFunction> f = functionOf(lib, required ? @"kernel_required" : @"kernel_optional", values, required);
			if (f == nil)
				return 0;
			p = [D newComputePipelineStateWithFunction:f error:&e];
		} else {
			id<MTLLibrary> callee = oracle_library(D, Exe, "oracle_aborts_callee");
			if (callee == nil)
				return 3;
			id<MTLFunction> f = functionOf(callee, required ? @"linked_required" : @"linked_optional", values, required);
			if (f == nil)
				return 0;
			MTLLinkedFunctions *linked = [MTLLinkedFunctions linkedFunctions];
			linked.functions = @[ f ];
			MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
			desc.computeFunction = [lib newFunctionWithName:required ? @"caller_required" : @"caller_optional"];
			desc.linkedFunctions = linked;
			p = [D newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&e];
		}
		if (p == nil)
			printError(e);
		else
			runPipeline(p);
		return 0;
	}
	if ([c hasPrefix:@"render."] || [c hasPrefix:@"mesh."] || [c hasPrefix:@"archive."]) {
		id<MTLLibrary> lib = oracle_library(D, Exe, "oracle_aborts");
		if (lib == nil)
			return 3;
		NSError *e = nil;
		if ([c hasPrefix:@"archive."]) {
			id<MTLBinaryArchive> archive = [D newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new]
			                                                           error:&e];
			if (archive == nil) {
				printf("the archive: ");
				printError(e);
				return 0;
			}
			MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
			desc.computeFunction = [lib newFunctionWithName:@"kernel_required"];
			const BOOL added = [archive addComputePipelineFunctionsWithDescriptor:desc error:&e];
			if (added)
				printf("YES\n");
			else {
				printf("NO: ");
				printError(e);
			}
			return 0;
		}
		id<MTLRenderPipelineState> p = nil;
		if ([c hasPrefix:@"mesh."]) {
			MTLMeshRenderPipelineDescriptor *desc = [MTLMeshRenderPipelineDescriptor new];
			desc.meshFunction = [lib newFunctionWithName:@"mesh_required"];
			desc.fragmentFunction = [lib newFunctionWithName:@"fragment_plain"];
			desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
			p = [D newRenderPipelineStateWithMeshDescriptor:desc options:0 reflection:nil error:&e];
		} else {
			const BOOL vertex = [c hasSuffix:@".vertex"];
			MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
			desc.vertexFunction = [lib newFunctionWithName:vertex ? @"vertex_required" : @"vertex_plain"];
			desc.fragmentFunction = [lib newFunctionWithName:vertex ? @"fragment_plain" : @"fragment_required"];
			desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
			p = [D newRenderPipelineStateWithDescriptor:desc error:&e];
		}
		if (p == nil)
			printError(e);
		else
			printf("made\n");
		return 0;
	}
	if ([c hasPrefix:@"view.minlod."]) {
		Class viewClass = NSClassFromString(@"MTLTextureViewDescriptor");
		MTLTextureDescriptor *d = rgba8(64, 64, 7);
		d.storageMode = MTLStorageModePrivate;
		id<MTLTexture> t = [D newTextureWithDescriptor:d];
		if (viewClass == nil || ![(id)t respondsToSelector:@selector(newTextureViewWithDescriptor:)]) {
			printf("no such member\n");
			return 0;
		}
		MTLTextureViewDescriptor *view = [viewClass new];
		if (![view respondsToSelector:@selector(setMinLOD:)]) {
			printf("no such member (the descriptor's minLOD)\n");
			return 0;
		}
		view.pixelFormat = MTLPixelFormatRGBA8Unorm;
		view.textureType = MTLTextureType2D;
		view.levelRange = NSMakeRange(0, 7);
		view.sliceRange = NSMakeRange(0, 1);
		((void (*)(id, SEL, float))objc_msgSend)(view, @selector(setMinLOD:), (float)atof(name + 12));
		printTexture([t newTextureViewWithDescriptor:view]);
		return 0;
	}
	if ([c hasPrefix:@"array.view."]) {
		MTLTextureDescriptor *d = rgba8(64, 64, 1);
		d.textureType = MTLTextureType2DArray;
		d.arrayLength = 4;
		id<MTLTexture> t = nil;
		if (!linearOf(sharedBuffer(), d, 256, 256 * 64, &t))
			return 0;
		if (t == nil) {
			printf("the array: nil\n");
			return 0;
		}
		if ([c hasSuffix:@".slice1"])
			printTexture([t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm
			                                  textureType:MTLTextureType2D
			                                       levels:NSMakeRange(0, 1)
			                                       slices:NSMakeRange(1, 1)]);
		else
			printTexture([t newTextureViewWithPixelFormat:(MTLPixelFormat)atoi(name + 11)]);
		return 0;
	}
	return 2;
}

// Runs this program again for `name`; prints its line, or how it ended.
static void child(const char *name, const char *device)
{
	int out[2], err[2];
	if (pipe(out) != 0 || pipe(err) != 0)
		exit(2);
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_adddup2(&fa, out[1], 1);
	posix_spawn_file_actions_adddup2(&fa, err[1], 2);
	posix_spawn_file_actions_addclose(&fa, out[0]);
	posix_spawn_file_actions_addclose(&fa, err[0]);
	char exe[PATH_MAX];
	uint32_t size = sizeof exe;
	extern int _NSGetExecutablePath(char *, uint32_t *);
	if (_NSGetExecutablePath(exe, &size) != 0)
		exit(2);
	char *args[] = {exe, (char *)device, (char *)"--case", (char *)name, NULL};
	pid_t pid = 0;
	if (posix_spawn(&pid, exe, &fa, NULL, args, environ) != 0)
		exit(2);
	posix_spawn_file_actions_destroy(&fa);
	close(out[1]);
	close(err[1]);
	NSMutableData *o = [NSMutableData data], *r = [NSMutableData data];
	char chunk[4096];
	ssize_t got;
	while ((got = read(out[0], chunk, sizeof chunk)) > 0)
		[o appendBytes:chunk length:(NSUInteger)got];
	while ((got = read(err[0], chunk, sizeof chunk)) > 0)
		[r appendBytes:chunk length:(NSUInteger)got];
	close(out[0]);
	close(err[0]);
	int status = 0;
	waitpid(pid, &status, 0);
	NSString *line = [[NSString alloc] initWithData:o encoding:NSUTF8StringEncoding];
	NSString *errText = [[NSString alloc] initWithData:r encoding:NSUTF8StringEncoding];
	printf("  %-24s -> ", name);
	if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
		printf("%s", line.UTF8String);
		if (![line hasSuffix:@"\n"])
			printf("\n");
		return;
	}
	// Every line it wrote to stderr, an assertion's words running over several.
	NSString *words = @"";
	for (NSString *l in [errText componentsSeparatedByString:@"\n"])
		if (l.length != 0)
			words = [words stringByAppendingFormat:@"%@%@", words.length ? @" | " : @"", l];
	if (WIFSIGNALED(status))
		printf("%sends the process: signal %d: %s\n", line.UTF8String, WTERMSIG(status), words.UTF8String);
	else
		printf("%sexits %d: %s\n", line.UTF8String, WEXITSTATUS(status), words.UTF8String);
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	@autoreleasepool {
		Exe = argv[0];
		if (argc >= 4 && !strcmp(argv[2], "--case")) {
			D = oracle_device(argv[1]);
			return runCase(argv[3]);
		}
		if (argc < 2) {
			fprintf(stderr, "usage: %s DEVICE [CASE]\n", argv[0]);
			return 2;
		}
		D = oracle_device(argv[1]);
		oracle_header("oracle_aborts", D);
		printf("# supportsFunctionPointers %d, MTL_DEBUG_LAYER %s\n", (int)D.supportsFunctionPointers,
		       getenv("MTL_DEBUG_LAYER") ? getenv("MTL_DEBUG_LAYER") : "unset");
		for (size_t i = 0; i < sizeof kCases / sizeof kCases[0]; i++) {
			if (argc > 2 && strcmp(argv[2], kCases[i]) != 0)
				continue;
			child(kCases[i], argv[1]);
		}
	}
	return 0;
}
