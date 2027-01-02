/*
 * RgfxMetalDevice (Pipelines): see RgfxMetalDevice+Pipelines.h. Our own ObjC++; the
 * only Apple-private names are in RgfxMetalPrivate.h.
 */

#import "RgfxMetalDevice+Pipelines.h"
#include "RgfxLogOnce.hpp"

#import "RgfxArgumentEncoder.h"
#import "RgfxBinaryArchive.h"
#import "RgfxBlockCall.h"
#import "RgfxComputePipelineState.h"
#import "RgfxDescriptorRead.h"
#import "RgfxDynamicLibrary.h"
#import "RgfxInterop.h"
#import "RgfxLibrary.h"
#import "RgfxLibraryFile.h"
#import "RgfxMetalError.h"
#import "RgfxPipelineReflection.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxUnsupported.h"

#include "RgfxAirArguments.hpp"
#include "RgfxLibraryKey.hpp"
#include "RgfxMetallibWriter.hpp"
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxLog.hpp"

#include <map>
#include <mutex>
#include <utility>

#include <string.h>
#include <unistd.h>

@implementation RgfxMetalDevice (Pipelines)

// --- libraries ---------------------------------------------------------------

namespace {

// How long a library create waits for the kext to post it on the control ring before it
// reports the ring full: the host drains the ring as it runs, so a full ring is transient.
constexpr useconds_t kLibraryRetrySleepUs = 1000;
constexpr int kLibraryRetries = 2000; // about two seconds

// The largest library create sent inline in the control ring (header and bytes): a
// quarter of the ring's data, so one create never holds most of it. Larger libraries go
// in a region block (LIBRARY_FROM_REGION).
constexpr uint64_t kLibraryInlineMax = RGFX_CONTROL_RING_DATA_SIZE / 4;

// Narrows a universal .metallib to its generic AIR slice, the only one the host compiles: for
// QuartzCore's library that is 1.6 MB of 160 MB. Other bytes are left as they are.
void selectAirSlice(const void *&bytes, NSUInteger &length)
{
	const uint8_t *p = static_cast<const uint8_t *>(bytes);
	size_t size = length;
	rgfxMetallibAirSlice(p, size);
	bytes = p;
	length = static_cast<NSUInteger>(size);
}

// The most shadows a process keeps by file (keptShadows); past it the one first in the
// map's order goes.
constexpr size_t kRgfxShadowsKept = 64;

// Metal's own library over the bytes of the file `file` the device `device` made before in this
// process, kept by the file's identity: Core Image makes a context for each image it draws
// (iconservicesagent, one for each icon), and each loads its kernel libraries again from the same
// files (newLibraryWithURL:), whose shadows Metal would otherwise make, and hash, again each time.
// The identity is the one the read was checked under before and after it, as
// rgfxLibraryKeyOfFile keys the library itself, so the bytes are those the kept shadow was made
// over. Never destroyed, as the keys of files are not: a library may be loaded on any thread
// while the process exits.
using RgfxShadowKey = std::pair<const void *, RgfxFileIdentity>;

std::mutex &keptShadowsLock()
{
	static std::mutex &lock = *new std::mutex();
	return lock;
}

std::map<RgfxShadowKey, id<MTLLibrary>> &keptShadows()
{
	static auto *kept = new std::map<RgfxShadowKey, id<MTLLibrary>>();
	return *kept;
}

} // namespace

// Every library-from-bytes entry point funnels through here. The bytes Metal's compiler answers for
// OpenCL C source (and, on macOS 11, for Metal source), which are no .metallib, are taken as the
// .metallib of their functions (RgfxMetallibOfClLibrary). A .metallib (or a fat file's AIR slice)
// is first looked up by its content key, which finds a library the device made for any process
// with no bytes sent, then, where it is small, by the key of its whole bytes; otherwise the bytes
// go as one LIBRARY_CREATE (waiting for room while the ring is momentarily full) or stream through
// region blocks, with the key, and the device's answer is waited for, so a library it refuses is
// nil and an NSError here, as Metal's. Bytes read from a file whose identity is `file` (null for
// none) take the keys the process found for that identity before, if any (rgfxLibraryKeyOfFile).
- (nullable id<MTLLibrary>)rgfxLibraryWithBytes:(const void *)bytes
                                         length:(NSUInteger)length
                                           file:(const RgfxFileIdentity *)file
                                          error:(__autoreleasing NSError **)error
{
	selectAirSlice(bytes, length);
	std::vector<uint8_t> clKernels;
	std::vector<std::string> leftOut;
	if (RgfxMetallibOfClLibrary(static_cast<const uint8_t *>(bytes), length, clKernels, &leftOut)) {
		static const int leftSite = 0;
		if (!leftOut.empty() && rgfxLogFirst(&leftSite))
			rgfxLogLine(@"RGFX: library: %lu of a compiled library's functions are of a kind the reader "
			            @"does not know, %s the first: left out (logged once a process)",
			            (unsigned long)leftOut.size(), leftOut[0].c_str());
		bytes = clKernels.data();
		length = clKernels.size();
	} else if (length < 16 || memcmp(bytes, "MTLB", 4) != 0) {
		// Neither: the host refuses it, and this says what it was. A compile whose container the
		// reader does not follow shows here as an app's shaders missing.
		static const int site = 0;
		uint32_t head[4] = {};
		if (bytes != nullptr)
			memcpy(head, bytes, MIN(length, sizeof(head)));
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: library: %lu bytes are neither a .metallib nor a container of Metal's "
			            @"compiler that reads: the u32s 0x%x 0x%x 0x%x 0x%x (logged once a process)",
			            (unsigned long)length, head[0], head[1], head[2], head[3]);
	}
	RgfxSerializer *ser = [self serializer];
	if (ser == nullptr) {
		if (error)
			*error = RgfxMakeError(RgfxMetalErrorNoRoute, @"library: no serialiser route");
		return nil;
	}
	uint8_t key[32];
	const uint8_t *p = static_cast<const uint8_t *>(bytes);
	const bool keyed = file != nullptr ? rgfxLibraryKeyOfFile(*file, p, length, key)
	                                   : rgfxLibraryKey(p, length, key);
	if (keyed) {
		id<MTLLibrary> found = [RgfxLibrary libraryFoundWithKey:key
		                                                 lookup:key
		                                                  bytes:bytes
		                                                 length:length
		                                                 device:self
		                                             serializer:ser];
		if (found != nil)
			return found;
		// Not under its content key: a small library is asked for by the key of its whole bytes
		// too, which the host keeps one under where it cannot vouch for the content key (Core
		// Image's, made again in every process before; rgfxLibraryWholeKey).
		uint8_t whole[32];
		if (length <= kRgfxWholeKeyMost &&
		    (file != nullptr ? rgfxLibraryWholeKeyOfFile(*file, p, length, whole)
		                     : rgfxLibraryWholeKey(p, length, whole))) {
			found = [RgfxLibrary libraryFoundWithKey:key
			                                  lookup:whole
			                                   bytes:bytes
			                                  length:length
			                                  device:self
			                              serializer:ser];
			if (found != nil)
				return found;
		}
	}
	// A small library travels inline in its create; a larger one streams through region
	// blocks that its chunks name, so no library is bounded by the ring's or region's size.
	const bool inlineCreate =
	    RGFX_LIBRARY_BYTES_OFFSET + static_cast<uint64_t>(length) + 8 <= kLibraryInlineMax;
	RgfxRegion *region = [self region];
	if (!inlineCreate && region == nullptr) {
		if (error)
			*error = RgfxMakeError(RgfxMetalErrorNoRoute,
			                       @"library: no device region for a large library");
		return nil;
	}
	id<MTLLibrary> lib = nil;
	uint32_t status = kRgfxNoAnswer;
	if (inlineCreate) {
		// Retried only while the create did not post; an answered refusal is final.
		for (int i = 0; i < kLibraryRetries && lib == nil && status == kRgfxNoAnswer; i++) {
			lib = [RgfxLibrary libraryWithData:bytes
			                            length:length
			                               key:keyed ? key : nullptr
			                            device:self
			                        serializer:ser
			                            status:&status];
			if (lib == nil && status == kRgfxNoAnswer)
				usleep(kLibraryRetrySleepUs);
		}
	} else {
		// Streamed through a staging window made for it.
		lib = [RgfxLibrary libraryStreamingBytes:bytes
		                                  length:length
		                                     key:keyed ? key : nullptr
		                                  region:region
		                                  device:self
		                              serializer:ser
		                                  status:&status];
	}
	if (lib == nil && error) {
		if (status == kRgfxNoAnswer)
			*error = RgfxNotSentError(@"library");
		else if (status == RGFX_STATUS_REFUSED)
			// The host read the bytes and they are no library: its make parses them and asks the GPU
			// nothing, so neither a lost device nor the GPU's memory answers so.
			*error = RgfxInvalidLibraryError(length);
		else
			// The create was not carried out (a message or a chunk the host does not take), which
			// says nothing of the bytes.
			*error = RgfxMakeError(RgfxMetalErrorRefused,
			                       [NSString stringWithFormat:@"library: the device did not make the "
			                                                  @"library (status %u)",
			                                                  status]);
	}
	if (lib == nil && status != kRgfxNoAnswer) {
		static const int refusedSite = 0;
		if (rgfxLogFirst(&refusedSite))
			rgfxLogLine(@"RGFX: library: the device refused a library of %lu bytes, status %u (logged "
			            @"once a process)",
			            (unsigned long)length, status);
	}
	return lib;
}

- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data
                               error:(__autoreleasing NSError **)error
{
	if (data == nil) {
		if (error)
			*error = RgfxNullLibraryDataError();
		return nil;
	}
	// Map the (possibly non-contiguous) dispatch_data_t to one byte range, then
	// forward it to the host unchanged.
	const void *bytes = nullptr;
	size_t size = 0;
	dispatch_data_t map = dispatch_data_create_map(data, &bytes, &size);
	id<MTLLibrary> lib = [self rgfxLibraryWithBytes:bytes length:size file:nullptr error:error];
	[self rgfxKeepSource:map ofLibrary:lib];
	return lib;
}

// Keeps `source` with `lib` for its shadow (RgfxLibrary): Metal's own library over the same
// bytes, made by the base device class, whose extern functions Core Image's link reads.
- (void)rgfxKeepSource:(dispatch_data_t)source ofLibrary:(id<MTLLibrary>)lib
{
	[self rgfxKeepSource:source ofLibrary:lib file:nullptr at:nil];
}

// As rgfxKeepSource:ofLibrary:, the bytes read from the file `file` at `url` (null for none): the shadow is
// the one the device made before over the same file in this process, where it made one
// (keptShadows), else made and kept, on every release: a shadow is only read (its functions, its
// extern functions, its reflection and what it serializes), and the file's identity is the one
// the library itself is kept by. Metal makes it from the file itself (RgfxShadowOfFile), and over the
// bytes where it can't.
- (void)rgfxKeepSource:(dispatch_data_t)source
             ofLibrary:(id<MTLLibrary>)lib
                  file:(const RgfxFileIdentity *)file
                    at:(NSURL *)url
{
	if (![(id)lib isKindOfClass:[RgfxLibrary class]])
		return;
	__weak RgfxMetalDevice *weakSelf = self;
	if (file == nullptr) {
		[(RgfxLibrary *)lib rgfxSetSource:source
		                      shadowMaker:^id<MTLLibrary>(dispatch_data_t bytes) {
			                      return [weakSelf rgfxMetalLibraryWithData:bytes];
		                      }];
		return;
	}
	const RgfxShadowKey key{ (__bridge const void *)self, *file };
	[(RgfxLibrary *)lib rgfxSetSource:source
	                      shadowMaker:^id<MTLLibrary>(dispatch_data_t bytes) {
		                      {
			                      std::lock_guard<std::mutex> hold(keptShadowsLock());
			                      auto found = keptShadows().find(key);
			                      if (found != keptShadows().end())
				                      return found->second;
		                      }
		                      // Made with no lock held: Metal's make takes as long as it takes.
		                      id<MTLLibrary> made =
		                          RgfxShadowOfFile(url, key.second, ^id<MTLLibrary>(NSURL *at, NSError *__autoreleasing *e) {
			                          return [weakSelf rgfxMetalLibraryWithURL:at error:e];
		                          });
		                      if (made == nil)
			                      made = [weakSelf rgfxMetalLibraryWithData:bytes];
		                      if (made == nil)
			                      return made;
		                      std::lock_guard<std::mutex> hold(keptShadowsLock());
		                      auto &kept = keptShadows();
		                      auto found = kept.find(key);
		                      if (found != kept.end())
			                      return found->second;
		                      if (kept.size() >= kRgfxShadowsKept)
			                      kept.erase(kept.begin());
		                      kept.emplace(key, made);
		                      return made;
	                      }];
}

// Metal's own library over `data` (measured: macOS 27 and 26.6.1, the base device class's
// newLibraryWithData:error: makes it on our device: an _MTLLibrary answering a Core Image kernel
// library's extern functions); nil where Metal refuses the bytes.
- (id<MTLLibrary>)rgfxMetalLibraryWithData:(dispatch_data_t)data
{
	NSError *error = nil;
	id<MTLLibrary> lib = [super newLibraryWithData:data error:&error];
	static char site;
	if (lib == nil && rgfxLogFirst(&site, static_cast<uint64_t>(error.code)))
		rgfxLogLine(@"RGFX: Metal's own library over %zu bytes: %@", dispatch_data_get_size(data),
		            error.localizedDescription);
	return lib;
}

// Metal's own library over the file at `url`, for a shadow; nil where the base class lacks the form.
- (id<MTLLibrary>)rgfxMetalLibraryWithURL:(NSURL *)url error:(__autoreleasing NSError **)error
{
	if (![IOGPUMetalDevice instancesRespondToSelector:@selector(newLibraryWithURL:error:)])
		return nil;
	return [super newLibraryWithURL:url error:error];
}

// Core Image's links (measured: macOS 27 and 26.6.1, the base device class's own, which link
// Core Image's extern functions on the CPU): Metal's own link over each function's shadow, its
// library made ours (RgfxLinkOverShadows). Metal's first link calls the second on `self`, which
// makes the library ours there.
- (id<MTLLibrary>)newLibraryWithImageFilterFunctionsSPI:(NSArray<id<MTLFunction>> *)functions
                                imageFilterFunctionInfo:(const void *)info
                                                  error:(__autoreleasing NSError **)error
{
	return RgfxLinkOverShadows(
	    functions,
	    ^id<MTLLibrary>(NSArray<id<MTLFunction>> *shadows, NSError *__autoreleasing *e) {
		    return [self rgfxMetalLinkImageFilterFunctions:shadows info:info error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    error);
}

- (id<MTLLibrary>)newLibraryWithCIFilters:(NSArray<id<MTLFunction>> *)functions
                  imageFilterFunctionInfo:(const void *)info
                                    error:(__autoreleasing NSError **)error
{
	return RgfxLinkOverShadows(
	    functions,
	    ^id<MTLLibrary>(NSArray<id<MTLFunction>> *shadows, NSError *__autoreleasing *e) {
		    return [self rgfxMetalLinkCIFilters:shadows info:info error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    error);
}

// A stitched library, by each of Metal's entry points for one (measured: the base device class's
// on macOS 27; macOS 26.6.1's has them all): the public one and its completion-handler form; the
// SPI form SkyLight calls, which runs the destination form on the device; the destination form,
// which also keeps the library in an archive, and through which Metal's archive adds one; and the
// DAG form SkyLight and MPS call. Each is Metal's own stitch over the functions' shadows, made ours
// (RgfxStitchOverShadows), so Metal's base path never reads our functions, which it cannot
// (-[RgfxFunction libraryData]).
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                                             error:(__autoreleasing NSError **)error
{
	return [self newLibraryWithStitchedDescriptor:descriptor destinationBinaryArchive:nil error:error];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)completionHandler
{
	descriptor = [descriptor copy];
	RgfxCreateLater(completionHandler, ^(NSError **error) {
		return [self newLibraryWithStitchedDescriptor:descriptor error:error];
	});
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptorSPI:(MTLStitchedLibraryDescriptor *)descriptor
                                                error:(__autoreleasing NSError **)error
{
	return [self newLibraryWithStitchedDescriptor:descriptor destinationBinaryArchive:nil error:error];
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                          destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                             error:(__autoreleasing NSError **)error
{
	return RgfxStitchOverShadows(
	    descriptor, archive,
	    ^id<MTLLibrary>(MTLStitchedLibraryDescriptor *shadowed, NSError *__autoreleasing *e) {
		    return [self rgfxMetalStitch:shadowed error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    error);
}

// A library of a descriptor, by _MTLDevice's entry points for one (measured: macOS 27's x86-64
// slice, `@32@0:8@16^@24` for the first two, `@40@0:8@16@24^@32` and `v32@0:8@16@?24`). On the
// M3 Max a stitched library's descriptor answers its stitched library, and any other descriptor
// MTLLibraryErrorDomain's MTLLibraryErrorInternal, "descriptor is not a
// MTLStitchedLibraryDescriptor." Ours is the same over the stitched route above.
- (nullable id<MTLLibrary>)rgfxLibraryWithDescriptor:(id)descriptor
                                             archive:(nullable id<MTLBinaryArchive>)archive
                                               error:(__autoreleasing NSError **)error
{
	if ([descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]])
		return [self newLibraryWithStitchedDescriptor:descriptor
		                     destinationBinaryArchive:archive
		                                        error:error];
	RGFX_UNSUPPORTED_ERROR_IN(error, "libraries of a descriptor other than a stitched library's",
	                          MTLLibraryErrorDomain, MTLLibraryErrorInternal);
	return nil;
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor error:(__autoreleasing NSError **)error
{
	return [self rgfxLibraryWithDescriptor:descriptor archive:nil error:error];
}

- (id<MTLLibrary>)newLibraryWithDescriptorSPI:(id)descriptor error:(__autoreleasing NSError **)error
{
	return [self rgfxLibraryWithDescriptor:descriptor archive:nil error:error];
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor
                  destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                     error:(__autoreleasing NSError **)error
{
	return [self rgfxLibraryWithDescriptor:descriptor archive:archive error:error];
}

- (void)newLibraryWithDescriptor:(id)descriptor completionHandler:(id)completionHandler
{
	descriptor = RgfxCopyOf(descriptor);
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *error = nil;
		id<MTLLibrary> lib = [self rgfxLibraryWithDescriptor:descriptor archive:nil error:&error];
		RgfxCallCreationHandler(completionHandler, lib, error, _cmd);
	});
}

// The DAG's text is Metal's to read (its parser answers its errors, MTLLibraryErrorDomain 3).
- (id<MTLLibrary>)newLibraryWithDAG:(id)dag
                          functions:(NSArray<id<MTLFunction>> *)functions
                              error:(__autoreleasing NSError **)error
{
	return RgfxLinkOverShadows(
	    functions,
	    ^id<MTLLibrary>(NSArray<id<MTLFunction>> *shadows, NSError *__autoreleasing *e) {
		    return [self rgfxMetalStitchDAG:dag functions:shadows error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    error);
}

// The base class's links, which a block cannot reach through `super`.
- (id<MTLLibrary>)rgfxMetalLinkImageFilterFunctions:(NSArray<id<MTLFunction>> *)shadows
                                               info:(const void *)info
                                              error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithImageFilterFunctionsSPI:shadows imageFilterFunctionInfo:info error:error];
}

- (id<MTLLibrary>)rgfxMetalLinkCIFilters:(NSArray<id<MTLFunction>> *)shadows
                                    info:(const void *)info
                                   error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithCIFilters:shadows imageFilterFunctionInfo:info error:error];
}

- (id<MTLLibrary>)rgfxMetalStitch:(MTLStitchedLibraryDescriptor *)descriptor
                            error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (id<MTLLibrary>)rgfxMetalStitchDAG:(id)dag
                           functions:(NSArray<id<MTLFunction>> *)shadows
                               error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithDAG:dag functions:shadows error:error];
}

// The library of the file at the URL's path, whatever its scheme, as Metal reads it, with Metal's
// errors for a file it cannot read (RgfxLibraryFile.h): Espresso names its kernels' libraries by
// URLs of no scheme. A file's library is keyed by the file's identity where it is the same before
// and after the read (rgfxLibraryKeyOfFile), so a framework's library loaded again is not hashed
// again.
// A nil URL ends the process, as Metal's device does at its assertion (measured: macOS 26.7.1, the
// AMD Radeon Pro 5300M and the Intel UHD 630, and macOS 27.0.1, the M3 Max, alike).
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(__autoreleasing NSError **)error
{
	if (url == nil)
		RgfxMetalAssertionFailed("-[_MTLDevice newLibraryWithURL:error:]", @"url must not be nil.");
	NSString *filePath = RgfxLibraryFilePath(url);
	const char *path = filePath.fileSystemRepresentation;
	RgfxFileIdentity before = {}, after = {};
	const bool identified = RgfxIdentityOfFile(path, before);
	// Of precise lifetime, so -bytes does not park the file's bytes in the caller's autorelease
	// pool (tests/bundle_autorelease_check.py): the source's block holds them.
	NS_VALID_UNTIL_END_OF_SCOPE NSData *data = RgfxLibraryFileData(filePath, error);
	if (data == nil)
		return nil;
	const bool same = identified && RgfxIdentityOfFile(path, after) && after == before &&
	                  after.size == data.length;
	id<MTLLibrary> lib = [self rgfxLibraryWithBytes:data.bytes
	                                         length:data.length
	                                           file:same ? &before : nullptr
	                                          error:error];
	dispatch_data_t source = dispatch_data_create(data.bytes, data.length, nil, ^{
		(void)data;
	});
	// The path is made absolute now: a relative one is of the current directory, which may change
	// before the shadow is made.
	[self rgfxKeepSource:source
	           ofLibrary:lib
	                file:same ? &before : nullptr
	                  at:same ? [NSURL fileURLWithPath:filePath] : nil];
	if ([(id)lib isKindOfClass:[RgfxLibrary class]])
		[(RgfxLibrary *)lib rgfxSetMadeFromURL:url];
	return lib;
}

// The library of the file at `filepath`, as newLibraryWithURL:error: reads it. A nil path ends the
// process, as Metal's device does at its assertion (measured: macOS 26.7.1, the AMD Radeon Pro
// 5300M and the Intel UHD 630, and macOS 27.0.1, the M3 Max, alike: "newLibraryWithFile: failed
// assertion `filepath must not be nil.'").
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(__autoreleasing NSError **)error
{
	if (filepath == nil)
		RgfxMetalAssertionFailed("newLibraryWithFile", @"filepath must not be nil.");
	return [self newLibraryWithURL:[NSURL fileURLWithPath:filepath] error:error];
}

- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle
                                        error:(__autoreleasing NSError **)error
{
	// A bundle's default library is its default.metallib resource, as Metal finds it.
	NSURL *url = [bundle URLForResource:@"default" withExtension:@"metallib"];
	if (url == nil) {
		if (error)
			*error = RgfxNoDefaultLibraryError();
		return nil;
	}
	return [self newLibraryWithURL:url error:error];
}

RGFX_ANSWERS(id<MTLLibrary>, newDefaultLibrary,
             [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil])

// A library of source compiled at run time: the form with a compiler task, with none.
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                                 error:(__autoreleasing NSError **)error
{
	return [self newLibraryWithSource:source options:options compilerTask:nil error:error];
}

- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
           completionHandler:(MTLNewLibraryCompletionHandler)completionHandler
{
	source = [source copy];
	options = [options copy];
	RgfxCreateLater(completionHandler, ^(NSError **error) {
		return [self newLibraryWithSource:source options:options error:error];
	});
}

// The forms with a compiler task (measured: _MTLDevice's on macOS 27's x86-64 slice,
// `@48@0:8@16@24@32^@40` and `v48@0:8@16@24@32@?40`). The first is Metal's own frontend over the
// device (RgfxCompileOverMetal): the base class's, which _MTLDevice's form without a task calls on
// the device, and which reaches Metal's compiler service through the base class alone, never the
// device's `compiler`, reading of the device only its feature profile, its families, and Metal's
// own settings for the compiler service and for shader capture (measured: macOS 26.7.1 on an AMD
// Radeon Pro 5300M and an Intel UHD 630, macOS 27 on the M3 Max). Its library's bytes are AIR, the
// same on the AMD and the Intel device.
// Where the base class lacks the form, its form without a task, which then calls none of ours.
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                          compilerTask:(id)compilerTask
                                 error:(__autoreleasing NSError **)error
{
	BOOL tasks = [IOGPUMetalDevice instancesRespondToSelector:_cmd];
	return RgfxCompileOverMetal(
	    ^id<MTLLibrary>(NSError *__autoreleasing *e) {
		    if (!tasks)
			    return [super newLibraryWithSource:source options:options error:e];
		    return [super newLibraryWithSource:source options:options compilerTask:compilerTask error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    error);
}

- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
                compilerTask:(id)compilerTask
           completionHandler:(id)completionHandler
{
	(void)compilerTask;
	source = [source copy];
	options = [options copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:&err];
		RgfxCallCreationHandler(completionHandler, lib, err, _cmd);
	});
}

// --- libraries of a function array and of packages ---------------------------

// A library of the functions given (newLibraryWithFunctionArray:error:, SPI), which holds them
// themselves, as both x86 Macs make one (RgfxFunctionArrayLibrary).
- (id<MTLLibrary>)newLibraryWithFunctionArray:(NSArray<id<MTLFunction>> *)functions
                                        error:(__autoreleasing NSError **)error
{
	return [RgfxFunctionArrayLibrary libraryOfFunctions:functions device:self error:error];
}

// The library of a Metal package and of an MPS graph package: Metal's own reading of the package,
// the base class's, made ours over the bytes of the library it answers (RgfxLibraryOverMetal), so
// a refusal is Metal's own, words and log line included. Both x86 Macs answer nil and
// MTLLibraryErrorDomain 1 "Invalid metal package" for a missing path and a .metallib, and nil and
// MTLLibraryErrorDomain 6 "failed to open MPSGraph package" for a missing package, logging "Error:
// did not find file at url: ..." (oracle_bundle libforms). Where the base class lacks the form, its
// words for a missing package.
- (id<MTLLibrary>)newLibraryWithMetalPackageURL:(NSURL *)url error:(__autoreleasing NSError **)error
{
	if (![IOGPUMetalDevice instancesRespondToSelector:_cmd]) {
		if (error)
			*error = [NSError errorWithDomain:MTLLibraryErrorDomain
			                             code:MTLLibraryErrorUnsupported
			                         userInfo:@{NSLocalizedDescriptionKey : @"Invalid metal package"}];
		return nil;
	}
	return RgfxLibraryOverMetal(
	    ^id<MTLLibrary>(NSError *__autoreleasing *e) {
		    return [self rgfxMetalLibraryOfPackage:url error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    @"newLibraryWithMetalPackageURL:", error);
}

- (id<MTLLibrary>)rgfxMetalLibraryOfPackage:(NSURL *)url error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithMetalPackageURL:url error:error];
}

- (id<MTLLibrary>)newLibraryWithMPSGraphPackageURL:(NSURL *)url
                                              name:(NSString *)name
                                             error:(__autoreleasing NSError **)error
{
	if (![IOGPUMetalDevice instancesRespondToSelector:_cmd]) {
		if (error)
			*error = [NSError errorWithDomain:MTLLibraryErrorDomain
			                             code:MTLLibraryErrorFileNotFound
			                         userInfo:@{NSLocalizedDescriptionKey : @"failed to open MPSGraph package"}];
		return nil;
	}
	return RgfxLibraryOverMetal(
	    ^id<MTLLibrary>(NSError *__autoreleasing *e) {
		    return [self rgfxMetalLibraryOfGraphPackage:url name:name error:e];
	    },
	    ^id<MTLLibrary>(dispatch_data_t data, NSError *__autoreleasing *e) {
		    return [self newLibraryWithData:data error:e];
	    },
	    @"newLibraryWithMPSGraphPackageURL:", error);
}

- (id<MTLLibrary>)rgfxMetalLibraryOfGraphPackage:(NSURL *)url
                                            name:(NSString *)name
                                           error:(__autoreleasing NSError **)error
{
	return [super newLibraryWithMPSGraphPackageURL:url name:name error:error];
}

// --- dynamic libraries -------------------------------------------------------

// The x86 Macs' refusal of a library that is not of type dynamic (measured: the AMD Radeon Pro
// 5300M and the Intel UHD Graphics 630, macOS 26.7.1, oracle_fnptr: newDynamicLibrary: of an
// executable library and newDynamicLibraryWithURL: of its file alike).
static NSError *rgfxNotDynamicError()
{
	return [NSError errorWithDomain:MTLBinaryArchiveDomain
	                           code:5
	                       userInfo:@{
		                       NSLocalizedDescriptionKey :
		                           @"Expected a library with type MTLLibraryTypeDynamic, found "
		                           @"invalid type: null"
	                       }];
}

// The dynamic library of `library`: nil and the x86 Macs' error for a library that is not one of
// ours of type dynamic (nil among them, which no measurement covers), or nil and an error naming
// the host's refusal of it (a library whose code reads a function constant, which Metal refuses
// too; its words on an x86 Mac are not measured).
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error
{
	RgfxSerializer *ser = [self serializer];
	if (![(id)library isKindOfClass:[RgfxLibrary class]] ||
	    library.type != MTLLibraryTypeDynamic) {
		if (error)
			*error = rgfxNotDynamicError();
		return nil;
	}
	uint32_t status = kRgfxNoAnswer;
	RgfxDynamicLibrary *made = [RgfxDynamicLibrary dynamicLibraryOfLibrary:(RgfxLibrary *)library
	                                                                device:self
	                                                            serializer:ser
	                                                                status:&status];
	if (made == nil && error) {
		if (status == kRgfxNoAnswer)
			*error = RgfxNotSentError(@"dynamic library");
		else
			*error = [NSError
			    errorWithDomain:MTLDynamicLibraryDomain
			               code:MTLDynamicLibraryErrorCompilationFailure
			           userInfo:@{
				           NSLocalizedDescriptionKey : [NSString
				               stringWithFormat:@"the device refused the library as a dynamic "
				                                @"library (status %u)",
				                                status]
			           }];
	}
	return made;
}

// The dynamic library in the file at `url`, read in this process as Metal reads it, with the
// x86 Macs' answers (measured: the AMD Radeon Pro 5300M and the Intel UHD Graphics 630, macOS
// 26.7.1, oracle_urls and oracle_fnptr): a nil URL is MTLBinaryArchiveDomain 1, "URL for dynamic
// library is nil"; a file that cannot be read is NSData's error (NSCocoaErrorDomain 260 for a
// missing file, 256 for a URL of no scheme or of another); bytes that are no .metallib are
// MTLDynamicLibraryDomain 1, "MTLDynamicLibrary could not be loaded as its AIR slice is missing";
// a .metallib not of type dynamic is newDynamicLibrary:'s error. Metal's universal file, which a
// Mac's serializeToURL: writes, is read as no .metallib: its AIR slice is not looked for.
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error
{
	if (url == nil) {
		if (error)
			*error = [NSError
			    errorWithDomain:MTLBinaryArchiveDomain
			               code:1
			           userInfo:@{NSLocalizedDescriptionKey : @"URL for dynamic library is nil"}];
		return nil;
	}
	// Of precise lifetime, so -bytes does not park the file's bytes in the caller's autorelease
	// pool (tests/bundle_autorelease_check.py): the source's block holds them.
	NS_VALID_UNTIL_END_OF_SCOPE NSData *data =
	    [NSData dataWithContentsOfURL:url options:0 error:error];
	if (data == nil)
		return nil;
	const uint8_t *bytes = static_cast<const uint8_t *>(data.bytes);
	if (data.length < 0x58 || std::memcmp(bytes, "MTLB", 4) != 0) {
		if (error)
			*error = [NSError errorWithDomain:MTLDynamicLibraryDomain
			                             code:MTLDynamicLibraryErrorInvalidFile
			                         userInfo:@{
				                         NSLocalizedDescriptionKey :
				                             @"MTLDynamicLibrary could not be loaded as its AIR "
				                             @"slice is missing"
			                         }];
		return nil;
	}
	if (bytes[0x0a] != 2) {
		if (error)
			*error = rgfxNotDynamicError();
		return nil;
	}
	dispatch_data_t source = dispatch_data_create(data.bytes, data.length, nil, ^{
		(void)data;
	});
	id<MTLLibrary> library = [self newLibraryWithData:source error:error];
	if (library == nil)
		return nil;
	if ([(id)library isKindOfClass:[RgfxLibrary class]])
		[(RgfxLibrary *)library rgfxSetMadeFromURL:url];
	return [self newDynamicLibrary:library error:error];
}

// --- render pipelines --------------------------------------------------------

// `state`, or nil and an NSError where the host refused its create: the kext hands the create's
// reply back before the create returns, so a refusal is known here, as Metal's creators know
// theirs. A create whose descriptor equals one the device accepted for this process is posted
// without waiting (RgfxKnownPipelines.hpp): the device refuses it only where the platform cannot
// make the new state's own pipeline, which shows at its gpuResourceID and in the command buffers
// that name it (docs/graphics-kext/design.md, "Known pipeline creates").
template <typename State>
static State rgfxUnlessRefused(State state, NSError *__autoreleasing *error)
{
	if (state == nil || ![state rgfxRefused])
		return state;
	if (error)
		*error = RgfxMakeError(RgfxMetalErrorRefused, @"pipeline: the device refused the pipeline");
	return nil;
}

// The pipeline `make` makes, or nil with the refusal it answers in `error`. A refusal is logged
// with the pipeline's functions, once for each text: an app whose pipeline is refused may draw
// nothing and say nothing, and the host's log names only the pipelines the host refused.
template <typename Make>
static auto rgfxLoggingRefusal(const char *kind, std::initializer_list<id<MTLFunction>> functions,
                               NSError *__autoreleasing *error, Make make)
{
	NSError *why = nil;
	auto state = make(&why);
	if (state == nil) {
		static char site;
		NSString *text = why.localizedDescription ?: @"no reason given";
		if (rgfxLogFirst(&site, rgfxLogKindOf(text.UTF8String))) {
			NSMutableArray<NSString *> *names = [NSMutableArray array];
			for (id<MTLFunction> f : functions)
				if (f != nil)
					[names addObject:f.name ?: @"?"];
			rgfxLogLine(@"RGFX: %s pipeline of %@ refused: %@ (logged once for each reason)", kind,
			            [names componentsJoinedByString:@" and "], text);
		}
	}
	if (state == nil && error)
		*error = why;
	return state;
}

// Runs `call`, the call of an asynchronous create's handler with the pipeline `state` it made, once
// the device has compiled the pipeline, where Metal calls it: the create returned when the device had
// its answers, before the driver's last step (docs/graphics-kext/design.md, "When an asynchronous
// create's handler is called"). At once where no pipeline was made, the handler then given the
// error, and where the device cannot tell when it is compiled. Every asynchronous pipeline create
// below calls its handler so.
- (void)rgfxOnceCompiled:(nullable id)state call:(dispatch_block_t)call
{
	RgfxOnceCompiled([self rgfxPipelineAwaits], self, RgfxResourceId(state), call);
}

// Creates a render pipeline state and registers it with the device's reply reader, so
// its reflection fills when the host answers this create's seqno. Every render-pipeline
// entry point funnels through here.
- (nullable id<MTLRenderPipelineState>)
    rgfxRenderPipelineForDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                            options:(MTLPipelineOption)options
                              error:(__autoreleasing NSError **)error
{
	// MTLPipelineOptionFailOnBinaryArchiveMiss answers Metal's miss where the descriptor's
	// archives lack one of its functions' compiles; without it a miss compiles as Metal's does.
	if ((options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0) {
		NSError *miss = [RgfxBinaryArchive rgfxMissOfRenderPipeline:descriptor];
		if (miss != nil) {
			if (error)
				*error = miss;
			return nil;
		}
	}
	const auto functions = {descriptor.vertexFunction, descriptor.fragmentFunction};
	return rgfxLoggingRefusal("render", functions, error, [&](NSError *__autoreleasing *why) {
		RgfxRenderPipelineState *state =
		    [RgfxRenderPipelineState renderPipelineStateWithDescriptor:descriptor
		                                                        device:self
		                                                    serializer:[self serializer]
		                                                         known:[self knownPipelines]
		                                                         error:why];
		[state rgfxRegisterWithReplyReader:[self replyReader]];
		return rgfxUnlessRefused(state, why);
	});
}

- (id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                   error:(__autoreleasing NSError **)error
{
	return [self rgfxRenderPipelineForDescriptor:descriptor options:MTLPipelineOptionNone error:error];
}

- (id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                 options:(MTLPipelineOption)options
                              reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                   error:(__autoreleasing NSError **)error
{
	id<MTLRenderPipelineState> state = [self rgfxRenderPipelineForDescriptor:descriptor options:options error:error];
	if (reflection)
		*reflection = state != nil ? RgfxRenderPipelineReflectionOf(descriptor.vertexFunction, RgfxVertexInputOf(descriptor),
		                                                            descriptor.fragmentFunction, options)
		                           : nil;
	return state;
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:
                               (MTLNewRenderPipelineStateCompletionHandler)completionHandler
{
	descriptor = [descriptor copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLRenderPipelineState> state = [self newRenderPipelineStateWithDescriptor:descriptor
		                                                                       error:&err];
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, err);
		                  }];
	});
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:
                               (MTLNewRenderPipelineStateWithReflectionCompletionHandler)
                                   completionHandler
{
	descriptor = [descriptor copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLRenderPipelineState> state = [self rgfxRenderPipelineForDescriptor:descriptor
		                                                                 options:options
		                                                                   error:&err];
		MTLRenderPipelineReflection *reflection = nil;
		if (state != nil)
			reflection = RgfxRenderPipelineReflectionOf(descriptor.vertexFunction,
			                                            descriptor.vertexDescriptor,
			                                            descriptor.fragmentFunction, options);
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, reflection, err);
		                  }];
	});
}

// --- mesh render pipelines ---------------------------------------------------

// Every mesh render pipeline entry point funnels through here: Metal's validation first, then the
// host's feature (a host without RGFX_FEATURE_MESH_PIPELINES makes none), the archive miss, and the
// create, which always waits for its answer. Its state answers as a render pipeline's, and its
// object and mesh stages' limits as the host's platform answered them.
- (nullable id<MTLRenderPipelineState>)
    rgfxMeshRenderPipelineForDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(__autoreleasing NSError **)error
{
	[RgfxRenderPipelineState rgfxEndAtInvalidMeshDescriptor:descriptor];
	if (![self rgfxMakesMeshPipelines]) {
		RGFX_UNSUPPORTED_ERROR(error, "mesh pipelines (the host makes none)");
		return nil;
	}
	if ((options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0) {
		NSError *miss = [RgfxBinaryArchive rgfxMissOfMeshRenderPipeline:descriptor];
		if (miss != nil) {
			if (error)
				*error = miss;
			return nil;
		}
	}
	const auto functions = {descriptor.objectFunction, descriptor.meshFunction,
	                        descriptor.fragmentFunction};
	return rgfxLoggingRefusal("mesh render", functions, error, [&](NSError *__autoreleasing *why) {
		RgfxRenderPipelineState *state = [RgfxRenderPipelineState
		    meshRenderPipelineStateWithDescriptor:descriptor
		                                   device:self
		                               serializer:[self serializer]
		                          maxTotalThreads:[self maxThreadsPerThreadgroup].width
		                                    error:why];
		[state rgfxRegisterWithReplyReader:[self replyReader]];
		return rgfxUnlessRefused(state, why);
	});
}

- (id<MTLRenderPipelineState>)
    newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                                  reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                       error:(__autoreleasing NSError **)error
{
	id<MTLRenderPipelineState> state = [self rgfxMeshRenderPipelineForDescriptor:descriptor
	                                                                     options:options
	                                                                       error:error];
	if (reflection)
		*reflection = state != nil ? RgfxMeshPipelineReflectionOf(descriptor.objectFunction, descriptor.meshFunction,
		                                                          descriptor.fragmentFunction, options)
		                           : nil;
	return state;
}

- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:
                                   (MTLNewRenderPipelineStateWithReflectionCompletionHandler)
                                       completionHandler
{
	descriptor = [descriptor copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLRenderPipelineState> state = [self rgfxMeshRenderPipelineForDescriptor:descriptor
		                                                                     options:options
		                                                                       error:&err];
		MTLRenderPipelineReflection *reflection = nil;
		if (state != nil)
			reflection = RgfxMeshPipelineReflectionOf(descriptor.objectFunction,
			                                          descriptor.meshFunction,
			                                          descriptor.fragmentFunction, options);
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, reflection, err);
		                  }];
	});
}

// The forms without options that IOGPUMetalDevice and _MTLDevice implement and no header declares
// (`@32@0:8@16^@24`, `v32@0:8@16@?24`, measured with their type encodings on macOS 27's x86-64
// slice and on the guest's macOS 26): the forms with no option.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:
                                  (MTLMeshRenderPipelineDescriptor *)descriptor
                                                                 error:(__autoreleasing NSError **)error
{
	return [self rgfxMeshRenderPipelineForDescriptor:descriptor
	                                         options:MTLPipelineOptionNone
	                                           error:error];
}

- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                               completionHandler:(id)completionHandler
{
	descriptor = [descriptor copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLRenderPipelineState> state = [self rgfxMeshRenderPipelineForDescriptor:descriptor
		                                                                     options:MTLPipelineOptionNone
		                                                                       error:&err];
		[self rgfxOnceCompiled:state
		                  call:^{
			                  RgfxCallCreationHandler(completionHandler, state, err, _cmd);
		                  }];
	});
}

// --- compute pipelines -------------------------------------------------------

// Creates a compute pipeline state (from a function or a descriptor) and registers it
// with the device's reply reader so its reflection fills on the host's answer. Every
// compute-pipeline entry point funnels through one of these two.
- (nullable id<MTLComputePipelineState>)rgfxComputePipelineForFunction:(id<MTLFunction>)function
                                                               error:(__autoreleasing NSError **)error
{
	return rgfxLoggingRefusal("compute", {function}, error, [&](NSError *__autoreleasing *why) {
		RgfxComputePipelineState *state =
		    [RgfxComputePipelineState computePipelineStateWithFunction:function
		                                                        device:self
		                                                    serializer:[self serializer]
		                                                         known:[self knownPipelines]
		                                                         error:why];
		[state rgfxRegisterWithReplyReader:[self replyReader]];
		return rgfxUnlessRefused(state, why);
	});
}

- (nullable id<MTLComputePipelineState>)
    rgfxComputePipelineForDescriptor:(MTLComputePipelineDescriptor *)descriptor
                             options:(MTLPipelineOption)options
                               error:(__autoreleasing NSError **)error
{
	// As a render pipeline's (above). A pipeline of a function alone names no archive, so it
	// compiles whatever its options, as Metal's does.
	if ((options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0) {
		NSError *miss = [RgfxBinaryArchive rgfxMissOfComputePipeline:descriptor];
		if (miss != nil) {
			if (error)
				*error = miss;
			return nil;
		}
	}
	const auto functions = {descriptor.computeFunction};
	return rgfxLoggingRefusal("compute", functions, error, [&](NSError *__autoreleasing *why) {
		RgfxComputePipelineState *state =
		    [RgfxComputePipelineState computePipelineStateWithDescriptor:descriptor
		                                                          device:self
		                                                      serializer:[self serializer]
		                                                           known:[self knownPipelines]
		                                                           error:why];
		[state rgfxRegisterWithReplyReader:[self replyReader]];
		return rgfxUnlessRefused(state, why);
	});
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                            error:(__autoreleasing NSError **)error
{
	return [self rgfxComputePipelineForFunction:computeFunction error:error];
}

- (id<MTLComputePipelineState>)
    newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                options:(MTLPipelineOption)options
                             reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                  error:(__autoreleasing NSError **)error
{
	id<MTLComputePipelineState> state = [self rgfxComputePipelineForFunction:computeFunction error:error];
	if (reflection)
		*reflection = state != nil ? RgfxComputePipelineReflectionOf(computeFunction, nil, options) : nil;
	return state;
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:
                              (MTLNewComputePipelineStateCompletionHandler)completionHandler
{
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLComputePipelineState> state =
		    [self newComputePipelineStateWithFunction:computeFunction error:&err];
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, err);
		                  }];
	});
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:
                              (MTLNewComputePipelineStateWithReflectionCompletionHandler)
                                  completionHandler
{
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLComputePipelineState> state =
		    [self newComputePipelineStateWithFunction:computeFunction error:&err];
		MTLComputePipelineReflection *reflection = nil;
		if (state != nil)
			reflection = RgfxComputePipelineReflectionOf(computeFunction, nil, options);
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, reflection, err);
		                  }];
	});
}

- (id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                  options:(MTLPipelineOption)options
                               reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                    error:(__autoreleasing NSError **)error
{
	id<MTLComputePipelineState> state = [self rgfxComputePipelineForDescriptor:descriptor
	                                                                 options:options
	                                                                   error:error];
	if (reflection)
		*reflection = state != nil ? RgfxComputePipelineReflectionOf(descriptor.computeFunction,
		                                                             RgfxStageInputOf(descriptor), options)
		                           : nil;
	return state;
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:
                                (MTLNewComputePipelineStateWithReflectionCompletionHandler)
                                    completionHandler
{
	descriptor = [descriptor copy];
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLComputePipelineState> state = [self rgfxComputePipelineForDescriptor:descriptor
		                                                                  options:options
		                                                                    error:&err];
		MTLComputePipelineReflection *reflection = nil;
		if (state != nil)
			reflection = RgfxComputePipelineReflectionOf(descriptor.computeFunction,
			                                             RgfxStageInputOf(descriptor), options);
		[self rgfxOnceCompiled:state
		                  call:^{
			                  if (completionHandler)
				                  completionHandler(state, reflection, err);
		                  }];
	});
}

// The descriptor's forms without options, which the MTLDevice protocol does not declare and
// _MTLDevice implements (measured: macOS 27 Metal.framework's x86-64 slice, `@32@0:8@16^@24` and
// `v32@0:8@16@?24`). WindowServer's Core Animation makes its compute_average_luma pipeline through
// the first (measured: the x86-64 guest, macOS 26, on opening Calculator): inherited, it sent the
// create on to the base device's `compiler`, which is nil on our device, so it answered nil with
// no error and Core Animation ended WindowServer. Both answer as the options form does with no
// options. No header gives the second's handler type: it is called by its own signature
// (RgfxBlockCall.h), as the other creators below without a public form call theirs.
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:
                                   (MTLComputePipelineDescriptor *)descriptor
                                                               error:(__autoreleasing NSError **)error
{
	return [self rgfxComputePipelineForDescriptor:descriptor
	                                      options:MTLPipelineOptionNone
	                                        error:error];
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:
                                (MTLNewComputePipelineStateCompletionHandler)completionHandler
{
	descriptor = [descriptor copy];
	id handler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLComputePipelineState> state =
		    [self rgfxComputePipelineForDescriptor:descriptor
		                                   options:MTLPipelineOptionNone
		                                     error:&err];
		[self rgfxOnceCompiled:state
		                  call:^{
			                  RgfxCallCreationHandler(handler, state, err, _cmd);
		                  }];
	});
}

// The precompiled forms (measured: _MTLDevice's on macOS 27's x86-64 slice, `v48@0:8@16Q24@32@?40`
// each): the pipeline cache they take is Metal's own, which the device keeps none of, so each
// makes the pipeline as the options form does, and refuses a descriptor of any other kind.
- (void)newPrecompiledComputePipelineStateWithDescriptor:(id)descriptor
                                                 options:(MTLPipelineOption)options
                                           pipelineCache:(id)pipelineCache
                                       completionHandler:(id)completionHandler
{
	(void)pipelineCache;
	descriptor = RgfxCopyOf(descriptor);
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLComputePipelineState> state = nil;
		id reflection = nil;
		if ([descriptor isKindOfClass:[MTLComputePipelineDescriptor class]]) {
			MTLComputePipelineDescriptor *d = descriptor;
			state = [self rgfxComputePipelineForDescriptor:d options:options error:&err];
			if (state != nil)
				reflection = RgfxComputePipelineReflectionOf(d.computeFunction, RgfxStageInputOf(d), options);
		} else {
			RGFX_UNSUPPORTED_ERROR(&err, "precompiled compute pipelines of another descriptor");
		}
		[self rgfxOnceCompiled:state
		                  call:^{
			                  RgfxCallCreationHandlerWithReflection(completionHandler, state, reflection,
			                                                        err, _cmd);
		                  }];
	});
}

- (void)newPrecompiledRenderPipelineStateWithDescriptor:(id)descriptor
                                                options:(MTLPipelineOption)options
                                          pipelineCache:(id)pipelineCache
                                      completionHandler:(id)completionHandler
{
	(void)pipelineCache;
	descriptor = RgfxCopyOf(descriptor);
	completionHandler = [completionHandler copy];
	RgfxRunCreation(^{
		NSError *err = nil;
		id<MTLRenderPipelineState> state = nil;
		id reflection = nil;
		if ([descriptor isKindOfClass:[MTLRenderPipelineDescriptor class]]) {
			MTLRenderPipelineDescriptor *d = descriptor;
			state = [self rgfxRenderPipelineForDescriptor:d options:options error:&err];
			if (state != nil)
				reflection = RgfxRenderPipelineReflectionOf(d.vertexFunction, d.vertexDescriptor, d.fragmentFunction,
				                                            options);
		} else {
			RGFX_UNSUPPORTED_ERROR(&err, "precompiled render pipelines of another descriptor");
		}
		[self rgfxOnceCompiled:state
		                  call:^{
			                  RgfxCallCreationHandlerWithReflection(completionHandler, state, reflection,
			                                                        err, _cmd);
		                  }];
	});
}

// Core Image's pipeline of a link (measured: _MTLDevice's on macOS 27's x86-64 slice,
// `@40@0:8@16r^{?=BQ^{?}}24^@32`). On the M3 Max, given the functions and info Core Image links,
// it answers the pipeline of the one kernel their link makes (`ciKernelMain`, of functionType 3;
// the two pipelines' limits match), and the link's error where the link fails. Ours is the same:
// our link (above), then our pipeline of its one function.
- (id<MTLComputePipelineState>)
    newComputePipelineStateWithImageFilterFunctionsSPI:(NSArray<id<MTLFunction>> *)functions
                               imageFilterFunctionInfo:(const void *)info
                                                 error:(__autoreleasing NSError **)error
{
	id<MTLLibrary> linked = [self newLibraryWithImageFilterFunctionsSPI:functions
	                                            imageFilterFunctionInfo:info
	                                                              error:error];
	if (linked == nil)
		return nil;
	NSArray<NSString *> *names = linked.functionNames;
	if (names.count != 1) {
		RGFX_UNSUPPORTED_ERROR(error, "a Core Image link of other than one kernel");
		return nil;
	}
	return [self rgfxComputePipelineForFunction:[linked newFunctionWithName:names[0]] error:error];
}

// --- binary archives ---------------------------------------------------------

// The device's archives are its own, keyed by its architecture's name (RgfxBinaryArchive.h).
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                 error:(__autoreleasing NSError **)error
{
	return [RgfxBinaryArchive archiveWithDescriptor:descriptor
	                                         device:self
	                                   architecture:[self architecture].name ?: @""
	                                          error:error];
}

// --- argument encoders -------------------------------------------------------

// The host lays the arguments out as its platform's encoder does (ARGUMENT_LAYOUT,
// RgfxArgumentEncoder.h); nil where it answers none, as Metal answers descriptors it refuses.
- (id<MTLArgumentEncoder>)
    newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments
{
	return [RgfxArgumentEncoder encoderOfArguments:arguments
	                                        region:[self region]
	                                        device:self
	                                    serializer:[self serializer]];
}

// The encoder of the argument buffer a buffer binding describes, as both x86 Macs make one (the
// AMD 5300M and the Intel 630 under macOS 26.7.1: oracle_bundle argbuf.binding.lib, the same
// encoder as the function's own of that buffer); nil for a binding of no argument buffer, as the
// AMD answers (argbuf.binding.plain). RgfxArgumentEncoder.h says how it is laid out.
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)bufferBinding
{
	return [RgfxArgumentEncoder encoderOfBinding:bufferBinding
	                                      region:[self region]
	                                      device:self
	                                  serializer:[self serializer]];
}

// The same with the encoder's struct type answered through `structType` (measured: _MTLDevice's on
// macOS 27's x86-64 slice, `@32@0:8@16^@24`; the M3 Max answers its encoder and an
// MTLStructTypeInternal). The device has no argument reflection, so it answers nil there.
- (id<MTLArgumentEncoder>)
    newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments
                         structType:(__autoreleasing id *)structType
{
	if (structType)
		*structType = nil;
	return [self newArgumentEncoderWithArguments:arguments];
}

@end
