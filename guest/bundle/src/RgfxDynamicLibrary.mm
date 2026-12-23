/*
 * RgfxDynamicLibrary: see RgfxDynamicLibrary.h. Our own ObjC++.
 */

#import "RgfxDynamicLibrary.h"

#import "RgfxInterop.h"
#import "RgfxLibrary.h"
#include "RgfxFiles.hpp"
#include "RgfxRingWriter.hpp"
#include "RgfxSerializer.hpp"

#include <cerrno>
#include <cstring>

namespace {

// Foundation's error for an atomic write of `path` that failed with `posix`, as this Mac's
// Foundation answers it (measured: macOS 27.0.1, beside RgfxWriteFileWhole on the same refusals:
// a folder the process may not write in, a read-only volume, a name too long, a directory at the
// path; tests/shell_tests.mm pins all but the volume against Foundation). NSCocoaErrorDomain, its write
// code for the errno, the file's path and file URL, and the POSIX error under it. A write refused
// its file in the folder (`madeFile` false) also names the folder (NSUserStringVariant "Folder",
// with which the description says "in the folder") and carries a debug description, ours in our
// own words. A rename onto a directory (EISDIR) answers what Foundation answers there: no such file
// (NSFileNoSuchFileError over ENOENT).
NSError *writeError(int posix, NSString *path, bool madeFile)
{
	if (madeFile && posix == EISDIR)
		posix = ENOENT;
	NSInteger code;
	switch (posix) {
	case ENOENT:
		code = NSFileNoSuchFileError;
		break;
	case EPERM:
	case EACCES:
		code = NSFileWriteNoPermissionError;
		break;
	case ENAMETOOLONG:
		code = NSFileWriteInvalidFileNameError;
		break;
	case EDQUOT:
	case ENOSPC:
		code = NSFileWriteOutOfSpaceError;
		break;
	case EROFS:
		code = NSFileWriteVolumeReadOnlyError;
		break;
	case EEXIST:
		code = NSFileWriteFileExistsError;
		break;
	default:
		code = NSFileWriteUnknownError;
		break;
	}
	NSMutableDictionary *info = [NSMutableDictionary dictionary];
	info[NSFilePathErrorKey] = path ?: @"";
	if (path.length > 0)
		info[NSURLErrorKey] = [NSURL fileURLWithPath:path isDirectory:NO];
	info[NSUnderlyingErrorKey] = [NSError errorWithDomain:NSPOSIXErrorDomain code:posix userInfo:nil];
	if (!madeFile) {
		info[@"NSUserStringVariant"] = @[ @"Folder" ];
		info[NSDebugDescriptionErrorKey] =
		    [NSString stringWithFormat:@"the file to write whole beside %@ could not be made: %s (errno %d)",
		                               path.lastPathComponent, strerror(posix), posix];
	}
	return [NSError errorWithDomain:NSCocoaErrorDomain code:code userInfo:info];
}

} // namespace

@implementation RgfxDynamicLibrary {
	RgfxLibrary *_library;
}

// The host drops the dynamic library as the app lets it go; a pipeline made with it keeps what it
// linked.
- (void)dealloc
{
	[self rgfxRetireThen:nullptr];
}

+ (instancetype)dynamicLibraryOfLibrary:(RgfxLibrary *)library
                                 device:(id<MTLDevice>)device
                             serializer:(RgfxSerializer *)serializer
                                 status:(uint32_t *)status
{
	*status = kRgfxNoAnswer;
	if (serializer == nullptr || library == nil)
		return nil;
	RgfxCreated created = serializer->createDynamicLibrary(library.rgfxObjId);
	if (!created.posted) {
		*status = kRgfxNoAnswer;
		return nil;
	}
	*status = created.status;
	if (created.status != RGFX_STATUS_OK)
		return nil;
	RgfxDynamicLibrary *made = [[RgfxDynamicLibrary alloc] initWithObjId:created.obj_id
	                                                               device:device
	                                                           serializer:serializer];
	if (made)
		made->_library = library;
	return made;
}

RGFX_ANSWERS(RgfxLibrary *, rgfxLibrary, _library)
RGFX_ANSWERS(dispatch_data_t, airData, [_library rgfxSource])

// --- MTLDynamicLibrary -----------------------------------------------------------------

RGFX_ANSWERS(NSString *, installName, _library.installName)

// The library's .metallib, written through a file beside `url` and a rename (RgfxWriteFileWhole,
// with the bundle's own file calls, which a sandboxed app's profile takes: RgfxFiles.hpp). A URL
// that is no file URL, or in a directory that is not there, is Metal's "Invalid URL"
// (MTLDynamicLibraryDomain 1, measured: the AMD Radeon Pro 5300M and the Intel UHD Graphics 630,
// macOS 26.7.1, oracle_fnptr), and writes nothing; another failure to write is Foundation's error
// for the write's errno (writeError).
- (BOOL)serializeToURL:(NSURL *)url error:(__autoreleasing NSError **)error
{
	auto invalid = ^BOOL(NSString *what) {
		if (error)
			*error = [NSError errorWithDomain:MTLDynamicLibraryDomain
			                             code:MTLDynamicLibraryErrorInvalidFile
			                         userInfo:@{NSLocalizedDescriptionKey : what}];
		return NO;
	};
	const char *directory = url.fileURL ? url.URLByDeletingLastPathComponent.fileSystemRepresentation : nullptr;
	if (directory == nullptr || !RgfxIsDirectory(directory))
		return invalid(@"Invalid URL");
	dispatch_data_t source = [_library rgfxSource];
	if (source == nil)
		return invalid(@"the library kept no bytes to write");
	const void *bytes = nullptr;
	size_t size = 0;
	dispatch_data_t map = dispatch_data_create_map(source, &bytes, &size);
	const char *path = url.fileSystemRepresentation;
	bool madeFile = false;
	const int failure = path != nullptr ? RgfxWriteFileWhole(path, bytes, size, &madeFile) : ENOENT;
	(void)map;
	if (failure != 0) {
		if (error)
			*error = writeError(failure, url.path, madeFile);
		return NO;
	}
	return YES;
}

// --- MTLDynamicLibrarySPI ---------------------------------------------------------------
// Members of Metal's dynamic-library SPI that the AMD 5300M's and the Intel 630's dynamic
// libraries both answer, from Metal's own _MTLDynamicLibrary (measured with respondsToSelector:,
// macOS 26.7.1, tools/oracle/oracle_spi_members.m ask); serializeToURL:options:error: is a
// forwarder (RgfxSpiForwarders.mm).

// The description Metal's dynamic library gives: the object's own description, then its label,
// its install name and the path of the file it was read from, each on a line of its own, indented
// by `indent` + 4 spaces, with "<none>" for a label or a path it has none of (measured: both x86
// Macs, of one made of a library and of one read back from its file, at indents 0 and 4, with and
// without a label).
- (NSString *)formattedDescription:(NSUInteger)indent
{
	NSString *pad = [@"\n" stringByPaddingToLength:indent + 5 withString:@" " startingAtIndex:0];
	NSString *label = self.label, *path = _library.rgfxURL.path;
	return [NSString stringWithFormat:@"%@%@label = %@ %@installName = %@ %@loadPath = %@", [super description],
	                                  pad, label ?: @"<none>", pad, self.installName, pad, path ?: @"<none>"];
}

// NO, as both x86 Macs' dynamic libraries answer (measured: macOS 26.7.1, oracle_spi_members ask
// answers): the device validates no shader.
RGFX_ANSWERS(BOOL, shaderValidationEnabled, NO)

@end
