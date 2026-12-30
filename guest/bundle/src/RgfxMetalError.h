/*
 * RgfxMetalError: the reims-graphics bundle's NSError domain and a small helper for
 * the shell's refusals. The pipeline/library factories and the device category hand
 * these back where a Metal call cannot be satisfied — a missing serialiser route, a
 * create the device was not sent, or a path the shell does not implement (source
 * compilation, a default library). The shell refuses such a call rather than
 * fabricating a result, the way the host device-info answers an unsupported query.
 *
 * Our own ObjC++; no Apple private SPI.
 */

#ifndef RGFX_METAL_ERROR_H_
#define RGFX_METAL_ERROR_H_

#import <Foundation/Foundation.h>

#include <stdio.h>
#include <stdlib.h>

#include "RgfxLog.hpp"

NS_ASSUME_NONNULL_BEGIN

/// The bundle's NSError domain.
static NSErrorDomain const RgfxMetalErrorDomain = @"RgfxMetalErrorDomain";

typedef NS_ENUM(NSInteger, RgfxMetalErrorCode) {
	/// No serialiser route: the device's ring transport is not up.
	RgfxMetalErrorNoRoute = 1,
	/// The create was not sent: the device has stopped, or its control ring stayed full.
	RgfxMetalErrorNotSent = 2,
	/// The descriptor was missing a required part (e.g. a pipeline's function).
	RgfxMetalErrorInvalidDescriptor = 3,
	/// A path the shell does not implement off the host compiler (source→AIR
	/// compilation, a default library baked into the bundle).
	RgfxMetalErrorUnsupported = 4,
	/// The device's GPU refused the object (a library whose bytes it could not build).
	RgfxMetalErrorRefused = 5,
};

/// Builds an NSError in RgfxMetalErrorDomain with `code` and `message`.
static inline NSError *RgfxMakeError(RgfxMetalErrorCode code, NSString *message)
{
	return [NSError errorWithDomain:RgfxMetalErrorDomain
	                           code:code
	                       userInfo:@{NSLocalizedDescriptionKey : message}];
}

/// The error of a create the device was not sent: the kext takes none once the device has stopped,
/// none the ring has no room for, and none that can lie in no block where it is too large for the
/// ring, which RgfxKextMessage logs. `what` names what was to be made.
static inline NSError *RgfxNotSentError(NSString *what)
{
	return RgfxMakeError(
	    RgfxMetalErrorNotSent,
	    [what stringByAppendingString:@": the device took no create, as it has stopped, its ring "
	                                  @"stayed full or the create was too large"]);
}

/// Ends the process as Metal does at a failed assertion of its validation, at a call every Mac
/// ends the process at (docs/graphics-kext/dgpu-oracle.md, class 3): Metal's words, `message`
/// from `function`, on stderr as Metal writes them, then SIGABRT. So the guest dies at the call
/// it dies at on a Mac, and the host is sent nothing of it. The words go to the unified log too,
/// as a process's stderr (WindowServer's, a launchd job's) is often kept nowhere.
__attribute__((noreturn)) static inline void RgfxMetalAssertionFailed(const char *function,
                                                                      NSString *message)
{
	fprintf(stderr, "%s: failed assertion `%s'\n", function, message.UTF8String);
	rgfxLogLine(@"RGFX: %s ends the process, as Metal's validation does: %@", function, message);
	abort();
}

NS_ASSUME_NONNULL_END

#endif // RGFX_METAL_ERROR_H_
