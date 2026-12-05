// rgfx_test_sdk_compat.hpp: the names of the macOS 27 SDK the bundle's shell tests use, declared for
// a build on an older SDK (an x86-64 Mac's Command Line Tools), as src/RgfxSdkCompat.h declares the
// bundle's own. With the macOS 27 SDK it declares nothing: the Metal names sit under the SDK's
// version, and each system call number under its own name. Imported by the tests that use them,
// after the SDK's headers.
//
// Each value is the macOS 27.2 SDK's (Xcode 27.2): the enumerators from
// Metal.framework/Headers/MTLPipeline.h (MTLForwardProgressUsage) and MTLTypes.h
// (MTLContentionRelief), the system call numbers from usr/include/sys/syscall.h. The tests
// that read these members ask the guest's Metal first (respondsToSelector:), so on an older
// release they read nothing the SDK lacks.
#ifndef RGFX_TEST_SDK_COMPAT_HPP_
#define RGFX_TEST_SDK_COMPAT_HPP_

#include <Availability.h>
#include <sys/syscall.h>

#if __MAC_OS_X_VERSION_MAX_ALLOWED < 270000
#import <Metal/Metal.h>

#import "RgfxComputePipelineState.h"
#import "RgfxSdkCompat.h"
#import "RgfxTexture.h"

enum : NSInteger {
	MTLForwardProgressUsageAutomatic = 0,
	MTLForwardProgressUsageWeak = 1,
	MTLForwardProgressUsageSIMDGroupParallel = 2,
};
typedef NSInteger MTLContentionRelief;
enum : NSInteger {
	MTLContentionReliefAutomatic = 0,
	MTLContentionReliefNone = 1,
};

@interface MTLComputePipelineDescriptor (RgfxTestSdkCompat)
@property(nonatomic) MTLContentionRelief contentionRelief;
@end

// MTLComputePipelineState's and MTLTexture's members on the 27 SDK, which the classes implement.
@interface RgfxComputePipelineState (RgfxTestSdkCompat)
@property(readonly) MTLForwardProgressUsage forwardProgressUsage;
@end
@interface RgfxTexture (RgfxTestSdkCompat)
@property(readonly) float minLOD;
@end
#endif

#ifndef SYS_fchflagsat
#define SYS_fchflagsat 214
#endif
#ifndef SYS_aio_readv
#define SYS_aio_readv 246
#endif
#ifndef SYS_aio_writev
#define SYS_aio_writev 247
#endif
#ifndef SYS_fsctlat
#define SYS_fsctlat 249
#endif
#ifndef SYS_guarded_ftruncate_np
#define SYS_guarded_ftruncate_np 352
#endif

#endif // RGFX_TEST_SDK_COMPAT_HPP_
