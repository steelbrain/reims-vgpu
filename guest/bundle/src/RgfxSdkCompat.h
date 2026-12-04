// RgfxSdkCompat.h: the names of the macOS 27 SDK the bundle's ObjC++ names, declared for a build
// on an older SDK (the Xcode of a macOS 26 guest). Included ahead of every ObjC++ file by the
// Makefile (OBJCXXFLAGS' -include). With the macOS 27 SDK it declares nothing.
//
// Every use of these names is one the bundle makes only where the guest's Metal answers the
// selector (respondsToSelector:), or a member the bundle refuses (RGFX_UNSUPPORTED), so a build
// against the older SDK makes the same code; the types are the integers and classes the newer
// SDK declares them as, by width alone.
#ifndef RGFX_SDK_COMPAT_H_
#define RGFX_SDK_COMPAT_H_

#import <Metal/Metal.h>
#include <Availability.h>

#if __MAC_OS_X_VERSION_MAX_ALLOWED < 270000
typedef NSInteger MTLTensorPlaneType;
typedef NSInteger MTLForwardProgressUsage;
@class MTLTensorBufferAttachments;

@interface MTLComputePipelineDescriptor (RgfxSdkCompat)
@property(nonatomic) MTLForwardProgressUsage forwardProgressUsage;
@end

@interface MTLTextureViewDescriptor (RgfxSdkCompat)
@property(nonatomic) float minLOD;
@end
#endif

#endif // RGFX_SDK_COMPAT_H_
