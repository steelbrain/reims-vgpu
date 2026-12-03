/*
 * RgfxMetalDevice (UnverifiedQueries): the device's MTLDeviceSPI queries the register lists
 * %spi-unverified, answered as its IOGPU base answers them and noted (RgfxUnverifiedQueries.h).
 * Our own ObjC++.
 */

#import "RgfxMetalDevice.h"

#import "RgfxUnverifiedQueries.h"

@implementation RgfxMetalDevice (UnverifiedQueries)

// At the bundle's load, before any device is made: each query joins the device's class where the
// base answers it.
+ (void)load
{
	rgfxInstallUnverifiedQueries(self);
}

@end
