// An image as Godot's executable is to the bundle (src/RgfxGodotCaller.hpp): it holds a class named
// GodotApplication, and asks the device its families from its own code. tests/inherited_tests.mm
// loads it (checkGodotsFamilies).
#import <Foundation/Foundation.h>

#include <objc/message.h>

@interface GodotApplication : NSObject
@end
@implementation GodotApplication
@end

// No tail call, or the device would see the caller's image as the one that asks.
extern "C" __attribute__((visibility("default"), disable_tail_calls)) BOOL godotAsksFamily(id device, NSInteger family)
{
	return reinterpret_cast<BOOL (*)(id, SEL, NSInteger)>(objc_msgSend)(
	    device, sel_registerName("supportsFamily:"), family);
}
