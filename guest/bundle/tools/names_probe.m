// names_probe: which of the names the bundle uses this macOS has. It reads the lines of
// tools/guest-names.py's `list` on its standard input: "lib PATH" loads that library, "sym NAME" is
// an import, there where dlsym finds it, and "sel NAME" a selector the bundle sends, there where
// any class of the process, or its metaclass, has a method of that name. Prints "release VERSION/DARWIN"
// and each line whose name is there; makes no device and sends none of them. Run in each guest macOS
// the bundle is for: names.txt, of the folder above the bundle, is made of what it prints.
// Build (on a Mac): xcrun clang -arch x86_64 -arch arm64 -mmacosx-version-min=11.0 -fobjc-arc
//                   -framework Foundation names_probe.m -o names_probe
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <sys/utsname.h>

#if __arm64__
#define ARM "arm64:"
#else
#define ARM ""
#endif

static void addMethods(Class of, NSMutableSet<NSString *> *names)
{
	unsigned count = 0;
	Method *methods = class_copyMethodList(of, &count);
	for (unsigned i = 0; i < count; i++)
		[names addObject:@(sel_getName(method_getName(methods[i])))];
	free(methods);
}

int main(void)
{
	@autoreleasepool {
		NSData *input = [NSFileHandle.fileHandleWithStandardInput readDataToEndOfFile];
		NSString *text = [[NSString alloc] initWithData:input encoding:NSUTF8StringEncoding];
		NSArray<NSString *> *lines = [text componentsSeparatedByString:@"\n"];
		for (NSString *line in lines) {
			if ([line hasPrefix:@"lib "] && !dlopen([line substringFromIndex:4].UTF8String, RTLD_LAZY))
				fprintf(stderr, "names_probe: %s\n", dlerror());
		}
		NSMutableSet<NSString *> *methods = [NSMutableSet set];
		unsigned count = 0;
		Class *classes = objc_copyClassList(&count);
		for (unsigned i = 0; i < count; i++) {
			addMethods(classes[i], methods);
			addMethods(object_getClass(classes[i]), methods);
		}
		free(classes);
		NSOperatingSystemVersion v = NSProcessInfo.processInfo.operatingSystemVersion;
		struct utsname kernel;
		uname(&kernel);
		printf("release %s%ld.%ld.%ld/%s\n", ARM, (long)v.majorVersion, (long)v.minorVersion,
		       (long)v.patchVersion, kernel.release);
		for (NSString *line in lines) {
			if (line.length < 5)
				continue;
			NSString *name = [line substringFromIndex:4];
			// A symbol's name in the file has the underscore dlsym leaves out.
			if (([line hasPrefix:@"sym _"] && dlsym(RTLD_DEFAULT, name.UTF8String + 1)) ||
			    ([line hasPrefix:@"sel "] && [methods containsObject:name]))
				printf("%s\n", line.UTF8String);
		}
	}
	return 0;
}
