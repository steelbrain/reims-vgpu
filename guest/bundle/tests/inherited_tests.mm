// The device's base classes' creators: every one is answered by the device itself or is in this
// file's list of those left to the base, each with why, so a creator a new macOS adds to
// IOGPUMetalDevice or _MTLDevice shows here rather than answering nil on the guest: inherited, a
// creator builds on the base device's compiler or IOGPU objects, which the device does not have,
// and answers nil with no error (as WindowServer's luma pipeline did, which ended it).
//   inherited_tests BUNDLE   loads BUNDLE, the device's x86-64 bundle (run under Rosetta, as the
//                            guest runs it), and enumerates both base classes at run time.
// It fails on:
//   - a base-class creator the device inherits that the list does not name: a selector of either
//     base class starting with new, compile, load, alloc, functionHandle or resolve;
//   - a listed selector the device answers itself (the list would be stale);
//   - a selector the device answers that a base class also has, with another number of arguments
//     or an argument or return value of another size.
// A listed selector this macOS's base classes lack is reported, not failed: the guest's macOS can
// differ.
// It also checks the device's targetDeviceArchitecture, Metal's MTLTargetDeviceArchitecture naming
// the device's own compiler target (checkTargetDeviceArchitecture); the device's answer to
// newResidencySetWithDescriptor:error:, its error out set to nil from an error it held: the x86
// device's nil, as the x86 Macs answer (measured: macOS 26.7.1, the AMD Radeon Pro 5300M and the
// Intel UHD 630), and the arm64 device's set of its own; the refusals Metal answers at a URL before it reads it
// (checkUrlRefusals); the device's `name` from the host's GPU name, on either guest
// (checkName), the other name MPS's code gets (checkMpsName) and the other class name the OpenGL
// renderer's gets (checkGLClassName); what an arm64 guest's WindowServer is told before it records
// a screen (checkRecordingFormats); what Metal's table of formats tells MPS of the sRGB ones there
// (checkSRGBWrites); the families it answers Godot (checkGodotsFamilies); its default sample
// positions (checkSamplePositions); and that each call Metal's device ends the process at for its argument
// ends it, in a process of its own (`inherited_tests --dies CASE BUNDLE`), with SIGABRT and
// Metal's words on stderr.
#import <Foundation/Foundation.h>

#include "RgfxCaps.hpp"
#include "RgfxGLCaller.hpp"
#include "RgfxMpsCaller.hpp"
#include "reims_graphics_wire.h"

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>
#include <vector>

extern char **environ;

namespace {

// Why a base-class creator is left to the base.
constexpr const char *kCompiler =
    "the base's compiler and its thread priority, which Metal's own library routes ask on the "
    "device (the link and stitch the device takes through super); nil there";
constexpr const char *kVariants =
    "the compiler's back half: pipelines and variants of the base compiler's output, which only "
    "the base's own creators have to give";
constexpr const char *kSerialized =
    "descriptors and struct types rebuilt from serialized bytes: plain objects, of no device state";
constexpr const char *kValues =
    "plain values Metal's compiler routes make: translated compiler options, a DAG's text, an "
    "error";
constexpr const char *kDynamicLoads =
    "the dynamic libraries of a pipeline's functions, which Metal's own pipeline routes load "
    "(measured on the M3 Max: Core Image's and a source library's pipelines); the device's "
    "functions name none";
constexpr const char *kGLDrawables =
    "a GL window's drawable: the base's opens user client type 7 on the accelerator, which the "
    "kext serves over the window's surface (guest/kext/src/RgfxGLUserClients.hpp); a kext "
    "without it refuses the open, and the base answers nil";
constexpr const char *kSubAllocation =
    "sub-allocations of Metal's own command buffers' memory (measured on the M3 Max: Core Image "
    "asks the device); the device's command buffers are its own";

struct Left {
	const char *selector;
	const char *why;
};

constexpr Left kLeftToTheBase[] = {
    {"compiler", kCompiler},
    {"compilerPropagatesThreadPriority:", kCompiler},
    {"newComputePipelineWithDescriptor:variant:", kVariants},
    {"newComputePipelineWithDescriptor:variant:errorMessage:", kVariants},
    {"newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:", kVariants},
    {"newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage:", kVariants},
    {"newRenderPipelineWithDescriptor:objectVariant:meshVariant:fragmentVariant:errorMessage:",
     kVariants},
    {"newRenderPipelineWithTileDescriptor:tileVariant:errorMessage:", kVariants},
    {"newComputeVariantWithCompilerOutput:pipelineStatisticsOutput:", kVariants},
    {"newVertexVariantWithCompilerOutput:pipelineStatisticsOutput:", kVariants},
    {"newFragmentVariantWithCompilerOutput:pipelineStatisticsOutput:", kVariants},
    {"newObjectVariantWithCompilerOutput:pipelineStatisticsOutput:", kVariants},
    {"newMeshVariantWithCompilerOutput:pipelineStatisticsOutput:", kVariants},
    {"newTileVariantWithCompilerOutput:pipelineStatisticsOutput:functionType:", kVariants},
    {"newComputePipelineDescriptorWithSerializedData:deserializationContext:", kSerialized},
    {"newRenderPipelineDescriptorWithSerializedData:deserializationContext:", kSerialized},
    {"newTileRenderPipelineDescriptorWithSerializedData:deserializationContext:", kSerialized},
    {"newMeshRenderPipelineDescriptorWithSerializedData:deserializationContext:", kSerialized},
    {"newStructTypeWithSerializedData:", kSerialized},
    {"newTranslatedDriverCompilerOptions:compilerOptionsSize:", kValues},
    {"newDagStringWithGraphs:", kValues},
    {"newDynamicLibraryError:message:", kValues},
    {"newGLDrawable", kGLDrawables},
    {"loadDynamicLibrariesForComputeDescriptor:error:", kDynamicLoads},
    {"loadDynamicLibrariesForComputeDescriptor:options:error:", kDynamicLoads},
    {"loadDynamicLibrariesForFunction:insertLibraries:error:", kDynamicLoads},
    {"loadDynamicLibrariesForFunction:insertLibraries:options:error:", kDynamicLoads},
    {"loadDynamicLibrariesForFunctionDescriptor:insertLibraries:error:", kDynamicLoads},
    {"loadDynamicLibrariesForFunctionDescriptor:insertLibraries:options:error:", kDynamicLoads},
    {"loadLibrariesRecursive:dylibs:insertLibraries:options:error:", kDynamicLoads},
    {"allocBufferSubDataWithLength:options:alignment:heapIndex:bufferIndex:bufferOffset:",
     kSubAllocation},
    {"allocBufferSubDataWithLength:options:alignment:heapIndex:bufferIndex:bufferOffset:"
     "parentAddress:parentLength:",
     kSubAllocation},
};

constexpr const char *kCreatorPrefixes[] = {"new", "compile", "load", "alloc", "functionHandle",
                                            "resolve"};

int g_failures;

void fail(NSString *message)
{
	printf("FAIL: %s\n", message.UTF8String);
	g_failures++;
}

BOOL isCreator(NSString *name)
{
	for (const char *prefix : kCreatorPrefixes) {
		if ([name hasPrefix:@(prefix)])
			return YES;
	}
	return NO;
}

const Left *leftToTheBase(NSString *name)
{
	for (const Left &left : kLeftToTheBase) {
		if ([name isEqualToString:@(left.selector)])
			return &left;
	}
	return nullptr;
}

// The class's own instance methods (its categories' included), by selector name.
NSDictionary<NSString *, NSValue *> *ownMethods(Class cls)
{
	NSMutableDictionary<NSString *, NSValue *> *out = [NSMutableDictionary dictionary];
	unsigned n = 0;
	Method *ms = class_copyMethodList(cls, &n);
	for (unsigned i = 0; i < n; i++)
		out[@(sel_getName(method_getName(ms[i])))] = [NSValue valueWithPointer:ms[i]];
	free(ms);
	return out;
}

NSUInteger sizeOfType(const char *type)
{
	NSUInteger size = 0, align = 0;
	NSGetSizeAndAlignment(type, &size, &align);
	return size;
}

// Where `ours` and `base`'s signatures differ in arity or in an argument's or the return's size, a
// description of it; else nil.
NSString *signatureDifference(Method ours, Method base)
{
	NSMethodSignature *a = [NSMethodSignature signatureWithObjCTypes:method_getTypeEncoding(ours)];
	NSMethodSignature *b = [NSMethodSignature signatureWithObjCTypes:method_getTypeEncoding(base)];
	if (a.numberOfArguments != b.numberOfArguments)
		return [NSString stringWithFormat:@"%lu arguments, the base's %lu",
		                                  (unsigned long)a.numberOfArguments,
		                                  (unsigned long)b.numberOfArguments];
	if (a.methodReturnLength != b.methodReturnLength)
		return [NSString stringWithFormat:@"a return of %lu bytes, the base's %lu",
		                                  (unsigned long)a.methodReturnLength,
		                                  (unsigned long)b.methodReturnLength];
	for (NSUInteger i = 2; i < a.numberOfArguments; i++) {
		const NSUInteger sa = sizeOfType([a getArgumentTypeAtIndex:i]);
		const NSUInteger sb = sizeOfType([b getArgumentTypeAtIndex:i]);
		if (sa != sb)
			return [NSString
			    stringWithFormat:@"argument %lu of %lu bytes (%s), the base's %lu (%s)",
			                     (unsigned long)(i - 2), (unsigned long)sa,
			                     [a getArgumentTypeAtIndex:i], (unsigned long)sb,
			                     [b getArgumentTypeAtIndex:i]];
	}
	return nil;
}

// The device's newResidencySetWithDescriptor:error: sets its error out to nil, though it held an
// error, and answers as the Macs of its architecture: the x86 device nil, as the x86 Macs make no
// set, and the arm64 device a set of its own, an RgfxResidencySet, as Apple silicon makes one
// (RgfxMakesResidencySets, src/RgfxResidencySet.h). The member reads none of the device's state,
// so it is called with the class as `self`, with no device made.
void checkResidencySetAnswer(Class device)
{
	SEL sel = sel_registerName("newResidencySetWithDescriptor:error:");
	Method m = class_getInstanceMethod(device, sel);
	if (m == nullptr) {
		fail(@"the device does not answer newResidencySetWithDescriptor:error:");
		return;
	}
	NSError *sentinel = [NSError errorWithDomain:@"inherited_tests" code:1 userInfo:nil];
	NSError *error = sentinel;
	typedef id __attribute__((ns_returns_retained)) (*NewSet)(id, SEL, id, NSError **);
	id set = ((NewSet)method_getImplementation(m))((id)device, sel, nil, &error);
#if defined(__arm64__)
	const bool answered = [set isKindOfClass:objc_getClass("RgfxResidencySet")];
	NSString *want = @"an RgfxResidencySet";
#else
	const bool answered = set == nil;
	NSString *want = @"nil";
#endif
	if (!answered || error != nil)
		fail([NSString stringWithFormat:@"newResidencySetWithDescriptor:error: answers %@, error %@ (want %@, "
		                                @"the error out set to nil)",
		                                set, error == sentinel ? @"untouched" : error, want]);
}

// The device's compiler target (src/RgfxMetalDevice.mm says why): an object of Metal's own
// MTLTargetDeviceArchitecture, as each Mac's device answers, never the IOGPU base's nil, at which
// Metal's loader ends the process; cpuType 0x01005247, subType 0, driverVersion 0x10000, and
// versionCombined 0x10000, which Metal works out from the version the device sets (1.0.0). The
// member reads no device state, so it is called with the class as `self`.
void checkTargetDeviceArchitecture(Class device)
{
	SEL sel = sel_registerName("targetDeviceArchitecture");
	Method m = class_getInstanceMethod(device, sel), base = class_getInstanceMethod(class_getSuperclass(device), sel);
	if (m == nullptr || (base != nullptr && method_getImplementation(m) == method_getImplementation(base))) {
		fail(@"the device does not answer targetDeviceArchitecture itself");
		return;
	}
	id a = ((id(*)(id, SEL))method_getImplementation(m))((id)device, sel);
	if (a == nil || strcmp(object_getClassName(a), "MTLTargetDeviceArchitecture") != 0) {
		fail([NSString stringWithFormat:@"targetDeviceArchitecture answers %@, not an MTLTargetDeviceArchitecture", a]);
		return;
	}
	const uint32_t cpuType = ((uint32_t(*)(id, SEL))objc_msgSend)(a, sel_registerName("cpuType"));
	const uint32_t subType = ((uint32_t(*)(id, SEL))objc_msgSend)(a, sel_registerName("subType"));
	const uint64_t driver = ((uint64_t(*)(id, SEL))objc_msgSend)(a, sel_registerName("driverVersion"));
	const uint32_t combined = ((uint32_t(*)(id, SEL))objc_msgSend)(a, sel_registerName("versionCombined"));
	if (cpuType != 0x01005247 || subType != 0 || driver != 0x10000 || combined != 0x10000)
		fail([NSString stringWithFormat:@"targetDeviceArchitecture answers cpuType 0x%x subType 0x%x driverVersion "
		                                @"0x%llx versionCombined 0x%x (want 0x1005247 0 0x10000 0x10000)",
		                                cpuType, subType, (unsigned long long)driver, combined]);
}

// The device's `name` (src/RgfxMetalDevice.mm) from the host's GPU name in the caps it holds. On
// an x86-64 guest it is the x86-64 name (rgfxMetalNameOf, src/RgfxCaps.hpp): the host's name as it
// is where it begins with the word AMD, as an AMD GPU's name does on RADV ("AMD Radeon RX 7900 XTX
// (RADV NAVI31)") and on AMD's own driver ("AMD Radeon 780M Graphics"), and else "AMD - " and the
// name without "Intel" and "NVIDIA", "Radeon RX 580 Series" too. On an arm64 guest it is the host's
// name whole. A host that gave no name, or caps never loaded, is "AMD - reims-graphics" on x86-64
// and "reims-graphics" on arm64. The device is made with +alloc alone and never released (no init
// opens an accelerator, so its dealloc would run on a device none made), and the bundle's own
// RgfxCaps::load takes each name into its caps, which the device's `caps` gives.
void checkName(Class device, const char *bundle)
{
	using Load = bool (*)(void *caps, const RgfxDeviceInfo &info);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto load = image ? reinterpret_cast<Load>(dlsym(image, "_ZN8RgfxCaps4loadERK14RgfxDeviceInfo")) : nullptr;
	SEL nameSel = sel_registerName("name"), capsSel = sel_registerName("caps");
	if (load == nullptr || class_getInstanceMethod(device, capsSel) == nullptr) {
		fail(@"the bundle exports no RgfxCaps::load, or the device answers no caps");
		return;
	}
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	const auto nameOf = [&]() {
		NSString *name = ((NSString * (*)(id, SEL)) objc_msgSend)(d, nameSel);
		return std::string(name != nil ? name.UTF8String : "(nil)");
	};
#if defined(__x86_64__)
	const bool x86 = true;
#else
	const bool x86 = false;
#endif
	const std::string none = x86 ? "AMD - reims-graphics" : "reims-graphics";
	if (nameOf() != none)
		fail([NSString stringWithFormat:@"name with no caps loaded answers \"%s\" (want \"%s\")", nameOf().c_str(), none.c_str()]);
	const struct {
		const char *host;
		const char *x86;
	} cases[] = {
	    {"AMD Radeon RX 7900 XTX (RADV NAVI31)", "AMD Radeon RX 7900 XTX (RADV NAVI31)"},
	    {"AMD Radeon 780M Graphics (RADV PHOENIX)", "AMD Radeon 780M Graphics (RADV PHOENIX)"},
	    {"AMD Radeon 780M Graphics", "AMD Radeon 780M Graphics"},
	    {"Radeon RX 580 Series", "AMD - Radeon RX 580 Series"},
	    {"NVIDIA GeForce RTX 3090", "AMD - GeForce RTX 3090"},
	    {"Intel(R) Iris(R) Xe Graphics (RPL-P)", "AMD - Iris(R) Xe Graphics (RPL-P)"},
	    {"", nullptr},
	};
	void *caps = const_cast<void *>(((const void *(*)(id, SEL))objc_msgSend)(d, capsSel));
	for (const auto &c : cases) {
		static RgfxDeviceInfo info;
		memset(&info, 0, sizeof(info));
		info.version = RGFX_DEVICE_INFO_VERSION;
		info.name_len = static_cast<uint32_t>(strlen(c.host));
		memcpy(info.name, c.host, info.name_len);
		if (!load(caps, info)) {
			fail([NSString stringWithFormat:@"RgfxCaps::load refused a device info of \"%s\"", c.host]);
			continue;
		}
		const std::string want = !c.host[0] ? none : x86 ? c.x86 : c.host;
		if (nameOf() != want)
			fail([NSString stringWithFormat:@"name of the host's \"%s\" answers \"%s\" (want \"%s\")", c.host,
			                                nameOf().c_str(), want.c_str()]);
	}
}

// The device's default sample positions (src/RgfxMetalDevice.mm), of its own and not its base's: at
// each sample count its caps hold, Metal's (measured: the M3 Max at 1, 2 and 4 samples, the AMD
// 5300M at 8), with nothing written past them; at a count they do not hold, nothing written. The
// device is made as checkName's is.
void checkSamplePositions(Class device, const char *bundle)
{
	struct Position {
		float x, y;
	};
	using Load = bool (*)(void *caps, const RgfxDeviceInfo &info);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto load = image ? reinterpret_cast<Load>(dlsym(image, "_ZN8RgfxCaps4loadERK14RgfxDeviceInfo")) : nullptr;
	SEL ask = sel_registerName("getDefaultSamplePositions:count:");
	Method mine = class_getInstanceMethod(device, ask), base = class_getInstanceMethod(class_getSuperclass(device), ask);
	if (load == nullptr || mine == nullptr ||
	    (base != nullptr && method_getImplementation(mine) == method_getImplementation(base))) {
		fail(@"the bundle exports no RgfxCaps::load, or the device leaves getDefaultSamplePositions:count: to its base");
		return;
	}
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	void *caps = const_cast<void *>(((const void *(*)(id, SEL))objc_msgSend)(d, sel_registerName("caps")));
	const std::vector<Position> wants[] = {
	    {{0.5f, 0.5f}},
	    {{0.75f, 0.75f}, {0.25f, 0.25f}},
	    {{0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}},
	    {{0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
	     {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}},
	};
	const Position unwritten = {-1.0f, -1.0f};
	for (const bool eight : {true, false}) {
		static RgfxDeviceInfo info;
		memset(&info, 0, sizeof(info));
		info.version = RGFX_DEVICE_INFO_VERSION;
		for (int i = 0; i < 4; i++)
			info.sample_counts[i] = i < 3 || eight;
		if (!load(caps, info)) {
			fail(@"RgfxCaps::load refused a device info of sample counts");
			return;
		}
		for (NSUInteger count = 0; count <= 9; count++) {
			std::vector<Position> want, got(10, unwritten);
			for (const auto &w : wants)
				if (w.size() == count && (count < 8 || eight))
					want = w;
			want.resize(10, unwritten);
			((void (*)(id, SEL, Position *, NSUInteger))objc_msgSend)(d, ask, got.data(), count);
			for (size_t i = 0; i < got.size(); i++)
				if (got[i].x != want[i].x || got[i].y != want[i].y)
					fail([NSString stringWithFormat:@"getDefaultSamplePositions: of %lu samples answers (%g, %g) at %zu "
					                                @"(want (%g, %g))",
					                                (unsigned long)count, got[i].x, got[i].y, i, want[i].x, want[i].y]);
		}
	}
}

// The device's name for MPS's code (src/RgfxMpsCaller.hpp says why it is another): for an address in
// an image of the system's own MPS, a nested framework's and MPSGraph's among them, the host's
// name without "AMD", "Intel" and "NVIDIA"; for one in Metal, Core ML, Vision, Foundation or this
// program, what `name` answers them; and before the first release of the rule, macOS 11 (Darwin 20)
// among them, or on one not read, every caller gets that. Each is asked twice, as the second answer
// is the kept one, MPS first for half of the names and last for the others.
void checkMpsName(const char *bundle)
{
	using Load = bool (*)(void *caps, const RgfxDeviceInfo &info);
	using NameFor = NSString *(*)(const void *caps, const void *caller, int darwinMajor);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto load = image ? reinterpret_cast<Load>(dlsym(image, "_ZN8RgfxCaps4loadERK14RgfxDeviceInfo")) : nullptr;
	const auto nameFor =
	    image ? reinterpret_cast<NameFor>(dlsym(image, "_Z17rgfxDeviceNameForRK8RgfxCapsPKvi")) : nullptr;
	if (load == nullptr || nameFor == nullptr) {
		fail(@"the bundle exports no RgfxCaps::load or no rgfxDeviceNameFor");
		return;
	}
	const struct {
		const char *framework, *cls;
		bool mps;
	} callers[] = {
	    {"MetalPerformanceShaders", "MPSKernel", true},          // MPSCore's
	    {"MetalPerformanceShaders", "MPSNDArrayMatrixMultiplication", true},
	    {"MetalPerformanceShaders", "MPSMatrixMultiplication", true},
	    {"MetalPerformanceShadersGraph", "MPSGraph", true},
	    {"Metal", "MTLTextureDescriptor", false},
	    {"CoreML", "MLModel", false},
	    {"Vision", "VNRequest", false},
	    {"Foundation", "NSFileManager", false},
	};
	const struct {
		const char *host, *mps, *x86;
	} names[] = {
	    {"AMD Radeon 780M Graphics (RADV PHOENIX)", "Radeon 780M Graphics (RADV PHOENIX)", "AMD Radeon 780M Graphics (RADV PHOENIX)"},
	    {"NVIDIA GeForce RTX 3090", "GeForce RTX 3090", "AMD - GeForce RTX 3090"},
	    {"Intel(R) Iris(R) Xe Graphics (RPL-P)", "Iris(R) Xe Graphics (RPL-P)", "AMD - Iris(R) Xe Graphics (RPL-P)"},
	    {"", "reims-graphics", "AMD - reims-graphics"},
	};
	alignas(RgfxCaps) static uint8_t caps[sizeof(RgfxCaps)]; // loaded by the bundle's own code
	bool forward = true;
	for (const auto &n : names) {
		static RgfxDeviceInfo info;
		memset(&info, 0, sizeof(info));
		info.version = RGFX_DEVICE_INFO_VERSION;
		info.name_len = static_cast<uint32_t>(strlen(n.host));
		memcpy(info.name, n.host, info.name_len);
		if (!load(caps, info)) {
			fail([NSString stringWithFormat:@"RgfxCaps::load refused a device info of \"%s\"", n.host]);
			continue;
		}
#if defined(__x86_64__)
		const char *others = n.x86;
#else
		const char *others = n.host[0] ? n.host : "reims-graphics";
#endif
		const size_t count = sizeof(callers) / sizeof(callers[0]);
		for (size_t k = 0; k < 2 * count; k++) {
			const auto &c = callers[forward ? k % count : count - 1 - k % count];
			dlopen([NSString stringWithFormat:@"/System/Library/Frameworks/%s.framework/%s", c.framework, c.framework].UTF8String, RTLD_NOW);
			// An address in the class's own code, not NSObject's: past its first method's start.
			unsigned methods = 0;
			Method *own = class_copyMethodList(objc_getClass(c.cls), &methods);
			const uintptr_t code = methods > 0 ? reinterpret_cast<uintptr_t>(method_getImplementation(own[0])) : 0;
			free(own);
			for (int darwin : {0, 20, kRgfxMpsNameFirstDarwin - 1, kRgfxMpsNameFirstDarwin, 27}) {
				const char *want = c.mps && darwin >= kRgfxMpsNameFirstDarwin ? n.mps : others;
				NSString *got = code != 0 ? nameFor(caps, reinterpret_cast<const void *>(code + 4), darwin) : nil;
				if (got == nil || strcmp(got.UTF8String, want) != 0)
					fail([NSString stringWithFormat:@"the name of the host's \"%s\" for %s's code on Darwin %d answers %@ "
					                                @"(want \"%s\")",
					                                n.host, c.cls, darwin, got, want]);
			}
		}
		if (strcmp(nameFor(caps, reinterpret_cast<const void *>(&checkMpsName), 27).UTF8String, others) != 0)
			fail(@"this program's code gets MPS's name");
		forward = !forward;
	}
}

// The device's class name for the system's OpenGL renderer (src/RgfxGLCaller.hpp says why it is
// another): for an address in the renderer the class it takes AMD's settings by, where the device
// info says the host draws under GL's modes, and the device's own where it says no, as an older
// host's does; for the code of OpenGL's framework, Metal, MPS, Core Image, SkyLight and this program
// the device's own on either host. And the device's maxBufferLength for the same code: the renderer's
// the length OpenCL's largest allocation follows, the others' the host's.
void checkGLClassName(const char *bundle)
{
	using Load = bool (*)(void *caps, const RgfxDeviceInfo &info);
	using ClassNameFor = NSString *(*)(const void *caps, const void *caller, NSString *own);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto load = image ? reinterpret_cast<Load>(dlsym(image, "_ZN8RgfxCaps4loadERK14RgfxDeviceInfo")) : nullptr;
	const auto classNameFor =
	    image ? reinterpret_cast<ClassNameFor>(dlsym(image, "_Z22rgfxDeviceClassNameForRK8RgfxCapsPKvP8NSString"))
	          : nullptr;
	using LengthFor = uint64_t (*)(const void *caps, const void *caller);
	const auto lengthFor =
	    image ? reinterpret_cast<LengthFor>(dlsym(image, "_Z22rgfxMaxBufferLengthForRK8RgfxCapsPKv")) : nullptr;
	if (load == nullptr || classNameFor == nullptr || lengthFor == nullptr) {
		fail(@"the bundle exports no RgfxCaps::load, rgfxDeviceClassNameFor or rgfxMaxBufferLengthFor");
		return;
	}
	const struct {
		const char *image, *symbol;
		bool renderer;
	} callers[] = {
	    {"/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/Contents/MacOS/AppleMetalOpenGLRenderer",
	     "gldCreateContext", true},
	    {"/System/Library/Frameworks/OpenGL.framework/OpenGL", "CGLCreateContext", false},
	    {"/System/Library/Frameworks/Metal.framework/Metal", "MTLCreateSystemDefaultDevice", false},
	    {"/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders",
	     "MPSSupportsMTLDevice", false},
	    {"/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", "CGMainDisplayID", false},
	    {nullptr, nullptr, false},
	};
	alignas(RgfxCaps) static uint8_t caps[sizeof(RgfxCaps)]; // loaded by the bundle's own code
	for (const bool draws : {false, true}) {
		static RgfxDeviceInfo info;
		memset(&info, 0, sizeof(info));
		info.version = RGFX_DEVICE_INFO_VERSION;
		info.flags[kRgfxFlagSupportsGLRasterModes] = draws;
		info.sizes[kRgfxSizeMaxBufferLength] = 2ull << 30;
		info.sizes[kRgfxSizeRecommendedMaxWorkingSetSize] = 8ull << 30;
		if (!load(caps, info)) {
			fail(@"RgfxCaps::load refused a device info");
			continue;
		}
		for (const auto &c : callers) {
			void *of = c.image != nullptr ? dlopen(c.image, RTLD_NOW) : nullptr;
			const void *code = c.image == nullptr ? reinterpret_cast<const void *>(&checkGLClassName)
			                   : of != nullptr    ? dlsym(of, c.symbol)
			                                      : nullptr;
			if (code == nullptr) {
				fail([NSString stringWithFormat:@"%s has no %s", c.image, c.symbol]);
				continue;
			}
			NSString *want = c.renderer && draws ? @"BronzeMtlDevice" : @"RgfxMetalDevice";
			NSString *got = classNameFor(caps, code, @"RgfxMetalDevice");
			if (![got isEqualToString:want])
				fail([NSString stringWithFormat:@"the class name for %s's code, where the host draws GL's modes: %d, "
				                                @"answers %@ (want %@)",
				                                c.image != nullptr ? c.image : "this program", draws, got, want]);
			const uint64_t length = lengthFor(caps, code), wanted = (c.renderer ? 6ull : 2ull) << 30;
			if (length != wanted)
				fail([NSString stringWithFormat:@"maxBufferLength for %s's code answers %llu (want %llu)",
				                                c.image != nullptr ? c.image : "this program", length, wanted]);
		}
	}
}

#if defined(__arm64__)
// Whether the device tells SkyLight's code, which draws screen recordings, that it draws into the
// two-plane Y'CbCr formats, and tells no other code so (supportsYCBCRFormats12,
// src/RgfxMetalDevice.mm): told no, WindowServer ends at the first frame of a recording in one.
void checkRecordingFormats(Class device, const char *bundle)
{
	using RecordsFor = bool (*)(const void *caller);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto recordsFor =
	    image ? reinterpret_cast<RecordsFor>(dlsym(image, "_Z21rgfxRecordsInYCbCrForPKv")) : nullptr;
	if (recordsFor == nullptr) {
		fail(@"the bundle exports no rgfxRecordsInYCbCrFor");
		return;
	}
	const struct {
		const char *image, *symbol;
		bool told;
	} callers[] = {
	    {"/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", "SLSMainConnectionID", true},
	    {"/System/Library/Frameworks/QuartzCore.framework/QuartzCore", "CACurrentMediaTime", false},
	    {"/System/Library/Frameworks/CoreVideo.framework/CoreVideo", "CVMetalTextureCacheCreate", false},
	    {"/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", "CGPathCreateMutable", false},
	};
	for (const auto &c : callers) {
		void *of = dlopen(c.image, RTLD_NOW);
		const void *code = of != nullptr ? dlsym(of, c.symbol) : nullptr;
		if (code == nullptr)
			fail([NSString stringWithFormat:@"%s has no %s", c.image, c.symbol]);
		else if (recordsFor(code) != c.told)
			fail([NSString stringWithFormat:@"supportsYCBCRFormats12 for %s's code answers %d", c.image, !c.told]);
	}
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	if (((BOOL(*)(id, SEL))objc_msgSend)(d, sel_registerName("supportsYCBCRFormats12")))
		fail(@"supportsYCBCRFormats12 answers a program YES");
}
#endif

// The device's refusals at a URL that Metal answers before it reads the URL: newArchiveWithURL:error:
// a device without Metal 4's, and newBinaryLibraryWithOptions:url:error: of no option, "At least one
// option must be set.", each at every URL, nil among them (measured: macOS 26.7.1, the AMD Radeon
// Pro 5300M and the Intel UHD 630, and, of the binary library, macOS 27.0.1, the M3 Max). Neither
// member reads the device's state, so each is called with the class as `self`.
void checkUrlRefusals(Class device)
{
	NSURL *urls[] = {nil, [NSURL fileURLWithPath:@"/no/such/archive.bin"], [NSURL URLWithString:@"/no/such/archive.bin"],
	                 [NSURL URLWithString:@"http://127.0.0.1:9/archive.bin"]};
	SEL archive = sel_registerName("newArchiveWithURL:error:"),
	    binary = sel_registerName("newBinaryLibraryWithOptions:url:error:");
	Method am = class_getInstanceMethod(device, archive), bm = class_getInstanceMethod(device, binary);
	if (am == nullptr || bm == nullptr) {
		fail(@"the device does not answer newArchiveWithURL:error: or newBinaryLibraryWithOptions:url:error:");
		return;
	}
	for (NSURL *url : urls) {
		NSError *error = nil;
		id made = ((id(*)(id, SEL, NSURL *, NSError **))method_getImplementation(am))((id)device, archive, url, &error);
		if (made != nil || ![error.domain isEqualToString:@"MTLDeviceErrorDomain"] || error.code != 1 ||
		    ![error.localizedDescription isEqualToString:@"Device does not support Metal 4."])
			fail([NSString stringWithFormat:@"newArchiveWithURL:%@ answers %@, error %@ (want nil, "
			                                @"MTLDeviceErrorDomain 1, \"Device does not support Metal 4.\")",
			                                url, made, error]);
		error = nil;
		made = ((id(*)(id, SEL, NSUInteger, NSURL *, NSError **))method_getImplementation(bm))((id)device, binary, 0,
		                                                                                         url, &error);
		if (made != nil || ![error.domain isEqualToString:@"MTLBinaryArchiveDomain"] || error.code != 2 ||
		    ![error.localizedDescription isEqualToString:@"At least one option must be set."])
			fail([NSString stringWithFormat:@"newBinaryLibraryWithOptions:0 url:%@ answers %@, error %@ (want nil, "
			                                @"MTLBinaryArchiveDomain 2, \"At least one option must be set.\")",
			                                url, made, error]);
	}
}

// The exit status of a death case that raised SIGABRT: its handler exits with it, so the death
// writes no crash report.
constexpr int kAborted = 128 + SIGABRT;

// A call Metal's device ends the process at, with Metal's words on stderr: its name, and the
// member called with the class as `self` (it ends the process before it reads any of the
// device's state).
struct Death {
	const char *name;
	const char *words;
	void (*call)(Class device);
};

const Death kDeaths[] = {
    // newLibraryWithURL:error: of nil (measured: macOS 26.7.1, the AMD Radeon Pro 5300M and the
    // Intel UHD 630, and macOS 27.0.1, the M3 Max: "failed assertion `url must not be nil.'").
    {"library-of-nil-url", "-[_MTLDevice newLibraryWithURL:error:]: failed assertion `url must not be nil.'",
     [](Class device) {
	     SEL sel = sel_registerName("newLibraryWithURL:error:");
	     NSError *error = nil;
	     ((id(*)(id, SEL, NSURL *, NSError **))method_getImplementation(class_getInstanceMethod(device, sel)))(
	         (id)device, sel, nil, &error);
     }},
    // newLibraryWithFile:error: of nil (measured alike: "failed assertion `filepath must not be
    // nil.'").
    {"library-of-nil-path", "newLibraryWithFile: failed assertion `filepath must not be nil.'",
     [](Class device) {
	     SEL sel = sel_registerName("newLibraryWithFile:error:");
	     NSError *error = nil;
	     ((id(*)(id, SEL, NSString *, NSError **))method_getImplementation(class_getInstanceMethod(device, sel)))(
	         (id)device, sel, nil, &error);
     }},
};

// Runs the death case `d` in a process of its own; fails where it does not end with SIGABRT and
// its words on stderr.
void checkDies(const Death &d, const char *bundle)
{
	char self[4096];
	uint32_t size = sizeof self;
	int fds[2];
	if (_NSGetExecutablePath(self, &size) != 0 || pipe(fds) != 0) {
		fail(@"cannot run a death case");
		return;
	}
	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init(&fa);
	posix_spawn_file_actions_adddup2(&fa, fds[1], 2);
	posix_spawn_file_actions_addclose(&fa, fds[0]);
	char *args[] = {self, const_cast<char *>("--dies"), const_cast<char *>(d.name), const_cast<char *>(bundle),
	                nullptr};
	pid_t pid = 0;
	const int spawned = posix_spawn(&pid, self, &fa, nullptr, args, environ);
	posix_spawn_file_actions_destroy(&fa);
	close(fds[1]);
	std::string err;
	char chunk[512];
	ssize_t n;
	while ((n = read(fds[0], chunk, sizeof chunk)) > 0)
		err.append(chunk, static_cast<size_t>(n));
	close(fds[0]);
	int status = 0;
	if (spawned != 0 || waitpid(pid, &status, 0) != pid) {
		fail([NSString stringWithFormat:@"--dies %s did not run", d.name]);
		return;
	}
	const bool aborted = WIFEXITED(status) && WEXITSTATUS(status) == kAborted;
	if (!aborted || err.find(d.words) == std::string::npos)
		fail([NSString stringWithFormat:@"--dies %s ended with status %d, not SIGABRT with \"%s\":\n%s", d.name,
		                                status, d.words, err.c_str()]);
}

#if defined(__arm64__)
// The two XR10 formats a layer has and their _sRGB twins, in Metal's own table of formats as it
// answers `device`: whether every one of them is a format there.
bool tableHasXR10(id device)
{
	struct Entry {
		uint64_t word[32]; // Metal's is shorter; the second word is the format's capabilities
	};
	const auto entry = reinterpret_cast<Entry (*)(id, NSUInteger)>(
	    dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice"));
	if (entry == nullptr) {
		fail(@"Metal exports no MTLPixelFormatGetInfoForDevice");
		return false;
	}
	for (NSUInteger format = 552; format <= 555; format++) {
		Entry e = entry(device, format);
		if (e.word[1] == 0)
			return false;
	}
	return true;
}

// WindowServer's questions of the Apple families (rgfxAsksOfLayers, src/RgfxMetalDevice.mm), in
// this process or in one of WindowServer's name: Metal's table of formats has the XR10 formats in
// WindowServer alone, and a question that is not the table's is answered as anywhere, by the
// host's families (none here, as no caps are loaded). So a macOS whose table asks from code of
// another name fails here, where a guest would leave such a layer's window empty.
void checkLayerQuestions(Class device, bool windowServer)
{
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	const char *who = windowServer ? "WindowServer" : "an app";
	if (tableHasXR10(d) != windowServer)
		fail([NSString stringWithFormat:@"Metal's table of formats %s the XR10 formats in %s",
		                                windowServer ? "lacks" : "has", who]);
	const auto supports =
	    reinterpret_cast<BOOL (*)(id, SEL, NSInteger)>(objc_msgSend);
	for (NSInteger family = 1001; family <= 1010; family++)
		if (supports(d, sel_registerName("supportsFamily:"), family))
			fail([NSString stringWithFormat:@"%s's own question of family %ld is answered yes", who,
			                                (long)family]);
}

// What Metal's table of formats says `device` can do with `format`, the second word of its entry.
uint64_t tableSays(id device, NSUInteger format)
{
	struct Entry {
		uint64_t word[32]; // Metal's is shorter
	};
	static const auto entry = reinterpret_cast<Entry (*)(id, NSUInteger)>(
	    dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice"));
	return entry != nullptr ? entry(device, format).word[1] : 0;
}

using WritesSRGB = bool (*)(id device, const void *caps, int64_t family, const void *frame,
                            bool (*reads)(const void *));

bool isThisProgram(const void *address)
{
	Dl_info asked, here;
	return dladdr(address, &asked) != 0 && dladdr(reinterpret_cast<const void *>(&isThisProgram), &here) != 0 &&
	       asked.dli_fbase == here.dli_fbase;
}

bool isNoCode(const void *) { return false; }

} // namespace

// A device of the test's own that Metal's table asks, `device` for all but the Apple families: it
// answers as the bundle's rule does for the readers `reads` names, or, with no rule, yes to Apple1
// and Apple2, as an Apple GPU does.
@interface TableStandIn : NSObject {
@public
	id device;
	const void *caps;
	WritesSRGB rule;
	bool (*reads)(const void *);
}
@end

@implementation TableStandIn
- (BOOL)supportsFamily:(NSInteger)family
{
	if (rule == nullptr)
		return family == 1001 || family == 1002;
	return rule(device, caps, family, __builtin_frame_address(0), reads);
}
- (id)forwardingTargetForSelector:(SEL)selector
{
	return device;
}
@end

namespace {

// What Metal's table says of the 8-bit sRGB formats as MPS reads it (src/RgfxFormatTable.hpp): with
// this program in MPS's place, an Apple2 GPU's answer, that kernels write them, and of every other
// format the device's own. To other readers, or with a host that stores none, the device's own of
// every format, which is also what the device answers this program. So a macOS whose table asks from
// other code fails here, where a guest's 3D models would end Preview.
void checkSRGBWrites(Class device, const char *bundle)
{
	using Load = bool (*)(void *caps, const RgfxDeviceInfo &info);
	void *image = dlopen(bundle, RTLD_NOW | RTLD_NOLOAD);
	const auto load = image ? reinterpret_cast<Load>(dlsym(image, "_ZN8RgfxCaps4loadERK14RgfxDeviceInfo")) : nullptr;
	const auto rule = image ? reinterpret_cast<WritesSRGB>(dlsym(
	                              image, "_Z19rgfxTableWritesSRGBP11objc_objectRK8RgfxCapsxPKvPFbS5_E"))
	                        : nullptr;
	if (load == nullptr || rule == nullptr) {
		fail(@"the bundle exports no RgfxCaps::load or no rgfxTableWritesSRGB");
		return;
	}
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	void *caps = const_cast<void *>(((const void *(*)(id, SEL))objc_msgSend)(d, sel_registerName("caps")));
	TableStandIn *asked = [TableStandIn new], *apple = [TableStandIn new];
	asked->device = apple->device = d;
	asked->caps = caps;
	asked->rule = rule;
	for (const bool stores : {true, false}) {
		static RgfxDeviceInfo info;
		memset(&info, 0, sizeof(info));
		info.version = RGFX_DEVICE_INFO_VERSION;
		info.flags[kRgfxFlagStoresSRGB] = stores;
		if (!load(caps, info)) {
			fail(@"RgfxCaps::load refused a device info of the sRGB stores");
			return;
		}
		for (NSUInteger format = 1; format < 640; format++) {
			// R8, RG8, RGBA8 and BGRA8, and the two private ones that Metal keeps with them.
			const bool srgb = format == 11 || format == 31 || format == 71 || format == 81;
			const bool alike = format == 85 || format == 301;
			const uint64_t own = tableSays(d, format), apples = tableSays(apple, format);
			if (srgb && own == apples)
				fail([NSString stringWithFormat:@"Metal's table says nothing more of format %lu on Apple2", (unsigned long)format]);
			asked->reads = isThisProgram;
			const uint64_t told = tableSays(asked, format);
			if (told != (srgb && stores ? apples : own) && !(alike && stores && told == apples))
				fail([NSString stringWithFormat:@"MPS is told 0x%llx of format %lu, the host %s sRGB (the device's own "
				                                @"0x%llx, Apple2's 0x%llx)",
				                                told, (unsigned long)format, stores ? "storing" : "storing no", own, apples]);
			asked->reads = isNoCode;
			if (tableSays(asked, format) != own)
				fail([NSString stringWithFormat:@"code that is not MPS's is told more of format %lu", (unsigned long)format]);
		}
	}
}

// checkLayerQuestions in a process of WindowServer's name: this binary run again, as the device
// reads the name once.
void checkWindowServerQuestions(const char *bundle)
{
	char self[4096];
	uint32_t size = sizeof self;
	char *args[] = {self, const_cast<char *>("--window-server"), const_cast<char *>(bundle), nullptr};
	pid_t pid = 0;
	int status = 0;
	fflush(stdout);
	if (_NSGetExecutablePath(self, &size) != 0 ||
	    posix_spawn(&pid, self, nullptr, nullptr, args, environ) != 0 ||
	    waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
		fail(@"--window-server failed");
}
#endif

// What Godot's Metal renderer is told of the GPU families, and nothing else is
// (src/RgfxGodotCaller.hpp): an image with the class GodotApplication, `godot`, that asks for Apple9
// first, as the renderer does, an arm64 guest's yes to Apple1 to Apple5 and no to every other, as no
// caps are loaded; this program no to all, before the class is there and after. Where the image asks
// for Apple1 first (`library`, in a process of its own), as the ANGLE and the MoltenVK in a Godot
// build do, no to all too.
// It holds the answer until every program of an arm64 guest gets those families from the host
// (crates/reims-vgpu/src/graphics/device_info.rs): then it goes with src/RgfxGodotCaller.hpp.
void checkGodotsFamilies(Class device, const char *godot, bool library)
{
	id d = ((id(*)(id, SEL))objc_msgSend)((id)device, sel_registerName("alloc"));
	const auto ask = reinterpret_cast<BOOL (*)(id, SEL, NSInteger)>(objc_msgSend);
	const auto checkOwn = [&](const char *when) {
		for (NSInteger family : {1001, 1004, 1005, 1006, 1007})
			if (ask(d, sel_registerName("supportsFamily:"), family))
				fail([NSString stringWithFormat:@"%s Godot's class is there, this program is told yes to "
				                                @"family %ld",
				                                when, (long)family]);
	};
	checkOwn("before");
	void *image = dlopen(godot, RTLD_NOW);
	const auto asks =
	    image ? reinterpret_cast<BOOL (*)(id, NSInteger)>(dlsym(image, "godotAsksFamily")) : nullptr;
	if (asks == nullptr) {
		fail([NSString stringWithFormat:@"cannot load %s: %s", godot, dlerror()]);
		return;
	}
#if defined(__arm64__)
	const NSInteger last = library ? 0 : 1005;
#else
	const NSInteger last = 0; // an x86-64 guest's Godot runs on another renderer
#endif
	(void)asks(d, 5001); // no Apple family: it decides nothing
	for (NSInteger i = 0; i < 2 * 9; i++) {
		const NSInteger family = library ? 1001 + i % 9 : 1009 - i % 9;
		const bool told = asks(d, family);
		if (told != (family <= last))
			fail([NSString stringWithFormat:@"%s is told %s to family %ld",
			                                library ? "a library in a Godot build" : "Godot's renderer",
			                                told ? "yes" : "no", (long)family]);
	}
	for (NSInteger family : {1010, 1011, 2002, 5001, 5002})
		if (asks(d, family))
			fail([NSString stringWithFormat:@"Godot is told yes to family %ld", (long)family]);
	checkOwn("after");
}

// checkGodotsFamilies where a library in the Godot build asks: this binary run again, as the bundle
// notes what is asked first once a process.
void checkGodotsLibraries(const char *bundle, const char *godot)
{
	char self[4096];
	uint32_t size = sizeof self;
	char *args[] = {self, const_cast<char *>("--godot-library"), const_cast<char *>(bundle),
	                const_cast<char *>(godot), nullptr};
	pid_t pid = 0;
	int status = 0;
	fflush(stdout);
	if (_NSGetExecutablePath(self, &size) != 0 ||
	    posix_spawn(&pid, self, nullptr, nullptr, args, environ) != 0 ||
	    waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
		fail(@"--godot-library failed");
}

} // namespace

int main(int argc, char **argv)
{
	@autoreleasepool {
		if (argc == 4 && strcmp(argv[1], "--dies") == 0) {
			signal(SIGABRT, [](int) { _exit(kAborted); });
			Class device = dlopen(argv[3], RTLD_NOW) != nullptr ? objc_getClass("RgfxMetalDevice") : Nil;
			for (const Death &d : kDeaths)
				if (device != Nil && strcmp(argv[2], d.name) == 0)
					d.call(device);
			return 0; // it went on: the check fails
		}
		if (argc == 4 && strcmp(argv[1], "--godot-library") == 0) {
			Class device = dlopen(argv[2], RTLD_NOW) != nullptr ? objc_getClass("RgfxMetalDevice") : Nil;
			if (device == Nil)
				fail(@"--godot-library cannot load the bundle");
			else
				checkGodotsFamilies(device, argv[3], true);
			return g_failures == 0 ? 0 : 1;
		}
#if defined(__arm64__)
		if (argc == 3 && strcmp(argv[1], "--window-server") == 0) {
			setprogname("WindowServer");
			Class device = dlopen(argv[2], RTLD_NOW) != nullptr ? objc_getClass("RgfxMetalDevice") : Nil;
			if (device == Nil)
				fail(@"--window-server cannot load the bundle");
			else
				checkLayerQuestions(device, true);
			return g_failures == 0 ? 0 : 1;
		}
#endif
		if (argc != 3) {
			fprintf(stderr, "usage: inherited_tests BUNDLE GODOT_CALLER\n");
			return 2;
		}
		if (dlopen(argv[1], RTLD_NOW) == nullptr) {
			printf("FAIL: cannot load %s: %s\n", argv[1], dlerror());
			return 1;
		}
		Class device = objc_getClass("RgfxMetalDevice");
		Class bases[] = {objc_getClass("IOGPUMetalDevice"), objc_getClass("_MTLDevice")};
		if (device == Nil || bases[0] == Nil || bases[1] == Nil ||
		    class_getSuperclass(device) != bases[0] || class_getSuperclass(bases[0]) != bases[1]) {
			printf("FAIL: RgfxMetalDevice is not a subclass of IOGPUMetalDevice, of _MTLDevice\n");
			return 1;
		}
		checkTargetDeviceArchitecture(device);
		checkResidencySetAnswer(device);
		checkUrlRefusals(device);
		checkName(device, argv[1]);
		checkMpsName(argv[1]);
		checkGLClassName(argv[1]);
#if defined(__arm64__)
		checkRecordingFormats(device, argv[1]);
#endif
		checkSamplePositions(device, argv[1]);
#if defined(__arm64__)
		checkSRGBWrites(device, argv[1]);
		checkLayerQuestions(device, false);
		checkWindowServerQuestions(argv[1]);
#endif
		checkGodotsFamilies(device, argv[2], false);
		checkGodotsLibraries(argv[1], argv[2]);
		for (const Death &d : kDeaths)
			checkDies(d, argv[1]);
		NSDictionary<NSString *, NSValue *> *ours = ownMethods(device);
		NSMutableSet<NSString *> *inBase = [NSMutableSet set];
		NSUInteger creators = 0, answered = 0, left = 0;
		for (Class base : bases) {
			NSDictionary<NSString *, NSValue *> *theirs = ownMethods(base);
			for (NSString *name in [theirs.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
				[inBase addObject:name];
				NSValue *mine = ours[name];
				if (mine != nil) {
					NSString *difference =
					    signatureDifference(static_cast<Method>(mine.pointerValue),
					                        static_cast<Method>(theirs[name].pointerValue));
					if (difference != nil)
						fail([NSString stringWithFormat:@"-[RgfxMetalDevice %@] takes %@", name,
						                                difference]);
				}
				if (!isCreator(name))
					continue;
				creators++;
				if (mine != nil) {
					answered++;
					if (leftToTheBase(name) != nullptr)
						fail([NSString stringWithFormat:@"%@ is listed as left to the base, but "
						                                @"the device answers it",
						                                name]);
				} else if (leftToTheBase(name) != nullptr) {
					left++;
				} else {
					fail([NSString stringWithFormat:@"the device inherits -[%s %@] (%s): answer "
					                                @"it, or list it with why",
					                                class_getName(base), name,
					                                method_getTypeEncoding(static_cast<Method>(
					                                    theirs[name].pointerValue))]);
				}
			}
		}
		for (const Left &l : kLeftToTheBase) {
			if (![inBase containsObject:@(l.selector)])
				printf("note: %s, listed, is not in this macOS's base classes\n", l.selector);
		}
		printf("inherited_tests: %lu base-class creators: %lu answered by the device, %lu left "
		       "to the base; %d failures\n",
		       (unsigned long)creators, (unsigned long)answered, (unsigned long)left, g_failures);
		return g_failures == 0 ? 0 : 1;
	}
}
