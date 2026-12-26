/*
 * RgfxFunction: see RgfxFunction.h. Our own ObjC++; no Apple private SPI.
 */

#import "RgfxFunction.h"

#import "RgfxArgumentEncoder.h"
#import "RgfxGLFunction.h"
#import "RgfxInterop.h"
#import "RgfxLibrary.h"
#import "RgfxMetalDevice.h"
#import "RgfxUnsupported.h"

#import "RgfxMetalError.h"
#import "RgfxPipelineReflection.h"
#import "RgfxReflection.h"
#import "RgfxTexture.h"
#include "RgfxLog.hpp"

#import <objc/message.h>
#import <objc/runtime.h>

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

// Logs, the first time `cls` hands `cmd` to a shadow, that Metal's own function answered it.
void logAnsweredByShadow(Class cls, SEL cmd)
{
	// Never destroyed: any thread may ask while the process exits.
	static std::mutex &lock = *new std::mutex();
	static std::set<std::pair<Class, SEL>> &logged = *new std::set<std::pair<Class, SEL>>();
	{
		std::lock_guard<std::mutex> hold(lock);
		if (!logged.insert({cls, cmd}).second)
			return;
	}
	rgfxLogLine(@"RGFX: answered by Metal's own function: -[%s %s]", class_getName(cls), sel_getName(cmd));
}

// Logs, once per reason, that a kernel's function of OpenCL mode was not made.
void logClOnce(const std::string &why)
{
	// Never destroyed: any thread may make a function while the process exits.
	static std::mutex &lock = *new std::mutex();
	static std::set<std::string> &said = *new std::set<std::string>();
	{
		std::lock_guard<std::mutex> hold(lock);
		if (!said.insert(why).second)
			return;
	}
	rgfxLogLine(@"RGFX: an OpenCL kernel's function was not made: %s; answered nil", why.c_str());
}

NSArray<NSNumber *> *numbersOf(const std::vector<uint32_t> &values)
{
	NSMutableArray<NSNumber *> *a = [NSMutableArray arrayWithCapacity:values.size()];
	for (uint32_t v : values)
		[a addObject:@(v)];
	return a;
}

// The plugin return data of a kernel's function of OpenCL mode, as Metal answers it
// (RgfxClMode.hpp): its buffers', values', samplers' and images' indices, its entry's name and its
// reqd_work_group_size, in a binary property list.
NSData *clReturnData(const RgfxClBindings &b, const std::string &entry)
{
	NSMutableDictionary *d = [NSMutableDictionary dictionary];
	if (!b.buffers.empty())
		d[@"LinkerScript_buffer_bindings"] = numbersOf(b.buffers);
	if (!b.byValue.empty())
		d[@"LinkerScript_byVal_bindings"] = numbersOf(b.byValue);
	if (!b.samplers.empty())
		d[@"LinkerScript_sampler_bindings"] = numbersOf(b.samplers);
	if (!b.textures.empty())
		d[@"LinkerScript_texture_bindings"] = numbersOf(b.textures);
	d[@"LinkerScript_function_name"] = @(entry.c_str());
	if (b.hasWorkGroupSize)
		d[@"air.work_group_size"] = @[ @(b.workGroupSize[0]), @(b.workGroupSize[1]), @(b.workGroupSize[2]) ];
	return [NSPropertyListSerialization dataWithPropertyList:d
	                                                  format:NSPropertyListBinaryFormat_v1_0
	                                                 options:0
	                                                   error:nil];
}

// The bitcodeType of an OpenCL kernel's function, and the plugin data the GL renderer gives it
// (GLDComputeProgramRec::createKernel; measured: 32 bytes, the first u32 2, the rest 0).
constexpr uint8_t kClBitcodeType = 2;
constexpr size_t kClPluginDataLength = 32;

bool isRendererPluginData(NSData *data)
{
	// Held in a variable of precise lifetime, so -bytes does not park the caller's data in its
	// autorelease pool (tests/bundle_autorelease_check.py).
	NS_VALID_UNTIL_END_OF_SCOPE NSData *held = data;
	if (held.length != kClPluginDataLength)
		return false;
	const uint8_t *p = static_cast<const uint8_t *>(held.bytes);
	for (size_t i = 0; i < kClPluginDataLength; i++)
		if (p[i] != (i == 0 ? 2 : 0))
			return false;
	return true;
}

} // namespace

@implementation RgfxFunction {
	RgfxResource *_library; // kept alive: a pipeline made from the function names it
	NSDictionary<NSString *, MTLFunctionConstant *> *_unspecialised; // declared, with no values
	uint64_t _libraryObjId;
	std::string _name;                          // the entry point, owned
	std::vector<RgfxFunctionConstant> _constants; // specialisation constants, owned
	std::vector<uint32_t> _unvalued;              // required ones given no value (0 in _constants)
	MTLFunctionType _type;                        // the stage, from the library's table
	BOOL _haveType;
	RgfxBitCodeHash _hash;                        // the bitcode hash, from the library's table
	BOOL _haveHash;
	// The lock of the stand-in hash bitCodeHash makes. The function's own, never the object's: an
	// app may hold @synchronized(function) while another thread reads the hash (AN APP'S LOCKS,
	// tests/queue_tests.mm). A plain mutex: it is held over the hash's arithmetic alone.
	std::mutex _hashLock;
	MTLPatchType _patchType;                      // the [[patch]] type and control point
	NSInteger _patchControlPointCount;            //   count, from the library's table
	MTLFunctionOptions _options;                  // the descriptor's, where made from one
	std::string _specializedName;                 // the descriptor's, where it gave one
	BOOL _haveSpecializedName;
	id<MTLFunction> _shadow;                      // Metal's own, for Core Image's link
	MTLFunctionConstantValues *_shadowValues;     // the values it was made with, for its shadow
	std::mutex _shadowLock;                       // guards the two above, set once in use
	std::shared_ptr<const RgfxAirFunction> _air;  // its arguments, from the library's bitcode
	std::shared_ptr<const RgfxAirVisible> _visible; // its signature, where it is a visible one
	std::once_flag _reflected;                      // the two below, made once from _visible
	id _returnType;                                 // what -returnType answers
	NSArray *_arguments;                            // what -arguments and -bindings answer
	BOOL _reflectedHere;                            // whether the two above are the answers
	std::shared_ptr<const RgfxClBindings> _cl;      // a kernel's function of OpenCL mode's
	NSData *_pluginData;                            //   bindings, and its plugin data
	std::mutex _relocationsLock;                    // guards _relocations
	NSArray *_relocations;                          // what -relocations answers, as set
	std::vector<RgfxStageAttributeDecl> _declaredAttributes; // its entry's, from its library
	BOOL _haveDeclaredAttributes;                            //   (set before it is vended)
	std::once_flag _attributesMade;                          // _attributes, made once
	NSArray *_attributes;                                    // what the two getters answer
}

+ (instancetype)functionWithLibrary:(RgfxResource *)library
                               name:(NSString *)name
                          constants:(const RgfxFunctionConstant *)constants
                              count:(uint32_t)count
                             device:(id<MTLDevice>)device
                         serializer:(RgfxSerializer *)serializer
{
	return [[RgfxFunction alloc] initWithLibrary:library
	                                        name:name
	                                   constants:constants
	                                       count:count
	                                      device:device
	                                  serializer:serializer];
}

- (instancetype)initWithLibrary:(RgfxResource *)library
                           name:(NSString *)name
                      constants:(const RgfxFunctionConstant *)constants
                          count:(uint32_t)count
                         device:(id<MTLDevice>)device
                     serializer:(RgfxSerializer *)serializer
{
	if (name == nil) {
		return nil;
	}
	// A function has no host handle of its own: it is named by the library objId
	// and entry point. RGFX_OBJ_NONE (0) is the base objId ("0 names no object").
	self = [super initWithObjId:RGFX_OBJ_NONE device:device serializer:serializer];
	if (self) {
		_library = library;
		_libraryObjId = library != nil ? library.rgfxObjId : RGFX_OBJ_NONE;
		_name = name.UTF8String ? name.UTF8String : "";
		_patchType = MTLPatchTypeNone;
		_patchControlPointCount = -1;
		if (count && constants) {
			_constants.assign(constants, constants + count);
		}
	}
	return self;
}

RGFX_ANSWERS(uint64_t, rgfxLibraryObjId, _libraryObjId)
RGFX_ANSWERS(const char *, rgfxEntryPointUTF8, _name.c_str())
RGFX_ANSWERS(const RgfxFunctionConstant *, rgfxConstants,
             _constants.empty() ? nullptr : _constants.data())
RGFX_ANSWERS(uint32_t, rgfxConstantCount, static_cast<uint32_t>(_constants.size()))

- (void)rgfxSetUnvaluedConstants:(const std::vector<uint32_t> &)indices
{
	_unvalued = indices;
}

- (std::vector<RgfxFunctionConstant>)rgfxValuedConstants
{
	std::vector<RgfxFunctionConstant> out;
	out.reserve(_constants.size());
	for (const RgfxFunctionConstant &k : _constants)
		if (std::find(_unvalued.begin(), _unvalued.end(), k.index) == _unvalued.end())
			out.push_back(k);
	return out;
}

- (void)rgfxSetFunctionType:(MTLFunctionType)type
{
	_type = type;
	_haveType = YES;
}

RGFX_ANSWERS(BOOL, rgfxFunctionTypeKnown, _haveType)

- (void)rgfxSetPatchType:(MTLPatchType)type controlPointCount:(NSInteger)count
{
	_patchType = type;
	_patchControlPointCount = count;
}

- (void)rgfxSetBitCodeHash:(const uint8_t *)hash
{
	std::memcpy(_hash.bytes, hash, sizeof(_hash.bytes));
	_haveHash = YES;
}

// The entry's HASH tag. A function whose library gave none (one with no function table) has no
// bitcode of its own here, so it answers a stand-in no other function shares, as callers key
// their pipelines by it: the SHA-256 of "rgfx-function-v1", its library's id and its name.
- (const RgfxBitCodeHash *)bitCodeHash
{
	std::lock_guard<std::mutex> hold(_hashLock);
	if (!_haveHash) {
		static const char kPrefix[] = "rgfx-function-v1";
		CC_SHA256_CTX ctx;
		CC_SHA256_Init(&ctx);
		CC_SHA256_Update(&ctx, kPrefix, sizeof(kPrefix) - 1);
		CC_SHA256_Update(&ctx, &_libraryObjId, sizeof(_libraryObjId));
		CC_SHA256_Update(&ctx, _name.data(), static_cast<CC_LONG>(_name.size()));
		CC_SHA256_Final(_hash.bytes, &ctx);
		_haveHash = YES;
	}
	return &_hash;
}

- (void)rgfxSetUnspecialisedConstants:(NSDictionary<NSString *, MTLFunctionConstant *> *)declared
{
	_unspecialised = declared.count ? [declared copy] : nil;
}

RGFX_ANSWERS(BOOL, rgfxUnspecialised, _unspecialised != nil)

// Metal's validation ends the process at a pipeline of such a function, a required constant's
// or an optional one's, with these words, on the AMD 5300M, the Intel 630 and the M3 Max alike:
// compute (by a function, by a descriptor and at a binary archive's add of one), render (its
// vertex and its fragment function) and mesh, in validateWithDevice: at the line each names
// (oracle_aborts kernel.*, render.*, mesh.mesh and archive.kernel, dgpu-oracle.md Q52). A tile
// pipeline's is not measured, and ends the process in its descriptor's words.
+ (void)rgfxEndAtUnspecialised:(id<MTLFunction>)function
                          role:(NSString *)role
                      pipeline:(NSString *)pipeline
                        device:(id<MTLDevice>)device
{
	if (![(id)function isKindOfClass:[RgfxFunction class]] ||
	    ![(RgfxFunction *)function rgfxUnspecialised])
		return;
	const bool apple = rgfxAppleGPU(device);
	const char *where = "validateWithDevice";
	if ([pipeline isEqualToString:@"Compute"])
		where = apple ? "validateWithDevice:1623" : "validateWithDevice:1530";
	else if ([pipeline isEqualToString:@"Render"])
		where = apple ? "validateWithDevice:5101" : "validateWithDevice:5044";
	else if ([pipeline isEqualToString:@"Mesh Render"])
		where = apple ? "validateWithDevice:1956" : "validateWithDevice:1884";
	RgfxMetalAssertionFailed(
	    where, [NSString stringWithFormat:@"%@ Pipeline Descriptor Validation\n%@ %@ cannot be used "
	                                      @"to build a pipeline state. Use "
	                                      @"newFunctionWithName:constantValues:... to get the "
	                                      @"specialized function\n",
	                                      pipeline, role, function.name]);
}

// --- MTLFunction -------------------------------------------------------------

- (NSString *)name
{
	if (_haveSpecializedName)
		return [NSString stringWithUTF8String:_specializedName.c_str()];
	return [NSString stringWithUTF8String:_name.c_str()];
}

- (MTLFunctionType)functionType
{
	if (_haveType)
		return _type; // the .metallib's TYPE tag, or its library's shadow's answer
	// A function of a library whose function list did not read and that has no shadow to ask
	// (RgfxLibrary): nothing on the guest tells its stage, and a pipeline create names the
	// function by its place in the descriptor, so this answers Vertex.
	return MTLFunctionTypeVertex;
}

- (NSDictionary<NSString *, MTLFunctionConstant *> *)functionConstantsDictionary
{
	// The constants the library's table declares, for a function made with no values; none
	// for one specialised by values, as Metal answers (measured: macOS 27 Metal).
	return _unspecialised ?: @{};
}

- (void)rgfxSetDeclaredStageAttributes:(const std::vector<RgfxStageAttributeDecl> &)attributes
{
	_declaredAttributes = attributes;
	_haveDeclaredAttributes = YES;
}

- (BOOL)rgfxDeclaredStageAttributes:(std::vector<RgfxStageAttributeDecl> &)out
{
	out = _declaredAttributes;
	return _haveDeclaredAttributes;
}

// The function's stage input attributes, made once (RgfxStageAttributesOf).
- (NSArray *)rgfxStageAttributes
{
	std::call_once(_attributesMade, [self] { _attributes = RgfxStageAttributesOf(self); });
	return _attributes;
}

// A vertex function's stage input attributes, and a kernel's, as Metal's function answers them: a
// vertex function answers the same objects for both getters, a kernel answers its own for
// stageInputAttributes and nil for vertexAttributes, and a fragment function nil for both
// (measured: tools/oracle/oracle_fnreflect, the AMD 5300M and the Intel 630 on macOS 26.7.1 and the
// M3 Max on macOS 27.0.1).
RGFX_ANSWERS(NSArray<MTLVertexAttribute *> *, vertexAttributes,
             self.functionType == MTLFunctionTypeVertex ? [self rgfxStageAttributes] : nil)

- (NSArray<MTLAttribute *> *)stageInputAttributes
{
	const MTLFunctionType type = self.functionType;
	return type == MTLFunctionTypeVertex || type == MTLFunctionTypeKernel ? [self rgfxStageAttributes] : nil;
}

// The MTLFunction SPI reflectionWithOptions:, which the system's GL renderer sends each kernel of
// an OpenCL program it builds (with options 3, reading the arguments'
// access, type, dataTypeDescription's isConstantBuffer and bufferDataSize):
// the function's arguments, as a pipeline's reflection of it lists them, in Metal's
// MTLFunctionReflectionInternal (RgfxFunctionReflectionOf). Metal's answers one for options 0, 1
// and 3 alike (measured: macOS 26.7.1, the AMD 5300M and the Intel 630), whose contents for 0 and
// 1 were not compared: the answer is the same for every value. nil, logged, where it is not made.
- (id)reflectionWithOptions:(NSUInteger)options
{
	return RgfxFunctionReflectionOf(self);
}

RGFX_ANSWERS(MTLPatchType, patchType, _patchType)
RGFX_ANSWERS(NSInteger, patchControlPointCount, _patchControlPointCount)
RGFX_ANSWERS(MTLFunctionOptions, options, _options)

- (void)rgfxSetOptions:(MTLFunctionOptions)options
{
	_options = options;
}

// Metal's function keeps what it is given, and answers it from options (measured: macOS 27).
- (void)setOptions:(MTLFunctionOptions)options
{
	_options = options;
}

- (void)rgfxSetSpecializedName:(NSString *)specializedName
{
	_specializedName = specializedName.UTF8String ? specializedName.UTF8String : "";
	_haveSpecializedName = YES;
}

RGFX_ANSWERS(const char *, rgfxSpecializedNameUTF8,
             _haveSpecializedName ? _specializedName.c_str() : nullptr)

- (void)rgfxSetShadow:(id<MTLFunction>)shadow
{
	std::lock_guard<std::mutex> hold(_shadowLock);
	_shadow = shadow;
}

- (id<MTLFunction>)rgfxShadow
{
	std::lock_guard<std::mutex> hold(_shadowLock);
	return _shadow;
}

- (void)rgfxSetShadowConstantValues:(MTLFunctionConstantValues *)values
{
	std::lock_guard<std::mutex> hold(_shadowLock);
	_shadowValues = [values copy];
}

// The shadow of a function made with constant values or a specialized name is Metal's own
// function of the same descriptor: its stitch finds a function by the name a graph's node gives,
// the specialized one where there is one, and links the specialised body. The descriptor carries
// no options and no archives, as the stitch over the shadows carries none
// (RgfxStitchOverShadows): Metal reads the shadows' AIR alone.
- (id<MTLFunction>)rgfxShadowOrMake
{
	std::lock_guard<std::mutex> hold(_shadowLock);
	if (_shadow != nil || ![_library isKindOfClass:[RgfxLibrary class]])
		return _shadow;
	id<MTLLibrary> metal = [(RgfxLibrary *)_library rgfxShadow];
	if (metal == nil)
		return nil;
	NSString *entry = [NSString stringWithUTF8String:_name.c_str()];
	if (_constants.empty() && _shadowValues == nil && !_haveSpecializedName) {
		_shadow = [metal newFunctionWithName:entry];
		return _shadow;
	}
	if (!_constants.empty() && _shadowValues == nil)
		return nil; // specialised by values this function does not hold: no shadow, not a wrong one
	MTLFunctionDescriptor *d = [MTLFunctionDescriptor functionDescriptor];
	d.name = entry;
	// Only values there are: macOS 11's setter ends the process on nil ("constantValues must not be
	// nil."), and a function with a specialized name alone has none.
	if (_shadowValues != nil)
		d.constantValues = _shadowValues;
	if (_haveSpecializedName)
		d.specializedName = [NSString stringWithUTF8String:_specializedName.c_str()];
	NSError *error = nil;
	_shadow = [metal newFunctionWithDescriptor:d error:&error];
	if (_shadow == nil) {
		static std::once_flag logged;
		std::call_once(logged, [&] {
			rgfxLogLine(@"RGFX: %s: Metal's own library made no function of its constant values: %@ "
			            @"(logged once a process)",
			            _name.c_str(), error.localizedDescription);
		});
	}
	return _shadow;
}

// The shadow's answer to `cmd`, Metal's own function's of the same entry point, logged once per
// class as forwarded selectors are; nil, logged, where there is none to ask.
- (id)rgfxShadowAnswer:(SEL)cmd
{
	id<MTLFunction> shadow = [self rgfxShadowOrMake];
	if (![shadow respondsToSelector:cmd]) {
		RgfxLogUnsupported([self class], cmd,
		                   "no function of Metal's own answers it (one of a library Metal's own "
		                   "does not hold, or that Metal's own library made none of)");
		return nil;
	}
	logAnsweredByShadow([self class], cmd);
	return ((id (*)(id, SEL))objc_msgSend)(shadow, cmd);
}

// The shadow's answer to `cmd`, a member answering an integer, as rgfxShadowAnswer: asks one
// answering an object; 0, logged, where there is none to ask.
- (uint64_t)rgfxShadowScalar:(SEL)cmd
{
	id<MTLFunction> shadow = [self rgfxShadowOrMake];
	if (![shadow respondsToSelector:cmd]) {
		RgfxLogUnsupported([self class], cmd,
		                   "no function of Metal's own answers it (one of a library Metal's own "
		                   "does not hold, or that Metal's own library made none of)");
		return 0;
	}
	logAnsweredByShadow([self class], cmd);
	return ((uint64_t (*)(id, SEL))objc_msgSend)(shadow, cmd);
}

// --- MTLFunctionSPI, as Metal's own function answers it -----------------------------------
// Core Image and MPS read these. Metal's answers depend on the function (measured: macOS 27):
// nil arguments, imported libraries and return type for a plain library function, the bindings
// and the type of a stitchable one, the declared constants of one made with no values for them,
// and the function's AIR as its bitcode data. The shadow, Metal's own function of the same entry
// point, answers them here, but a visible function's reflection, which Metal makes with its
// device's compiler (RgfxReflection.h): Metal's own function on our device has none, and answers
// nil.

// A visible function's reflection, made once from its signature: false where Metal's own
// function answers it (no signature read, or none Metal's classes could be made of, logged once a
// process).
- (BOOL)rgfxReflected
{
	std::call_once(_reflected, [self] {
		if (_visible == nullptr || _visible->signature == RgfxAirVisible::Signature::Unknown)
			return;
		if (_visible->signature == RgfxAirVisible::Signature::None) {
			// A visible function that is not stitchable (measured: macOS 27, M3 Max; macOS 26.7.1,
			// AMD Radeon Pro 5300M).
			_arguments = @[];
			_reflectedHere = YES;
			return;
		}
		NSString *why = nil;
		id returnType = nil;
		NSArray *arguments = nil;
		if (!rgfxStitchableReflection(*_visible, &returnType, &arguments, &why)) {
			static std::once_flag logged;
			std::call_once(logged, [&] {
				rgfxLogLine(@"RGFX: %s: no reflection made (%@): Metal's own function answers it (logged "
				            @"once a process)",
				            _name.c_str(), why);
			});
			return;
		}
		_returnType = returnType;
		_arguments = arguments;
		_reflectedHere = YES;
	});
	return _reflectedHere;
}

RGFX_ANSWERS(NSArray *, arguments, [self rgfxReflected] ? _arguments : [self rgfxShadowAnswer:_cmd])

// The same object as -arguments (measured, as -arguments).
RGFX_ANSWERS(NSArray *, bindings, [self rgfxReflected] ? _arguments : [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(NSArray *, importedLibraries, [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(id, returnType, [self rgfxReflected] ? _returnType : [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(id, bitcodeData, [self rgfxShadowAnswer:_cmd])

// What Metal's own function reads from its library for its tools: the source file and line of the
// entry point and the path of the library's unpacked sources (from a library built with them),
// its debug instrumentation, the symbols it imports and the type of the render target array index
// a vertex function writes (0 where it writes none). The shadow answers each, Metal's own function
// of the same entry point over the same bytes (measured: M3 Max, macOS 27, nil and 0 for a function
// of a library built without them).
RGFX_ANSWERS(id, filePath, [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(id, unpackedFilePath, [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(id, debugInstrumentationData, [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(id, importedSymbols, [self rgfxShadowAnswer:_cmd])
RGFX_ANSWERS(NSInteger, lineNumber, static_cast<NSInteger>([self rgfxShadowScalar:_cmd]))
RGFX_ANSWERS(NSUInteger, renderTargetArrayIndexType,
             static_cast<NSUInteger>([self rgfxShadowScalar:_cmd]))

// The relocations a link applies to the function: nil until set, then the array set itself, as
// Metal's function keeps it (measured: M3 Max, macOS 27).
- (NSArray *)relocations
{
	std::lock_guard<std::mutex> hold(_relocationsLock);
	return _relocations;
}

- (void)setRelocations:(NSArray *)relocations
{
	std::lock_guard<std::mutex> hold(_relocationsLock);
	_relocations = relocations;
}

// Metal's base function ends the process here, a failure Metal reports ("Driver needs to override
// this"; _MTLFunction, macOS 27.0.1), which neither x86 Mac's function overrides:
// a fresh one of the AMD 5300M's and of the Intel 630's ends the process at it (measured, macOS
// 26.7.1, oracle_spi_members answers). So does this.
- (id)functionHandle
{
	RgfxMetalAssertionFailed("-[_MTLFunction functionHandle]", @"Driver needs to override this");
}

// Metal answers nil for a function specialised by values (measured).
- (NSArray *)functionConstants
{
	if (!_constants.empty())
		return nil;
	return [self rgfxShadowAnswer:_cmd];
}

// Metal answers nil for every function, one made of a descriptor with plugin data too (measured):
// its setPluginData: ends the process. A kernel's function of OpenCL mode holds the plugin data it
// was made with (measured: macOS 26.7.1, newFunctionWithPluginData:bitcodeType:).
RGFX_ANSWERS(id, pluginData, _pluginData)

- (id<MTLFunction>)newFunctionWithPluginData:(NSData *)pluginData bitcodeType:(uint8_t)bitcodeType
{
	if (bitcodeType != kClBitcodeType || !isRendererPluginData(pluginData)) {
		logClOnce("its plugin data or bitcodeType is not the GL renderer's");
		return nil;
	}
	id device = self.device;
	if (![device respondsToSelector:@selector(rgfxMakesOpenCLModePipelines)] ||
	    ![(RgfxMetalDevice *)device rgfxMakesOpenCLModePipelines]) {
		logClOnce("the host makes no pipeline of OpenCL mode");
		return nil;
	}
	if (![_library isKindOfClass:[RgfxLibrary class]]) {
		logClOnce("its library is not the device's");
		return nil;
	}
	RgfxLibrary *library = (RgfxLibrary *)_library;
	std::shared_ptr<const RgfxAirEntries> module = [library rgfxAirEntryNamed:_name];
	const RgfxAirEntry *entry = nullptr;
	if (module != nullptr)
		for (const RgfxAirEntry &e : module->entries)
			if (e.name == _name)
				entry = &e;
	if (entry == nullptr) {
		logClOnce("its AIR names no entry " + _name);
		return nil;
	}
	RgfxClBindings bindings;
	std::string why;
	if (!RgfxClBindingsOf(*entry, bindings, why)) {
		logClOnce(why);
		return nil;
	}
	id<MTLFunction> variant = [library newFunctionWithName:@(_name.c_str())];
	if (![(id)variant isKindOfClass:[RgfxFunction class]]) {
		logClOnce("its library has no function " + _name);
		return nil;
	}
	[(RgfxFunction *)variant rgfxSetClBindings:std::make_shared<const RgfxClBindings>(bindings)
	                                pluginData:[pluginData copy]];
	RgfxGLSetPluginReturnData(variant, clReturnData(bindings, _name));
	return variant;
}

- (void)rgfxSetClBindings:(std::shared_ptr<const RgfxClBindings>)bindings pluginData:(NSData *)pluginData
{
	_cl = std::move(bindings);
	_pluginData = pluginData;
}

RGFX_ANSWERS(std::shared_ptr<const RgfxClBindings>, rgfxClBindings, _cl)

// Metal's function aborts here, for any argument, nil too (measured: macOS 27), and so does ours.
- (void)setPluginData:(id)pluginData
{
	rgfxLogDeathLine(@"RGFX: -[%s setPluginData:] ends the process, as Metal's function does",
	            class_getName([self class]));
	abort();
}

// What this class does not implement goes to the shadow, Metal's own function of the same entry
// point, where it answers it (rgfxSetShadow:); nothing else answers in its place.
- (id)forwardingTargetForSelector:(SEL)aSelector
{
	id<MTLFunction> shadow = [self rgfxShadow];
	if (shadow != nil && [shadow respondsToSelector:aSelector]) {
		logAnsweredByShadow([self class], aSelector);
		return shadow;
	}
	return [super forwardingTargetForSelector:aSelector];
}

- (BOOL)respondsToSelector:(SEL)aSelector
{
	if ([super respondsToSelector:aSelector])
		return YES;
	id<MTLFunction> shadow = [self rgfxShadow];
	return shadow != nil && [shadow respondsToSelector:aSelector];
}

RGFX_ANSWERS(RgfxResource *, rgfxLibrary, _library)

- (void)rgfxSetAirFunction:(std::shared_ptr<const RgfxAirFunction>)air
{
	_air = std::move(air);
}

RGFX_ANSWERS(std::shared_ptr<const RgfxAirFunction>, rgfxAirFunction, _air)

- (void)rgfxSetAirVisible:(std::shared_ptr<const RgfxAirVisible>)visible
{
	_visible = std::move(visible);
}

// The host lays out the argument buffer the function takes at `bufferIndex` from the library's
// function (ARGUMENT_LAYOUT, RgfxArgumentEncoder.h); nil where it takes none there.
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
{
	id<MTLDevice> device = self.device;
	RgfxRegion *region = [device conformsToProtocol:@protocol(RgfxRegionHolder)]
	                         ? [(id<RgfxRegionHolder>)device region]
	                         : nullptr;
	return [RgfxArgumentEncoder encoderOfFunction:self
	                                  bufferIndex:bufferIndex
	                                       region:region
	                                       device:device
	                                   serializer:[self serializer]];
}

// The encoder with the buffer's reflection: the binding of that buffer index, an
// MTLBufferBindingInternal, as a pipeline of the function reflects it, its argument buffer's
// arrays of stride 0 where the library's reflection gives them their element's size (measured:
// oracle_bundle argbuf.reflection against argbuf.binding and argbuf.binding.lib, the AMD 5300M and
// the Intel 630 under macOS 26.7.1 and the M3 Max under macOS 27.0.1 alike). Built from the
// function's AIR as its pipelines' reflection is (RgfxStageReflectionOf); the library's binding,
// Metal's own over the same bytes, where that is not made; nil, logged, where the library keeps no
// source to reflect either.
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument *)reflection
{
	id<MTLArgumentEncoder> encoder = [self newArgumentEncoderWithBufferIndex:bufferIndex];
	if (reflection)
		*reflection = encoder != nil ? [self rgfxArgumentOfBufferAtIndex:bufferIndex] : nil;
	return encoder;
}

- (MTLArgument *)rgfxArgumentOfBufferAtIndex:(NSUInteger)bufferIndex
{
	RgfxStageReflection stage;
	NSString *why = nil;
	if (RgfxStageReflectionOf(self, @"stageInBuffer", {}, stage, &why)) {
		for (NSArray *list : {stage.bindings, stage.programScope}) {
			for (id binding in list) {
				if ([binding isKindOfClass:[MTLArgument class]] &&
				    ((MTLArgument *)binding).type == MTLArgumentTypeBuffer &&
				    ((MTLArgument *)binding).index == bufferIndex)
					return (MTLArgument *)binding;
			}
		}
	}
	RgfxResource *library = [self rgfxLibrary];
	const char *entry = [self rgfxEntryPointUTF8];
	NSString *name = entry != nullptr ? @(entry) : nil;
	if (name != nil && [library respondsToSelector:@selector(reflectionForFunctionWithName:)]) {
		MTLFunctionReflection *reflection =
		    [(id<MTLLibrary>)library reflectionForFunctionWithName:name];
		for (id<MTLBinding> binding in reflection.bindings) {
			if (binding.type == MTLBindingTypeBuffer && binding.index == bufferIndex &&
			    [(id)binding isKindOfClass:[MTLArgument class]])
				return (MTLArgument *)binding;
		}
	}
	RGFX_UNSUPPORTED("an argument buffer's reflection, where the function's library has none");
	return nil;
}

@end

RgfxLinkedFunctionRef RgfxLinkedFunctionRefOf(RgfxFunction *function, uint32_t list,
                                              const char *group)
{
	RgfxLinkedFunctionRef r = {};
	r.function.library = function.rgfxLibraryObjId;
	r.function.entry_point = [function rgfxEntryPointUTF8];
	r.function.constants = [function rgfxConstants];
	r.function.constant_count = [function rgfxConstantCount];
	r.list = list;
	r.options = static_cast<uint32_t>(function.options);
	r.group = group;
	r.specialized_name = [function rgfxSpecializedNameUTF8];
	return r;
}

// `linked`'s private functions, nil on macOS 11, whose MTLLinkedFunctions has none.
static NSArray<id<MTLFunction>> *privateFunctionsOf(MTLLinkedFunctions *linked)
{
	return [linked respondsToSelector:@selector(privateFunctions)] ? linked.privateFunctions : nil;
}

id<MTLFunction> RgfxCollectLinkedFunctions(MTLLinkedFunctions *linked, RgfxLinkedFunctionList &out)
{
	if (linked == nil)
		return nil;
	auto add = [&](NSArray<id<MTLFunction>> *functions, uint32_t list,
	               const char *group) -> id<MTLFunction> {
		for (id<MTLFunction> fn in functions) {
			if (![(id)fn isKindOfClass:[RgfxFunction class]])
				return fn;
			out.refs.push_back(RgfxLinkedFunctionRefOf((RgfxFunction *)fn, list, group));
		}
		return nil;
	};
	if (id<MTLFunction> foreign = add(linked.functions, RGFX_LINKED_FUNCTIONS, nullptr))
		return foreign;
	if (id<MTLFunction> foreign = add(linked.binaryFunctions, RGFX_LINKED_BINARY_FUNCTIONS, nullptr))
		return foreign;
	NSDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups = linked.groups;
	for (NSString *name in [groups.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
		out.groups.emplace_back(name.UTF8String != nullptr ? name.UTF8String : "");
		if (id<MTLFunction> foreign = add(groups[name], RGFX_LINKED_GROUP, out.groups.back().c_str()))
			return foreign;
	}
	return add(privateFunctionsOf(linked), RGFX_LINKED_PRIVATE_FUNCTIONS, nullptr);
}

// A pipeline that links a function made with no values for the constants it declares, a
// required one's or an optional one's, is refused by Metal's compiler, never its validation, with
// these words: CompilerError 2 on the AMD 5300M and the Intel 630, AGXMetalG15X_M1 3 on the M3
// Max (oracle_aborts linked.*, dgpu-oracle.md Q52), as the host's platform refused it before the
// host made each linked function with its values.
NSError *RgfxUnspecialisedLinkedError(MTLLinkedFunctions *linked, id<MTLDevice> device)
{
	if (linked == nil)
		return nil;
	const bool apple = rgfxAppleGPU(device);
	auto first = [apple](NSArray<id<MTLFunction>> *functions) -> NSError * {
		for (id<MTLFunction> fn in functions) {
			if ([(id)fn isKindOfClass:[RgfxFunction class]] && [(RgfxFunction *)fn rgfxUnspecialised])
				return [NSError
				    errorWithDomain:apple ? @"AGXMetalG15X_M1" : @"CompilerError"
				               code:apple ? 3 : 2
				           userInfo:@{
					           NSLocalizedDescriptionKey :
					               @"error: cannot lower module with unresolved function constants\n"
				           }];
		}
		return nil;
	};
	if (NSError *refusal = first(linked.functions))
		return refusal;
	if (NSError *refusal = first(linked.binaryFunctions))
		return refusal;
	NSDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups = linked.groups;
	for (NSString *name in [groups.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
		if (NSError *refusal = first(groups[name]))
			return refusal;
	}
	return first(privateFunctionsOf(linked));
}
