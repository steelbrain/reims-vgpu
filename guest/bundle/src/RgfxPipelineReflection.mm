// RgfxPipelineReflection: see RgfxPipelineReflection.h. Our own ObjC++: Metal's reflection classes,
// their initialisers and their instance variables are named as the Objective-C runtime lists them
// (measured: macOS 26.7.1, AMD Radeon Pro 5300M and Intel UHD Graphics 630; tools/oracle
// oracle_reflection's class dump; macOS 11.7.11 and 12.7.6, the classes' dump in a guest).
#import "RgfxPipelineReflection.h"

#import "RgfxMetalPrivate.h"

#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <map>
#include <set>
#include <string>

NS_ASSUME_NONNULL_BEGIN
// The initialisers and setters of Metal's reflection classes the answers are made through, beside
// RgfxMetalPrivate.h's (measured: the class dump, macOS 26.7.1 and 27).
@protocol RgfxPipelineReflectionCalls
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                                index:(NSUInteger)index
                               active:(BOOL)active
                          arrayLength:(NSUInteger)arrayLength;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                             isActive:(BOOL)isActive
                        locationIndex:(NSUInteger)locationIndex
                            arraySize:(NSUInteger)arraySize
                             dataType:(NSUInteger)dataType
                          pixelFormat:(NSUInteger)pixelFormat
                              aluType:(NSUInteger)aluType
                     isConstantBuffer:(BOOL)isConstantBuffer
                             dataSize:(NSUInteger)dataSize
                            alignment:(NSUInteger)alignment;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                             isActive:(BOOL)isActive
                        locationIndex:(NSUInteger)locationIndex
                            arraySize:(NSUInteger)arraySize
                             dataType:(NSUInteger)dataType
                             dataSize:(NSUInteger)dataSize
                            alignment:(NSUInteger)alignment;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                               active:(BOOL)active
                                index:(NSUInteger)index
                             dataType:(NSUInteger)dataType
                          builtInType:(NSUInteger)builtInType;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                             isActive:(BOOL)isActive
                        locationIndex:(NSUInteger)locationIndex
                             dataType:(NSUInteger)dataType
                          pixelFormat:(NSUInteger)pixelFormat
                              aluType:(NSUInteger)aluType
                             dataSize:(NSUInteger)dataSize
                            alignment:(NSUInteger)alignment;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                               active:(BOOL)active
                                index:(NSUInteger)index
                             dataType:(NSUInteger)dataType
                          builtInType:(NSUInteger)builtInType
                 meshVertexStructType:(nullable id)vertexStruct
              meshPrimitiveStructType:(nullable id)primitiveStruct
                      meshVertexCount:(unsigned short)vertexCount
                   meshPrimitiveCount:(unsigned short)primitiveCount
                     meshTopologyType:(NSUInteger)topology;
- (nullable instancetype)initWithElementType:(NSUInteger)elementType
                      elementTypeDescription:(nullable id)elementTypeDescription
                                      access:(NSUInteger)access
                                   alignment:(NSUInteger)alignment
                                    dataSize:(NSUInteger)dataSize
             elementIsIndirectArgumentBuffer:(BOOL)elementIsIndirectArgumentBuffer
                            isConstantBuffer:(BOOL)isConstantBuffer
                                    doRetain:(BOOL)doRetain;
// An Apple GPU's imageblock and imageblock data arguments' (measured: macOS 27.0.1 on the M3
// Max, the classes' method lists, `@80@0:8@16Q24Q32B40Q44Q52I60@64B72I76` and
// `@72@0:8@16Q24Q32B40Q44I52@56B64I68`).
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                             isActive:(BOOL)isActive
                                index:(NSUInteger)index
                                 kind:(NSUInteger)kind
                             dataSize:(uint32_t)dataSize
                  masterStructMembers:(nullable id)masterStructMembers
              aliasImplicitImageBlock:(BOOL)aliasImplicitImageBlock
  aliasImplicitImageBlockRenderTarget:(uint32_t)aliasImplicitImageBlockRenderTarget;
- (nullable instancetype)initWithName:(NSString *)name
                                 type:(NSUInteger)type
                               access:(NSUInteger)access
                             isActive:(BOOL)isActive
                                index:(NSUInteger)index
                             dataSize:(uint32_t)dataSize
                  masterStructMembers:(nullable id)masterStructMembers
              aliasImplicitImageBlock:(BOOL)aliasImplicitImageBlock
  aliasImplicitImageBlockRenderTarget:(uint32_t)aliasImplicitImageBlockRenderTarget;
// A struct type's before macOS 12, of no type name (measured: macOS 11.7.11).
- (nullable instancetype)initWithMembers:(__unsafe_unretained id _Nonnull const *_Nullable)members
                                   count:(NSUInteger)count;
- (void)setIsIndirectArgumentBuffer:(BOOL)value;
- (void)setIndirectArgumentIndexStride:(NSUInteger)stride;
- (void)setVertexDescriptorBuffer:(BOOL)value;
- (void)setIsArgument:(BOOL)value;
- (void)setIsUsed:(BOOL)value;
@end
NS_ASSUME_NONNULL_END

namespace {

// What Metal's reflection answers where its public enums name no value (measured, both x86 Macs).
// A struct member's render target and raster order group where it has none, and a reflection's
// trace buffer index.
constexpr NSUInteger kNoIndex = 0xFFFFFFFF;
// The binding type of a built-in argument, of an argument buffer's constant member, and of a mesh.
constexpr NSUInteger kBuiltInBindingType = 15;
constexpr NSUInteger kIndirectConstantBindingType = 4;
// The binding type of a kernel's argument passed by value (an OpenCL C kernel's, `air.constant`).
constexpr NSUInteger kValueBindingType = 22;
constexpr NSUInteger kMeshBindingType = 35;
// The built-in type and data type of a mesh, and the data type of mesh_grid_properties.
constexpr NSUInteger kMeshBuiltInType = 24;
constexpr NSUInteger kMeshDataType = 157;
constexpr NSUInteger kMeshGridPropertiesDataType = 156;
// A constant buffer's alignment on an x86 Mac, and a descriptor buffer's. On an Apple GPU a
// constant buffer's alignment is its pointee's, but at least 4 (measured:
// tools/pipeline_reflection_check Apple on the M3 Max under macOS 27.0.1: 16 for a struct of
// float4x4 members, 8 for a half3 and for structs of 8, 4 for a float, a half and a char, where an
// x86 Mac answers 32). A constant buffer of void takes the same rule: 4 is measured on an Apple GPU
// (c_void), 32 is not measured on an x86 Mac.
constexpr NSUInteger kConstantBufferAlignment = 32;
constexpr NSUInteger kAppleConstantBufferMinAlignment = 4;
constexpr NSUInteger kDescriptorBufferAlignment = 4;
// What a vertex function's post-vertex dump stride adds to its outputs' size (the AMD GPU's).
constexpr uint64_t kPostVertexDumpPadding = 12;
// An explicit imageblock's kind (imageBlockKind), and the index an imageblock and a fragment
// function's imageblock data are at, whatever the argument's place (measured: c_imageblock_explicit,
// c_imageblock_late and r_imageblock_data on the M3 Max under macOS 27.0.1).
constexpr NSUInteger kExplicitImageblockKind = 1;
constexpr NSUInteger kImageblockIndex = 0;
// The print style a vertex pipeline's reflection is of, and a mesh pipeline's.
constexpr NSUInteger kVertexPrintStyle = 3;
constexpr NSUInteger kMeshPrintStyle = 26;
// The most attributes a vertex or stage input descriptor has.
constexpr NSUInteger kMaxAttributes = 31;

// The built-in arguments whose answers were measured: the AIR's kind, and Metal's built-in type.
// A kernel's simdgroup_index_in_threadgroup is not listed by Metal (measured: k_more).
const struct {
	const char *kind;
	NSUInteger type; // 0: Metal lists it nowhere
} kBuiltIns[] = {
    {"air.vertex_id", 1},
    {"air.instance_id", 2},
    {"air.base_vertex", 3},
    {"air.base_instance", 4},
    {"air.thread_position_in_grid", 5},
    {"air.threads_per_grid", 6},
    {"air.thread_position_in_threadgroup", 7},
    {"air.thread_index_in_threadgroup", 8},
    {"air.threads_per_threadgroup", 9},
    {"air.threadgroup_position_in_grid", 10},
    {"air.threadgroups_per_grid", 11},
    {"air.thread_index_in_quadgroup", 17},
    {"air.thread_index_in_simdgroup", 18},
    {"air.threads_per_simdgroup", 20},
    {"air.mesh_grid_properties", 23},
    // A post-tessellation vertex function's (measured: tools/pipeline_reflection_check's r_patch and
    // r_patch_points on the AMD Radeon Pro 5300M and the Intel UHD Graphics 630 under macOS 26.7.1,
    // and the M3 Max under macOS 27.0.1).
    {"air.patch_id", 13},
    {"air.position_in_patch", 14},
    // A kernel's stage input region (measured: a kernel of air.stage_in_grid_origin and
    // air.stage_in_grid_size, both uint2, its pipeline made with no stage input descriptor, on the
    // M3 Max under macOS 27.0.1 and the AMD Radeon Pro 5300M and the Intel UHD Graphics 630 under
    // macOS 26.7.1: data type 34, jobs 30339, 30340 and 30341).
    {"air.stage_in_grid_origin", 15},
    {"air.stage_in_grid_size", 16},
    {"air.simdgroup_index_in_threadgroup", 0},
    {"air.simdgroups_per_threadgroup", 0},
    {"air.quadgroup_index_in_threadgroup", 0},
    {"air.quadgroups_per_threadgroup", 0},
    {"air.dispatch_threads_per_threadgroup", 0},
    // A kernel's (measured: tools/pipeline_reflection_check's c_dispatch_groups on the AMD Radeon Pro
    // 5300M under macOS 26.7.1, job 37031; its thread_execution_width is threads_per_simdgroup).
    {"air.dispatch_simdgroups_per_threadgroup", 0},
    {"air.dispatch_quadgroups_per_threadgroup", 0},
    // Vertex amplification's, of uint (measured: r_amplification, as c_dispatch_groups).
    {"air.amplification_id", 21},
    {"air.amplification_count", 22},
};

// A fragment function's built-ins its own reflection lists, as a vertex function's, where its
// pipeline's lists them nowhere: vertex amplification's (measured: f_amplification's
// functionReflection, oracle_fnreflect as c_dispatch_groups, where f_more's front_facing and
// sample_id are listed nowhere).
bool fragmentFunctionLists(const std::string &kind)
{
	return kind == "air.amplification_id" || kind == "air.amplification_count";
}

// A stage's nodes that are no binding and no built-in: a kernel's and a vertex function's stage
// input attributes, and a post-tessellation vertex function's patch input attributes and its
// control points.
bool isStageInput(const std::string &kind)
{
	return kind == "air.stage_in" || kind == "air.vertex_input" || kind == "air.patch_input" ||
	       kind == "air.patch_control_point_input";
}

// A stage input whose reads use the descriptor's buffer that holds its attribute: a kernel's and a
// vertex function's. A post-tessellation vertex function's patch inputs and control points use
// none: Metal answers each of its descriptor's buffers unused, isUsed and isActive 0, though the
// function reads attributes they hold (measured: r_patch and r_patch_points, as kBuiltIns'
// post-tessellation ones).
bool usesDescriptorBuffer(const std::string &kind)
{
	return kind == "air.stage_in" || kind == "air.vertex_input";
}

// The classes the answers are made of, each looked up once with the initialiser it is made with.
// macOS 11 and 12 have no binding classes (MTLBinding is macOS 13's), and macOS 11's struct type
// takes no type name (measured: macOS 11.7.11 and 12.7.6, the classes' dump in a guest): there each
// binding is an argument of the release's argument classes (`legacy`), and a struct type is made of
// its members alone. A buffer's, a texture's and threadgroup memory's argument is of the class of
// its kind (MTLBufferArgument, MTLTextureArgument, MTLThreadgroupMemoryArgument), which takes the
// initialiser macOS 13's binding class of that kind takes; any other is an MTLArgumentInternal. Only
// an argument of its kind's class answers that kind's getters: the guest's frameworks ask them (the
// GL renderer asks a vertex descriptor's buffer for its bufferDataType), and on an argument of
// another class each such getter fails its assertion and ends the process (measured: macOS 11.7.11
// and 12.7.6, each getter of each class, made by each initialiser, in a guest).
struct Classes {
	Class type, structType, arrayType, pointerType, textureType, member, binding, bufferBinding, textureBinding,
	    threadgroupBinding, builtIn, indirectConstant, payload, meshBuiltIn, compute, render;
	Class imageblock = Nil, imageblockData = Nil; // an Apple GPU's, Nil where missing (no reflection of one)
	bool legacy = false;      // no binding classes: the bindings are the release's arguments
	bool namedStructs = true; // the struct type's initialiser takes a type name
	NSString *missing;        // the first class or initialiser that is not there, or nil
};

// The class Metal names `name`, or its stand-in among `standIns`
// (RgfxPipelineReflectionUseClassesForTests).
Class classNamed(NSDictionary<NSString *, id> *standIns, const char *name)
{
	id stand = standIns[@(name)];
	if (stand == nil)
		return NSClassFromString(@(name));
	return stand == [NSNull null] ? Nil : (Class)stand;
}

Classes lookUpClasses(NSDictionary<NSString *, id> *standIns)
{
	Classes c;
	struct Needed {
		Class *cls;
		const char *name;
		SEL init;
	};
	// Each class of `list` with its initialiser; false, setting `missing`, at the first missing.
	auto find = [&c, standIns](const Needed *list, size_t count) {
		for (size_t i = 0; i < count; i++) {
			const Needed &n = list[i];
			*n.cls = classNamed(standIns, n.name);
			if (*n.cls == Nil || ![*n.cls instancesRespondToSelector:n.init]) {
				c.missing = [NSString stringWithFormat:@"-[%s %s]", n.name, sel_getName(n.init)];
				return false;
			}
		}
		return true;
	};
	const Needed kTypes[] = {
	    {&c.type, "MTLTypeInternal", @selector(initWithDataType:)},
	    {&c.structType, "MTLStructTypeInternal", @selector(initWithMembers:count:typeName:)},
	    {&c.arrayType, "MTLArrayTypeInternal",
	     @selector(initWithArrayLength:elementType:stride:pixelFormat:aluType:details:)},
	    {&c.pointerType, "MTLPointerTypeInternal",
	     @selector(initWithElementType:elementTypeDescription:access:alignment:dataSize:
	                   elementIsIndirectArgumentBuffer:isConstantBuffer:doRetain:)},
	    {&c.textureType, "MTLTextureReferenceTypeInternal",
	     @selector(initWithDataType:textureType:access:isDepthTexture:)},
	    {&c.member, "MTLStructMemberInternal",
	     @selector(initWithName:offset:dataType:pixelFormat:aluType:indirectArgumentIndex:render_target:
	                   raster_order_group:details:)},
	};
	const Needed kBindings[] = {
	    {&c.binding, "MTLBindingInternal", @selector(initWithName:type:access:index:active:arrayLength:)},
	    {&c.bufferBinding, "MTLBufferBindingInternal",
	     @selector(initWithName:type:access:isActive:locationIndex:arraySize:dataType:pixelFormat:aluType:
	                   isConstantBuffer:dataSize:alignment:)},
	    {&c.textureBinding, "MTLTextureBindingInternal",
	     @selector(initWithName:access:isActive:locationIndex:arraySize:dataType:textureType:isDepthTexture:)},
	    {&c.threadgroupBinding, "MTLThreadgroupMemoryBindingInternal",
	     @selector(initWithName:type:access:isActive:locationIndex:arraySize:dataType:dataSize:alignment:)},
	};
	const Needed kArguments[] = {
	    {&c.builtIn, "MTLBuiltInArgument", @selector(initWithName:type:access:active:index:dataType:builtInType:)},
	    {&c.indirectConstant, "MTLIndirectConstantArgument",
	     @selector(initWithName:type:access:isActive:locationIndex:dataType:pixelFormat:aluType:dataSize:
	                   alignment:)},
	};
	const Needed kMeshes[] = {
	    {&c.payload, "MTLObjectPayloadBindingInternal",
	     @selector(initWithName:type:access:isActive:locationIndex:arraySize:dataType:dataSize:alignment:)},
	    {&c.meshBuiltIn, "MTLBuiltInMeshArgument",
	     @selector(initWithName:type:access:active:index:dataType:builtInType:meshVertexStructType:
	                   meshPrimitiveStructType:meshVertexCount:meshPrimitiveCount:meshTopologyType:)},
	};
	const Needed kPipelines[] = {
	    {&c.compute, "MTLComputePipelineReflectionInternal", @selector(init)},
	    {&c.render, "MTLRenderPipelineReflectionInternal", @selector(init)},
	};
	// Before macOS 13, the release's argument classes in their place, of the same initialisers.
	const Needed kLegacyBindings[] = {
	    {&c.binding, "MTLArgumentInternal", @selector(initWithName:type:access:index:active:arrayLength:)},
	    {&c.bufferBinding, "MTLBufferArgument",
	     @selector(initWithName:type:access:isActive:locationIndex:arraySize:dataType:pixelFormat:aluType:
	                   isConstantBuffer:dataSize:alignment:)},
	    {&c.textureBinding, "MTLTextureArgument",
	     @selector(initWithName:access:isActive:locationIndex:arraySize:dataType:textureType:isDepthTexture:)},
	    {&c.threadgroupBinding, "MTLThreadgroupMemoryArgument",
	     @selector(initWithName:type:access:isActive:locationIndex:arraySize:dataType:dataSize:alignment:)},
	};
	// Before macOS 13, no binding classes and no mesh's (both macOS 13's); before macOS 12, a struct
	// type of no type name.
	c.legacy = classNamed(standIns, "MTLBindingInternal") == Nil;
	Class structType = classNamed(standIns, "MTLStructTypeInternal");
	c.namedStructs = !c.legacy || structType == Nil ||
	                 [structType instancesRespondToSelector:@selector(initWithMembers:count:typeName:)];
	Needed types[std::size(kTypes)];
	std::copy(std::begin(kTypes), std::end(kTypes), types);
	if (!c.namedStructs)
		types[1].init = @selector(initWithMembers:count:);
	if (!find(types, std::size(types)))
		return c;
	if (c.legacy) {
		find(kLegacyBindings, std::size(kLegacyBindings)) && find(kArguments, std::size(kArguments)) &&
		    find(kPipelines, std::size(kPipelines));
		return c;
	}
	find(kBindings, std::size(kBindings)) && find(kArguments, std::size(kArguments)) &&
	    find(kMeshes, std::size(kMeshes)) && find(kPipelines, std::size(kPipelines));
	// Only a pipeline of an imageblock needs these: one the release lacks makes no reflection of it.
	const Needed kImageblocks[] = {
	    {&c.imageblock, "MTLImageBlockArgument",
	     @selector(initWithName:type:access:isActive:index:kind:dataSize:masterStructMembers:aliasImplicitImageBlock:
	                   aliasImplicitImageBlockRenderTarget:)},
	    {&c.imageblockData, "MTLImageBlockDataArgument",
	     @selector(initWithName:type:access:isActive:index:dataSize:masterStructMembers:aliasImplicitImageBlock:
	                   aliasImplicitImageBlockRenderTarget:)},
	};
	for (const Needed &n : kImageblocks) {
		*n.cls = classNamed(standIns, n.name);
		if (*n.cls != Nil && ![*n.cls instancesRespondToSelector:n.init])
			*n.cls = Nil;
	}
	return c;
}

const Classes *gTestClassSet; // the stand-ins' (RgfxPipelineReflectionUseClassesForTests), or null
NSDictionary<NSString *, id> *gTestStandIns; // the stand-ins themselves, or nil

const Classes &classes()
{
	// Never destroyed: a pipeline may be reflected on any thread while the process exits.
	static const Classes &c = *new Classes(lookUpClasses(nil));
	return gTestClassSet != nullptr ? *gTestClassSet : c;
}

// The instance variable `name` of `o`'s class or a superclass, of an encoding of `type`'s first
// character; null where there is none.
Ivar ivarOf(id o, const char *name, char type)
{
	for (Class k = object_getClass(o); k != Nil; k = class_getSuperclass(k)) {
		Ivar v = class_getInstanceVariable(k, name);
		if (v != nullptr) {
			const char *e = ivar_getTypeEncoding(v);
			return e != nullptr && e[0] == type ? v : nullptr;
		}
	}
	return nullptr;
}


// What the AIR names the scalar of a type: its data type, its size, and whether Metal has matrices
// of it.
const struct {
	const char *name;
	NSUInteger type;
	uint32_t bytes;
	bool matrices;
} kScalars[] = {
    {"float", MTLDataTypeFloat, 4, true}, {"half", MTLDataTypeHalf, 2, true},     {"bfloat", MTLDataTypeBFloat, 2, false},
    {"int", MTLDataTypeInt, 4, false},    {"uint", MTLDataTypeUInt, 4, false},    {"short", MTLDataTypeShort, 2, false},
    {"ushort", MTLDataTypeUShort, 2, false}, {"char", MTLDataTypeChar, 1, false}, {"uchar", MTLDataTypeUChar, 1, false},
    {"bool", MTLDataTypeBool, 1, false},  {"long", MTLDataTypeLong, 8, false},    {"ulong", MTLDataTypeULong, 8, false},
};

// The scalar, vector or matrix the AIR names `name` (`float`, `half3`, `packed_float3`,
// `float4x4`): its data type and its natural alignment. False for another name.
bool valueType(const std::string &name, NSUInteger &type, uint32_t &align)
{
	const bool packed = name.compare(0, 7, "packed_") == 0;
	const std::string n = packed ? name.substr(7) : name;
	for (const auto &s : kScalars) {
		const size_t len = strlen(s.name);
		if (n.compare(0, len, s.name) != 0)
			continue;
		const std::string rest = n.substr(len);
		if (rest.empty() && !packed) {
			type = s.type;
			align = s.bytes;
			return true;
		}
		if (rest.size() == 1 && rest[0] >= '2' && rest[0] <= '4') {
			const uint32_t lanes = static_cast<uint32_t>(rest[0] - '0');
			type = s.type + lanes - 1;
			align = packed ? s.bytes : s.bytes * (lanes == 3 ? 4 : lanes);
			return true;
		}
		if (s.matrices && !packed && rest.size() == 3 && rest[1] == 'x' && rest[0] >= '2' && rest[0] <= '4' &&
		    rest[2] >= '2' && rest[2] <= '4') {
			const uint32_t rows = static_cast<uint32_t>(rest[2] - '0');
			type = (s.type == MTLDataTypeFloat ? MTLDataTypeFloat2x2 : MTLDataTypeHalf2x2) +
			       static_cast<NSUInteger>(rest[0] - '2') * 3 + (rows - 2);
			align = s.bytes * (rows == 3 ? 4 : rows);
			return true;
		}
		return false;
	}
	return false;
}

// A texture the AIR names `name` (`texture2d<float, read>`, `depthcube_array<float, sample>`, and
// an array of them, `array<texture2d<float, sample>, 3>`): its texture type, sample data type and
// whether it is a depth texture. False for another name.
bool textureType(const std::string &name, NSUInteger &type, NSUInteger &dataType, bool &depth)
{
	std::string n = name;
	if (n.compare(0, 6, "array<") == 0)
		n = n.substr(6);
	const size_t open = n.find('<'), comma = n.find(',', open);
	if (open == std::string::npos || comma == std::string::npos)
		return false;
	std::string shape = n.substr(0, open);
	depth = shape.compare(0, 5, "depth") == 0;
	if (depth)
		shape = "texture" + shape.substr(5);
	static const struct {
		const char *shape;
		MTLTextureType type;
	} kShapes[] = {
	    {"texture1d", MTLTextureType1D},
	    {"texture1d_array", MTLTextureType1DArray},
	    {"texture2d", MTLTextureType2D},
	    {"texture2d_array", MTLTextureType2DArray},
	    {"texture2d_ms", MTLTextureType2DMultisample},
	    {"texture2d_ms_array", MTLTextureType2DMultisampleArray},
	    {"texturecube", MTLTextureTypeCube},
	    {"texturecube_array", MTLTextureTypeCubeArray},
	    {"texture3d", MTLTextureType3D},
	    {"texture_buffer", MTLTextureTypeTextureBuffer},
	};
	bool found = false;
	for (const auto &s : kShapes) {
		if (shape == s.shape) {
			type = s.type;
			found = true;
		}
	}
	// An OpenCL C image's sample type is `unknown` (`texture2d<unknown, read>`, Metal's compile of
	// an image2d_t), which Metal's pipelines of OpenCL mode answer as MTLDataTypeNone; they answer
	// its 1D images as 2D textures, image1d_t's texture1d a 2D one and image1d_array_t's
	// texture1d_array a 2D array one (measured: macOS 26.7.1, the Intel 630 and the AMD 5300M
	// alike, of every image of OpenCL C 1.2 and image2d_depth_t).
	const std::string sample = n.substr(open + 1, comma - open - 1);
	if (sample == "unknown") {
		if (type == MTLTextureType1D)
			type = MTLTextureType2D;
		else if (type == MTLTextureType1DArray)
			type = MTLTextureType2DArray;
		dataType = MTLDataTypeNone;
		return found;
	}
	// A texture of ulong is one of 64-bit atomics (measured: the Intel UHD Graphics 630 answers it of
	// MTLDataTypeULong; the AMD Radeon Pro 5300M makes no pipeline of one).
	uint32_t align = 0;
	return found && valueType(sample, dataType, align) &&
	       (dataType == MTLDataTypeFloat || dataType == MTLDataTypeHalf || dataType == MTLDataTypeInt ||
	        dataType == MTLDataTypeUInt || dataType == MTLDataTypeShort || dataType == MTLDataTypeUShort ||
	        dataType == MTLDataTypeULong);
}

// The binding type of a function table, an acceleration structure, an indirect command buffer, a
// pipeline state or a depth/stencil state the AIR names `kind`, and an argument buffer member's data
// type of one; false for another kind (measured: k_tables, f_tables and k_ab_tables, both x86 Macs;
// the AMD Radeon Pro 5300M makes no render pipeline of a fragment function of either;
// k_ab_render_commands, k_ab_compute_commands and oracle_bundle_ds.metal's div_ds, the M3 Max, whose
// binding types have no name in Metal's headers).
bool tableType(const std::string &kind, NSUInteger *binding = nullptr, NSUInteger *dataType = nullptr)
{
	static const struct {
		const char *kind;
		MTLBindingType binding;
		MTLDataType dataType;
	} kTables[] = {
	    {"air.visible_function_table", MTLBindingTypeVisibleFunctionTable, MTLDataTypeVisibleFunctionTable},
	    {"air.intersection_function_table", MTLBindingTypeIntersectionFunctionTable,
	     MTLDataTypeIntersectionFunctionTable},
	    {"air.primitive_acceleration_structure", MTLBindingTypePrimitiveAccelerationStructure,
	     MTLDataTypePrimitiveAccelerationStructure},
	    {"air.instance_acceleration_structure", MTLBindingTypeInstanceAccelerationStructure,
	     MTLDataTypeInstanceAccelerationStructure},
	    {"air.render_pipeline_state", static_cast<MTLBindingType>(19), MTLDataTypeRenderPipeline},
	    {"air.compute_pipeline_state", static_cast<MTLBindingType>(20), MTLDataTypeComputePipeline},
	    {"air.command_buffer", static_cast<MTLBindingType>(21), MTLDataTypeIndirectCommandBuffer},
	    {"air.depth_stencil_state", static_cast<MTLBindingType>(36), MTLDataTypeDepthStencilState},
	};
	for (const auto &t : kTables) {
		if (kind == t.kind) {
			if (binding != nullptr)
				*binding = t.binding;
			if (dataType != nullptr)
				*dataType = t.dataType;
			return true;
		}
	}
	return false;
}

// A binding's access, as Metal numbers it: read and sample 0, read_write 1, write 2.
NSUInteger accessOf(RgfxAirAccess a)
{
	switch (a) {
	case RgfxAirAccess::ReadWrite: return MTLBindingAccessReadWrite;
	case RgfxAirAccess::Write: return MTLBindingAccessWriteOnly;
	default: return MTLBindingAccessReadOnly;
	}
}

// Makes the objects; the first thing it cannot make sets `why`.
struct Maker {
	const Classes &c;
	bool appleGPU = false; // an Apple GPU's answers where they differ (RgfxStageReflectionOfEntry)
	NSString *why = nil;
	NSString *leftOut = nil; // the first built-in left out (RgfxStageReflection)

	bool fail(NSString *w)
	{
		if (why == nil)
			why = w;
		return false;
	}

	static id<RgfxMetalReflectionInitialisers, RgfxPipelineReflectionCalls> make(Class cls) { return [cls alloc]; }

	// Sets `o`'s object instance variable `name` (retained, as Metal's classes keep theirs).
	bool setObject(id o, const char *name, id value)
	{
		Ivar v = ivarOf(o, name, '@');
		if (v == nullptr)
			return fail([NSString stringWithFormat:@"Metal's %s has no %s", class_getName(object_getClass(o)), name]);
		object_setIvarWithStrongDefault(o, v, value);
		return true;
	}

	// Sets `o`'s unsigned instance variable `name`, of the encoding `type` ('Q', 'I', 'S', 'c', 'C'
	// or 'B').
	bool setNumber(id o, const char *name, char type, uint64_t value)
	{
		Ivar v = ivarOf(o, name, type);
		if (v == nullptr)
			return fail([NSString stringWithFormat:@"Metal's %s has no %s of %c", class_getName(object_getClass(o)),
			                                       name, type]);
		uint8_t *at = reinterpret_cast<uint8_t *>((__bridge void *)o) + ivar_getOffset(v);
		switch (type) {
		case 'Q': *reinterpret_cast<uint64_t *>(at) = value; break;
		case 'I': *reinterpret_cast<uint32_t *>(at) = static_cast<uint32_t>(value); break;
		case 'S': *reinterpret_cast<uint16_t *>(at) = static_cast<uint16_t>(value); break;
		default: *at = static_cast<uint8_t>(value); break;
		}
		return true;
	}

	// A texture's type: `dataType` is its sample type (MTLDataTypeFloat for texture2d<float>); the
	// type's own data type is MTLDataTypeTexture.
	id texture(NSUInteger dataType, NSUInteger textureType, NSUInteger access, bool depth)
	{
		return [make(c.textureType) initWithDataType:dataType textureType:textureType access:access isDepthTexture:depth];
	}

	id pointer(NSUInteger elementType, id elementInfo, NSUInteger access, NSUInteger alignment, NSUInteger size,
	           bool argumentBuffer, bool constant)
	{
		return [make(c.pointerType) initWithElementType:elementType
		                         elementTypeDescription:elementInfo
		                                         access:access
		                                      alignment:alignment
		                                       dataSize:size
		                elementIsIndirectArgumentBuffer:argumentBuffer
		                               isConstantBuffer:constant
		                                       doRetain:YES];
	}

	id array(NSUInteger length, NSUInteger elementType, NSUInteger stride, id elementInfo)
	{
		id a = [make(c.arrayType) initWithArrayLength:length
		                                  elementType:elementType
		                                       stride:stride
		                                  pixelFormat:MTLPixelFormatInvalid
		                                      aluType:0
		                                      details:nil];
		if (a != nil && elementInfo != nil)
			setObject(a, "_elementTypeInfo", elementInfo);
		return a;
	}

	// An argument buffer's array of members (a C array of them, or of structs of them): its
	// elements' binding `details` (none for structs'), each element `ids` ids from the last. Its
	// _isIndirectArgumentBuffer is a char on macOS 26.7.1 and a bool on macOS 27 (measured: the
	// class's instance variables).
	id argumentArray(NSUInteger length, NSUInteger elementType, NSUInteger stride, id elementInfo, id details,
	                 NSUInteger ids)
	{
		id a = array(length, elementType, stride, elementInfo);
		const char flag = a != nil && ivarOf(a, "_isIndirectArgumentBuffer", 'c') != nullptr ? 'c' : 'B';
		if (a == nil || (details != nil && !setObject(a, "_details", details)) ||
		    !setNumber(a, "_isIndirectArgumentBuffer", flag, 1))
			return nil;
		[a setIndirectArgumentIndexStride:ids];
		return a;
	}

	// A struct type of `members` (MTLStructMemberInternal), nameless as Metal's are.
	id structOf(NSArray *members, bool argumentBuffer)
	{
		std::vector<__unsafe_unretained id> list(members.count);
		for (NSUInteger i = 0; i < members.count; i++)
			list[i] = members[i];
		id s = c.namedStructs ? [make(c.structType) initWithMembers:list.data() count:list.size() typeName:nil]
		                      : [make(c.structType) initWithMembers:list.data() count:list.size()];
		if (argumentBuffer)
			[s setIsIndirectArgumentBuffer:YES];
		return s;
	}

	id member(const std::string &name, NSUInteger offset, NSUInteger dataType, NSUInteger argumentIndex,
	          NSUInteger renderTarget, NSUInteger rasterOrderGroup, id typeInfo, id details)
	{
		id m = [make(c.member) initWithName:@(name.c_str())
		                             offset:offset
		                           dataType:dataType
		                        pixelFormat:MTLPixelFormatInvalid
		                            aluType:0
		              indirectArgumentIndex:argumentIndex
		                      render_target:renderTarget
		                 raster_order_group:rasterOrderGroup
		                            details:nil];
		if (m == nil || !setObject(m, "_typeInfo", typeInfo) || !setObject(m, "_details", details))
			return nil;
		return m;
	}

	// The struct type of a layout: a struct's, or an argument buffer's (`argumentBuffer`).
	id structType(const std::vector<RgfxAirMember> &layout, bool argumentBuffer)
	{
		NSMutableArray *members = [NSMutableArray arrayWithCapacity:layout.size()];
		for (const RgfxAirMember &m : layout) {
			id one = argumentBuffer ? argumentMember(m) : plainMember(m);
			if (one == nil)
				return nil;
			[members addObject:one];
		}
		return structOf(members, argumentBuffer);
	}

	// A struct's member: a scalar, vector or matrix, a struct, or an array of either.
	id plainMember(const RgfxAirMember &m)
	{
		const NSUInteger rt = m.hasRenderTarget ? m.renderTarget : kNoIndex;
		const NSUInteger rog = m.hasRasterOrderGroup ? m.rasterOrderGroup : kNoIndex;
		if (m.indirect != nullptr || m.hasFirstId) {
			fail(@"a struct holds an argument buffer's member");
			return nil;
		}
		NSUInteger type = MTLDataTypeNone;
		uint32_t align = 0;
		id info = nil;
		if (m.layout != nullptr) {
			type = MTLDataTypeStruct;
			info = structType(*m.layout, false);
			if (info == nil)
				return nil;
		} else if (!valueType(m.typeName, type, align)) {
			fail([NSString stringWithFormat:@"a struct member's type %s was not measured", m.typeName.c_str()]);
			return nil;
		}
		if (m.arrayLength == 0)
			return member(m.name, m.offset, type, 0, rt, rog, info, nil);
		// An array is of its element's data type, its stride the element's size (measured: Inner,
		// float, float4, float4x4 and uint2).
		id a = array(m.arrayLength, type, m.size, info);
		return a == nil ? nil : member(m.name, m.offset, MTLDataTypeArray, 0, rt, rog, a, nil);
	}

	// How many ids an argument buffer's layout takes: past its last member's last, each member's
	// ids from its first, where it is a struct of members, or its node's index.
	bool idsOf(const std::vector<RgfxAirMember> &layout, unsigned depth, NSUInteger &out)
	{
		out = 0;
		for (const RgfxAirMember &m : layout) {
			NSUInteger first = 0, each = 0;
			if (m.hasFirstId && m.layout != nullptr && depth < kRgfxAirNesting) {
				if (!idsOf(*m.layout, depth + 1, each))
					return false;
				first = m.firstId;
			} else if (m.indirect != nullptr && !m.hasFirstId) {
				first = m.indirect->index;
				each = m.indirect->count;
			} else {
				return false;
			}
			out = std::max<NSUInteger>(out, first + each * std::max<NSUInteger>(m.arrayLength, 1));
		}
		return true;
	}

	// An argument buffer's member, as Metal answers each kind (measured: k_argument_buffer,
	// k_nested, k_nested_more and k_ab_tables, both x86 Macs):
	// - a texture, a buffer, a sampler, a constant, a pointer to an argument buffer of its own, a
	//   function table, an acceleration structure, a command buffer or a pipeline state: its binding
	//   its details, of the binding's data type and type object (a texture's an object of its own);
	// - a metal::array of textures or samplers (one node of a count): an array of the element's data
	//   type, of stride 0 and index stride 1, the binding its member's details;
	// - a C array of any of those (a member of an array length): an argument buffer's array, the
	//   element's binding its details, not its member's, of the element's type object (none for a
	//   constant or a sampler), of the constant's size's stride, 0 for a resource's;
	// - a struct of members (its first id), or a C array of them: a struct of the member's own
	//   argument buffer members, at ids from the struct's first, its argument index; an array's
	//   index stride is the ids an element takes.
	id argumentMember(const RgfxAirMember &m)
	{
		const NSUInteger rt = m.hasRenderTarget ? m.renderTarget : kNoIndex;
		const NSUInteger rog = m.hasRasterOrderGroup ? m.rasterOrderGroup : kNoIndex;
		if (m.hasFirstId) {
			NSUInteger ids = 0;
			if (m.layout == nullptr || m.indirect != nullptr || !idsOf(*m.layout, 0, ids)) {
				fail(@"an argument buffer's struct of members of no layout");
				return nil;
			}
			id st = structType(*m.layout, true);
			if (st == nil)
				return nil;
			if (m.arrayLength == 0)
				return member(m.name, m.offset, MTLDataTypeStruct, m.firstId, rt, rog, st, nil);
			id a = argumentArray(m.arrayLength, MTLDataTypeStruct, 0, st, nil, ids);
			return a == nil ? nil : member(m.name, m.offset, MTLDataTypeArray, m.firstId, rt, rog, a, nil);
		}
		if (m.indirect == nullptr) {
			fail(@"an argument buffer's member of no node");
			return nil;
		}
		if (m.indirect->indexIsGlobal || m.indirect->countIsGlobal) {
			fail(@"an argument buffer's member at an index or of a count function constants compute");
			return nil;
		}
		const RgfxAirNode &n = *m.indirect;
		id info = nil;
		id binding = resource(n, RgfxAirEntryStage::Kernel, &info, &m);
		if (binding == nil)
			return nil;
		NSUInteger type = MTLDataTypeNone;
		if (n.kind == "air.texture") {
			// The member's texture type is an object of its own, not its binding's (measured: the
			// instance variables' objects), as is an array's element type.
			NSUInteger shape = 0, dataType = 0;
			bool depth = false;
			textureType(n.typeName, shape, dataType, depth);
			info = texture(dataType, shape, accessOf(n.access), depth);
			type = MTLDataTypeTexture;
		} else if (n.kind == "air.buffer" || n.kind == "air.indirect_buffer") {
			type = MTLDataTypePointer;
		} else if (n.kind == "air.sampler") {
			type = MTLDataTypeSampler;
		} else if (n.kind == "air.indirect_constant") {
			uint32_t align = 0;
			if (!valueType(n.typeName, type, align))
				return nil;
		} else if (!tableType(n.kind, nullptr, &type)) {
			fail([NSString stringWithFormat:@"an argument buffer's member of %s was not measured", n.kind.c_str()]);
			return nil;
		}
		if (m.arrayLength != 0) {
			if (n.count != 1) {
				fail(@"an argument buffer's C array of arrays");
				return nil;
			}
			const NSUInteger stride = n.kind == "air.indirect_constant" ? m.size : 0;
			id a = argumentArray(m.arrayLength, type, stride, info, binding, 1);
			return a == nil ? nil : member(m.name, m.offset, MTLDataTypeArray, n.index, rt, rog, a, nil);
		}
		if (n.count > 1) {
			if (n.kind != "air.texture" && n.kind != "air.sampler") {
				fail(@"an argument buffer's array of other than textures and samplers");
				return nil;
			}
			id a = array(n.count, type, 0, info);
			if (a == nil)
				return nil;
			[a setIndirectArgumentIndexStride:1];
			info = a;
			type = MTLDataTypeArray;
		}
		return member(m.name, m.offset, type, n.index, rt, rog, info, binding);
	}

	// The binding of a resource argument (or an argument buffer's member, `m` its layout entry),
	// and in `*info` its type object; nil for another kind.
	id resource(const RgfxAirNode &n, RgfxAirEntryStage stage, id __strong *info, const RgfxAirMember *m)
	{
		NSString *name = @(n.name.c_str());
		const BOOL used = !n.unused;
		*info = nil;
		if (n.kind == "air.texture") {
			NSUInteger type = 0, dataType = 0;
			bool depth = false;
			if (!textureType(n.typeName, type, dataType, depth)) {
				fail([NSString stringWithFormat:@"a texture of %s was not measured", n.typeName.c_str()]);
				return nil;
			}
			const NSUInteger access = accessOf(n.access);
			id t = texture(dataType, type, access, depth);
			id b = [make(c.textureBinding) initWithName:name
			                                    access:access
			                                  isActive:used
			                             locationIndex:n.index
			                                 arraySize:n.count
			                                  dataType:dataType
			                               textureType:type
			                            isDepthTexture:depth];
			// Its texture type: Metal's own object's, the binding's and its member's alike.
			if (b == nil || !setObject(b, "_typeInfo", t))
				return nil;
			*info = t;
			return argument(b, used);
		}
		if (n.kind == "air.sampler") {
			id b = [make(c.binding) initWithName:name
			                               type:MTLBindingTypeSampler
			                             access:MTLBindingAccessReadOnly
			                              index:n.index
			                             active:used
			                        arrayLength:n.count];
			return argument(b, used);
		}
		NSUInteger table = 0;
		if (tableType(n.kind, &table)) {
			// Read only whatever the AIR's access (measured: an intersection function table of
			// air.read_write answers MTLBindingAccessReadOnly), of no type object.
			id b = [make(c.binding) initWithName:name
			                               type:table
			                             access:MTLBindingAccessReadOnly
			                              index:n.index
			                             active:used
			                        arrayLength:n.count];
			return argument(b, used);
		}
		if (n.kind == "air.indirect_constant") {
			NSUInteger type = 0;
			uint32_t align = 0;
			if (m == nullptr || !valueType(n.typeName, type, align)) {
				fail(@"an argument buffer's constant of a type not measured");
				return nil;
			}
			id b = [make(c.indirectConstant) initWithName:name
			                                        type:kIndirectConstantBindingType
			                                      access:MTLBindingAccessReadOnly
			                                    isActive:used
			                               locationIndex:n.index
			                                    dataType:type
			                                 pixelFormat:MTLPixelFormatInvalid
			                                     aluType:0
			                                    dataSize:m->size
			                                   alignment:align];
			return argument(b, used);
		}
		// A kernel's argument passed by value, as Metal's compiler describes an OpenCL C kernel's
		// scalar one: a buffer binding of type 22, read only, of the value's type, size and
		// alignment, its type object a pointer to the value that is no constant buffer (measured:
		// macOS 26.7.1, the AMD 5300M and the Intel 630 alike, a float and a uint). A struct passed
		// so is of MTLDataTypeStruct, its size and alignment the node's, as both Macs' pipelines of
		// OpenCL mode answer one of a float and an int (8 bytes, aligned to 4); its function
		// reflection's binding type was not measured apart from the scalars', and is theirs.
		if (n.kind == "air.constant") {
			NSUInteger type = 0;
			uint32_t align = 0;
			id element = nil;
			if (n.layout != nullptr && n.hasTypeSize && n.hasTypeAlign) {
				type = MTLDataTypeStruct;
				align = n.typeAlign;
				if ((element = structType(*n.layout, false)) == nil)
					return nil;
			} else if (n.layout != nullptr || !n.hasTypeSize || !valueType(n.typeName, type, align)) {
				fail([NSString stringWithFormat:@"a value argument of %s was not measured", n.typeName.c_str()]);
				return nil;
			}
			const NSUInteger alignment = n.hasTypeAlign ? n.typeAlign : align;
			id p = pointer(type, element, MTLBindingAccessReadOnly, alignment, n.typeSize, false, false);
			id b = [make(c.bufferBinding) initWithName:name
			                                     type:kValueBindingType
			                                   access:MTLBindingAccessReadOnly
			                                 isActive:used
			                            locationIndex:n.index
			                                arraySize:1
			                                 dataType:type
			                              pixelFormat:MTLPixelFormatInvalid
			                                  aluType:0
			                         isConstantBuffer:NO
			                                 dataSize:n.typeSize
			                                alignment:alignment];
			if (p == nil || b == nil || !setObject(b, "_typeInfo", p))
				return nil;
			*info = p;
			return argument(b, used);
		}
		if (n.kind == "air.payload") {
			if (c.legacy) {
				fail(@"Metal has no MTLObjectPayloadBindingInternal");
				return nil;
			}
			if (n.layout == nullptr || !n.hasTypeSize || !n.hasTypeAlign) {
				fail(@"a payload of other than a struct");
				return nil;
			}
			id st = structType(*n.layout, false);
			const NSUInteger access =
			    stage == RgfxAirEntryStage::Object ? MTLBindingAccessReadWrite : MTLBindingAccessReadOnly;
			id p = st == nil ? nil : pointer(MTLDataTypeStruct, st, access, n.typeAlign, n.typeSize, false, false);
			id b = [make(c.payload) initWithName:name
			                               type:MTLBindingTypeObjectPayload
			                             access:access
			                           isActive:used
			                      locationIndex:kNoIndex
			                          arraySize:1
			                           dataType:MTLDataTypeStruct
			                           dataSize:n.typeSize
			                          alignment:n.typeAlign];
			if (p == nil || b == nil || !setObject(b, "_typeInfo", p))
				return nil;
			*info = p;
			return argument(b, used);
		}
		const bool argumentBuffer = n.kind == "air.indirect_buffer";
		if (n.kind != "air.buffer" && !argumentBuffer) {
			fail([NSString stringWithFormat:@"a binding of %s was not measured", n.kind.c_str()]);
			return nil;
		}
		// A buffer of a type the compiler writes no size and no alignment for: void, a struct the
		// program only declares, and Metal's own rasterization_rate_map_data. It is of
		// MTLDataTypeNone, of 0 bytes aligned to 0 (measured: the M3 Max, macOS 27.0.1, c_void,
		// c_ab_void, c_opaque and c_ab_opaque; a constant one's alignment is the device's least, as any
		// other's). The renderer of 3D models of macOS 27 declares such members in its argument
		// buffers, and draws nothing where a function of its has no reflection.
		const bool ofVoid = !argumentBuffer && n.layout == nullptr &&
		                    (n.typeName == "void" || (!n.hasTypeSize && !n.hasTypeAlign && n.addressSpace != 3));
		if (!n.hasAddressSpace || (!ofVoid && (!n.hasTypeSize || !n.hasTypeAlign))) {
			fail(@"a buffer of no address space or pointee");
			return nil;
		}
		NSUInteger type = MTLDataTypeStruct;
		uint32_t align = 0;
		id st = nil;
		if (ofVoid) {
			type = MTLDataTypeNone;
		} else if (n.layout != nullptr) {
			st = structType(*n.layout, argumentBuffer);
			if (st == nil)
				return nil;
		} else if (argumentBuffer || !valueType(n.typeName, type, align)) {
			fail([NSString stringWithFormat:@"a buffer of %s was not measured", n.typeName.c_str()]);
			return nil;
		}
		const NSUInteger access = accessOf(n.access);
		if (n.addressSpace == 3) {
			if (argumentBuffer || m != nullptr)
				return nil;
			id p = pointer(type, st, access, n.typeAlign, n.typeSize, false, false);
			id b = [make(c.threadgroupBinding) initWithName:name
			                                          type:MTLBindingTypeThreadgroupMemory
			                                        access:access
			                                      isActive:used
			                                 locationIndex:n.index
			                                     arraySize:n.count
			                                      dataType:type
			                                      dataSize:n.typeSize
			                                     alignment:n.typeAlign];
			if (p == nil || b == nil || !setObject(b, "_typeInfo", p))
				return nil;
			*info = p;
			return argument(b, used);
		}
		if (n.addressSpace != 1 && n.addressSpace != 2) {
			fail(@"a buffer of an address space not measured");
			return nil;
		}
		const bool constant = n.addressSpace == 2;
		const NSUInteger alignment =
		    !constant  ? n.typeAlign
		    : appleGPU ? std::max<NSUInteger>(n.typeAlign, kAppleConstantBufferMinAlignment)
		               : kConstantBufferAlignment;
		id p = pointer(type, st, access, alignment, n.typeSize, argumentBuffer, constant);
		id b = [make(c.bufferBinding) initWithName:name
		                                     type:MTLBindingTypeBuffer
		                                   access:access
		                                 isActive:used
		                            locationIndex:n.index
		                                arraySize:n.count
		                                 dataType:type
		                              pixelFormat:MTLPixelFormatInvalid
		                                  aluType:0
		                         isConstantBuffer:constant
		                                 dataSize:n.typeSize
		                                alignment:alignment];
		if (p == nil || b == nil || !setObject(b, "_typeInfo", p))
			return nil;
		*info = p;
		return argument(b, used);
	}

	// `b`, an argument, used or not. Before macOS 13 an argument is one by its class, and its use is
	// its `active`, where its class has no setter of either.
	id argument(id b, BOOL used)
	{
		if (b == nil)
			return nil;
		if (!c.legacy || [b respondsToSelector:@selector(setIsArgument:)])
			[b setIsArgument:YES];
		if (!c.legacy || [b respondsToSelector:@selector(setIsUsed:)])
			[b setIsUsed:used];
		return b;
	}

	// A descriptor's buffer, the `ordinal`th of its buffers in buffer index order.
	id descriptorBuffer(NSString *prefix, size_t ordinal, const RgfxDescriptorBuffer &d, bool used)
	{
		id p = pointer(MTLDataTypeStruct, nil, MTLBindingAccessReadOnly, kDescriptorBufferAlignment,
		               static_cast<NSUInteger>(d.stride), false, false);
		NSString *name = [NSString stringWithFormat:@"%@.%zu", prefix, ordinal];
		id b = [make(c.bufferBinding) initWithName:name
		                                     type:MTLBindingTypeBuffer
		                                   access:MTLBindingAccessReadOnly
		                                 isActive:used
		                            locationIndex:d.index
		                                arraySize:1
		                                 dataType:MTLDataTypeStruct
		                              pixelFormat:MTLPixelFormatInvalid
		                                  aluType:0
		                         isConstantBuffer:NO
		                                 dataSize:static_cast<NSUInteger>(d.stride)
		                                alignment:kDescriptorBufferAlignment];
		if (p == nil || b == nil || !setObject(b, "_typeInfo", p))
			return nil;
		// No argument of the function's (measured: isArgument 0). Before macOS 13 its use is its
		// `active` alone.
		[b setVertexDescriptorBuffer:YES];
		if (!c.legacy || [b respondsToSelector:@selector(setIsUsed:)])
			[b setIsUsed:used];
		return b;
	}

	// An Apple GPU's kernel's explicit imageblock (`air.imageblock`), or a fragment function's input
	// of its tile's imageblock data (`air.imageblock_data`), as Metal answers them (measured:
	// pipeline_reflection_check's c_imageblock_explicit, c_imageblock_late, c_imageblock_on,
	// r_imageblock_data and r_imageblock_master, the M3 Max under macOS 27.0.1, and the AMD Radeon
	// Pro 5300M and the Intel UHD Graphics 630 under macOS 26.7.1): an MTLImageBlockArgument of binding
	// type 17, kind 1 (explicit), or an MTLImageBlockDataArgument of binding type 16; read-only, at
	// index 0 wherever the argument is, of the data's size and of its struct's type (a nameless struct
	// of its members, their raster order groups among them), the data's master struct, where it views
	// one, its masterStructMembers (a struct of the same form), and aliasing no implicit imageblock
	// (its render target 0xFFFFFFFF). Neither x86 Mac makes a pipeline of a kernel's imageblock: there
	// one makes no reflection, as an implicit imageblock does on any GPU (the M3 Max makes no pipeline
	// of c_imageblock's). Imageblock data is answered on every GPU: the Intel GPU makes both render
	// cases' pipelines, the AMD GPU r_imageblock_master's and none of r_imageblock_data's (its compiler
	// dies), and each answers them so.
	id imageblock(const RgfxAirNode &n)
	{
		const bool data = n.kind == "air.imageblock_data";
		if (!appleGPU && !data) {
			fail(@"a kernel's imageblock, of which no x86 Mac's Metal makes a pipeline");
			return nil;
		}
		if (!data && n.imageblockLayout != "explicit") {
			fail(@"an imageblock of an implicit layout was not measured");
			return nil;
		}
		if (!n.hasImageblockDataSize || n.layout == nullptr) {
			fail(@"an imageblock of no size or struct");
			return nil;
		}
		Class cls = data ? c.imageblockData : c.imageblock;
		if (cls == Nil) {
			fail(data ? @"Metal has no MTLImageBlockDataArgument" : @"Metal has no MTLImageBlockArgument");
			return nil;
		}
		id st = structType(*n.layout, false);
		id master = data && n.imageblockMaster != nullptr ? structType(*n.imageblockMaster, false) : nil;
		if (st == nil || (n.imageblockMaster != nullptr && master == nil))
			return nil;
		NSString *name = @(n.name.c_str());
		const BOOL used = !n.unused;
		id b = data ? [make(cls) initWithName:name
		                                 type:MTLBindingTypeImageblockData
		                               access:MTLBindingAccessReadOnly
		                             isActive:used
		                                index:kImageblockIndex
		                             dataSize:n.imageblockDataSize
		                  masterStructMembers:master
		              aliasImplicitImageBlock:NO
		  aliasImplicitImageBlockRenderTarget:static_cast<uint32_t>(kNoIndex)]
		            : [make(cls) initWithName:name
		                                 type:MTLBindingTypeImageblock
		                               access:MTLBindingAccessReadOnly
		                             isActive:used
		                                index:kImageblockIndex
		                                 kind:kExplicitImageblockKind
		                             dataSize:n.imageblockDataSize
		                  masterStructMembers:nil
		              aliasImplicitImageBlock:NO
		  aliasImplicitImageBlockRenderTarget:static_cast<uint32_t>(kNoIndex)];
		if (b == nil || !setObject(b, "_typeInfo", st))
			return nil;
		return argument(b, used);
	}

	// A built-in argument, or a mesh; nil with `*listed` false for one Metal lists nowhere.
	id builtIn(const RgfxAirNode &n, bool *listed)
	{
		*listed = true;
		NSString *name = @(n.name.c_str());
		if (n.kind == "air.mesh") {
			if (c.legacy) {
				fail(@"Metal has no MTLBuiltInMeshArgument");
				return nil;
			}
			if (!n.hasMesh)
				return nil;
			NSUInteger topology = 0;
			if (n.meshTopology == "air.point")
				topology = MTLPrimitiveTopologyClassPoint;
			else if (n.meshTopology == "air.line")
				topology = MTLPrimitiveTopologyClassLine;
			else if (n.meshTopology == "air.triangle")
				topology = MTLPrimitiveTopologyClassTriangle;
			else {
				fail([NSString stringWithFormat:@"a mesh of %s was not measured", n.meshTopology.c_str()]);
				return nil;
			}
			id vertexStruct = dataStruct(n.meshVertexData);
			id primitiveStruct = dataStruct(n.meshPrimitiveData);
			if (vertexStruct == nil || primitiveStruct == nil)
				return nil;
			id b = [make(c.meshBuiltIn) initWithName:name
			                                   type:kMeshBindingType
			                                 access:MTLBindingAccessWriteOnly
			                                 active:!n.unused
			                                  index:0
			                               dataType:kMeshDataType
			                            builtInType:kMeshBuiltInType
			                   meshVertexStructType:vertexStruct
			                meshPrimitiveStructType:primitiveStruct
			                        meshVertexCount:static_cast<unsigned short>(n.meshVertices)
			                     meshPrimitiveCount:static_cast<unsigned short>(n.meshPrimitives)
			                       meshTopologyType:topology];
			return argument(b, !n.unused);
		}
		NSUInteger type = 0;
		bool known = false;
		for (const auto &k : kBuiltIns) {
			if (n.kind == k.kind) {
				type = k.type;
				known = true;
			}
		}
		// A node at a location is a binding, which the public lists answer: none is left out.
		if (!known && n.hasLocation) {
			fail([NSString stringWithFormat:@"a binding of %s was not measured", n.kind.c_str()]);
			return nil;
		}
		if (!known) {
			if (leftOut == nil)
				leftOut = [NSString stringWithFormat:@"a built-in %s was not measured", n.kind.c_str()];
			*listed = false;
			return nil;
		}
		if (type == 0) {
			*listed = false;
			return nil;
		}
		NSUInteger dataType = 0;
		uint32_t align = 0;
		if (n.kind == "air.mesh_grid_properties")
			dataType = kMeshGridPropertiesDataType;
		else if (!valueType(n.typeName, dataType, align)) {
			fail([NSString stringWithFormat:@"a built-in of %s was not measured", n.typeName.c_str()]);
			return nil;
		}
		id b = [make(c.builtIn) initWithName:name
		                               type:kBuiltInBindingType
		                             access:MTLBindingAccessReadOnly
		                             active:!n.unused
		                              index:0
		                           dataType:dataType
		                        builtInType:type];
		return argument(b, !n.unused);
	}

	// A mesh's vertex or primitive data, as a struct of its members, each at offset 0.
	id dataStruct(const std::vector<RgfxAirOutput> &data)
	{
		NSMutableArray *members = [NSMutableArray arrayWithCapacity:data.size()];
		for (const RgfxAirOutput &o : data) {
			NSUInteger type = 0;
			uint32_t align = 0;
			if (!valueType(o.typeName, type, align)) {
				fail([NSString stringWithFormat:@"a mesh's data of %s was not measured", o.typeName.c_str()]);
				return nil;
			}
			id one = member(o.name, 0, type, 0, kNoIndex, kNoIndex, nil, nil);
			if (one == nil)
				return nil;
			[members addObject:one];
		}
		return structOf(members, false);
	}
};

// The value of the bool function constant `name` among the function's `values`: false where the
// module declares no such constant or the function has no bool value for it.
bool predicateValue(const RgfxAirEntries &module, const std::string &name, const RgfxFunctionConstant *values,
                    uint32_t count, bool &out)
{
	for (const auto &c : module.constants) {
		if (c.first != name)
			continue;
		for (uint32_t i = 0; i < count; i++) {
			if (values[i].index == c.second && values[i].data_type == MTLDataTypeBool) {
				out = values[i].value[0] != 0;
				return true;
			}
		}
		return false;
	}
	return false;
}

// `n` as the function's constant `values` specialise it (`spec`: what rgfxAirSpecialise answered,
// null where the module's code was not read; for a function made by name, `byName`, the globals
// rgfxAirUnspecialisedGlobals answered, and no body): `kept` false where its predicate leaves it
// out; its index and count where constants compute them; `unused` too where the specialised code
// does not use it. A predicate is evaluated with each constant the function has no value of
// unknown, three-valued, as the module's initialisers compute it (RgfxAirArguments.hpp: false &&
// x is false, true || x true, !x unknown): the argument is kept only where it is true, and left out
// where it is false or unknown; where the module's code is not read, the predicate is the value of
// the constant it names, unknown where the function has none. A function made by name knows no
// constant and no constant's being defined, so it keeps no argument under a predicate of
// constants; an index constants compute is 0xFFFFFFFF there. False, with `*why`, where an index or
// a count a specialised function needs is not known.
// measured (oracle predref, macbook-pro-2019 on macOS 26.7.1, the AMD Radeon Pro 5300M; libraries
// of the same functions compiled at run time and built for macOS 11 and 26 answer alike): a
// function's reflectionWithOptions: and its pipelines' reflection leave out an argument under
// `[[function_constant(k)]]` where the values lack k, and one under !k or k && j (j true) or k || j
// (j false), and keep one under k || j (j true), `is_function_constant_defined(k) ? k : true` and
// !k (k false); a function made by name lists none under a predicate, that last one among them,
// and lists one at `[[buffer(kIndex)]]` at 0xFFFFFFFF.
bool specialise(RgfxAirNode &n, const RgfxAirSpecialisation *spec, const RgfxAirEntries &module,
                const RgfxFunctionConstant *values, uint32_t count, bool byName, bool &kept, NSString *__strong *why)
{
	auto global = [&](uint64_t g, int64_t &v) {
		if (spec == nullptr)
			return false;
		auto it = spec->globals.find(g);
		if (it == spec->globals.end())
			return false;
		v = it->second;
		return true;
	};
	kept = true;
	if (n.predicated) {
		int64_t v = 0;
		bool on = false;
		if (global(n.predicateGlobal, v))
			on = v != 0;
		else if (!predicateValue(module, n.predicate, values, count, on))
			on = false; // unknown
		n.predicated = false;
		kept = on;
		if (!kept)
			return true;
	}
	int64_t v = 0;
	if (n.indexIsGlobal) {
		if (byName && !global(n.indexGlobal, v)) {
			v = static_cast<int64_t>(kNoIndex);
		} else if (!global(n.indexGlobal, v) || v < 0 || v > INT32_MAX) {
			*why = @"an argument's binding index is computed from function constants the function has no value of";
			return false;
		}
		n.index = static_cast<uint32_t>(v);
		n.indexIsGlobal = false;
	}
	if (n.countIsGlobal) {
		if (!global(n.countGlobal, v) || v < 1 || v > INT32_MAX) {
			*why = @"an argument's count is computed from function constants the function has no value of";
			return false;
		}
		n.count = static_cast<uint32_t>(v);
		n.countIsGlobal = false;
	}
	// Used or not (isUsed and isActive) as the reader follows the specialised code. A known
	// difference, closed and not emulated: where the values give no value of a constant the
	// function requires, which is undefined in Metal, Metal can answer an argument unused that the
	// reader answers used (measured: tests/predicated_arguments.metal's v_pred made with kB alone,
	// its positions, on the AMD Radeon Pro 5300M under macOS 26.7.1); no guest-visible failure
	// traces to it (RgfxPipelineReflection.h).
	if (spec != nullptr && spec->bodyRead && n.hasPosition && n.position < spec->used.size() && !spec->used[n.position])
		n.unused = true;
	return true;
}

// The size of a vertex function's outputs: each one's value type's (a packed size: lanes times the
// scalar's), and nothing for a void function.
bool outputBytes(const std::vector<RgfxAirOutput> &outputs, uint64_t &out)
{
	out = 0;
	for (const RgfxAirOutput &o : outputs) {
		NSUInteger type = 0;
		uint32_t align = 0;
		if (!valueType(o.typeName, type, align))
			return false;
		for (const auto &s : kScalars) {
			if (type >= s.type && type <= s.type + 3 &&
			    o.typeName.compare(o.typeName.compare(0, 7, "packed_") == 0 ? 7 : 0, strlen(s.name), s.name) == 0) {
				out += static_cast<uint64_t>(s.bytes) * (type - s.type + 1);
				break;
			}
		}
	}
	return true;
}

// An immutable array of `a`'s objects; nil where it is empty.
NSArray *listOf(NSMutableArray *a)
{
	return a.count == 0 ? nil : [NSArray arrayWithArray:a];
}

} // namespace

void RgfxPipelineReflectionUseClassesForTests(NSDictionary<NSString *, id> *standIns)
{
	static Classes &set = *new Classes(); // never destroyed, as classes()'s
	if (standIns == nil) {
		gTestClassSet = nullptr;
		gTestStandIns = nil;
		return;
	}
	set = lookUpClasses(standIns);
	gTestClassSet = &set;
	gTestStandIns = [standIns copy];
}

// The buffers the attributes of `descriptor`, a vertex or a stage input one, lie in, by their index,
// each with the attributes there.
template <typename Descriptor>
static std::vector<RgfxDescriptorBuffer> descriptorBuffers(Descriptor *descriptor)
{
	std::vector<RgfxDescriptorBuffer> out;
	if (descriptor == nil)
		return out;
	for (NSUInteger i = 0; i < kMaxAttributes; i++) {
		auto *a = descriptor.attributes[i];
		if (a.format == 0) // MTLVertexFormatInvalid, MTLAttributeFormatInvalid
			continue;
		auto at = out.begin();
		while (at != out.end() && at->index < a.bufferIndex)
			++at;
		if (at == out.end() || at->index != a.bufferIndex) {
			RgfxDescriptorBuffer b;
			b.index = static_cast<uint32_t>(a.bufferIndex);
			b.stride = descriptor.layouts[a.bufferIndex].stride;
			at = out.insert(at, b);
		}
		at->attributes.push_back(static_cast<uint32_t>(i));
	}
	return out;
}

std::vector<RgfxDescriptorBuffer> RgfxVertexDescriptorBuffers(MTLVertexDescriptor *descriptor)
{
	return descriptorBuffers(descriptor);
}

std::vector<RgfxDescriptorBuffer> RgfxStageInputBuffers(MTLStageInputOutputDescriptor *descriptor)
{
	return descriptorBuffers(descriptor);
}

NSError *RgfxInvalidLocationError(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                  const RgfxFunctionConstant *values, uint32_t count,
                                  const RgfxFunctionConstant *lacking, uint32_t lackingCount)
{
	// Each binding node's table: 0 buffers, 1 threadgroup memory, 2 textures, 3 samplers; -1 for a
	// node of none (a built-in, a stage input), -2 for one of a table the answer is not known for.
	auto tableOf = [](const RgfxAirNode &n) {
		if (!n.hasLocation || isStageInput(n.kind))
			return -1;
		if (n.kind == "air.buffer")
			return !n.hasAddressSpace ? -2 : n.addressSpace == 3 ? 1 : 0;
		// Function tables and acceleration structures take locations of the buffers' table, and
		// Metal's word for them is `buffer` (measured: oracle Q33's probe of them).
		if (n.kind == "air.indirect_buffer" || n.kind == "air.constant" ||
		    n.kind == "air.visible_function_table" || n.kind == "air.intersection_function_table" ||
		    n.kind == "air.primitive_acceleration_structure" ||
		    n.kind == "air.instance_acceleration_structure")
			return 0;
		if (n.kind == "air.texture")
			return 2;
		if (n.kind == "air.sampler")
			return 3;
		return -2;
	};
	static const char *const kWords[] = {"buffer", "buffer", "texture", "sampler"};
	// The globals the initialisers leave under the values, which the arguments' predicates,
	// indices and counts read; which arguments the body uses changes nothing here, and following
	// it costs many times them (rgfxAirConstantGlobals), at every make of the function.
	std::map<uint64_t, int64_t> globals;
	if (!rgfxAirConstantGlobals(module, values, count, globals))
		return nil;
	auto global = [&](uint64_t g, int64_t &v) {
		auto it = globals.find(g);
		if (it == globals.end())
			return false;
		v = it->second;
		return true;
	};
	// And, first where a global the values do not decide is read, with a value for each constant
	// the values lack: one these decide and the values do not is one the values leave undecided,
	// where one neither decides is one the reader does not follow.
	std::map<uint64_t, int64_t> filled;
	bool filledRun = false;
	auto undecided = [&](uint64_t g) {
		if (lackingCount == 0)
			return false;
		if (!filledRun) {
			filledRun = true;
			std::vector<RgfxFunctionConstant> all(values, values + count);
			all.insert(all.end(), lacking, lacking + lackingCount);
			if (!rgfxAirConstantGlobals(module, all.data(), static_cast<uint32_t>(all.size()), filled))
				filled.clear();
		}
		return globals.count(g) == 0 && filled.count(g) != 0;
	};
	struct Taken {
		int table;
		uint64_t from, to;
	};
	std::vector<Taken> taken;
	NSMutableString *what = nil;
	for (const RgfxAirNode &n : entry.arguments) {
		const int table = tableOf(n);
		if (table == -1)
			continue;
		if (table == -2)
			return nil;
		int64_t v = 0;
		if (n.predicated) {
			if (!global(n.predicateGlobal, v)) {
				if (undecided(n.predicateGlobal))
					continue; // left out, as Metal leaves it out
				return nil;
			}
			if (v == 0)
				continue;
		}
		uint64_t index = n.index, length = n.count;
		bool indexUndecided = false;
		if (n.indexIsGlobal) {
			if (global(n.indexGlobal, v)) {
				if (v < 0 || v > UINT32_MAX)
					return nil;
				index = static_cast<uint64_t>(v);
			} else if (undecided(n.indexGlobal)) {
				indexUndecided = true;
			} else {
				return nil;
			}
		}
		if (n.countIsGlobal) {
			if (!global(n.countGlobal, v) || v < 0 || v > UINT32_MAX)
				return nil;
			length = static_cast<uint64_t>(v);
		}
		if (indexUndecided) {
			// Its location printed as its operands are: the index's global by name, and the count.
			// It takes no location, so it overlaps none after it.
			if (what == nil)
				what = [NSMutableString string];
			[what appendFormat:@"error: %s argument %s has invalid location (<%s,%llu>) in %s\n", kWords[table],
			                   n.name.c_str(), n.indexGlobalName.c_str(), static_cast<unsigned long long>(length),
			                   entry.name.c_str()];
			continue;
		}
		if (length == 0)
			continue;
		bool overlaps = false;
		for (const Taken &t : taken)
			overlaps = overlaps || (t.table == table && t.from < index + length && index < t.to);
		if (overlaps) {
			if (n.name.empty())
				return nil;
			if (what == nil)
				what = [NSMutableString string];
			[what appendFormat:@"error: %s argument %s has invalid location (<%llu,%llu>) in %s\n", kWords[table],
			                   n.name.c_str(), static_cast<unsigned long long>(index),
			                   static_cast<unsigned long long>(length), entry.name.c_str()];
		}
		taken.push_back({table, index, index + length});
	}
	if (what == nil)
		return nil;
	return [NSError errorWithDomain:MTLLibraryErrorDomain
	                           code:MTLLibraryErrorCompileFailure
	                       userInfo:@{NSLocalizedDescriptionKey : [what copy]}];
}

// The bindings Metal lists for a resource argument: `n` itself, or for an array of buffers
// (`array_ref<T>`, which Metal Performance Shaders' kernels bind) one of each, at the indices from
// the array's first, named `name.0`, `name.1` and so on (measured: the M3 Max, macOS 27.0.1, a
// kernel of the system's of two void buffers).
static std::vector<RgfxAirNode> eachBuffer(const RgfxAirNode &n)
{
	static constexpr std::string_view kArray = "array_ref<";
	if (n.kind != "air.buffer" || n.typeName.compare(0, kArray.size(), kArray) != 0 || n.typeName.back() != '>')
		return {n};
	std::vector<RgfxAirNode> each(n.count, n);
	for (uint32_t i = 0; i < n.count; i++) {
		each[i].typeName = n.typeName.substr(kArray.size(), n.typeName.size() - kArray.size() - 1);
		each[i].name = n.name + "." + std::to_string(i);
		each[i].index = n.index + i;
		each[i].count = 1;
	}
	return each;
}

bool RgfxStageReflectionOfEntry(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                const RgfxFunctionConstant *values, uint32_t count, NSString *prefix,
                                const std::vector<RgfxDescriptorBuffer> &buffers, RgfxStageReflection &out,
                                NSString *__strong *why, bool appleGPU, bool byName)
{
	const Classes &c = classes();
	if (c.missing != nil) {
		*why = [NSString stringWithFormat:@"Metal has no %@", c.missing];
		return false;
	}
	Maker m{c};
	m.appleGPU = appleGPU;
	NSMutableArray *bindings = [NSMutableArray array];
	NSMutableArray *programScope = [NSMutableArray array];
	NSMutableArray *builtIns = [NSMutableArray array];
	// The function as its constants' values specialise it: its nodes' indices, counts and
	// predicates where constants compute them, and which arguments its specialised code uses. A
	// function made by name is not specialised: its constants' globals are those no constant
	// decides, and which arguments it uses the AIR's.
	RgfxAirSpecialisation spec;
	const bool specialised = byName ? rgfxAirUnspecialisedGlobals(module, spec.globals)
	                                : rgfxAirSpecialise(module, entry, values, count, spec);
	std::vector<RgfxAirNode> nodes;
	nodes.reserve(entry.arguments.size());
	for (const RgfxAirNode &n : entry.arguments) {
		RgfxAirNode s = n;
		bool kept = true;
		if (!specialise(s, specialised ? &spec : nullptr, module, values, count, byName, kept, why))
			return false;
		if (kept)
			nodes.push_back(std::move(s));
	}
	// And the bindings the program names at its own scope that the function reads, itself or through
	// a function it calls: one only code the constants remove reads is not listed, where an argument
	// is, unused (measured: tests/program_scope.metal, the M3 Max under macOS 27).
	for (const RgfxAirNode &n : entry.programScope) {
		RgfxAirNode s = n;
		bool kept = true;
		if (!specialise(s, specialised ? &spec : nullptr, module, values, count, byName, kept, why))
			return false;
		if (kept && spec.unreadGlobals.count(n.programGlobal) == 0)
			nodes.push_back(std::move(s));
	}
	// The descriptor's buffers, each used where the function reads an attribute it holds through a
	// stage input that uses it (usesDescriptorBuffer).
	std::set<uint32_t> read;
	for (const RgfxAirNode &n : nodes)
		if (usesDescriptorBuffer(n.kind) && n.hasLocation && !n.unused)
			read.insert(n.index);
	for (size_t i = 0; i < buffers.size(); i++) {
		const RgfxDescriptorBuffer &d = buffers[i];
		bool used = false;
		for (uint32_t a : d.attributes)
			used = used || read.count(a) != 0;
		id b = m.descriptorBuffer(prefix, i, d, used);
		if (b == nil) {
			*why = m.why ?: @"Metal's descriptor buffer was not made";
			return false;
		}
		[bindings addObject:b];
	}
	for (const RgfxAirNode &n : nodes) {
		if (isStageInput(n.kind))
			continue;
		if (n.kind == "air.imageblock" || n.kind == "air.imageblock_data") {
			id b = m.imageblock(n);
			if (b == nil) {
				*why = m.why ?: @"Metal's imageblock was not made";
				return false;
			}
			[bindings addObject:b];
			continue;
		}
		const bool resource = n.kind == "air.buffer" || n.kind == "air.indirect_buffer" || n.kind == "air.texture" ||
		                      n.kind == "air.sampler" || n.kind == "air.payload" || n.kind == "air.constant" ||
		                      tableType(n.kind);
		if (resource) {
			for (const RgfxAirNode &one : eachBuffer(n)) {
				id info = nil;
				id b = m.resource(one, entry.stage, &info, nullptr);
				// One the program names at its own scope says it is no argument, but a kernel's.
				const bool own = one.programGlobal == UINT64_MAX;
				if (b == nil || (!own && entry.stage != RgfxAirEntryStage::Kernel &&
				                 !m.setNumber(b, "_argument", @encode(BOOL)[0], 0))) {
					*why = m.why ?: [NSString stringWithFormat:@"Metal's binding of %s was not made", n.kind.c_str()];
					return false;
				}
				[own ? bindings : programScope addObject:b];
			}
			continue;
		}
		// A fragment function's built-ins and inputs Metal lists nowhere, the colour attachments it
		// reads among them (measured: f_fetch's), but those its own reflection lists.
		if (entry.stage == RgfxAirEntryStage::Fragment && !fragmentFunctionLists(n.kind)) {
			if (n.hasLocation) {
				*why = [NSString stringWithFormat:@"a fragment binding of %s was not measured", n.kind.c_str()];
				return false;
			}
			continue;
		}
		bool listed = true;
		id b = m.builtIn(n, &listed);
		if (b == nil && listed) {
			*why = m.why ?: [NSString stringWithFormat:@"Metal's built-in of %s was not made", n.kind.c_str()];
			return false;
		}
		if (b != nil)
			[builtIns addObject:b];
	}
	uint64_t bytes = 0;
	if (entry.stage == RgfxAirEntryStage::Vertex && !outputBytes(entry.outputs, bytes)) {
		*why = @"a vertex output of a type not measured";
		return false;
	}
	// A post-tessellation vertex function's position in its patch is dumped beside its outputs,
	// whether or not the function takes it: Metal's postVertexDumpStride adds 12 for a triangle
	// patch's (a float3) and 8 for a quad's (a float2) (measured: r_patch, r_patch_points,
	// r_patch_buffers, r_patch_plain and r_patch_unused, as kBuiltIns' post-tessellation ones, and
	// on the M3 Max under macOS 27.0.1).
	if (entry.stage == RgfxAirEntryStage::Vertex)
		bytes += entry.patch == RgfxAirPatch::Triangle ? 12 : entry.patch == RgfxAirPatch::Quad ? 8 : 0;
	out.bindings = listOf(bindings);
	out.programScope = listOf(programScope);
	out.fragment = entry.stage == RgfxAirEntryStage::Fragment;
	out.annotation = @(entry.annotation.c_str());
	out.builtIns = listOf(builtIns);
	out.leftOut = m.leftOut;
	out.outputBytes = bytes;
	return true;
}

// What Metal's `bindings` of a stage lists, nil where there are none.
static NSArray *everyBinding(const RgfxStageReflection &stage)
{
	if (stage.programScope == nil)
		return stage.bindings != nil ? [NSArray arrayWithArray:stage.bindings] : nil;
	return stage.bindings != nil ? [stage.bindings arrayByAddingObjectsFromArray:stage.programScope]
	                             : stage.programScope;
}

id RgfxComputePipelineReflectionMake(const RgfxStageReflection &kernel, NSString *__strong *why)
{
	const Classes &c = classes();
	if (c.missing != nil) {
		*why = [NSString stringWithFormat:@"Metal has no %@", c.missing];
		return nil;
	}
	Maker m{c};
	id r = [[c.compute alloc] init];
	// A GL shader variant's return data goes where Metal's class keeps one: macOS 26's does
	// (measured: 26.7.1), macOS 27's has no such instance variable (measured: 27.0.1).
	const bool keepsReturnData = class_getInstanceVariable(c.compute, "_pluginReturnData") != nullptr;
	if (r == nil || !m.setObject(r, "_arguments", kernel.bindings) ||
	    (kernel.pluginReturnData != nil && keepsReturnData &&
	     !m.setObject(r, "_pluginReturnData", kernel.pluginReturnData)) ||
	    (!c.legacy &&
	     !m.setObject(r, "_bindings", everyBinding(kernel))) ||
	    !m.setObject(r, "_builtInArguments", kernel.builtIns) || !m.setNumber(r, "_traceBufferIndex", 'I', kNoIndex)) {
		*why = m.why ?: @"Metal's compute pipeline reflection was not made";
		return nil;
	}
	return r;
}

id RgfxFunctionReflectionMake(const RgfxStageReflection &stage, NSString *__strong *why)
{
	const Classes &c = classes();
	if (c.missing != nil) {
		*why = [NSString stringWithFormat:@"Metal has no %@", c.missing];
		return nil;
	}
	// Metal's class of a function's own reflection (macOS 26's MTLFunctionReflection), which
	// macOS releases before 26 do not have.
	static Class cls = NSClassFromString(@"MTLFunctionReflectionInternal");
	if (cls == Nil || ![cls instancesRespondToSelector:@selector(init)]) {
		*why = @"Metal has no MTLFunctionReflectionInternal";
		return nil;
	}
	Maker m{c};
	id r = [[cls alloc] init];
	// As the compute pipeline's, a GL shader variant's return data where the class keeps one
	// (measured: macOS 26.7.1's does).
	const bool keepsReturnData = class_getInstanceVariable(cls, "_pluginReturnData") != nullptr;
	NSArray *every = everyBinding(stage);
	const bool keepsAnnotation = class_getInstanceVariable(cls, "_userAnnotation") != nullptr;
	const bool alone = stage.fragment && stage.bindings == nil && stage.programScope != nil;
	if (r == nil || !m.setObject(r, "_arguments", every) ||
	    (!c.legacy && !m.setObject(r, "_bindings", alone ? nil : every)) ||
	    !m.setObject(r, "_builtInArguments", stage.builtIns) ||
	    (keepsAnnotation && !m.setObject(r, "_userAnnotation", stage.annotation)) ||
	    (stage.pluginReturnData != nil && keepsReturnData &&
	     !m.setObject(r, "_pluginReturnData", stage.pluginReturnData))) {
		*why = m.why ?: @"Metal's function reflection was not made";
		return nil;
	}
	return r;
}

bool RgfxSpecialiseStageAttributes(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                   const RgfxFunctionConstant *values, uint32_t count,
                                   std::vector<RgfxStageAttributeDecl> &attributes, NSString *__strong *why)
{
	RgfxAirSpecialisation spec;
	const bool specialised = rgfxAirSpecialise(module, entry, values, count, spec);
	// Each attribute's node, by its index: whether the values keep it, and whether the specialised
	// code reads it. A control point's attributes are its control points node's.
	struct Fate {
		bool kept = true, read = true;
	};
	std::map<uint32_t, Fate> fates;
	for (const RgfxAirNode &n : entry.arguments) {
		if (n.kind == "air.patch_control_point_input") {
			for (const RgfxAirNode &p : n.controlPoints)
				fates[p.index] = Fate{};
			continue;
		}
		if (!isStageInput(n.kind) || !n.hasLocation)
			continue;
		RgfxAirNode s = n;
		bool kept = true;
		if (!specialise(s, specialised ? &spec : nullptr, module, values, count, false, kept, why))
			return false;
		fates[s.index] = Fate{kept, !s.unused};
	}
	std::vector<RgfxStageAttributeDecl> out;
	out.reserve(attributes.size());
	for (RgfxStageAttributeDecl &a : attributes) {
		auto it = fates.find(a.index);
		if (it == fates.end()) {
			*why = [NSString stringWithFormat:@"no stage input of its AIR is its attribute %u", a.index];
			return false;
		}
		if (!it->second.kept)
			continue;
		a.active = a.active && (a.patchControlPoint || it->second.read);
		out.push_back(std::move(a));
	}
	attributes = std::move(out);
	return true;
}

NSArray *RgfxStageAttributesMake(const std::vector<RgfxStageAttributeDecl> &attributes, bool vertex,
                                 NSString *__strong *why)
{
	static Class vertexClass = NSClassFromString(@"MTLVertexAttributeInternal");
	static Class attributeClass = NSClassFromString(@"MTLAttributeInternal");
	const char *name = vertex ? "MTLVertexAttributeInternal" : "MTLAttributeInternal";
	Class cls = gTestClassSet != nullptr ? classNamed(gTestStandIns, name) : vertex ? vertexClass : attributeClass;
	if (cls == Nil || ![cls instancesRespondToSelector:@selector(init)]) {
		*why = vertex ? @"Metal has no MTLVertexAttributeInternal" : @"Metal has no MTLAttributeInternal";
		return nil;
	}
	Maker m{classes()};
	NSMutableArray *list = [NSMutableArray arrayWithCapacity:attributes.size()];
	for (const RgfxStageAttributeDecl &a : attributes) {
		id o = [[cls alloc] init];
		const uint8_t flags = (a.active ? 1u : 0u) | (a.patchData ? 2u : 0u) | (a.patchControlPoint ? 4u : 0u);
		if (o == nil || !m.setObject(o, "_name", @(a.name.c_str())) ||
		    !m.setNumber(o, "_attributeIndex", 'Q', a.index) || !m.setNumber(o, "_attributeType", 'Q', a.type) ||
		    !m.setNumber(o, "_flags", 'C', flags)) {
			*why = m.why ?: @"Metal's attribute was not made";
			return nil;
		}
		[list addObject:o];
	}
	return [list copy];
}

id RgfxRenderPipelineReflectionMake(const RgfxStageReflection *vertex, const RgfxStageReflection *fragment,
                                    const RgfxStageReflection *object, const RgfxStageReflection *mesh,
                                    NSString *__strong *why)
{
	const Classes &c = classes();
	if (c.missing != nil) {
		*why = [NSString stringWithFormat:@"Metal has no %@", c.missing];
		return nil;
	}
	Maker m{c};
	id r = [[c.render alloc] init];
	bool ok = r != nil;
	const struct {
		const RgfxStageReflection *stage;
		const char *arguments, *bindings, *builtIns, *pluginReturnData;
	} kStages[] = {
	    {vertex, "_vertexArguments", "_vertexBindings", "_vertexBuiltInArguments", "_vertexPluginReturnData"},
	    {fragment, "_fragmentArguments", "_fragmentBindings", nullptr, "_fragmentPluginReturnData"},
	    {object, "_objectArguments", "_objectBindings", "_objectBuiltInArguments", "_objectPluginReturnData"},
	    {mesh, "_meshArguments", "_meshBindings", "_meshBuiltInArguments", "_meshPluginReturnData"},
	};
	for (const auto &s : kStages) {
		if (!ok || s.stage == nullptr)
			continue;
		if (s.stage->bindings != nil)
			ok = m.setObject(r, s.arguments, s.stage->bindings);
		if (NSArray *every = ok && !c.legacy ? everyBinding(*s.stage) : nil)
			ok = m.setObject(r, s.bindings, every);
	}
	for (const auto &s : kStages) {
		if (ok && s.stage != nullptr && s.stage->builtIns != nil && s.builtIns != nullptr)
			ok = m.setObject(r, s.builtIns, s.stage->builtIns);
	}
	// A GL shader variant's return data, which Metal's own device answers from its compiler's
	// run of the GL code generator (measured: macOS 26.7.1, the bytes the generator gives), where
	// Metal's class keeps one, as the compute pipeline's.
	for (const auto &s : kStages) {
		if (ok && s.stage != nullptr && s.stage->pluginReturnData != nil &&
		    class_getInstanceVariable(c.render, s.pluginReturnData) != nullptr)
			ok = m.setObject(r, s.pluginReturnData, s.stage->pluginReturnData);
	}
	const uint64_t stride = vertex != nullptr ? vertex->outputBytes + kPostVertexDumpPadding : 0;
	ok = ok && m.setNumber(r, "_postVertexDumpStride", 'Q', stride) &&
	     m.setNumber(r, "_traceBufferIndex", 'I', kNoIndex) &&
	     (c.legacy || m.setNumber(r, "_printStyle", 'Q', mesh != nullptr ? kMeshPrintStyle : kVertexPrintStyle));
	if (!ok) {
		*why = m.why ?: @"Metal's render pipeline reflection was not made";
		return nil;
	}
	return r;
}
