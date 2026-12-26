// RgfxPipelineReflection: the reflection Metal answers for a render, mesh or compute pipeline (the
// `reflection:` out-parameter of the pipeline creators, and their completion handlers' second
// argument), built in the guest from the AIR metadata of the pipeline's functions
// (RgfxAirArguments.hpp, rgfxReadAirEntries) and the pipeline's descriptor.
//
// Metal's own device makes it with its compiler, from what the compiler reports of each function
// it compiled; ours has none, and the host sends none (the wire's RgfxPipelineReflection carries
// the pipeline state's own limits). The answers are an x86 Mac's Metal's (measured: macOS 26.7.1,
// an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 alike, over
// tools/oracle/oracle_reflection.metal: tools/oracle/oracle_reflection.m prints them, and
// tools/pipeline_reflection_check.mm compares ours with the device's own, getter by getter and
// instance variable by instance variable):
//   - options of neither MTLPipelineOptionBindingInfo nor MTLPipelineOptionBufferTypeInfo answer
//     no reflection (nil); either answers the whole of it;
//   - each stage's bindings are its function's arguments of a buffer, an argument buffer,
//     threadgroup memory, a texture, a sampler, an object's payload, a function table or an
//     acceleration structure, in the order the function declares them, after the buffers its
//     vertex or stage input descriptor reads; its built-in arguments (thread_position_in_grid,
//     vertex_id, a mesh, ...) are listed apart; a fragment function's, and the colour attachments
//     it reads, are not listed; an empty list is none, which `-...Bindings` answers as an empty
//     array and `-...Arguments` as nil;
//   - an argument buffer's members are its textures, buffers, samplers, constants and pointers to
//     argument buffers of their own, metal::arrays of textures and samplers, C arrays of any of
//     those, and structs of members and C arrays of them, as RgfxPipelineReflection.mm's
//     argumentMember says;
//   - the function is specialised by its constants' values first (RgfxAirArguments.hpp, "An entry
//     point's specialisation"): an argument its predicate leaves out (`[[function_constant(k)]]`,
//     of a constant or of an expression of them) is left out, one at an index or of a count
//     constants compute is at that index and of that count, and one the AIR marks
//     `air.arg_unused`, or the specialised code does not use, is not used (isUsed and isActive
//     0); a predicate that reads a constant the function has no value of is evaluated with it
//     unknown, and the argument kept only where the predicate is true all the same (k || true); a
//     function made by name (newFunctionWithName:, no values) keeps no argument under a predicate,
//     lists one at an index constants compute at 0xFFFFFFFF, and its uses are the AIR's
//     (RgfxPipelineReflection.mm's specialise, measured);
//   - a constant buffer's alignment is 32, a device or threadgroup buffer's its pointee's; on an
//     Apple GPU (rgfxAppleGPU, the arm64 guest's device) a constant buffer's is its pointee's too,
//     but at least 4, the M3 Max's answer (tools/pipeline_reflection_check Apple, macOS 27.0.1),
//     which differs from an x86 Mac's there and nowhere else a getter reaches;
//   - a fragment function's input of its tile's imageblock data (`[[imageblock_data]]`, and
//     `[[imageblock_data(Master)]]`, a view of a master struct) is a binding in its place among the
//     others, and so, on an Apple GPU, is a kernel's imageblock of an explicit layout, as the M3
//     Max and the x86 Macs answer them (RgfxPipelineReflection.mm's imageblock); a texture in a
//     raster order group (`[[texture(n), raster_order_group(g)]]`) is answered as one in none;
//   - a descriptor's buffer is named `vertexBuffer.N` (`stageInBuffer.N` for a compute
//     pipeline's), N its place among the descriptor's buffers in buffer index order (buffers 1, 4
//     and 30 are `vertexBuffer.0`, `.1` and `.2`), at its buffer index, of its layout's stride,
//     alignment 4 and data type struct,
//     of no struct type, used where the function reads an attribute it holds, and no argument
//     (isArgument 0) where every other binding is one;
//   - a post-tessellation vertex function's control points and patch inputs are no binding, its
//     descriptor's buffers are unused whatever it reads of them, and its position in the patch
//     and its patch's id are built-ins (types 14 and 13);
//   - a vertex function's `postVertexDumpStride` is its outputs' size and 12 (the AMD GPU's; the
//     Intel GPU's is 8 more than the outputs), and a post-tessellation vertex function's 12 more
//     for a triangle patch and 8 for a quad, whether or not it takes its position in the patch; a
//     mesh pipeline's 0.
// The objects are Metal's own reflection classes, made through their initialisers, with the
// instance variables those leave unset set by name, each class, initialiser and instance variable
// looked up at run time: what is missing makes no reflection.
// Before macOS 13, whose Metal has no binding classes (MTLBindingInternal and its kind), each
// binding is an argument of that release's argument class of its kind (MTLBufferArgument,
// MTLTextureArgument, MTLThreadgroupMemoryArgument, and MTLArgumentInternal for the others), made
// by the initialiser macOS 13's binding class of the kind takes (MTLArgumentType numbers each kind
// as MTLBindingType does), its use its `active`, of the binding's own type object; only an
// argument of its kind's class answers that kind's getters, which the guest's frameworks ask;
// built-ins and an argument buffer's constants are of that release's MTLBuiltInArgument and
// MTLIndirectConstantArgument; the pipelines' reflections keep no binding lists and no print
// style, and a struct type is made of no type name where its class takes none (macOS 11). Mesh
// pipelines and objects' payloads, macOS 13's, answer none (measured: macOS 11.7.11's and 12.7.6's
// classes, their instance variables and methods, and each argument class's getters). The GL
// renderer reads a stage's uniforms and textures from these arguments, beside its variant's return
// data (measured: macOS 11.7.11, a reflection of return data alone binds none of them).
//
// What is left out, logged once per reason, answering nil (no reflection, as the device did
// before):
//   - a function no library of ours made, or whose library kept no bytes (Core Image's link,
//     stitching), or whose module the reader does not follow;
//   - an argument at a binding index or of a count function constants compute, where the function
//     has no value of a constant it needs (a count, made by name), or the module's code is not one
//     the reader follows;
//   - a binding, member or type of a kind no x86 Mac's answer was measured for, a kernel's
//     imageblock among them on an x86 Mac's device (neither x86 Mac makes a pipeline of one), and
//     on an Apple GPU's one of an implicit layout (the M3 Max makes no pipeline of it).
// A built-in argument of a kind not measured is left out of the built-ins alone, logged once per
// kind: MTLComputePipelineReflection and MTLRenderPipelineReflection list bindings only, so every
// documented answer is whole without it (`air.thread_execution_width`, the kind Metal's compiler
// gives [[thread_execution_width]] up to language 2.4, is one).
// Where the module's code is not one the reader follows, an argument the AIR marks used whose only
// reads are in code the function's constants remove is answered used, where Metal answers it
// unused (it reflects the specialised code).
// Where the values give no value of a constant the function requires (MTLFunctionConstant's
// `required`), which is undefined in Metal, an argument's use (isUsed and isActive) is the reader's
// above and can differ from Metal's (measured: tests/predicated_arguments.metal's v_pred made with
// kB alone, on the AMD Radeon Pro 5300M under macOS 26.7.1); it is not emulated. Where they give
// every required constant, an optional one without a value among them (v_dflt's kA, required 0),
// the uses are Metal's (test_function_reflection_of_predicated_arguments).
#ifndef RGFX_PIPELINE_REFLECTION_H_
#define RGFX_PIPELINE_REFLECTION_H_

#import <Metal/Metal.h>

#ifdef __cplusplus
#include <cstdint>
#include <vector>

#include "RgfxAirArguments.hpp"
#include "RgfxFunctionConstants.hpp" // RgfxStageAttributeDecl
#include "reims_graphics_wire.h" // RgfxFunctionConstant

NS_ASSUME_NONNULL_BEGIN

// Whether a pipeline made with `options` answers a reflection.
static inline bool RgfxPipelineOptionsReflect(MTLPipelineOption options)
{
	return (options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) != 0;
}

// One buffer a vertex or stage input descriptor's attributes read: its index, its layout's stride
// and the attributes that read it.
struct RgfxDescriptorBuffer {
	uint32_t index = 0;
	uint64_t stride = 0;
	std::vector<uint32_t> attributes;
};

// The buffers a vertex or stage input descriptor's attributes of a format read, in buffer index
// order.
std::vector<RgfxDescriptorBuffer> RgfxVertexDescriptorBuffers(MTLVertexDescriptor *_Nullable descriptor);
std::vector<RgfxDescriptorBuffer> RgfxStageInputBuffers(MTLStageInputOutputDescriptor *_Nullable descriptor);

// One stage's answers.
struct RgfxStageReflection {
	NSArray *_Nullable bindings = nil; // its arguments' and descriptor's; nil where there are none
	// The bindings its program names at its own scope that it reads, itself or through a function it
	// calls, nil where there are none: Metal's lists of bindings have them behind `bindings`, and its
	// older lists of arguments have none; each says it is no argument (isArgument), but a kernel's
	// (measured: tests/program_scope.metal, the M3 Max under macOS 27).
	NSArray *_Nullable programScope = nil;
	bool fragment = false; // a fragment function's
	// What a function's own reflection answers for its [[user_annotation("...")]]: the text, and ""
	// without one, as Metal answers for a library it has not met before (measured:
	// tests/annotations.metal, the M3 Max under macOS 27; for some it has, it answers nil).
	NSString *_Nullable annotation = nil;
	NSArray *_Nullable builtIns = nil; // nil where there are none
	NSString *_Nullable leftOut = nil; // the first built-in `builtIns` lacks, unmeasured; nil for none
	uint64_t outputBytes = 0;          // a vertex function's outputs' size, its patch's position's
	NSData *_Nullable pluginReturnData = nil; // a GL shader variant's (RgfxGLPluginReturnData)
};

// The answers of the entry point `entry` of the module `module` (rgfxReadAirEntries), specialised by
// the `count` function constant values at `values`, the descriptor's `buffers` (in buffer index
// order) first, named `prefix.0` on: false where they are not made (the file's comment), with
// `*why` saying why. `appleGPU` asks for an Apple GPU's answers where they differ from an x86
// Mac's; `byName` for a function made by name, which no values specialise (RgfxFunction's
// rgfxUnspecialised).
bool RgfxStageReflectionOfEntry(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                const RgfxFunctionConstant *_Nullable values, uint32_t count, NSString *prefix,
                                const std::vector<RgfxDescriptorBuffer> &buffers, RgfxStageReflection &out,
                                NSString *__strong _Nullable *_Nonnull why, bool appleGPU = false,
                                bool byName = false);

// Metal's refusal of the entry point `entry` of the module `module` (rgfxReadAirEntries) specialised
// by the `count` function constant values at `values`, where they put two of its present arguments
// at overlapping locations of one argument table, or leave a present argument's location undecided;
// nil where they do neither, and nil where that is not known. `lacking` are the `lackingCount`
// constants the function declares and the values give no value, each with a value of its type
// (0): a global the initialisers decide with those and not without is one the values leave
// undecided. Metal refuses such values where it makes the function, by values or by a descriptor,
// at once or with a completion handler, the function's specialized name or not
// (MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, its description alone in the userInfo): a
// line for each argument, in their order, whose location overlaps an earlier present one's in its
// table, with its own index and count ("error: buffer argument b has invalid location (<0,1>) in
// k_overlap\n"), or whose index the values leave undecided, with the name of the global the
// module's initialiser stores its index in and its count ("error: texture argument ts has invalid
// location (<_ZL32__metal_implicit_attr_int_expr_2,2>) in k_texarr\n"), such an argument taking no
// location the others could overlap; as `buffer` (a buffer, a constant buffer, an argument
// buffer, threadgroup memory), `texture` (a texture or an array of them) or `sampler`. A buffer's
// table is not threadgroup memory's. An argument is present where its predicate is true, used or
// not, its code dead or not, and left out where its predicate is false or the values leave it
// undecided; its index or count may be a function constant's. A kernel's, a vertex function's and
// a fragment function's alike (measured: tools/oracle/oracle_overlap, the AMD Radeon Pro 5300M and
// the Intel UHD Graphics 630 on macOS 26.7.1 and the M3 Max on macOS 27.0.1, the same answers; and
// for undecided locations, a probe of tests/undecided_locations.metal's functions, the 5300M on
// macOS 26.7.1 and the M3 Max on macOS 27.0.1, the same answers). Not known, so not refused: a
// predicate, index or count the module's code does not compute from the values, filled or not, a
// count the values leave undecided (not measured), a buffer whose address space is not stated,
// and an argument of another table's kind (a function table, an acceleration structure), which
// the host's compile then refuses.
NSError *_Nullable RgfxInvalidLocationError(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                            const RgfxFunctionConstant *_Nullable values, uint32_t count,
                                            const RgfxFunctionConstant *_Nullable lacking, uint32_t lackingCount);

// As RgfxStageReflectionOfEntry, of `function`, one of our libraries' (RgfxFunction), with an
// Apple GPU's answers where its device is one (rgfxAppleGPU); where
// `openCLMode` and the function is a kernel's of OpenCL mode (RgfxFunction's rgfxClBindings), as
// its pipeline of OpenCL mode binds it (RgfxClMode.hpp). This and the creators' three below are
// RgfxPipelineReflectionOf.mm's.
bool RgfxStageReflectionOf(id<MTLFunction> function, NSString *prefix, const std::vector<RgfxDescriptorBuffer> &buffers,
                           RgfxStageReflection &out, NSString *__strong _Nullable *_Nonnull why,
                           bool openCLMode = false);

// Metal's compute pipeline reflection of a kernel's answers; nil, with `*why`, where Metal lacks a
// class or instance variable it needs.
id _Nullable RgfxComputePipelineReflectionMake(const RgfxStageReflection &kernel, NSString *__strong _Nullable *_Nonnull why);

// Metal's reflection of a function by itself (MTLFunctionReflectionInternal, which
// -[_MTLFunction reflectionWithOptions:] answers): its arguments and bindings, the same objects, as
// a pipeline's of the function lists them (measured: macOS 26.7.1, the AMD 5300M and the Intel 630
// alike, OpenCL C and Metal kernels), the bindings its program names among both. Of a fragment
// function that has no binding but those, Metal lists them as arguments alone, and so does this
// (measured: tests/program_scope.metal's shown_alone, the M3 Max under macOS 27). nil, with
// `*why`, as RgfxComputePipelineReflectionMake.
id _Nullable RgfxFunctionReflectionMake(const RgfxStageReflection &stage, NSString *__strong _Nullable *_Nonnull why);

// A function's stage input attributes, as Metal's function answers them as its vertexAttributes
// and stageInputAttributes (measured: tools/oracle/oracle_fnreflect, the AMD 5300M and the Intel
// 630 on macOS 26.7.1 and the M3 Max on macOS 27.0.1, the same answers): a function made by name
// answers each attribute its library's metadata declares (rgfxReadStageAttributes), as declared, in
// their order; one specialised by constant values answers them as the values specialise its AIR
// (RgfxAirArguments.hpp, "An entry point's specialisation"): an attribute whose predicate the
// values make false is left out, and one the specialised code does not read is inactive; a
// control point's attribute stays as declared, active whether or not the function reads it. These
// are `attributes` specialised by the `count` constant values at `values` of the entry point
// `entry` of `module`, each matched to its stage input node by its index: false, with `*why`,
// where a value a predicate needs is not known, or no node of the entry is the attribute's. Where
// the module's code is not one the reader follows, an attribute only code the values remove reads
// stays active, where Metal answers it inactive.
bool RgfxSpecialiseStageAttributes(const RgfxAirEntries &module, const RgfxAirEntry &entry,
                                   const RgfxFunctionConstant *_Nullable values, uint32_t count,
                                   std::vector<RgfxStageAttributeDecl> &attributes,
                                   NSString *__strong _Nullable *_Nonnull why);

// Metal's objects of `attributes`, in their order: of MTLVertexAttributeInternal where `vertex` (a
// vertex function's, which answers the same objects as its vertexAttributes and its
// stageInputAttributes), else of MTLAttributeInternal (a kernel's stageInputAttributes). Each is
// made by `init` and its instance variables set: `_name`, `_attributeIndex`, `_attributeType` and
// `_flags`, whose bit 0 is isActive, bit 1 isPatchData and bit 2 isPatchControlPointData (measured:
// each bit set alone on objects of both classes against their getters, macOS 26.7.1 on the AMD
// 5300M and macOS 27.0.1 on the M3 Max, and the bits of every attribute Metal makes). nil, with
// `*why`, where Metal lacks the class or one of the instance variables.
NSArray *_Nullable RgfxStageAttributesMake(const std::vector<RgfxStageAttributeDecl> &attributes, bool vertex,
                                           NSString *__strong _Nullable *_Nonnull why);

// Metal's render pipeline reflection of its stages' answers, null for a stage the pipeline does not
// have: a vertex pipeline's (`vertex`, `fragment`), or a mesh pipeline's (`object`, `mesh`,
// `fragment`, with `mesh` not null). nil, with `*why`, as RgfxComputePipelineReflectionMake.
id _Nullable RgfxRenderPipelineReflectionMake(const RgfxStageReflection *_Nullable vertex,
                                              const RgfxStageReflection *_Nullable fragment,
                                              const RgfxStageReflection *_Nullable object,
                                              const RgfxStageReflection *_Nullable mesh,
                                              NSString *__strong _Nullable *_Nonnull why);

// The reflection the creators answer for a pipeline of these functions and descriptor, made with
// `options`: nil where the options ask for none, and nil, logged once per reason, where it is not
// made.
id _Nullable RgfxComputePipelineReflectionOf(id<MTLFunction> _Nullable kernel,
                                             MTLStageInputOutputDescriptor *_Nullable stageInput,
                                             MTLPipelineOption options);
id _Nullable RgfxRenderPipelineReflectionOf(id<MTLFunction> _Nullable vertex,
                                            MTLVertexDescriptor *_Nullable vertexDescriptor,
                                            id<MTLFunction> _Nullable fragment, MTLPipelineOption options);
// For tests: answers from then on of the classes `standIns` names in place of Metal's (each Metal
// class's name, to its stand-in, or to NSNull for one Metal is to lack), as on a release whose
// Metal has those; nil goes back to Metal's own.
void RgfxPipelineReflectionUseClassesForTests(NSDictionary<NSString *, id> *_Nullable standIns);

// The stage input attributes `function`, one of our libraries' (RgfxFunction), answers: those of
// Metal's own function of the same name and constant values, where its library has Metal's own
// library (the one Metal compiled, linked or stitched, or one made over the library's bytes) and
// Metal makes the function; else those its library declares for it, or where it declares none
// those of Metal's own unspecialised function in the library Metal compiled, as its constant values
// specialise them (RgfxSpecialiseStageAttributes). In Metal's objects (RgfxStageAttributesMake, of
// MTLVertexAttributeInternal for a vertex function); nil where Metal's function answers nil or
// none are declared, and nil, logged once per reason, where they are not made.
NSArray *_Nullable RgfxStageAttributesOf(id<MTLFunction> function);

// The reflection a function answers by itself (RgfxFunctionReflectionMake): nil, logged once per
// reason, where it is not made.
id _Nullable RgfxFunctionReflectionOf(id<MTLFunction> function);
id _Nullable RgfxMeshPipelineReflectionOf(id<MTLFunction> _Nullable object, id<MTLFunction> _Nullable mesh,
                                          id<MTLFunction> _Nullable fragment, MTLPipelineOption options);

NS_ASSUME_NONNULL_END
#endif

#endif // RGFX_PIPELINE_REFLECTION_H_
