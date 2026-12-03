/*
 * RgfxFunction: the reims-graphics bundle's MTLFunction wrapper. A function is a
 * pure guest-side reference — an entry point in a library, optionally specialised
 * by function constants — that a pipeline create names by (library objId +
 * entry-point name + constants). There is no FUNCTION_CREATE wire message and no
 * host handle of its own, so a function carries the sentinel objId RGFX_OBJ_NONE
 * (RgfxObjectModel.hpp: "0 names no object"); its identity is the library objId
 * and name it holds. RgfxLibrary's `-newFunctionWithName:` vends it.
 *
 * Our own ObjC++: it conforms to MTLFunction but subclasses only NSObject (via
 * RgfxResource), so it instantiates and is unit-tested on the Mac.
 */

#ifndef RGFX_FUNCTION_H_
#define RGFX_FUNCTION_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#include "reims_graphics_wire.h" // RgfxFunctionConstant

#ifdef __cplusplus
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "RgfxAirArguments.hpp" // RgfxAirFunction
#include "RgfxClMode.hpp"         // RgfxClBindings
#include "RgfxFunctionConstants.hpp" // RgfxStageAttributeDecl
#include "RgfxSerializer.hpp"   // RgfxLinkedFunctionRef
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxFunction : RgfxResource <MTLFunction>

/// A function reference naming `name` in `library`, specialised by `count` function
/// constants at `constants` (may be null when `count` is 0; the constants are copied).
/// The function keeps `library` alive, so the host still holds it when a pipeline is
/// made from the function, as Metal's functions outlive their library. `device`/
/// `serializer` are the owning library's (both may be nil in a unit test). Returns nil
/// if `name` is nil.
+ (nullable instancetype)functionWithLibrary:(nullable RgfxResource *)library
                                        name:(NSString *)name
                                   constants:(nullable const RgfxFunctionConstant *)constants
                                       count:(uint32_t)count
                                      device:(nullable id<MTLDevice>)device
                                  serializer:(nullable RgfxSerializer *)serializer;

/// Designated initialiser. Holds `library` (and its objId), the entry-point name
/// (copied) and a copy of the `count` function constants at `constants`.
- (nullable instancetype)initWithLibrary:(nullable RgfxResource *)library
                                    name:(NSString *)name
                               constants:(nullable const RgfxFunctionConstant *)constants
                                   count:(uint32_t)count
                                  device:(nullable id<MTLDevice>)device
                              serializer:(nullable RgfxSerializer *)serializer
    NS_DESIGNATED_INITIALIZER;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

/// The library this function's entry point lives in (the objId a pipeline create
/// names it by). RGFX_OBJ_NONE if the function was made without one.
@property(nonatomic, readonly) uint64_t rgfxLibraryObjId;

/// The entry-point name, as a NUL-terminated C string valid for the function's
/// lifetime (what a pipeline create copies to the wire).
- (const char *)rgfxEntryPointUTF8;

/// The function constants that specialise this function (null when none), and
/// their count. Borrowed: valid for the function's lifetime.
- (nullable const RgfxFunctionConstant *)rgfxConstants;
- (uint32_t)rgfxConstantCount;

/// Sets the indices of the required constants the process gave no value (the library's
/// rgfxResolveConstants): their records among rgfxConstants hold 0, which the host's compile takes,
/// where Metal's reflection of the function takes them as constants of no value.
- (void)rgfxSetUnvaluedConstants:(const std::vector<uint32_t> &)indices;

/// The constants the process gave values: rgfxConstants less those rgfxSetUnvaluedConstants:
/// names, which the function's reflection is specialised by (RgfxPipelineReflectionOf.mm).
- (std::vector<RgfxFunctionConstant>)rgfxValuedConstants;

/// Sets the stage `functionType` answers: the library reads it from the .metallib's
/// function list. A function made without it answers the placeholder stage.
- (void)rgfxSetFunctionType:(MTLFunctionType)type;

/// Whether the library told the function's stage (rgfxSetFunctionType:): where it did not,
/// `functionType` answers the placeholder stage.
- (BOOL)rgfxFunctionTypeKnown;

/// Sets the options `options` answers: those of the descriptor the function was made
/// from (`newFunctionWithDescriptor:`). A function made by name answers none.
- (void)rgfxSetOptions:(MTLFunctionOptions)options;

/// Sets the descriptor's `specializedName` (`newFunctionWithDescriptor:`): the name `name`
/// answers, and the one a pipeline that links the function resolves references to it by
/// (measured on an M3 Max, macOS 27.0.1). The entry point stays the one it was made from.
- (void)rgfxSetSpecializedName:(NSString *)specializedName;

/// The specialized name as a NUL-terminated C string valid for the function's lifetime;
/// null where the function was made with none.
- (nullable const char *)rgfxSpecializedNameUTF8;

/// The 32 bytes of a function's bitcode hash (bitCodeHash), as the runtime's SPI types it.
typedef struct {
	uint8_t bytes[32];
} RgfxBitCodeHash;

/// Sets the hash bitCodeHash answers: the library reads the 32 bytes from the entry's HASH tag
/// in the .metallib's function list.
- (void)rgfxSetBitCodeHash:(const uint8_t *)hash;

/// Sets what `patchType` and `patchControlPointCount` answer: the library reads them from the
/// .metallib's function list (a post-tessellation vertex function's TESS tag). A function made
/// without them answers MTLPatchTypeNone and -1, as Metal's answer for a function with no
/// [[patch]].
- (void)rgfxSetPatchType:(MTLPatchType)type controlPointCount:(NSInteger)count;

/// Sets the function Metal's own library made of the same entry point (`shadow`, an extern
/// function of the library's shadow, RgfxLibrary): what Metal's Core Image link reads in this
/// function's place, since it reads Metal's internal objects no RgfxFunction holds. A function
/// with a shadow hands each message it does not implement to the shadow, which answers it as
/// Metal's own function of the same entry point: Core Image reflects its kernels through Metal's
/// private getters (measured: macOS 26.6.1, `-returnType`). Each selector so handed is logged
/// once per class ("RGFX: answered by Metal's own function: -[RgfxFunction returnType]").
- (void)rgfxSetShadow:(id<MTLFunction>)shadow;

/// The shadow `rgfxSetShadow:` set; nil for none.
- (nullable id<MTLFunction>)rgfxShadow;

/// Sets the constant values the function was made with (`newFunctionWithName:constantValues:`
/// and `newFunctionWithDescriptor:`), which its shadow is made with (rgfxShadowOrMake). Copied.
- (void)rgfxSetShadowConstantValues:(nullable MTLFunctionConstantValues *)values;

/// The shadow, made where there is none from the library's shadow: by entry point, as Metal's
/// library answers newFunctionWithName: (measured: macOS 27), for a function made with no
/// constant values and no specialized name; else by a descriptor of the entry point, the constant
/// values and the specialized name, as the stitch of a function MPS specialises needs it (measured:
/// macOS 26.6.1 on the RTX 5080 host, Metal's own library on this device makes it and stitches
/// it). nil where the library has no shadow, or Metal's own library made no such function, which
/// is logged once.
- (nullable id<MTLFunction>)rgfxShadowOrMake;

/// The library the function was made from; nil where it was made without one.
- (nullable RgfxResource *)rgfxLibrary;
/// The reflection of the buffer the function takes at `bufferIndex`
/// (newArgumentEncoderWithBufferIndex:reflection:): that binding as its pipelines reflect it, built
/// from its AIR (RgfxStageReflectionOf), else that binding of its library's reflection of it; nil,
/// logged, where there is neither.
- (nullable MTLArgument *)rgfxArgumentOfBufferAtIndex:(NSUInteger)bufferIndex;

#ifdef __cplusplus
/// Sets the entry point's binding arguments, as its AIR module declares them: the library reads
/// them from the bitcode its .metallib holds for the entry point (RgfxAirArguments.hpp).
- (void)rgfxSetAirFunction:(std::shared_ptr<const RgfxAirFunction>)air;
/// The arguments `rgfxSetAirFunction:` set; null where the library could not read them, so
/// which textures the function writes is unknown.
- (std::shared_ptr<const RgfxAirFunction>)rgfxAirFunction;
/// Sets a visible function's signature, as its AIR module declares it: the library reads it from
/// the bitcode its .metallib holds for the function (RgfxAirArguments.hpp). The function then
/// answers -returnType, -arguments and -bindings from it (RgfxReflection.h) where Metal's own
/// function would make them with its device's compiler, which ours does not have: nil and an
/// empty array for one that is not stitchable; Metal's own function answers where it is null, or
/// of a type the reader does not know.
- (void)rgfxSetAirVisible:(std::shared_ptr<const RgfxAirVisible>)visible;
/// Marks the function as a kernel's of OpenCL mode (newFunctionWithPluginData:bitcodeType: of 2):
/// what its pipelines bind, which their reflection follows (RgfxClMode.hpp), and the plugin data
/// it was made with, which `pluginData` answers.
- (void)rgfxSetClBindings:(std::shared_ptr<const RgfxClBindings>)bindings pluginData:(NSData *)pluginData;
/// Sets the stage input attributes the function's entry declares, as its library's metadata
/// holds them (rgfxReadStageAttributes; none for a function of no stage input): what its
/// vertexAttributes and stageInputAttributes answer, as its constant values specialise them
/// (RgfxStageAttributesOf).
- (void)rgfxSetDeclaredStageAttributes:(const std::vector<RgfxStageAttributeDecl> &)attributes;
/// Copies what `rgfxSetDeclaredStageAttributes:` set into `out`: false where it was not set, the
/// library having read no metadata of the function.
- (BOOL)rgfxDeclaredStageAttributes:(std::vector<RgfxStageAttributeDecl> &)out;
/// What `rgfxSetClBindings:pluginData:` set; null for any other function.
- (std::shared_ptr<const RgfxClBindings>)rgfxClBindings;
#endif

/// The function a pipeline of OpenCL mode is made of, which the GL renderer asks of each kernel
/// of an OpenCL program it builds (with 32 bytes of plugin data
/// and bitcodeType 2; measured: macOS 26.7.1). Metal answers a new function of
/// the same name and stage holding the plugin data, and Metal links the kernel for OpenCL mode as
/// it makes the pipeline. Ours is a new function of the same entry point, with the plugin return
/// data Metal's has (RgfxGLPluginReturnData, RgfxClMode.hpp); the host links the kernel
/// (RGFX_COMPUTE_PIPELINE_OPENCL_MODE). nil, logged once per reason, where the plugin data or
/// bitcodeType is not the renderer's, the host makes no pipeline of OpenCL mode
/// (RGFX_FEATURE_OPENCL_MODE), or the kernel binds what the rule does not cover. bitcodeType is an
/// unsigned char, as Metal's (measured type on the M3 Max, macOS 27).
- (nullable id<MTLFunction>)newFunctionWithPluginData:(NSData *)pluginData bitcodeType:(uint8_t)bitcodeType;

/// The function SPI RenderBox reads as it keys its pipelines: the SHA-256 of the function's
/// bitcode, valid for the function's life (measured type: r^{?=[32C]}16@0:8).
- (const RgfxBitCodeHash *)bitCodeHash;

/// Marks the function as made with no constant values (`-newFunctionWithName:`) from an entry
/// that declares the constants `declared` (by name, non-empty). Metal answers them from
/// `functionConstantsDictionary` and builds no pipeline of such a function (measured: its
/// pipeline creators assert); a function specialised by values answers none.
- (void)rgfxSetUnspecialisedConstants:(NSDictionary<NSString *, MTLFunctionConstant *> *)declared;

/// Whether the function declares constants and was made with no values for them: a pipeline of
/// it ends the process (rgfxEndAtUnspecialised:role:pipeline:device:).
- (BOOL)rgfxUnspecialised;

/// Ends the process where `function` is an unspecialised RgfxFunction (rgfxUnspecialised), as
/// Metal's validation of a pipeline descriptor naming it does, with its words: `pipeline` the
/// descriptor's kind ("Compute", "Render", "Mesh Render", "Tile Render") and `role` the
/// function's place in it ("function", "vertexFunction", ...). Any other function goes on.
+ (void)rgfxEndAtUnspecialised:(nullable id<MTLFunction>)function
                          role:(NSString *)role
                      pipeline:(NSString *)pipeline
                        device:(nullable id<MTLDevice>)device;

@end

#ifdef __cplusplus
/// The functions a pipeline stage links, as its create sends them: their references,
/// and the group names those of a group point into.
struct RgfxLinkedFunctionList {
	std::vector<RgfxLinkedFunctionRef> refs;
	std::deque<std::string> groups;
};

/// `function` as a pipeline's linked function names it, in list `list` (an RGFX_LINKED_*) and,
/// for RGFX_LINKED_GROUP, group `group`: its library, name, constants, options and
/// specializedName, each pointing into `function`, which outlives the reference.
RgfxLinkedFunctionRef RgfxLinkedFunctionRefOf(RgfxFunction *function, uint32_t list,
                                              const char *_Nullable group);

/// Appends `linked`'s functions to `out` in the wire's order: its functions, its
/// binary functions, each group's in the order of their names, then its private
/// functions, each with the options it was made with. Answers the first that is not
/// an RgfxFunction (another device's library made it, so it names no library the host
/// holds), leaving `out` partly filled; nil when every one is, or `linked` is nil.
id<MTLFunction> _Nullable RgfxCollectLinkedFunctions(MTLLinkedFunctions *_Nullable linked,
                                                     RgfxLinkedFunctionList &out);

/// The refusal of a pipeline that links `linked`'s functions, where one in any of its lists is an
/// unspecialised RgfxFunction (rgfxUnspecialised): Metal's compiler error, the x86 Macs' or, on a
/// device that answers as an Apple GPU, the M3 Max's. So each linked function the host is sent was
/// made with constant values or by a descriptor, or declares none, and the host makes it with its
/// values, none among them too, as a stage's function. nil where none is, or `linked` is nil.
NSError *_Nullable RgfxUnspecialisedLinkedError(MTLLinkedFunctions *_Nullable linked,
                                                id<MTLDevice> _Nullable device);
#endif

NS_ASSUME_NONNULL_END

#endif // RGFX_FUNCTION_H_
