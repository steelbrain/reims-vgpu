/*
 * RgfxGLFunction: a function of GL IR, which the device answers macOS's OpenGL renderer over
 * Metal (AppleMetalOpenGLRenderer) for each shader it compiles
 * (newFunctionWithGLIR:, newFunctionWithGLCoreIR: and newFunctionWithGLESIR:, each with and
 * without an inputs description). The renderer makes each variant of the shader from it with
 * newFunctionWithPluginData:bitcodeType:, and its pipelines of the variants.
 *
 * Metal's own devices keep the IR and the plugin data in the function, and lower the two to AIR
 * when a pipeline is made, in their compiler service. The device has none: a variant is lowered
 * here, in the renderer's process (RgfxGLLowering.hpp), to a .metallib of one function, which the
 * device makes a library of (newLibraryWithData:, so it reaches the host as any library does, by
 * its content key), and the variant is that library's function. The generator's return data
 * stays with it (RgfxGLPluginReturnData), for the pipeline reflection to answer as Metal's does.
 * A tessellated draw's kernel variant takes a patch control point input, which Metal compiles in
 * no kernel: its pipeline is made of the variant made a kernel under the pipeline's stage input
 * descriptor (RgfxGLStageInKernel), and answers the variant's reflection.
 * A render pipeline whose GL functions and vertex descriptor do not agree, which Metal's own
 * devices make, is made of variants lowered again to agree (RgfxGLLinkedDescriptor).
 *
 * Our own ObjC++ over public Metal API; it subclasses only NSObject, so it is unit-tested on the
 * Mac.
 */
#ifndef RGFX_GL_FUNCTION_H_
#define RGFX_GL_FUNCTION_H_

#import <Metal/Metal.h>

struct RgfxAirEntry; // RgfxAirArguments.hpp
struct RgfxGLLink;   // RgfxGLLowering.hpp

NS_ASSUME_NONNULL_BEGIN

@interface RgfxGLFunction : NSObject <MTLFunction>

/// A function of the GL IR at `ir` (a u32 length, then that many bytes, which are copied) of
/// stage `functionType`, on `device`. `inputsDescription` is kept as given. Nil where `ir` is
/// null.
- (nullable instancetype)initWithIR:(const void *_Nullable)ir
                       functionType:(MTLFunctionType)functionType
                  inputsDescription:(nullable id)inputsDescription
                             device:(id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/// The variant of the shader that `pluginData` selects: the function of the device's library of
/// the variant's .metallib, holding the generator's return data. Nil, logged once per reason,
/// where the variant is not lowered or the device makes no library or function of it.
/// `bitcodeType` (1 for GL, 3 for GL ES) does not change the lowering.
- (nullable id<MTLFunction>)newFunctionWithPluginData:(NSData *)pluginData bitcodeType:(uint8_t)bitcodeType;

/// The IR (its u32 length first), as the renderer gave it.
@property(nonatomic, readonly) NSData *rgfxIR;

/// The inputs description the renderer gave; nil where it gave none.
@property(nonatomic, readonly, nullable) id rgfxInputsDescription;

@end

/// Starts what the process's first variant needs of the disk, on a thread of the bundle's own, once a
/// process: the system's LLVM and GL generator are loaded, the generator's builtins read into the
/// system's file cache, and the names in the app's store of lowered variants listed
/// (RgfxGLStore.hpp). An OpenGL renderer's queue asks for it as it is made, which is before the app
/// draws, so the thread that draws first does not wait for the disk where this is done by then; a
/// variant asked for meanwhile waits for the libraries.
void RgfxGLMakeReady();

/// The GL code generator's return data of a variant RgfxGLFunction made; nil for any other
/// function, and for a variant it gave none.
NSData *_Nullable RgfxGLPluginReturnData(id<MTLFunction> _Nullable function);

/// Keeps `data` as `function`'s return data (RgfxGLPluginReturnData answers it).
void RgfxGLSetPluginReturnData(id<MTLFunction> function, NSData *_Nullable data);

/// A compute pipeline's kernel for `function` under `stageInput`, where `function` is a variant
/// RgfxGLFunction made of a kernel that takes a patch control point input (the vertex and control
/// stages of a tessellated draw, merged) and `stageInput` is not nil: YES, with `*kernel` the
/// function of the device's library of the kernel under the descriptor (RgfxGLSpecializeStageIn),
/// which takes no stage input, made once per descriptor and kept with the variant. `*kernel` is
/// nil, with `*error` set and the reason logged once, where it is not made. NO, writing nothing,
/// for any other function or a nil descriptor.
BOOL RgfxGLStageInKernel(id<MTLFunction> _Nullable function, MTLStageInputOutputDescriptor *_Nullable stageInput,
                         id<MTLFunction> _Nullable __strong *_Nonnull kernel, NSError *_Nullable *_Nullable error);

/// What a pipeline of the GL variants whose entry points are `vertex` and `fragment` (null for a
/// pipeline without one), of a vertex descriptor whose attributes have `formats` (MTLVertexFormat, 0
/// for an attribute it lacks), asks of each. A normalized format an integer input reads becomes its
/// codes' in `formats` (RgfxGLCodesFormat).
void RgfxGLLinksOf(const RgfxAirEntry &vertex, const RgfxAirEntry *_Nullable fragment, uint32_t formats[_Nonnull 31],
                   RgfxGLLink &vertexLink, RgfxGLLink &fragmentLink);

/// The descriptor to make `descriptor`'s render pipeline of, where its functions are variants
/// RgfxGLFunction made and one of them does not agree with the rest of the pipeline as the host
/// needs it to (RgfxGLLink): a copy whose functions are lowered again to agree. Each is made once
/// for what is asked of it, and kept with its variant and in the app's store. Nil where nothing is
/// asked, which every pipeline of other functions is, and, with the reason logged once, where a
/// function is not made: the pipeline is then the descriptor's own.
MTLRenderPipelineDescriptor *_Nullable RgfxGLLinkedDescriptor(MTLRenderPipelineDescriptor *descriptor);

NS_ASSUME_NONNULL_END

#endif // RGFX_GL_FUNCTION_H_
