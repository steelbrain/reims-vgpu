/*
 * RgfxTexture: the reims-graphics bundle's MTLTexture wrapper (resource slice,
 * following the RgfxBuffer worked example in RgfxBuffer.h / the wrapper convention
 * in RgfxResource.h).
 *
 * A device-placed texture is created by `+textureWithDescriptor:heap:heapOffset:
 * device:serializer:` with `heap` == RGFX_OBJ_NONE, which routes an
 * `RGFX_CMD_TEXTURE_CREATE` through the serialiser (picking the objId, the GPU
 * address and the resource id) and wraps the result. A heap-placed texture passes
 * the owning heap's objId and the placement offset; the host derives its address
 * from the heap it pinned, so no device address is picked. The device category
 * `newTextureWithDescriptor:` and the heap's `newTextureWithDescriptor:offset:`
 * are thin forwarders to this factory.
 *
 * The getters answer from the stored shape (the `RgfxTextureDescriptor` the create
 * carried) and the picked resource id. A view (`newTextureViewWithPixelFormat:` and its
 * longer forms, RGFX_CMD_TEXTURE_VIEW) is an RgfxTexture of its own shape and resource id
 * that keeps its texture and answers its memory (RgfxTexture.mm, "views"). Our own ObjC++: it conforms to the real
 * `MTLTexture` protocol but subclasses only NSObject (via RgfxResource), so it
 * instantiates and is unit-tested on the Mac.
 */

#ifndef RGFX_TEXTURE_H_
#define RGFX_TEXTURE_H_

#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>

#import "RgfxResource.h"

#include "RgfxObjectModel.hpp"   // RgfxObjId
#include "reims_graphics_wire.h" // RgfxTextureDescriptor (a typedef, not a tag)

#ifdef __cplusplus
#include <memory>

class RgfxRegion;
class RgfxSerializer;
class RgfxSlabs;
class RgfxTextureUploads;
#endif

#ifdef __cplusplus
/// The wire's RgfxTextureDescriptor of `d`: each Metal enum its raw value, the four swizzle
/// channels one byte each, red lowest (RgfxTexture.mm).
RgfxTextureDescriptor rgfxTextureDescriptorFromMTL(MTLTextureDescriptor *_Nonnull d);

/// Whether a texture of `d` of memory of its own takes more bytes than `maxLength` (the device's
/// maxBufferLength; 0 holds none back): every level of every slice and sample, in its format's
/// blocks, which its allocatedSize answers. The device's newTextureWithDescriptor: answers nil
/// for one, sending nothing, as the Intel 630 under macOS 26.7.1 answers nil past its
/// maxBufferLength (oracle_texdesc device: 2 GiB made, a row more nil), as a buffer and a heap
/// past it are nil there and here; the AMD 5300M makes one of 16 GiB and none of 20 GiB, its
/// maxBufferLength 3.2 GB (docs/graphics-kext/dgpu-oracle.md, Q24).
bool rgfxTexturePastLength(MTLTextureDescriptor *_Nonnull d, uint64_t maxLength);

/// The widest texture buffer (MTLTextureTypeTextureBuffer) Metal's descriptor validation takes, in
/// elements of any format: 268435456 (2^28), what the AMD 5300M and the Intel 630 under macOS
/// 26.7.1 and the M3 Max under macOS 27.0.1 answer to the device's maxTextureBufferWidth (SPI) and
/// take at the device's, a Private heap's and a Shared buffer's creators, 1-, 2-, 4-, 8- and
/// 16-byte formats alike, ending the process one element past it with the width line every type
/// gives (oracle_texdesc --texbuf, docs/graphics-kext/dgpu-oracle.md, Q24). MoltenVK makes a
/// texel buffer view's texture so, its width the view's elements.
constexpr uint64_t kRgfxMaxTextureBufferWidth = uint64_t{1} << 28;
#endif

NS_ASSUME_NONNULL_BEGIN

#ifdef __cplusplus
/// The kext's two calls a shared texture makes (RgfxUserClientABI.hpp's SharedTextureExport and
/// SharedTextureImport), which the device makes over its connection where the kext offers them
/// (kRgfxKextFeatureSharedTextures), and a test over a stand-in. `exportTexture` names the
/// process's texture `texture` by its token, the IOSurface `surfaceId`; `importTexture` opens the
/// texture the token `surfaceId` names as the process's new texture `texture` at resource id
/// `resourceId`, its descriptor in `*desc`. Each answers the device's status (RGFX_STATUS_OK),
/// or kRgfxShareNoStatus where the kext answered none.
struct RgfxTextureShareLink {
	uint32_t (*exportTexture)(void *context, uint64_t texture, uint32_t surfaceId);
	uint32_t (*importTexture)(void *context, uint64_t texture, uint64_t resourceId,
	                          uint32_t surfaceId, RgfxTextureDescriptor *desc);
	void *context;
};
constexpr uint32_t kRgfxShareNoStatus = ~0u;

/// The calls the device's shared textures take: `kext`, where the kext's word `kextFeatures`
/// offers them (kRgfxKextFeatureSharedTextures, which the kext sets only where the device's
/// FEATURES_EXT offers shared texture names); else null. A host that reads 0 there, one built
/// before the register among them, so gets nil from newSharedTextureWithDescriptor:,
/// newSharedTextureHandle and newSharedTextureWithHandle:, and none of their messages.
const RgfxTextureShareLink *_Nullable rgfxOfferedTextureShare(uint64_t kextFeatures,
                                                              const RgfxTextureShareLink *kext);
#endif

/// Metal's protocol of the textures a GPU driver makes (Metal's own, declared here by its name:
/// MTLTextureSPI's members and one more, `@24@0:8Q16`; measured under macOS 27.0.1). With Metal's
/// validation layer on, a render pass takes only such a texture, and ends the process at any
/// other: "texture is not a MTLTextureImplementation."
@protocol MTLTextureImplementation <MTLTexture>
- (NSString *)formattedDescription:(NSUInteger)indent;
@end

@interface RgfxTexture : RgfxResource <MTLTextureImplementation>

/// MTLTextureSPI's `swizzleKey`, which the system's GL renderer asks of every texture it samples
/// or draws to: the four channels of `swizzle`, one byte each, red lowest, as Metal's x86 devices
/// answer it (measured: macOS 26.7.1, an AMD 5300M and an Intel 630: 0x05040302 for the default
/// swizzle, of any pixel format, and 0x01020202 for a view of red, red, red, one).
- (uint32_t)swizzleKey;

/// Creates a texture of shape `descriptor`. When `heap` is RGFX_OBJ_NONE the
/// texture is device-placed (a GPU address is picked); otherwise it lies at
/// `heapOffset` in the heap `heap`. A resource id is picked either way, and given
/// back as the texture goes. Serialises an `RGFX_CMD_TEXTURE_CREATE` through
/// `serializer`; `device` is the owning shell (nil in a unit test). Returns nil if
/// `serializer` is null or `descriptor` is nil, or where no resource id is left
/// (every chunk of the guest's pool is held), as Metal answers a texture it cannot
/// make.
+ (nullable instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          heap:(RgfxObjId)heap
                                    heapOffset:(uint64_t)heapOffset
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

/// Creates a texture of shape `descriptor` over `buffer` from `offset`, each row `bytesPerRow`
/// apart, serialising an `RGFX_CMD_TEXTURE_FROM_BUFFER`; the texture keeps `buffer`, which its
/// `buffer`, `bufferOffset` and `bufferBytesPerRow` answer. Nil where textureWithDescriptor:
/// answers nil. Made by the buffer's public form (RGFX_TEXTURE_CREATOR_PUBLIC), from a descriptor
/// that asked its own storage mode.
+ (nullable instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                        buffer:(RgfxResource<MTLBuffer> *)buffer
                                        offset:(uint64_t)offset
                                   bytesPerRow:(uint64_t)bytesPerRow
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

/// As textureWithDescriptor:buffer:offset:bytesPerRow:device:serializer:, made by the guest's
/// creator `creator` (an `RGFX_TEXTURE_CREATOR_*`) from a descriptor that asked `askedStorage`,
/// which the message names, with whether `buffer` is a heap's, where the kext took
/// TEXTURE_CREATOR (RgfxSerializer::carriesTextureCreator). There, a texture the tiled creator
/// made tells the host of each didModifyData and level-0 replaceRegion: of it, of one level too
/// (TEXTURE_DID_MODIFY_DATA).
+ (nullable instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                        buffer:(RgfxResource<MTLBuffer> *)buffer
                                        offset:(uint64_t)offset
                                   bytesPerRow:(uint64_t)bytesPerRow
                                       creator:(uint32_t)creator
                                  askedStorage:(MTLStorageMode)askedStorage
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

/// As textureWithDescriptor:buffer:offset:bytesPerRow:device:serializer:, by Metal's linear form
/// (newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:), which takes a 2D array:
/// serialises an `RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER` carrying `bytesPerImage`.
+ (nullable instancetype)linearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                              buffer:(RgfxResource<MTLBuffer> *)buffer
                                              offset:(uint64_t)offset
                                         bytesPerRow:(uint64_t)bytesPerRow
                                       bytesPerImage:(uint64_t)bytesPerImage
                                              device:(nullable id<MTLDevice>)device
                                          serializer:(nullable RgfxSerializer *)serializer;

#ifdef __cplusplus
/// Creates a Managed texture of shape `descriptor` whose CPU copy is a Shared buffer of `slabs`
/// where given (the device took RGFX_FEATURE_MANAGED_TEXTURE_SLABS), as a device buffer of its
/// size takes (RgfxSlabs.hpp), else over a block of `region`, in the layout RgfxManagedLayout.hpp gives, which the guest maps:
/// `replaceRegion:` writes it and tells the host the region (RGFX_CMD_TEXTURE_REPLACE_REGION),
/// `getBytes:` reads it, and a blit encoder's synchronize has the host copy the GPU's copy into
/// it (docs/graphics-kext/design.md, Decided 4). Serialises the copy's Shared buffer and an
/// RGFX_CMD_MANAGED_TEXTURE_CREATE. Nil for a pixel format or shape no CPU copy holds
/// (rgfxManagedCopyHolds:), or where the slabs or the region have no room or no resource id is
/// left.
+ (nullable instancetype)managedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                               region:(RgfxRegion *)region
                                                slabs:(nullable RgfxSlabs *)slabs
                                               device:(nullable id<MTLDevice>)device
                                           serializer:(RgfxSerializer *)serializer;

/// Whether a CPU copy holds a Managed texture of `descriptor`: its pixel format has a block
/// (rgfxPixelFormatBlock) and its shape a layout (RgfxManagedLayout::init). It asks for no memory.
+ (BOOL)rgfxManagedCopyHolds:(nullable MTLTextureDescriptor *)descriptor;

/// newTextureWithDescriptor:'s texture of a Managed `descriptor` on a device with a region and a
/// route. Where a CPU copy holds its format and shape, managedTextureWithDescriptor:'s texture,
/// or nil, `*copyRefused` YES, where its copy could not be had: a Managed texture is never made
/// without its CPU copy because memory for one was refused, as its uploads would have nowhere to
/// go, and Metal's Managed texture has its copy or is not made. Where none holds them (depth,
/// stencil, multisample and the formats of no block, which Metal makes in Managed storage on an
/// Apple GPU, rgfxEndAtInvalidTextureDescriptor), the texture textureWithDescriptor: makes, with
/// no copy and no memory asked for one.
+ (nullable instancetype)textureWithManagedDescriptor:(MTLTextureDescriptor *)descriptor
                                               region:(RgfxRegion *)region
                                                slabs:(nullable RgfxSlabs *)slabs
                                               device:(nullable id<MTLDevice>)device
                                           serializer:(RgfxSerializer *)serializer
                                          copyRefused:(BOOL *_Nullable)copyRefused;

/// newSharedTextureWithDescriptor:'s texture of shape `descriptor`, which the caller has checked
/// as the device's plain create checks one: Private, other processes open it from its handles
/// (newSharedTextureHandle), each over the one token the texture keeps, an IOSurface of a page
/// that holds no texels, named to the kext at the first handle. Serialises an
/// RGFX_CMD_SHARED_TEXTURE_CREATE. Nil where `share` is null (the kext or the device carries no
/// shared textures), for any other storage mode, as Metal answers (measured:
/// tools/oracle/oracle_shtex.m refuse, the M3 Max and the AMD 5300M and Intel 630), and where
/// textureWithDescriptor: answers nil; nothing is posted then.
+ (nullable instancetype)sharedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                              device:(nullable id<MTLDevice>)device
                                          serializer:(nullable RgfxSerializer *)serializer
                                               share:(const RgfxTextureShareLink *_Nullable)share;

/// newSharedTextureWithHandle:'s texture: the one another process's shared texture (or this
/// process's) is, opened through the kext by the handle's token, of that texture's descriptor and
/// the handle's label, shareable, its handles over the same token. Nil for a nil handle, a handle
/// with no token this process holds, a token named nowhere, where `share` is null, and where the
/// kext or the device opened nothing; the resource id goes back then.
+ (nullable instancetype)textureFromSharedHandle:(nullable MTLSharedTextureHandle *)handle
                                          device:(nullable id<MTLDevice>)device
                                      serializer:(nullable RgfxSerializer *)serializer
                                           share:(const RgfxTextureShareLink *_Nullable)share;

/// Designated initialiser: wraps an already-created host texture. `objId`,
/// `gpuAddress` (0 when heap-placed) and `resourceId` are the guest-picked values
/// the create returned; `desc` is the mapped shape the getters answer from. The
/// texture gives `resourceId` back to `serializer` as it goes.
- (instancetype)initWithObjId:(uint64_t)objId
                   gpuAddress:(uint64_t)gpuAddress
                   resourceId:(uint64_t)resourceId
                   descriptor:(const RgfxTextureDescriptor &)desc
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_DESIGNATED_INITIALIZER;
#endif

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

/// Keeps the members of `descriptor` that the wire's texture descriptor does not carry
/// (allowGPUOptimizedContents, compressionType), which the texture answers. Each
/// factory calls it on the texture it made; until then the texture answers Metal's defaults.
- (void)rgfxTakeDescriptor:(nullable MTLTextureDescriptor *)descriptor;

#ifdef __cplusplus
/// Adds what a two-plane texture's texels are converted by, its surface's range and matrix, to its
/// gpuResourceID (RgfxTextureWord.hpp). The factory of a texture over a surface calls it.
- (void)rgfxTakeSurfaceFacts:(const RgfxSurfaceFacts &)facts;
#endif

@end

#ifdef __cplusplus
/// Whether a shader may read a texture's border texels, which its gpuResourceID then holds
/// (RgfxTextureWord.hpp): by Metal 4.1's read(sampler, ...), from macOS 27.
bool rgfxShadersReadBorders(void);
#endif

/// Ends the process, with Metal's words, at a descriptor Metal's texture descriptor validation
/// (`-[MTLTextureDescriptorInternal validateWithDevice:]`) ends it at, as the AMD 5300M and the
/// Intel 630 under macOS 26.7.1 end it at every texture creator (oracle_texdesc at the device's, a
/// Private heap's and a Shared buffer's; oracle_surftex over an IOSurface; Q12; Q20): one
/// assertion listing every rule broken, a line each: a width, height, depth or array length of 0
/// or past what the type takes (16384 a side, 2048 for a 3D texture's and an array's, and a
/// texture buffer's width kRgfxMaxTextureBufferWidth, at every creator alike), a format
/// the device lacks (Invalid, the three-channel formats, the packed 16-bit ones, sRGB R8 and RG8,
/// ASTC, ETC2, EAC, PVRTC, the XR10 formats, Unspecialized, every two-plane one, and
/// Depth24Unorm_Stencil8 and X24_Stencil8 as the lane answers no Depth24Stencil8, as the Intel 630
/// does), a depth, height, array length, sample count or level count the type does not take,
/// more levels than the size holds, a cube not square, a multisample texture of a format that has
/// none or a count the device does not make (`device`'s supportsTextureSampleCount:, else the x86
/// Macs' 2, 4 and 8), a compressed, depth or 4:2:2 format of a type it does not take, a 4:2:2
/// one of an odd width or with levels, a depth, stencil or multisample texture in Shared or
/// Managed storage, Memoryless storage and a storage mode Metal has no name for, and usage bit
/// 0x80. A type past MTLTextureTypeTextureBuffer ends it with no words, as there. The device's, the heaps' and a buffer's texture creators, by the public form and the
/// linear and tiled SPI, and the creator over an IOSurface, call it before they send the host
/// anything; it returns for any other descriptor. Where `device` is an Apple GPU
/// (rgfxAppleGPU), the rules are the M3 Max's, which differ in the formats it lacks, the
/// multisample formats and the storage it takes, and its compressed formats (RgfxTexture.mm).
void rgfxEndAtInvalidTextureDescriptor(MTLTextureDescriptor *descriptor, id<MTLDevice> device = nil);

/// Whether Metal's rules for `device` are an Apple GPU's: where `device` answers an Apple family
/// (Apple7, every Apple-silicon Mac's), and in an arm64 guest where it is the guest's device
/// (RgfxAppleRulesDevice), whatever families it answers, as every GPU an arm64 Mac has is Apple's.
/// False for nil.
bool rgfxAppleGPU(id<MTLDevice> _Nullable device);

/// Whether `device` responds to gpuCoreCount (MTLDeviceSPI): only an Apple GPU's (rgfxAppleGPU)
/// does, as the M3 Max's answers its 40 cores; the AMD Radeon Pro 5300M's and the Intel UHD 630's
/// devices do not respond to it (measured: macOS 26.7.1, oracle_caps), so neither does an x86-64
/// guest's. False for nil.
bool rgfxAnswersGpuCoreCount(id<MTLDevice> _Nullable device);

/// Ends the process, with the M3 Max's words, at a texture of a depth or stencil format over a
/// buffer's bytes, by the public newTextureWithDescriptor:offset:bytesPerRow: and the linear SPI,
/// where `device` is an Apple GPU (rgfxAppleGPU): the M3 Max under macOS 27.0.1 with no validation
/// layer ends it at Depth16Unorm, Depth32Float, Stencil8, Depth32Float_Stencil8 and X32_Stencil8
/// in Shared storage over a Shared buffer, after the descriptor's validation, which takes them
/// ("Linear texture: cannot create compressed, depth, or stencil textures", oracle_bundle Apple
/// buftex.depth*, linear.depth, 11-13). The x86 Macs end it at the descriptor's validation, at
/// the storage (rgfxEndAtInvalidTextureDescriptor). It returns for any other texture.
void rgfxEndAtLinearDepthStencil(MTLTextureDescriptor *descriptor, id<MTLDevice> _Nullable device);

/// Whether `format` is a block-compressed format the device has: BC1 to BC7, and on an Apple GPU
/// (rgfxAppleGPU) PVRTC, EAC, ETC2 and ASTC too.
bool rgfxBlockCompressedFormat(uint64_t format, id<MTLDevice> _Nullable device);

/// The format MPS is told of a texture of `format` in an arm64 guest (`-pixelFormat`,
/// RgfxTexture.mm, which says why): RGBA16Float for BGRA10_XR, BGR10_XR and their _sRGB twins,
/// whose reads and writes on the GPU convert between those values and the texels; else `format`.
constexpr MTLPixelFormat rgfxFormatForMps(MTLPixelFormat format)
{
	return format >= MTLPixelFormatBGRA10_XR && format <= MTLPixelFormatBGR10_XR_sRGB
	           ? MTLPixelFormatRGBA16Float
	           : format;
}

/// Whether the device's and a heap's texture creators answer nil for `descriptor`, past Metal's
/// validation, sending nothing: on an Apple GPU, a two-plane Y'CbCr or RGB format or Unspecialized
/// (263), as the M3 Max under macOS 27.0.1 answers at both (oracle_texdesc device and heap,
/// fmt.ycbcr500 and fmt.unspecialized). The two-plane XR10 formats, RGB10A8_2P_XR10 (550) and its
/// sRGB twin (551), are made: Metal on the M3 Max makes a texture of either of its own memory, as
/// the Vulkan platform's tests that compare theirs with Metal's make them
/// (two_plane_xr10_fills_off_a_surface_are_metals, heap_texture_sizes_are_metals), and 14.6.1's
/// WindowServer, on a display that answers extended range, flattens a window's layers into a
/// Private one of usage ShaderRead and RenderTarget and ends the process at a nil.
/// A buffer's
/// creator (`overBuffer`) answers nil for them too, as the Vulkan platform makes no texture of
/// one over a buffer. The x86 Macs end the process at each of them in the validation.
bool rgfxDeviceMakesNoTextureOf(MTLTextureDescriptor *_Nullable descriptor,
                                id<MTLDevice> _Nullable device, bool overBuffer = false);

/// Whether the device's texture creator answers nil for the raw format `format`, past Metal's
/// validation, sending nothing: RGBA16Float_XR (556), as the AMD 5300M under macOS 26.7.1 answers
/// at 1, 4 and 8 samples and the M3 Max under macOS 27 at 1 and 4 (measured: oracle_shtex
/// formats, a Private 2D texture of each, the device's plain and shared creators alike). The Intel
/// 630 makes it; the x86 guest answers as the 5300M does, and the arm64 guest as the M3 does.
bool rgfxDeviceMakesNoTextureOfFormat(uint64_t format);

/// Ends the process, with Metal's words, where a heap's texture creator ends it after the
/// descriptor's validation, as the AMD 5300M and the Intel 630 under macOS 26.7.1 end it at a
/// Private heap (oracle_texdesc heap): a descriptor of another storage mode than the heap's, but,
/// on an Apple GPU, a Memoryless one, which the M3 Max makes there.
void rgfxEndAtHeapStorageMismatch(MTLTextureDescriptor *descriptor, MTLStorageMode heapMode,
                                  id<MTLDevice> device = nil);

/// Ends the process, with Metal's words, where `minimumLinearTextureAlignmentForPixelFormat:` ends
/// it on the x86-64 Macs, and returns for the 64 raw formats both answer (256), alike on the AMD
/// 5300M and the Intel 630 under macOS 26.7.1 with no validation layer: of every raw value from 0
/// to 799, and 1000, 1023, 4096 and 65535 (oracle_bundle linalign), they answer 46 of the SDK's
/// formats and 18 of no name there (84, 85, 300 to 304, 313 to 315, 323 to 325, 556, 586, 587, 628
/// and 629), and end the process at every other: the block-compressed and 4:2:2 formats ("Linear
/// textures do not support compressed pixel formats"), the depth and stencil ones ("...
/// depth/stencil pixel formats"), and every other value, a format the device lacks, which Metal
/// names MTLPixelFormatInvalid (Invalid itself, sRGB R8 and RG8, the three-channel formats, PVRTC,
/// EAC, ETC2, ASTC, the packed 16-bit ones, D24S8 and X24S8 as the lane answers no
/// Depth24Stencil8, as the Intel 630 does, Unspecialized, the XR10 formats, the Y'CbCr ones, and
/// values no format has).
/// On an Apple GPU (`device`, rgfxAppleGPU), the M3 Max's rules under macOS 27.0.1 with no
/// validation layer (oracle_bundle Apple linalign, 11-13, the same raw values): it answers 175
/// values, among them those the x86 Macs lack but Invalid, D24S8 and X24S8 (B5G6R5, A1BGR5, ABGR4,
/// sRGB R8 and RG8, Unspecialized, the two-plane and XR10 formats) and values of no name in the SDK
/// (26, 44, 66, 116, 501, 504, 521, 524, 546 to 548, 560, 562 to 613 and 615 to 629); it ends the
/// process at every compressed format it has (PVRTC, EAC, ETC2 and ASTC too, and 185, 191, 203,
/// 209, 221 and 227) with the compressed words, at 651 and 652 too with the depth/stencil words,
/// and at every other value as Invalid (rgfxLinearAlignmentAnswer).
void rgfxEndAtUnalignableLinearFormat(MTLPixelFormat format, id<MTLDevice> _Nullable device = nil);

/// The device's queue for the CPU's copies into and out of its textures, made at the first one
/// and kept with the device; nil for a nil device.
id<MTLCommandQueue> _Nullable rgfxCopyQueue(id<MTLDevice> _Nullable device);

/// Commits `cb`, a copy on that queue, and waits for it: whether the device made it. `reads` says it
/// copies out of a texture for the CPU, which leaves the rows read ahead as they are.
bool rgfxMakeCopy(id<MTLDevice> _Nullable device, id<MTLCommandBuffer> _Nullable cb, bool reads);

#ifdef __cplusplus
/// A device whose texture uploads need not be waited for: textureUploads, null where its host
/// orders no queue's buffers after another's (RgfxTextureUploads.hpp).
@protocol RgfxTextureUploading <NSObject>
- (std::shared_ptr<RgfxTextureUploads>)textureUploads;
@end
#endif

/// A device that holds a reserve for the CPU's copies into and out of its textures whose staging
/// buffer was refused (RgfxCopyReserve, RgfxUploads.h): RgfxMetalDevice.
@protocol RgfxCopyReserving <NSObject>
/// Runs `body` with the reserve's buffer, its bytes and its size, one copy at a time: the reserve
/// is the device's, made as it started, so the copy takes no memory. Where the device has none,
/// it is made once more first, and where that is refused too the process ends
/// (RgfxCopyReserve::use); so `body` always runs. `staging` is the staging buffer's length that
/// was refused, which the end's line says.
- (void)rgfxUseCopyReserveFor:(uint64_t)staging
                         body:(NS_NOESCAPE void (^)(id<MTLBuffer> buffer, uint8_t *bytes,
                                                     uint64_t size))body;
@end

/// What minimumLinearTextureAlignmentForPixelFormat: does at `format` on `device`
/// (rgfxEndAtUnalignableLinearFormat): answers it, or ends the process as at a compressed format,
/// a depth or stencil one, or one the device lacks (Invalid).
enum class RgfxLinearAlignmentAnswer { kAnswered, kCompressed, kDepthStencil, kInvalid };
RgfxLinearAlignmentAnswer rgfxLinearAlignmentAnswer(MTLPixelFormat format,
                                                    id<MTLDevice> _Nullable device = nil);

/// Ends the process, with Metal's words, where newTextureWithDescriptor:iosurface:plane: ends it on
/// the AMD 5300M and the Intel 630 under macOS 26.7.1 (oracle_surftex, docs/graphics-kext/
/// dgpu-oracle.md, Q20). At the descriptor's own validation, over any surface
/// (rgfxEndAtInvalidTextureDescriptor, every two-plane format among those the device lacks, Q13).
/// Then over a surface without planes: at a type other than 2D or TextureBuffer, a depth other than 1, more
/// than one level, rows wider than the surface's bytesPerRow (a compressed or 4:2:2 format's
/// counted in its blocks), a depth or stencil format, a plane other than 0, and more rows than
/// the surface's. Over a plane of a surface with planes, on an Apple GPU (rgfxAppleGPU), at a
/// Cube or CubeArray type, as the M3 Max under macOS 27.0.1 ends it at a plane of a one-plane
/// BGRA surface and the luma plane of a 420v one ("carriesComplexTexture || numFaces == 1",
/// oracle_surftex Apple), where the x86 Macs make it. The device's creator calls it before it
/// sends the host anything; it returns for any other texture, which the creator makes, or answers
/// nil for (rgfxSurfaceMakesNoTextureOf, RgfxIOSurfaceTexture).
void rgfxEndAtInvalidSurfaceTexture(MTLTextureDescriptor *descriptor, IOSurfaceRef surface,
                                    NSUInteger plane, id<MTLDevice> device = nil);

/// Whether newTextureWithDescriptor:iosurface:plane: answers nil for `descriptor`, past what it
/// ends the process at (rgfxEndAtInvalidSurfaceTexture), sending nothing: on an Apple GPU
/// (rgfxAppleGPU), a compressed format it has (rgfxBlockCompressedFormat: BC, PVRTC, EAC, ETC2,
/// ASTC), and a two-plane format of 4:2:0 or 4:2:2 chroma of an odd width or height that is a
/// render target or that a shader writes, as the M3 Max under macOS 27.0.1 answers over a surface
/// without planes, a one-plane surface's plane and either plane of a 420v surface (oracle_surftex
/// Apple, Q20); 4:4:4 and XR10 ones it makes. The x86 Macs make a BC texture wherever its rows fit
/// and end the process at every two-plane format (rgfxEndAtInvalidTextureDescriptor).
bool rgfxSurfaceMakesNoTextureOf(MTLTextureDescriptor *_Nullable descriptor,
                                 id<MTLDevice> _Nullable device);

/// Ends the process, with Metal's words, at a view of a texture in `from`, of `fromType`,
/// `levelCount` levels and `sliceCount` slices, that Metal's validation ends it at on the AMD 5300M
/// and the Intel 630 under macOS 26.7.1 with no validation layer (oracle_bundle view.*): in no
/// format (MTLPixelFormatInvalid), but where `device` is an Apple GPU (rgfxAppleGPU), as the M3
/// Max under macOS 27.0.1 answers nil for it (oracle_bundle Apple view.noformat, 11-13); in a
/// format of one texel a block of other bytes than the texture's (RGBA16Float in RGBA8Unorm); and,
/// for a view naming its type, levels and slices (`subrange`), levels or slices past the
/// texture's, a type of another family (a 2D texture as 3D), or a cube's slices not a multiple of
/// six. The M3 Max ends the process at each of these in the same words (oracle_bundle Apple
/// view.*, 11-13). It returns for any other view, among them those the oracles did not measure
/// (empty ranges, other slice counts, compressed formats), which the bundle answers nil.
void rgfxEndAtViewMetalEnds(MTLPixelFormat from, MTLTextureType fromType, uint64_t levelCount,
                            uint64_t sliceCount, MTLPixelFormat format, MTLTextureType type,
                            NSRange levels, NSRange slices, bool subrange,
                            id<MTLDevice> _Nullable device = nil);

/// A device whose linear texture alignment the bundle's own callers ask without
/// `minimumLinearTextureAlignmentForPixelFormat:`, which ends the process at some formats
/// (rgfxEndAtUnalignableLinearFormat), where Metal's own creators do not.
@protocol RgfxLinearAlignmentSource <NSObject>
- (NSUInteger)rgfxLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format;
@end

#if defined(__arm64__)
/// The device of an arm64 guest (RgfxMetalDevice), whose texture rules are an Apple GPU's
/// (rgfxAppleGPU) though it answers no Apple family while the host lets it answer none
/// (device_info.rs, cap_apple_families): an arm64 Mac's GPU is always Apple's, and the guest's
/// frameworks make what an Apple GPU takes, such as a texture of a two-plane format, which the
/// x86 Macs' rules end the process at.
@protocol RgfxAppleRulesDevice <NSObject>
- (BOOL)rgfxAppleRules;
@end
#endif

NS_ASSUME_NONNULL_END

#endif // RGFX_TEXTURE_H_
