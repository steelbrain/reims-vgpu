//! The device-info caps blob: the host fills [`RgfxDeviceInfo`] from the
//! platform's [`DeviceCaps`] and [`IdentityCaps`], so the guest bundle's `MTLDevice`
//! answers `supportsFamily:` of every family, `supportsFeatureSet:` of every
//! feature set, its identity (the host GPU's real name among it), the limits and
//! the feature queries as the host device does on the Vulkan platform. A query the platform cannot answer (a runtime gap, an `Err`
//! or `None` in the caps) is reported as unsupported here, never guessed yes.
//! Where the lane's own device can do less than the host GPU, its answer is the
//! lane's ([`lane`]'s table).
//!
//! The decoder does not touch this: [`super::GraphicsDevice`] writes it once at
//! the device's init into the region at
//! [`RGFX_DEVICE_INFO_OFFSET`](reims_vgpu_graphics::wire::RGFX_DEVICE_INFO_OFFSET),
//! and the guest bundle reads it there, not a guest command.

use reims_vgpu_graphics::wire::{
    RGFX_DEVICE_ARCHITECTURE_NAME_LEN, RGFX_DEVICE_INFO_COUNTER_POINTS, RGFX_DEVICE_INFO_FAMILIES,
    RGFX_DEVICE_INFO_FEATURE_SETS, RGFX_DEVICE_INFO_FORMATS, RGFX_DEVICE_INFO_IDENTITY_FLAGS,
    RGFX_DEVICE_INFO_SIZES, RGFX_DEVICE_INFO_SPARSE_TILES, RGFX_DEVICE_INFO_VERSION,
    RGFX_DEVICE_NAME_LEN, RgfxDeviceInfo, RgfxFormatAnswers,
};
use reims_vgpu_vulkan::core::platform::caps::{
    COUNTER_SAMPLING_POINTS, DeviceCaps, FAMILIES, FEATURE_SETS, Flags, FormatAnswers,
    IdentityCaps, Limits, SAMPLE_COUNTS, SDK_FAMILIES, SDK_PIXEL_FORMATS, SPARSE_PAGE_SIZES,
    SPARSE_SAMPLE_COUNTS, feature_set_family,
};
use reims_vgpu_vulkan::core::raise::RaiseResult;

use crate::GuestArch;

/// `MTLGPUFamilyMetal4`.
const MTL_GPU_FAMILY_METAL4: i64 = 5002;

/// Whether the device makes mesh render pipelines and draws them (`RGFX_FEATURE_MESH_PIPELINES`):
/// where the platform answers `supportsMeshShaders` yes. Metal3's answer does not say it: every Mac
/// GPU that answers Metal3 makes them, the x86 Macs' AMD and Intel GPUs too (measured:
/// `guest/bundle/tools/oracle/oracle_mesh` on the AMD Radeon Pro 5300M and the Intel UHD Graphics
/// 630, macOS 26.7.1, and the M3 Max, macOS 27.0.1), and a host's GPU without Vulkan's mesh stages
/// answers Metal3 and makes none.
pub(crate) fn makes_mesh_pipelines(identity: &IdentityCaps) -> bool {
    identity.flags.supports_mesh_shaders == Some(true)
}

/// Whether the device makes the guest's rasterization rate maps on its platform
/// (`RGFX_FEATURE_RATE_MAPS`): where the platform answers a largest layer count of one or more,
/// which the device info gives the guest, yes. rt makes none and answers 0, so the device offers
/// no rate map, and the guest's `supportsRasterizationRateMapWithLayerCount:` answers no for every
/// count and `newRasterizationRateMapWithDescriptor:` nil, with no message to the host.
pub(crate) fn makes_rate_maps(identity: &IdentityCaps) -> bool {
    identity
        .sizes
        .largest_rasterization_rate_map_layer_count
        .is_some_and(|layers| layers >= 1)
}

/// Whether the device makes a Shared heap the guest's `newHeapWithDescriptor:` asks of it
/// (`HEAP_CREATE` of storage mode Shared), for a guest of `guest`'s architecture: an arm64
/// guest's yes, as an Apple silicon Mac's Metal makes one, of either heap type, with textures in
/// it (the M3 Max, macOS 27.0.1); an x86-64 guest's no, as the x86 Macs' Metal ends the process at
/// its descriptor, "Heap Descriptor Validation / Shared storage mode disallowed", for either heap
/// type and with or without its validation layer (measured: the AMD Radeon Pro 5300M and the
/// Intel UHD Graphics 630, macOS 26.7.1, potluck jobs 79571 and 79572). The guest's bundle
/// ends an x86-64 guest's process there itself and sends nothing (`guest/bundle/src/RgfxHeap.mm`),
/// so a `HEAP_CREATE` of a Shared heap from one is refused unmade
/// (`GraphicsDecoder::set_refuses_shared_heaps`). The heaps the bundle lays over its own Shared
/// memory (`HEAP_OVER_POOL`, `HEAP_OVER_HOST_MEMORY`), which hold its Shared
/// buffers and the textures over them, are not the guest's heaps, and are made for either guest.
pub(crate) fn makes_shared_heaps(guest: GuestArch) -> bool {
    guest == GuestArch::Arm64
}

/// 1 when the query answered a present `true`; 0 for a present `false` or a host
/// gap (an `Err`). A gap is never reported as support.
fn bit(answer: &RaiseResult<bool>) -> u8 {
    u8::from(matches!(answer, Ok(true)))
}

/// 1 for a present `true`; 0 for a `false` or a query the platform has no answer of.
fn known(answer: Option<bool>) -> u8 {
    u8::from(answer == Some(true))
}

/// `text` in `out`, cut at `out`'s length on a character's boundary; its length.
fn put_text(out: &mut [u8], text: &str) -> u32 {
    let mut len = text.len().min(out.len());
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    out[..len].copy_from_slice(&text.as_bytes()[..len]);
    // At most 256 bytes: lossless.
    len as u32
}

/// `answers` as the blob holds them; a value the blob's field cannot hold (no such answer is
/// known) is 0, no answer.
fn format_answers(answers: &FormatAnswers) -> RgfxFormatAnswers {
    let mut out = RgfxFormatAnswers {
        format: u32::try_from(answers.format).unwrap_or(0),
        texture_buffer_alignment: answers
            .texture_buffer_alignment
            .and_then(|a| u32::try_from(a).ok())
            .unwrap_or(0),
        // Past 65535 none, where the guest answers the device's largest, which is at least it.
        linear_alignment: answers
            .linear_alignment
            .and_then(|a| u16::try_from(a).ok())
            .unwrap_or(0),
        ..RgfxFormatAnswers::default()
    };
    if let Some(tiles) = answers.sparse_tiles {
        for (out, tile) in out.sparse_tiles.iter_mut().zip(tiles) {
            if let (Ok(w), Ok(h), Ok(d)) = (
                u16::try_from(tile[0]),
                u16::try_from(tile[1]),
                u16::try_from(tile[2]),
            ) {
                *out = [w, h, d];
            }
        }
    }
    out
}

/// The index of `family` in [`SDK_FAMILIES`].
fn at(family: i64) -> usize {
    SDK_FAMILIES
        .iter()
        .position(|&f| f == family)
        .unwrap_or_else(|| unreachable!("{family} is an SDK family"))
}

/// A feature that the rows of Apple's Metal Feature Set Tables require of an Apple GPU family.
/// [`WIRED`] lists those the lane's wire, decoder and bundle carry; the bundle answers each other
/// one's members as Metal answers a device without the feature, and marks them
/// `RGFX_UNSUPPORTED`. A shader's piece ([`Piece::UlongAtomicMinMax`]) has no members: the
/// platform translates it, and it is in [`WIRED`] once the platform makes it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Piece {
    /// `MTLArgumentEncoder`, from the device, a function and an encoder (argument buffers tier 1).
    ArgumentEncoders,
    /// Placement in an `Automatic` heap, and `heapTextureSizeAndAlignWithDescriptor:` (resource
    /// heaps).
    AutomaticHeaps,
    /// A pass's sample positions (programmable sample positions).
    SamplePositions,
    /// `MTLIOCommandQueue` and its file handles (fast resource loading).
    IoCommandQueues,
    /// Texture views, the stencil texture views among them.
    TextureViews,
    /// Indirect command buffers, render and compute, and their executions.
    IndirectCommandBuffers,
    /// Memory barriers in a compute indirect command buffer.
    ComputeIndirectBarriers,
    /// `MTLBinaryArchive`.
    BinaryArchives,
    /// Tile pipelines and a pass's tile size (tile shaders).
    TilePipelines,
    /// `imageblockMemoryLengthForDimensions:` (imageblocks).
    Imageblocks,
    /// A tile dispatch of a nonsquare tile.
    NonsquareTileDispatch,
    /// Sparse textures, and the resource state encoder that maps them.
    SparseTextures,
    /// `MTLResidencySet`.
    ResidencySets,
    /// `MTLLogState` (shader logging).
    ShaderLogging,
    /// Shader validation chosen per pipeline.
    ShaderValidation,
    /// Acceleration structures and intersection functions (ray tracing).
    RayTracing,
    /// Visible function tables and function handles (function pointers).
    FunctionPointers,
    /// `MTLDynamicLibrary`.
    DynamicLibraries,
    /// Rasterization rate maps (variable rasterization rate).
    RasterizationRateMaps,
    /// Mesh pipelines and their draws (mesh shading).
    MeshShading,
    /// `setColorAttachmentMap:`.
    ColorAttachmentMapping,
    /// `MTLTextureViewPool`.
    TextureViewPools,
    /// The Metal 4 programming model.
    Metal4,
    /// Placement sparse buffers and textures.
    PlacementSparse,
    /// 64-bit atomic minimum and maximum using `ulong`, on both buffers and textures, which the
    /// tables give Apple8 on macOS alone (the note to their "64-bit atomics" row, an Apple9 one).
    /// A shader's piece, which no wire message carries: the platform translates the shader. rt
    /// refuses the texture form (`atomic_min` and `atomic_max` of a `ulong` texture) on every
    /// device, so the piece is not in [`WIRED`]: it joins it when rt makes that form, and until
    /// then it holds Apple8 and the families after it back.
    UlongAtomicMinMax,
    /// Mesh draws in an indirect command buffer.
    IndirectMeshDraws,
    /// Memory barriers in a render indirect command buffer.
    RenderIndirectBarriers,
    /// `setDepthTestMinBound:maxBound:` (depth bounds testing).
    DepthBounds,
}

/// The pieces each Apple family's rows add to the family before it, Apple1 to Apple11, read from
/// the 2026-10-23 edition of Apple's Metal Feature Set Tables. Its first Apple column is Apple2:
/// Apple1, which left the tables with the A7, answers as Apple2, as Metal answers on an M3 Max and
/// as metal2vulkan's family audit reads it, so Apple1 takes Apple2's pieces. Apple11 has no column
/// in any edition, and adds none.
const APPLE_PIECES: [(i64, &[Piece]); 11] = {
    use Piece as P;
    [
        (
            1001,
            &[
                P::ArgumentEncoders,
                P::AutomaticHeaps,
                P::SamplePositions,
                P::IoCommandQueues,
                P::TextureViews,
            ],
        ),
        (1002, &[]),
        (
            1003,
            &[
                P::IndirectCommandBuffers,
                P::ComputeIndirectBarriers,
                P::BinaryArchives,
            ],
        ),
        (1004, &[P::TilePipelines, P::Imageblocks]),
        (1005, &[P::NonsquareTileDispatch]),
        (
            1006,
            &[
                P::SparseTextures,
                P::ResidencySets,
                P::ShaderLogging,
                P::ShaderValidation,
                P::RayTracing,
                P::FunctionPointers,
                P::DynamicLibraries,
                P::RasterizationRateMaps,
            ],
        ),
        (
            1007,
            &[
                P::MeshShading,
                P::ColorAttachmentMapping,
                P::TextureViewPools,
                P::Metal4,
            ],
        ),
        (1008, &[P::PlacementSparse, P::UlongAtomicMinMax]),
        (1009, &[P::IndirectMeshDraws, P::RenderIndirectBarriers]),
        (1010, &[P::DepthBounds]),
        (1011, &[]),
    ]
};

/// The pieces the lane carries: argument encoders (the host's layout, `ARGUMENT_LAYOUT`, and the
/// sampler ids `SAMPLER_STATE` answers), texture views (`TEXTURE_VIEW`), placement in an Automatic
/// heap with the heap texture size (`HEAP_TEXTURE_SIZE_AND_ALIGN`), a pass's sample positions
/// (after its colour records, `RGFX_PASS_FLAG_SAMPLE_POSITIONS`), indirect command buffers, render
/// and compute, with the memory barriers of a compute one's commands (`ICB_CREATE`, `ICB_WRITE`
/// and `ICB_SLOTS`, and their executions' render and compute ops), and two the bundle does in the guest with no wire
/// message: binary archives (`RgfxBinaryArchive`: no compiled code crosses) and IO queues
/// (Metal's own IO queue and file handles over the bundle's device, `RgfxMetalDevice+IO.h`), and
/// mesh shading
/// (`MESH_RENDER_PIPELINE_CREATE` and the object and mesh stages' render ops, where the platform
/// makes mesh pipelines: [`makes_mesh_pipelines`]). Mesh draws in an indirect command buffer are
/// not: no mesh pipeline the bundle makes supports them, as on the x86 Macs. And rasterization
/// rate maps (`RATE_MAP_CREATE`, `RATE_MAP_RESET` and `RATE_MAP_QUERY`, and a pass's map after its
/// other records, `RGFX_PASS_FLAG_RATE_MAP`), whose layer counts are the platform's, and which the
/// device offers only where the platform makes a layer ([`makes_rate_maps`]). Function
/// pointers (`FUNCTION_HANDLE_CREATE`, `FUNCTION_TABLE_CREATE` and `FUNCTION_TABLE_SET`, and a
/// compute pass's table bindings) are carried in compute pipelines alone, so their piece stays out
/// of this list until a render pipeline's are carried too, and so are dynamic libraries
/// (`DYNAMIC_LIBRARY_CREATE`, and the run of libraries that ends a compute create).
/// A piece joins this list when its wire messages, its decoding and its bundle members land (a
/// shader's piece, when the platform makes it), and
/// the Apple families it holds back rise with it once every piece up to Apple7's is here
/// ([`cap_apple_families`]).
const WIRED: &[Piece] = &[
    Piece::ArgumentEncoders,
    Piece::AutomaticHeaps,
    Piece::SamplePositions,
    Piece::TextureViews,
    Piece::IndirectCommandBuffers,
    Piece::ComputeIndirectBarriers,
    Piece::BinaryArchives,
    Piece::IoCommandQueues,
    Piece::MeshShading,
    Piece::RasterizationRateMaps,
];

/// `MTLGPUFamilyApple7`, the M1's: the first Apple family a Mac's GPU answers. A Mac's GPU
/// answers no Apple family (an Intel or AMD GPU) or every one from Apple1 to Apple7 at least (an
/// Apple silicon GPU); none answers Apple1 or Apple2 without Apple7.
const FIRST_MAC_APPLE_FAMILY: i64 = 1007;

/// `identity` with each Apple family answered yes only where the platform answers yes and `wired`
/// holds every piece of its rows and of each Apple family's before it ([`APPLE_PIECES`]) and of
/// Apple7's and each family's before it ([`FIRST_MAC_APPLE_FAMILY`]), and each iOS feature set of
/// a family so lowered answered no with it. Short of Apple7, the device answers no Apple family,
/// as an Intel or AMD Mac's GPU does:
/// the guest's frameworks choose their paths by the families a Mac's GPU answers together, and
/// Apple1 and Apple2 without Apple3 is no Mac's. On those answers RenderBox makes its passes'
/// extra attachments memoryless and uses them in a way Metal fails: every command buffer it
/// renders an app's icon in failed with `MTLCommandBufferErrorInvalidResource` and the icons
/// were blank (measured, an x86-64 macOS 26 guest); with no Apple family it renders them.
fn cap_apple_families(identity: &mut IdentityCaps, wired: &[Piece]) {
    let holds = |pieces: &[Piece]| pieces.iter().all(|piece| wired.contains(piece));
    let mut carried = APPLE_PIECES
        .iter()
        .filter(|(family, _)| *family <= FIRST_MAC_APPLE_FAMILY)
        .all(|(_, pieces)| holds(pieces));
    let mut lowered = [false; SDK_FAMILIES.len()];
    for (family, pieces) in APPLE_PIECES {
        carried &= holds(pieces);
        if !carried {
            identity.families[at(family)] = Some(false);
            lowered[at(family)] = true;
        }
    }
    for (answer, &set) in identity.feature_sets.iter_mut().zip(&FEATURE_SETS) {
        if feature_set_family(set).is_some_and(|family| lowered[at(family)]) {
            *answer = Some(false);
        }
    }
}

/// The guest's device's answers where they are not the platform's: what the lane does not
/// carry yet. The guest's `MTLDevice` is the lane's own, which can do only what the wire, the
/// bundle and the decoder carry, so it answers no to a feature they lack whatever the host GPU
/// answers, and an app takes its fallback instead of sending a selector the bundle does not
/// implement. Each row names what it waits on, and goes when that lands:
///
/// | answer | the lane's | waits on |
/// |---|---|---|
/// | `supportsFamily:` of Apple1 to Apple11, and `supportsFeatureSet:` of the iOS sets that go with them | the platform's, but no from the first Apple family whose rows need a piece the lane lacks, and no for every one while the lane lacks a piece of Apple7's rows or of a family's before it ([`cap_apple_families`]): today no for every one, as an Intel or AMD Mac's GPU answers, though the lane carries Apple1's to Apple3's pieces | each piece in [`APPLE_PIECES`] up to Apple7's the lane lacks, from Apple4's tile pipelines and imageblocks on, then each later family's |
/// | `supportsFamily:` of Mac1, Mac2, Common1 to Common3 and Metal3 | the platform's | nothing [`APPLE_PIECES`] lists: it lists the Apple families' pieces alone, and the pieces of Apple1 and Apple2 these rows were held to (argument encoders, automatic heaps, sample positions and IO command queues) the lane carries |
/// | `supportsFamily:` of Metal4 | no | the `MTL4` API: its command queues and buffers, argument tables, compiler and allocators |
/// | `supportsRaytracing`, `supportsRaytracingFromRender`, `supportsPrimitiveMotionBlur` | no | acceleration structures, their builds, and intersection function tables |
/// | `supportsFunctionPointersFromRender` | no, as the AMD Radeon Pro 5300M answers | a render pipeline's visible function tables and function handles: the lane carries a compute pipeline's alone |
/// | `supportsRenderDynamicLibraries` | no, as the AMD Radeon Pro 5300M answers | a render pipeline's preloaded and linked dynamic libraries: the lane carries a compute pipeline's alone |
/// | `supportsPlacementSparse` | no | placement sparse buffers and textures |
/// | `supportsCounterSampling:` | no, at every point | counter sample buffers |
/// | `supportsFeatureSet:` of `macOS_ReadWriteTextureTier2` (10002) | for an x86-64 guest yes where `readWriteTextureSupport` answers tier 2 and no where it answers less, the pair each x86 Mac answers; for an arm64 guest the platform's no, as the M3 Max answers ([`lane_feature_sets`]) | nothing: the pairs real Macs answer |
/// | `supportsTextureWriteRoundingMode:` | no, for modes 1 and 2, as the AMD Radeon Pro 5300M and the Intel UHD 630 answer (macOS 26.7.1, `oracle_caps`), where the M3 Max answers yes for both: no pipeline create carries a rounding mode, so the host's pipelines round as the runtime's default, toward zero, whatever the descriptor asks, and a pipeline asked for mode 2, to nearest even, would round toward zero | a render, mesh and compute pipeline create's rounding mode on the wire, which the runtime takes |
/// | `maximumConcurrentCompilationTaskCount` | the guest's own logical processor count, its `hw.logicalcpu`, at either state of `shouldMaximizeConcurrentCompilation`, which the guest's device reads in the guest (the bundle's `rgfxConcurrentCompilationTaskCount`) | nothing: a choice, the one count both Macs measured answer at YES, and the M3 Max's at NO, where the 2019 MacBook Pro's GPUs answer 2 |
/// | `location`, `locationNumber`, `maxTransferRate` | for an x86-64 guest a card in the first slot, and its link's rate where it has memory of its own; for an arm64 guest the platform's, none ([`lane_location`]) | nothing: where the guest finds the device |
/// | `recommendedMaxWorkingSetSize` | on a GPU that shares the CPU's memory, three quarters of the guest's RAM rounded down to 16 KiB, or the platform's where that is less or the host maps no RAM; on a GPU of its own memory the platform's ([`lane_working_set`]) | nothing: a choice |
/// | `maxBufferLength` | the platform's, but at most three quarters of `recommendedMaxWorkingSetSize`, rounded down to 16 KiB, and at most 2 GiB ([`lane_max_buffer_length`], [`BUFFER_LENGTH_CAP`]) | nothing: a choice, under the most the platform's shaders address in a buffer |
/// | `isFramebufferReadSupported` (SPI) | no for an x86-64 guest; the platform's for an arm64 guest ([`lane_flags`]) | nothing: a choice |
/// | `maxComputeThreadgroupMemory` (SPI) | for an x86-64 guest the device's `maxThreadgroupMemoryLength`; for an arm64 guest the platform's ([`lane_limits`]) | nothing: what the device takes |
/// | `supportsTextureSampleCount:` | the platform's for an x86-64 guest; for an arm64 guest the platform's, but no for 8, as an Apple silicon Mac's Metal answers ([`lane_sample_counts`]) | nothing: the Mac's answer |
/// | `supportsTileShaders`, `supportsNonSquareTileShaders`, `supportsImageBlocks` (SPI) | no ([`lane_flags`]) | tile pipelines, their non-square dispatch and imageblocks, Apple4's and Apple5's pieces |
///
/// The rows marked "a choice" are answers real Macs give, picked from those the lane can keep for
/// what they cost the host (docs/graphics-kext/dgpu-oracle.md, "Reading the oracles").
///
/// `hasUnifiedMemory` is the platform's: the decoder keeps `Managed` resources in one copy or two
/// by the same answer (docs/graphics-kext/design.md, Decided 4).
///
/// `minimumLinearTextureAlignmentForPixelFormat:` and the SPI `linearTextureAlignmentBytes` and
/// `deviceLinearTextureAlignmentBytes` are the platform's too, but for an x86-64 guest at least the
/// line the host's GPU writes back ([`lane_linear_alignment`]), as each Mac answers its own GPU's
/// (256 bytes on an AMD Radeon Pro 5300M and an Intel UHD 630, 16 on an Apple M3 Max, macOS
/// 26.7.1). The platform's is the alignment of a texture's offset and rows in a buffer at which the
/// host GPU's linear images hold it in place (`Device::minimum_linear_texture_alignment` of the
/// runtime, which reads the rows of the driver's own linear images of the format, made to be read,
/// rendered to and written by shaders: the smallest power of two, from the texel's bytes on, that
/// rounds a row to the image's: 256 on RADV and 128 on NVIDIA's driver, read from its records on
/// the hosts, 2026-11-12; the texel's own bytes, 1 to 16, on ANV, which rounds a row to nothing
/// more). The selector answers each format's own, as the format answers carry it
/// ([`RgfxFormatAnswers::linear_alignment`]), and the SPI ones the largest of the formats a buffer
/// backs. The Macs measured answer one value for every format, but a host GPU may ask more of
/// larger texels: a Radeon RX 550 answers 256 bytes for texels of 1 to 4 bytes, 512 for 8 and 1024
/// for 16 (read on 2026-11-12). With the largest for every format, a texture of smaller texels at
/// its own alignment was nil: Geekbench's `MPSImageGaussianBlur` source on the RX 550, `RGBA8Unorm`
/// rows of 7680 bytes over a buffer, against 1024. The guest's frameworks lay the rows of a texture
/// over a buffer out at a multiple of the answer, and an x86-64 guest's device answers nil to one off
/// it, as the 5300M's does, an arm64 guest's to one off an Apple silicon Mac's 16 bytes alone, as
/// an app made for one may lay rows at that without asking (`RgfxBuffer.mm`): over a cold boot and a 15 s Safari scroll of a macOS 11.7.11
/// guest on a Radeon 780M, 1399 textures were shadows for their pitch with the device answering 16
/// (A8 rows of 64 and 128 bytes, a BGRA8 surface 463 pixels wide at 1856), and 11 with it answering
/// 512. A layout at the GPU's own pitch is one the runtime takes in place: on NVIDIA's driver only
/// that pitch is (the tight row rounded up to 128), so rows at another multiple of 128, such as the
/// tight row rounded up to 256, are the runtime's shadow.
///
/// The answer moves only the layouts the guest's frameworks make by it. The device's tiled form
/// (`newTiledTextureWithBytesNoCopy:` and a buffer's `newTiledTextureWithDescriptor:offset:
/// bytesPerRow:`) takes a texture at any offset and pitch, as the 5300M's does (`RgfxBuffer.mm`),
/// and WindowServer makes textures by it over the images other processes hand it, in no-copy
/// buffers over pages it maps read-only, each buffer at the start of a page and the texels where
/// the image puts them. In a desktop and Finder walk of a macOS 26.7.2 guest on a Radeon 780M,
/// the device answering 256 for every format such a texture had, 233 of them were the runtime's
/// shadows: 134 icons of 128 x 128 `BGRA8Unorm` 32 bytes into their buffers with rows of 512
/// bytes, one more 32 bytes in with rows of 320, and 98 at offset 0 with rows at multiples of 32
/// bytes off 256 (192 for widths of 42 to 48 pixels, 128 for 26 to 32). Textures of the tiled form
/// over writable pages keep their own layouts too: `A8Unorm` 256 bytes in, rows at multiples of
/// 64 bytes. RADV takes a `LINEAR` plane only at an offset and a row pitch that are multiples of
/// 256 bytes on GFX9 to GFX11 (the pitch 128 on GFX12; Mesa 26.2.6's
/// `ac_surface_override_offset_stride`, which `radv_image`'s layout calls for an explicit
/// modifier's plane), so such textures are shadows there at any answer of the device's. On an
/// Iris Xe, over a walk of every step of the same guest, 514 of the 515 read-only ones lay in
/// place.
///
/// An IOSurface's rows follow two other answers. A surface made with no pitch named
/// (`IOSurfaceCreate`, and CoreVideo's buffers and pools) takes rows at IOSurface's own
/// alignment, `IOSurfaceGetPropertyAlignment(kIOSurfaceBytesPerRow)`: 64 bytes on the 5300M's Mac
/// (macOS 26.7.1), and here the device info's `linear_row_alignment` where the guest's kext raises
/// it to that. CoreAnimation names the rows of its backing stores' surfaces itself, rounded to the
/// device's `iosurfaceTextureAlignmentBytes` and to no less than 64 bytes, and IOSurface keeps
/// them. The guest's device answers Metal's 16 for `iosurfaceTextureAlignmentBytes` and
/// `iosurfaceReadOnlyTextureAlignmentBytes` (the 5300M, the 630 and the M3 Max answer the first
/// 16), not the platform's answers this info carries: CoreAnimation makes no texture of a surface
/// whose rows are not at a multiple of the answer, and other code's surfaces keep IOSurface's own
/// rows (the bundle's `kRgfxIOSurfaceTextureAlignmentBytes`; macOS 26.7.2 guests answering an
/// RTX 3090's and an RTX 2080's 128 drew Safari's pages blank). So a texture over a backing store
/// at a pitch that is not the GPU's is the runtime's shadow. metal2vulkan measured a macOS 26.7.2
/// guest's surfaces on RADV at 4032 bytes for 1001 `BGRA` pixels, 7360 for 1831 and 14656 for
/// 3662, IOSurface's 64-byte rows, before the kext raised them.
fn lane(mut identity: IdentityCaps, guest_ram: Option<u64>) -> IdentityCaps {
    cap_apple_families(&mut identity, WIRED);
    identity.families[at(MTL_GPU_FAMILY_METAL4)] = Some(false);
    let f = &mut identity.flags;
    for no in [
        &mut f.supports_raytracing,
        &mut f.supports_raytracing_from_render,
        &mut f.supports_primitive_motion_blur,
        &mut f.supports_render_dynamic_libraries,
        &mut f.supports_placement_sparse,
    ] {
        *no = Some(false);
    }
    identity.counter_sampling = [Some(false); 5];
    let unified = identity.flags.has_unified_memory == Some(true);
    let z = &mut identity.sizes;
    z.recommended_max_working_set_size =
        lane_working_set(z.recommended_max_working_set_size, unified, guest_ram);
    z.max_buffer_length =
        lane_max_buffer_length(z.max_buffer_length, z.recommended_max_working_set_size);
    identity
}

/// `recommendedMaxWorkingSetSize`, which the guest's kext also states as the GPU's memory
/// (`VRAM,totalMB`, its `RgfxMemorySize.hpp`) and [`lane_max_buffer_length`] follows, on a GPU
/// that shares the CPU's memory (`unified`) for a guest with `guest_ram` bytes of RAM where the
/// host maps it: three quarters of that RAM, rounded down to 16 KiB, or the platform's where that
/// is less, as on a host whose RAM leaves the device less than the guest's (the Vulkan platform's
/// `limit_beside_the_guest`: 4 GiB for a guest of 8 on a host of 16); on a GPU of its own memory, or with no map, the platform's. A Mac's GPU that shares
/// its memory answers a share of the Mac's RAM, from an Intel UHD Graphics 630's 1610612736 bytes
/// of 64 GiB (0.023, macOS 26.7.1) to an Apple M3 Max's 55662788608 of 64 GiB (0.81, macOS
/// 27.0.1), and three quarters lies between. The Vulkan platform answers the host GPU's
/// device-local memory, which on a GPU that shares the CPU's memory is a share of the host's RAM
/// and can be more than the guest's: guests of 8 GiB were told 11864629248 bytes on a Radeon 780M
/// (macOS 11.7.11, 12.7.6 and 26.7.2) and 24950464512 on an Iris Xe (macOS 14.8.9). A GPU of its
/// own memory answers that memory, as an AMD Radeon Pro 5300M answers 4278190080 bytes, its 4 GiB
/// less 16 MiB (macOS 26.7.1), whatever the Mac's RAM: the platform's answer is the host GPU's
/// own, less what the host's video and desktop keep of it. Over a cold boot and a Safari scroll of a macOS 14.8.9 guest on an Iris Xe, told
/// 24950464512, 5726617600, 4278190080 or 1610612736 bytes, the guest's work was the same: the
/// runtime's blocks, the page's frames and the display's presents.
///
/// The RAM is what the host's memory map holds
/// ([`GraphicsConfig::memory_map`](crate::GraphicsConfig::memory_map)): on QEMU's `q35`, the
/// guest's RAM (guests of 8 GiB were told 6442450944 bytes, three quarters of it, in macOS
/// 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2 on a Radeon 780M, and in 14.8.9 and 26.7.2
/// on an Iris Xe); on its `vmapple` under TCG on Linux, the guest's RAM too (macOS 14.6.1, 15.6.1
/// and 26.6.2 guests of 8 GiB were told 6442450944 bytes on a Radeon 780M); on its `vmapple` under
/// HVF on a Mac, the guest's RAM and the firmware's 1 MiB and the config's 64 KiB, which add
/// 816 KiB to the answer for a guest of 8 GiB (a macOS 27.0.1 guest on an Apple M3 Max was told
/// 6443286528 bytes, 0.7505 of its `hw.memsize`).
fn lane_working_set(platform: Option<u64>, unified: bool, guest_ram: Option<u64>) -> Option<u64> {
    const PAGE: u64 = 16 << 10;
    match (platform, guest_ram) {
        (Some(set), Some(ram)) if unified => Some(set.min(ram / 4 * 3 / PAGE * PAGE)),
        (set, _) => set,
    }
}

/// The most `maxBufferLength` answers, whatever the platform and the working set: 2 GiB, the
/// Intel UHD 630 Mac's own answer (2147483648 bytes, docs/graphics-kext/dgpu-oracle.md, Q9).
/// The Vulkan platform's runtime has one direct access form for a buffer argument, which needs a
/// buffer of at most 2 GiB. Each Mac answers its own GPU's (an AMD Radeon Pro 5300M 3208642560
/// bytes, an Apple M3 Max 41747087360), so a guest's frameworks take 2 GiB as a real Mac's answer.
const BUFFER_LENGTH_CAP: u64 = 1 << 31;

/// `maxBufferLength`: the platform's, but at most three quarters of its
/// `recommended_max_working_set_size`, rounded down to 16 KiB, and at most [`BUFFER_LENGTH_CAP`];
/// the platform's under that cap alone
/// where it gives no working set, and none where it gives no answer. Three quarters is the rule
/// both Macs measured with GPU memory of their own answer by: an AMD Radeon Pro 5300M (macOS
/// 26.7.1) 3208642560 of 4278190080 bytes, three quarters exactly, and an Apple M3 Max (macOS
/// 27.0.1) 41747087360 of 55662788608, three quarters rounded down to its 16 KiB pages. It keeps the
/// answer to a buffer the host's memory can hold: the Vulkan platform answers the driver's
/// `maxBufferSize` (a terabyte on an RTX 5080), which no allocation reaches, and its working set is
/// the GPU's device-local memory. The cap keeps it to a buffer the platform's shaders address
/// whole, in its direct form. Never above the platform's answer.
fn lane_max_buffer_length(platform: Option<u64>, working_set: Option<u64>) -> Option<u64> {
    const PAGE: u64 = 16 << 10;
    let length = match (platform, working_set) {
        (Some(length), Some(set)) => Some(length.min(set / 4 * 3 / PAGE * PAGE)),
        (length, _) => length,
    };
    length.map(|length| length.min(BUFFER_LENGTH_CAP))
}

/// The device's answer to a linear texture alignment the platform answers as `platform`, for a
/// guest of `guest`'s architecture: for an x86-64 guest no less than `line`, the bytes the host's
/// GPU writes back whole for a store to a part of them ([`DeviceCaps::written_line`]). ANV rounds
/// a row to its texel's bytes (1 to 16) where its GPUs write back 64: an app that laid two
/// textures of a buffer out by that answer had both in one line, and a shader's store to the one
/// put old bytes over what the CPU had written to the other. The x86 Macs answer 256, which
/// would keep them apart as well, but more rows would be longer at 256 than the driver's own, and
/// where the driver holds the memory at its own rows alone, a texture with longer ones is the
/// runtime's shadow, copied in and out. For an arm64 guest the platform's, as an Apple silicon
/// Mac's GPU answers 16.
fn lane_linear_alignment(platform: u64, guest: GuestArch, line: u64) -> u64 {
    match guest {
        GuestArch::X86_64 => platform.max(line),
        GuestArch::Arm64 => platform,
    }
}

/// The device's `NSUInteger` SPI answers where the lane's differ from the platform's, for a guest
/// of `guest`'s architecture: `maxComputeThreadgroupMemory`, for an x86-64 guest the device's
/// `maxThreadgroupMemoryLength` where the platform answers more, as the AMD Radeon Pro 5300M and
/// the Intel UHD 630 answer the two alike, 65536 bytes each (macOS 26.7.1, `oracle_caps`). The
/// Vulkan platform answers Metal's 65536 on the M3 Max, but its runtime refuses a kernel's
/// threadgroup memory past `maxThreadgroupMemoryLength` (32,752 or 32,768 bytes), so a guest
/// framework that sized a kernel by the x86 Macs' rule, by either answer, would have its pipeline
/// refused. For an arm64 guest the platform's, the M3 Max's 65536 against its 32768, the pair
/// Apple's frameworks meet on that Mac, whose Metal refuses a kernel past 32768 too.
///
/// And the two linear texture alignments, each [`lane_linear_alignment`]'s over `line`.
fn lane_limits(mut limits: Limits, guest: GuestArch, line: u64) -> Limits {
    for alignment in [
        &mut limits.linear_texture_alignment_bytes,
        &mut limits.device_linear_texture_alignment_bytes,
    ] {
        *alignment = lane_linear_alignment(*alignment, guest, line);
    }
    if guest == GuestArch::X86_64 {
        limits.max_compute_threadgroup_memory = limits
            .max_compute_threadgroup_memory
            .min(limits.max_threadgroup_memory_length);
    }
    limits
}

/// The device's `BOOL` SPI answers where the lane's differ from the platform's, for a guest of
/// `guest`'s architecture:
/// - `isFramebufferReadSupported`, for an x86-64 guest no, as an AMD Radeon Pro 5300M answers,
///   where an Intel UHD 630 answers yes (macOS 26.7.1, measured again on 2026-11-09): of the two
///   answers the x86 Macs give, the one that steers the guest's frameworks off reading their
///   attachments in a fragment function, which costs the Vulkan platform most (an input
///   attachment, or the pixel interlock), onto the paths they take on an AMD Mac. For an arm64
///   guest the platform's, as an Apple silicon Mac's GPU answers yes (an Apple M3 Max, macOS
///   27.0.1): CoreAnimation in an arm64 guest compiles framebuffer fetch into its generic shader
///   by this answer, and that shader blends against the fetched destination whatever the answer,
///   so with no it blended against NaN and drew the menu bar black in 14.6.1, 15.6.1, 26.6.2 and
///   27.0.1 guests (Metal on the M3 Max writes the same NaN for that pipeline and its buffers).
///   The platform answers yes where
///   its compile layer fetches a colour attachment at all (KosmicKrisp, RADV, ANV and NVIDIA); a
///   pipeline that fetches an attachment of a format the runtime does not fetch on the host's GPU
///   (the one- and two-channel 8-bit sRGB formats on ANV and NVIDIA, and the packed 16-bit ones
///   and `RGB9E5Float` on NVIDIA) is a gap its creator answers nil for
///   (`reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused_error`);
/// - `supports_gl_raster_modes`, by which the guest's OpenGL renderer is given AMD's settings
///   (`guest/bundle/src/RgfxGLCaller.hpp`), for an x86-64 guest the platform's, and for an arm64
///   guest no, which keeps the settings it has: no arm64 guest has run under the others. A yes
///   needs OpenGL's clip space too, whose z runs from -w to w: under AMD's settings the renderer
///   leaves it to the driver, and on a platform that clips at Metal's 0 every OpenGL picture loses
///   what lies nearer than the middle of its depth range, VLC's film, drawn at z = -1, with it
///   (`guest/bundle/tools/gl_cases.m`, the ortho-* cases);
/// - `stores_srgb`, by which Metal Performance Shaders write the 8-bit sRGB formats
///   (`guest/bundle/src/RgfxFormatTable.hpp`), for an arm64 guest the platform's, and for an x86-64
///   guest no, as no GPU of an x86 Mac writes them and its macOS asks for none written;
/// - `supportsTileShaders`, `supportsNonSquareTileShaders` and `supportsImageBlocks` no, as the
///   5300M and the UHD 630 answer: the lane carries neither tile pipelines, nor their non-square
///   dispatch, nor imageblocks ([`Piece::TilePipelines`], [`Piece::NonsquareTileDispatch`],
///   [`Piece::Imageblocks`]).
fn lane_flags(mut flags: Flags, guest: GuestArch) -> Flags {
    match guest {
        GuestArch::X86_64 => {
            flags.is_framebuffer_read_supported = false;
            flags.stores_srgb = false;
        }
        GuestArch::Arm64 => flags.supports_gl_raster_modes = false,
    }
    flags.supports_tile_shaders = false;
    flags.supports_non_square_tile_shaders = false;
    flags.supports_image_blocks = false;
    flags
}

/// The sample counts of [`SAMPLE_COUNTS`] an Apple silicon Mac's Metal answers
/// `supportsTextureSampleCount:` yes for: 1, 2 and 4, and not 8 (measured on an M3 Max, macOS
/// 27.0.1: yes for 1, 2 and 4, no for 3, 5, 8, 16 and 32), where the x86 Macs' AMD Radeon Pro
/// 5300M and Intel UHD 630 answer yes for 8 too (docs/graphics-kext/dgpu-oracle.md, Q9).
const APPLE_SILICON_SAMPLE_COUNTS: [u64; 3] = [1, 2, 4];

/// The device's `supportsTextureSampleCount:` answers of each of [`SAMPLE_COUNTS`], for a guest of
/// `guest`'s architecture: the platform's ([`bit`]), and for an arm64 guest no for a count an
/// Apple silicon Mac's Metal answers no for ([`APPLE_SILICON_SAMPLE_COUNTS`]): an arm64 guest's
/// frameworks are those of such a Mac, and the host's driver can make 8 samples where none does.
fn lane_sample_counts(counts: &[RaiseResult<bool>; 4], guest: GuestArch) -> [u8; 4] {
    let mut answers = counts.each_ref().map(bit);
    if guest == GuestArch::Arm64 {
        for (answer, n) in answers.iter_mut().zip(SAMPLE_COUNTS) {
            if !APPLE_SILICON_SAMPLE_COUNTS.contains(&n) {
                *answer = 0;
            }
        }
    }
    answers
}

/// `MTLFeatureSet_macOS_ReadWriteTextureTier2`.
const READ_WRITE_TEXTURE_TIER2_SET: u64 = 10002;
/// `MTLReadWriteTextureTier2`.
const READ_WRITE_TEXTURE_TIER2: u64 = 2;

/// `identity` with the `supportsFeatureSet:` answers where the lane's differ from the platform's,
/// for a guest of `guest`'s architecture: `macOS_ReadWriteTextureTier2` (10002), for an x86-64
/// guest yes where `readWriteTextureSupport` answers tier 2 and no where it answers less or
/// nothing, the pair each x86 Mac answers: the AMD Radeon Pro 5300M yes with tier 2, the Intel UHD
/// 630 no with tier 1 (macOS 26.7.1, `oracle_caps`: docs/graphics-kext/dgpu-oracle.md, Q9). The
/// platform answers no with tier 2, the Apple M3 Max's pair, which no x86 Mac answers; an arm64
/// guest keeps it.
fn lane_feature_sets(mut identity: IdentityCaps, guest: GuestArch) -> IdentityCaps {
    if guest == GuestArch::X86_64 {
        let tier2 = identity.sizes.read_write_texture_support == Some(READ_WRITE_TEXTURE_TIER2);
        for (answer, &set) in identity.feature_sets.iter_mut().zip(&FEATURE_SETS) {
            if set == READ_WRITE_TEXTURE_TIER2_SET {
                *answer = Some(tier2);
            }
        }
    }
    identity
}

/// `MTLDeviceLocationSlot`.
const LOCATION_SLOT: u64 = 1;
/// The bytes a second of a PCI Express 3.0 link of 16 lanes, a Mac Pro's slot, by its clock alone.
const SLOT_RATE: u64 = 16_000_000_000;

/// `identity` with `location`, `locationNumber` and `maxTransferRate` for a guest of `guest`'s
/// architecture. An x86-64 guest finds the device as a PCI card, so Metal's answer is a slot
/// (`MTLDeviceLocationSlot`), the first, as the guest has no other GPU, and the most a Mac Pro's
/// slot brings to a card's own memory, or 0 where the GPU has none.
///
/// VideoToolbox goes by the slot. On a GPU in one it gives an encoder's session the GPU's registry
/// ID, and AppleGVA's H.264 encoder then lists 420v and 420f alone as what it takes, so
/// VideoToolbox converts an app's 2vuy pictures. For a built-in GPU AppleGVA lists 2vuy too on
/// every Mac but the two that have no GPU beside AMD's, the iMac Pro and the 2019 Mac Pro, and
/// then refuses each such picture (read in macOS 26.7.2's AppleGVA and VideoToolbox).
///
/// Metal gives these answers of Intel Macs' GPUs alone: an arm64 guest keeps the platform's.
fn lane_location(mut identity: IdentityCaps, guest: GuestArch) -> IdentityCaps {
    if guest == GuestArch::X86_64 {
        let unified = identity.flags.has_unified_memory == Some(true);
        let z = &mut identity.sizes;
        z.location = Some(LOCATION_SLOT);
        z.location_number = Some(1);
        z.max_transfer_rate = Some(if unified { 0 } else { SLOT_RATE });
    }
    identity
}

/// Answers in `info` that the device is built in, as every Mac's GPU without a location is, for an
/// x86-64 guest on a host that encodes no ordinary H.264 and awaits no encoder of it
/// ([`GraphicsVideo::on_later_codec`](super::decode::GraphicsVideo::on_later_codec)). macOS codes
/// those sessions in its own software there. On a host that answered low-latency H.264 alone, its
/// encoder process crashed more than twice as often for a GPU in a slot ([`lane_location`]) as for
/// one built in, though no picture was lost (measured, docs/graphics-kext/design.md).
pub(super) fn place_built_in(info: &mut RgfxDeviceInfo) {
    // `location`, `locationNumber` and `maxTransferRate`.
    info.sizes[1..=3].fill(0);
}

/// The device-info caps blob for `caps` and `identity`, for a guest of `guest`'s architecture with
/// `guest_ram` bytes of RAM where the host maps it: every value the guest bundle reads once at
/// init, the host device's answers but where the lane's own differ ([`lane`],
/// [`lane_feature_sets`], [`lane_location`], [`lane_flags`]).
pub fn device_info(
    caps: &DeviceCaps,
    identity: IdentityCaps,
    guest: GuestArch,
    guest_ram: Option<u64>,
) -> RgfxDeviceInfo {
    let identity = lane_location(lane_feature_sets(lane(identity, guest_ram), guest), guest);
    let mut info = RgfxDeviceInfo {
        version: RGFX_DEVICE_INFO_VERSION,
        registry_id: caps.registry_id,
        // The platform's device has no such answer: Vulkan gives no count of cores.
        gpu_core_count: 0,
        max_vertex_amplification_count: caps.max_vertex_amplification_count,
        heap_buffer_page_private: match &caps.heap_buffer_page_private {
            Ok(sa) => [sa.size, sa.align],
            Err(_) => [0, 0],
        },
        min_linear_alignment_bgra8: *caps.min_linear_alignment_bgra8.as_ref().unwrap_or(&0),
        ..RgfxDeviceInfo::default()
    };
    info.name_len = put_text(&mut info.name, caps.name.as_deref().unwrap_or(""));
    info.architecture_name_len = put_text(
        &mut info.architecture_name,
        identity.architecture_name.as_deref().unwrap_or(""),
    );
    let t = caps.max_threads_per_threadgroup;
    info.max_threads_per_threadgroup = [t.width, t.height, t.depth];

    let l = &lane_limits(caps.limits, guest, caps.written_line);
    // In the order of the guest's `RgfxCaps.hpp`, as the three arrays below: 0 for an answer no
    // guest reads.
    info.limits = [
        l.device_linear_texture_alignment_bytes,
        0,
        0,
        l.linear_texture_alignment_bytes,
        0,
        0,
        0,
        l.max_compute_textures,
        l.max_compute_threadgroup_memory,
        0,
        0,
        0,
        l.max_fragment_textures,
        0,
        0,
        l.max_texture_height_2d,
        0,
        l.max_texture_width_2d,
        l.max_threadgroup_memory_length,
        0,
        0,
        0,
        0,
        0,
        l.max_vertex_samplers,
        0,
        0,
    ];
    let z = &identity.sizes;
    let sizes: [Option<u64>; RGFX_DEVICE_INFO_SIZES] = [
        z.recommended_max_working_set_size,
        z.location,
        z.location_number,
        z.max_transfer_rate,
        z.peer_group_id,
        z.peer_index,
        z.peer_count,
        z.max_buffer_length,
        z.max_argument_buffer_sampler_count,
        z.argument_buffers_support,
        z.read_write_texture_support,
        z.sparse_tile_size_in_bytes,
        None,
        z.largest_vertex_amplification_count,
        z.largest_rasterization_rate_map_layer_count,
        None,
        z.half_fp_config,
        z.single_fp_config,
        z.double_fp_config,
    ];
    info.sizes = sizes.map(|size| size.unwrap_or(0));

    // Every family of the SDK, then -1009, which core's caps answer last.
    let families = SDK_FAMILIES
        .iter()
        .zip(identity.families)
        .map(|(&family, answer)| (family, known(answer)))
        .chain(std::iter::once((FAMILIES[6], bit(&caps.families[6]))));
    let mut family_count = 0;
    for (k, (family, answer)) in families.enumerate() {
        info.family_values[k] = family;
        info.family_answers[k] = answer;
        family_count = k + 1;
    }
    // At most RGFX_DEVICE_INFO_FAMILIES: lossless.
    info.family_count = family_count as u32;
    for (k, (&set, answer)) in FEATURE_SETS.iter().zip(identity.feature_sets).enumerate() {
        info.feature_set_values[k] = set;
        info.feature_set_answers[k] = known(answer);
    }
    info.feature_set_count = FEATURE_SETS.len() as u32;

    info.sample_counts = lane_sample_counts(&caps.sample_counts, guest);
    info.primitive_types = caps.primitive_types.each_ref().map(bit);
    // The lane's no for every mode, whatever the platform answers ([`lane`]'s table).
    info.write_rounding_modes = [0; 2];
    let f = &lane_flags(caps.flags, guest);
    info.flags = [
        f.are_raster_order_groups_supported,
        f.is_depth24_stencil8_pixel_format_supported,
        f.is_framebuffer_read_supported,
        false,
        false,
        false,
        false,
        f.supports_gl_raster_modes,
        f.stores_srgb,
        false,
        f.supports_dynamic_attribute_stride,
        false,
        false,
        false,
        f.supports_image_blocks,
        false,
        false,
        f.supports_non_square_tile_shaders,
        f.supports_programmable_sample_positions,
        false,
        false,
        f.supports_simd_reduction,
        false,
        f.supports_texture_2d_multisample_array,
        f.supports_tile_shaders,
    ]
    .map(u8::from);
    let g = &identity.flags;
    // `supports_mesh_shaders` is the feature word's (`makes_mesh_pipelines`).
    let identity_flags: [Option<bool>; RGFX_DEVICE_INFO_IDENTITY_FLAGS] = [
        g.is_low_power,
        g.is_headless,
        g.is_removable,
        g.has_unified_memory,
        g.supports_32bit_float_filtering,
        g.supports_32bit_msaa,
        g.supports_query_texture_lod,
        g.supports_bc_texture_compression,
        g.supports_pull_model_interpolation,
        g.are_barycentric_coords_supported,
        g.supports_shader_barycentric_coordinates,
        g.supports_dynamic_libraries,
        g.supports_render_dynamic_libraries,
        g.supports_raytracing,
        g.supports_function_pointers,
        None,
        g.supports_raytracing_from_render,
        g.supports_primitive_motion_blur,
        g.supports_placement_sparse,
    ];
    info.identity_flags = identity_flags.map(known);
    info.counter_sampling = identity.counter_sampling.map(known);
    let mut format_count = 0;
    for (out, answers) in info.formats.iter_mut().zip(&identity.formats) {
        let mut answers = *answers;
        answers.linear_alignment = answers
            .linear_alignment
            .map(|a| lane_linear_alignment(a, guest, caps.written_line));
        *out = format_answers(&answers);
        format_count += 1;
    }
    info.format_count = format_count;
    info
}

// The blob holds every answer the host asks.
const _: () = assert!(SDK_FAMILIES.len() < RGFX_DEVICE_INFO_FAMILIES);
const _: () = assert!(FEATURE_SETS.len() <= RGFX_DEVICE_INFO_FEATURE_SETS);
const _: () = assert!(COUNTER_SAMPLING_POINTS.len() == RGFX_DEVICE_INFO_COUNTER_POINTS);
const _: () = assert!(RGFX_DEVICE_NAME_LEN <= 256 && RGFX_DEVICE_ARCHITECTURE_NAME_LEN <= 256);
const _: () = assert!(FAMILIES[6] == -1009);
const _: () = assert!(SDK_PIXEL_FORMATS.len() <= RGFX_DEVICE_INFO_FORMATS);
const _: () =
    assert!(SPARSE_SAMPLE_COUNTS.len() * SPARSE_PAGE_SIZES.len() == RGFX_DEVICE_INFO_SPARSE_TILES);

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_vulkan::core::platform::device::GpuDevice;
    use reims_vgpu_vulkan::core::raise::Raise;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use zerocopy::IntoBytes;

    use super::*;

    /// `MTLGPUFamilyMetal3`.
    const MTL_GPU_FAMILY_METAL3: i64 = 5001;

    /// The answer the blob gives of `family`, as the bundle looks it up: `None` where it lists
    /// no such family.
    fn family(info: &RgfxDeviceInfo, family: i64) -> Option<u8> {
        let n = info.family_count as usize;
        info.family_values[..n]
            .iter()
            .position(|&f| f == family)
            .map(|k| info.family_answers[k])
    }

    /// The answer the blob gives of feature set `set`.
    fn feature_set(info: &RgfxDeviceInfo, set: u64) -> Option<u8> {
        let n = info.feature_set_count as usize;
        info.feature_set_values[..n]
            .iter()
            .position(|&f| f == set)
            .map(|k| info.feature_set_answers[k])
    }

    /// The blob mirrors the device's caps: the name, a limit and a flag by
    /// position, and the version.
    #[test]
    fn mirrors_the_device_caps() {
        let p = Arc::new(FakePlatform::new());
        let caps = p.device().caps();
        let info = device_info(&caps, p.device().identity_caps(), GuestArch::X86_64, None);

        assert_eq!(info.version, RGFX_DEVICE_INFO_VERSION);
        assert_eq!(info.registry_id, caps.registry_id);
        assert_eq!(
            &info.name[..info.name_len as usize],
            caps.name.as_deref().unwrap().as_bytes()
        );
        assert_eq!(info.gpu_core_count, 0);
        // The last limit a guest reads, by position, is max_vertex_samplers.
        assert_eq!(info.limits[24], caps.limits.max_vertex_samplers);
        // The first flag by position is are_raster_order_groups_supported.
        assert_eq!(
            info.flags[0],
            u8::from(caps.flags.are_raster_order_groups_supported)
        );
    }

    /// Every family of the SDK and -1009 is answered, each the platform's (the fake answers as
    /// an M3 Max: Apple1 to Apple9, Mac1 and Mac2, the Common families and Metal3), but the
    /// Apple families, none of which the lane claims short of Apple7's pieces, and Metal4; a value
    /// that names no family is listed nowhere
    #[test]
    fn every_family_is_the_platforms_or_the_lanes() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        caps.families[6] = Ok(false);
        let info = device_info(&caps, p.device().identity_caps(), GuestArch::X86_64, None);
        assert_eq!(info.family_count, 21);
        for yes in [2001, 2002, 3001, 3002, 3003, 5001] {
            assert_eq!(family(&info, yes), Some(1), "family {yes}");
        }
        for no in [
            1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 4001, 4002, 5002,
            -1009,
        ] {
            assert_eq!(family(&info, no), Some(0), "family {no}");
        }
        assert_eq!(family(&info, 7), None);
    }

    /// The device makes rate maps where the platform answers a layer count of one or more (the
    /// fake, 2, as an M3 Max), and not where it answers 0, as rt does, or has no answer
    #[test]
    fn rate_maps_follow_the_platform_s_layer_count() {
        let p = Arc::new(FakePlatform::new());
        let mut identity = p.device().identity_caps();
        assert_eq!(
            identity.sizes.largest_rasterization_rate_map_layer_count,
            Some(2)
        );
        assert!(makes_rate_maps(&identity));
        identity.sizes.largest_rasterization_rate_map_layer_count = Some(1);
        assert!(makes_rate_maps(&identity));
        identity.sizes.largest_rasterization_rate_map_layer_count = Some(0);
        assert!(!makes_rate_maps(&identity));
        identity.sizes.largest_rasterization_rate_map_layer_count = None;
        assert!(!makes_rate_maps(&identity));
    }

    /// The device makes mesh pipelines where the platform answers `supportsMeshShaders` yes (the
    /// fake, as an M3 Max), and not where it answers no, or has no answer, though it answers
    /// Metal3 yes
    #[test]
    fn mesh_pipelines_follow_the_platform_s_mesh_shaders() {
        let p = Arc::new(FakePlatform::new());
        let mut identity = p.device().identity_caps();
        assert!(makes_mesh_pipelines(&identity));
        assert_eq!(identity.families[at(MTL_GPU_FAMILY_METAL3)], Some(true));
        identity.flags.supports_mesh_shaders = Some(false);
        assert!(!makes_mesh_pipelines(&identity));
        identity.flags.supports_mesh_shaders = None;
        assert!(!makes_mesh_pipelines(&identity));
    }

    /// Every feature set is answered as the platform answers it, the fake's (an M3 Max's) every
    /// iOS one and macOS' but 10002 and no tvOS one, but the iOS sets, whose families the lane
    /// answers no, and 10002, which an x86-64 guest's lane answers yes with the fake's tier 2
    /// ([`lane_feature_sets`]); the macOS sets stand with Mac1 and Mac2
    #[test]
    fn every_feature_set_is_the_platforms_or_its_familys() {
        let p = Arc::new(FakePlatform::new());
        let info = device_info(
            &p.device().caps(),
            p.device().identity_caps(),
            GuestArch::X86_64,
            None,
        );
        assert_eq!(info.feature_set_count as usize, FEATURE_SETS.len());
        for set in [10000, 10001, 10002, 10003, 10004, 10005] {
            assert_eq!(feature_set(&info, set), Some(1), "feature set {set}");
        }
        for set in [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 30000, 30005,
        ] {
            assert_eq!(feature_set(&info, set), Some(0), "feature set {set}");
        }
    }

    /// `supportsFeatureSet:` of `macOS_ReadWriteTextureTier2` (10002) is, for an x86-64 guest,
    /// the pair the x86 Macs answer with `readWriteTextureSupport`: yes with tier 2, as the AMD
    /// Radeon Pro 5300M answers, no with tier 1, as the Intel UHD 630 does, and no with no answer;
    /// for an arm64 guest the platform's no with tier 2, as the Apple M3 Max answers
    /// (docs/graphics-kext/dgpu-oracle.md:563, Q9's `supportsFeatureSet:(10002)` row)
    #[test]
    fn the_read_write_tier_2_feature_set_pairs_with_the_tier_as_on_the_x86_macs() {
        let p = Arc::new(FakePlatform::new());
        let caps = p.device().caps();
        let answers = |tier: Option<u64>, guest: GuestArch| {
            let mut identity = p.device().identity_caps();
            identity.sizes.read_write_texture_support = tier;
            let info = device_info(&caps, identity, guest, None);
            // readWriteTextureSupport, the eleventh of the sizes.
            (info.sizes[10], feature_set(&info, 10002))
        };
        assert_eq!(
            answers(Some(2), GuestArch::X86_64),
            (2, Some(1)),
            "the 5300M's"
        );
        assert_eq!(
            answers(Some(1), GuestArch::X86_64),
            (1, Some(0)),
            "the 630's"
        );
        assert_eq!(answers(None, GuestArch::X86_64), (0, Some(0)), "no tier");
        assert_eq!(
            answers(Some(2), GuestArch::Arm64),
            (2, Some(0)),
            "the M3 Max's"
        );
    }

    /// An x86-64 guest's device is a card in the first slot, neither removable nor headless, with
    /// a rate where it has memory of its own; an arm64 guest's location is the platform's
    /// ([`lane_location`])
    #[test]
    fn an_x86_64_guests_device_is_a_card_in_a_slot() {
        let p = Arc::new(FakePlatform::new());
        let caps = p.device().caps();
        let answers = |unified: bool, guest: GuestArch| {
            let mut identity = p.device().identity_caps();
            identity.flags.has_unified_memory = Some(unified);
            let info = device_info(&caps, identity, guest, None);
            // The second to the fourth of the sizes; isHeadless and isRemovable.
            let (sizes, flags) = (info.sizes, info.identity_flags);
            ([sizes[1], sizes[2], sizes[3]], [flags[1], flags[2]])
        };
        assert_eq!(
            answers(false, GuestArch::X86_64),
            ([1, 1, 16_000_000_000], [0, 0])
        );
        assert_eq!(answers(true, GuestArch::X86_64), ([1, 1, 0], [0, 0]));
        let mut info = device_info(&caps, p.device().identity_caps(), GuestArch::X86_64, None);
        let slot = info;
        place_built_in(&mut info);
        assert_eq!(info.sizes[..4], [slot.sizes[0], 0, 0, 0]);
        assert_eq!(info.sizes[4..], slot.sizes[4..]);
        let z = p.device().identity_caps().sizes;
        let platforms = [z.location, z.location_number, z.max_transfer_rate];
        for unified in [false, true] {
            let (sizes, _) = answers(unified, GuestArch::Arm64);
            assert_eq!(sizes, platforms.map(Option::unwrap_or_default));
        }
    }

    /// An Apple family keeps the platform's yes only while the lane carries every piece of its
    /// rows and the rows before it, and every piece up to Apple7's: with every piece the fake's
    /// Apple1 to Apple9 and their iOS sets stand; without placement sparse, an Apple8 piece,
    /// Apple1 to Apple7 and their sets stand and Apple8 and Apple9 do not; without a piece of
    /// Apple7's rows or a family's before it (Apple7's Metal 4, Apple4's imageblocks, Apple1's
    /// argument encoders) no Apple family and no iOS set stands, while Mac2 and the macOS sets
    /// do; the lane's own pieces, Apple1's, Apple2's and binary archives, claim none, nor do
    /// Apple1 to Apple3's, while Apple1 to Apple7's claim those seven
    #[test]
    fn an_apple_family_drops_where_the_lane_lacks_a_piece() {
        let p = Arc::new(FakePlatform::new());
        let platform = p.device().identity_caps();
        let capped = |wired: &[Piece]| -> IdentityCaps {
            let mut identity = platform.clone();
            cap_apple_families(&mut identity, wired);
            identity
        };
        let up_to = |families: usize| -> Vec<Piece> {
            APPLE_PIECES[..families]
                .iter()
                .flat_map(|(_, pieces)| pieces.iter().copied())
                .collect()
        };
        let every = up_to(APPLE_PIECES.len());
        let without = |missing: Piece| -> IdentityCaps {
            let wired: Vec<Piece> = every.iter().copied().filter(|&p| p != missing).collect();
            capped(&wired)
        };
        let answer = |identity: &IdentityCaps, family: i64| identity.families[at(family)];
        let set = |identity: &IdentityCaps, set: u64| {
            identity.feature_sets[FEATURE_SETS.iter().position(|&s| s == set).unwrap()]
        };

        let whole = capped(&every);
        assert_eq!(whole.families, platform.families);
        assert_eq!(whole.feature_sets, platform.feature_sets);

        // Past Apple7, a family falls with its own pieces and the later ones with it.
        let no_placement = without(Piece::PlacementSparse);
        for family in [1001, 1002, 1003, 1004, 1005, 1006, 1007, 2001, 2002, 5001] {
            assert_eq!(answer(&no_placement, family), Some(true), "family {family}");
        }
        for family in [1008, 1009] {
            assert_eq!(
                answer(&no_placement, family),
                Some(false),
                "family {family}"
            );
        }
        // iOS_GPUFamily1_v1 (0) and iOS_GPUFamily5_v1 (16) stand.
        assert_eq!(set(&no_placement, 0), Some(true));
        assert_eq!(set(&no_placement, 16), Some(true));

        // Short of Apple7, no Apple family stands, whichever piece is missing.
        for missing in [Piece::Metal4, Piece::Imageblocks, Piece::ArgumentEncoders] {
            let short = without(missing);
            for family in 1001..=1011 {
                assert_eq!(
                    answer(&short, family),
                    Some(false),
                    "{missing:?} family {family}"
                );
            }
            assert_eq!(answer(&short, 2002), Some(true), "{missing:?}");
            // iOS_GPUFamily1_v1 (0), 2_v1 (1), 3_v4 (14) and 5_v1 (16) fall;
            // macOS_GPUFamily2_v1 (10005) stands.
            for s in [0, 1, 14, 16] {
                assert_eq!(set(&short, s), Some(false), "{missing:?} set {s}");
            }
            assert_eq!(set(&short, 10005), Some(true), "{missing:?}");
        }

        // The lane's own pieces: argument encoders, texture views, Automatic heaps, sample
        // positions and IO queues, Apple1's and Apple2's, indirect command buffers, compute
        // indirect barriers and binary archives, Apple3's, and rasterization rate maps, Apple6's.
        // They fall short of Apple7, so no Apple family stands; Mac2 does.
        for piece in [
            Piece::ArgumentEncoders,
            Piece::TextureViews,
            Piece::AutomaticHeaps,
            Piece::SamplePositions,
            Piece::IoCommandQueues,
            Piece::IndirectCommandBuffers,
            Piece::ComputeIndirectBarriers,
            Piece::BinaryArchives,
            Piece::RasterizationRateMaps,
        ] {
            assert!(WIRED.contains(&piece), "{piece:?}");
        }
        let lane = capped(WIRED);
        for family in 1001..=1011 {
            assert_eq!(answer(&lane, family), Some(false), "family {family}");
        }
        assert_eq!(answer(&lane, 2002), Some(true));
        assert_eq!(set(&lane, 0), Some(false));
        assert_eq!(set(&lane, 10005), Some(true));

        // Every piece of Apple1 to Apple3's claims none; every piece of Apple1 to Apple7's claims
        // those seven, and not Apple8.
        let apple3 = capped(&up_to(3));
        for family in 1001..=1011 {
            assert_eq!(answer(&apple3, family), Some(false), "family {family}");
        }
        let apple7 = capped(&up_to(7));
        for family in 1001..=1007 {
            assert_eq!(answer(&apple7, family), Some(true), "family {family}");
        }
        assert_eq!(answer(&apple7, 1008), Some(false));
    }

    /// Apple8's 64-bit atomic minimum and maximum, whose texture form rt refuses, is not the
    /// lane's: with every other piece, Apple1 to Apple7 stand and Apple8 and Apple9 do not
    #[test]
    fn ulong_atomic_min_max_holds_apple8_back() {
        assert!(!WIRED.contains(&Piece::UlongAtomicMinMax));
        let p = Arc::new(FakePlatform::new());
        let mut identity = p.device().identity_caps();
        let every_other: Vec<Piece> = (APPLE_PIECES.iter())
            .flat_map(|(_, pieces)| pieces.iter().copied())
            .filter(|&piece| piece != Piece::UlongAtomicMinMax)
            .collect();
        cap_apple_families(&mut identity, &every_other);
        for family in 1001..=1007 {
            assert_eq!(identity.families[at(family)], Some(true), "family {family}");
        }
        for family in [1008, 1009] {
            assert_eq!(
                identity.families[at(family)],
                Some(false),
                "family {family}"
            );
        }
    }

    /// The identity is the platform's, a name longer than v1's 32 bytes whole and the memory as
    /// the platform shares it, but where the lane's table says otherwise: what the wire does
    /// not carry answers no
    #[test]
    fn the_identity_is_the_platforms_but_the_lanes_table() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        caps.name = Some(String::from("NVIDIA GeForce RTX 5080 Laptop GPU"));
        let mut identity = p.device().identity_caps();
        identity.flags.has_unified_memory = Some(false);
        identity.flags.is_low_power = Some(true);
        let info = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        assert_eq!(
            &info.name[..info.name_len as usize],
            b"NVIDIA GeForce RTX 5080 Laptop GPU"
        );
        assert_eq!(
            &info.architecture_name[..info.architecture_name_len as usize],
            b"fake_gpu"
        );
        // is_low_power, then is_headless, is_removable, has_unified_memory.
        assert_eq!(info.identity_flags[..4], [1, 0, 0, 0]);
        // supports_bc_texture_compression is the platform's yes; dynamic libraries (11) the
        // platform's yes, but a render pipeline's (12) the lane's no; raytracing (13) the lane's
        // no; function pointers (14) the platform's yes.
        assert_eq!(info.identity_flags[7], 1);
        assert_eq!(info.identity_flags[11], 1);
        assert_eq!(info.identity_flags[12], 0);
        assert_eq!(info.identity_flags[13], 0);
        assert_eq!(info.identity_flags[14], 1);
        assert_eq!(info.identity_flags[18], 0);
        assert_eq!(info.counter_sampling, [0; 5]);
        // recommended_max_working_set_size first, the rate maps' layers at 14 (the platform's 2),
        // the driver's FP configs last, the platform's.
        assert_eq!(
            info.sizes[0],
            identity.sizes.recommended_max_working_set_size.unwrap()
        );
        // maxBufferLength the platform's, an M3 Max's 41747087360 on the fake, past the lane's
        // 2 GiB.
        assert_eq!(identity.sizes.max_buffer_length, Some(41_747_087_360));
        assert_eq!(
            info.sizes[reims_vgpu_graphics::wire::RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH],
            BUFFER_LENGTH_CAP
        );
        assert_eq!(info.sizes[13], 8);
        assert_eq!(info.sizes[14], 2);
        assert_eq!(info.sizes[16..], [0xe, 0x54, 0]);
        // Every SDK format, each the platform's: BGRA8Unorm (80) 16-byte texture buffers and
        // linear textures and 64x64 tiles; BC1_RGBA (130) neither texture buffers nor linear
        // textures.
        assert_eq!(info.format_count as usize, SDK_PIXEL_FORMATS.len());
        let at = |f: u32| info.formats.iter().find(|a| a.format == f).unwrap();
        assert_eq!(at(80).texture_buffer_alignment, 16);
        assert_eq!(at(80).linear_alignment, 16);
        assert_eq!(at(80).sparse_tiles[0], [64, 64, 1]);
        assert_eq!(at(80).sparse_tiles[8], [128, 128, 1]);
        assert_eq!(at(130).texture_buffer_alignment, 0);
        assert_eq!(at(130).linear_alignment, 0);
    }

    /// `maxBufferLength` is three quarters of the working set rounded down to 16 KiB where that is
    /// below the platform's answer, and the platform's otherwise, but never past 2 GiB, the Intel
    /// UHD 630's answer, which the platform's shaders address whole; the linear texture
    /// alignments are the platform's, below 256 bytes as past it; for an x86-64 guest the
    /// framebuffer read, tile shader and imageblock answers are no, whatever the platform's, and
    /// the other SPI flags the platform's.
    #[test]
    fn the_lanes_buffer_length_and_spi_flags_and_the_platforms_linear_alignments() {
        const CAP: u64 = 2_147_483_648;
        assert_eq!(BUFFER_LENGTH_CAP, CAP);
        // An RTX 5080 on the Vulkan platform: a terabyte against 17094934528 bytes of VRAM, whose
        // three quarters, 12821200896 bytes, pass the cap.
        assert_eq!(
            lane_max_buffer_length(Some(1 << 40), Some(17_094_934_528)),
            Some(CAP)
        );
        // The 5300M's and the M3 Max's working sets give the cap, where the 5300M answers
        // 3208642560 bytes, three quarters of its, and the M3 Max 41747087360.
        assert_eq!(
            lane_max_buffer_length(Some(u64::MAX), Some(4_278_190_080)),
            Some(CAP)
        );
        assert_eq!(
            lane_max_buffer_length(Some(u64::MAX), Some(55_662_788_608)),
            Some(CAP)
        );
        // Of a working set of 3 GiB the cap, where three quarters are 2.25 GiB; of one of 2 GiB
        // three quarters, 1.5 GiB.
        assert_eq!(
            lane_max_buffer_length(Some(u64::MAX), Some(3 << 30)),
            Some(CAP)
        );
        assert_eq!(
            lane_max_buffer_length(Some(u64::MAX), Some(2 << 30)),
            Some(1_610_612_736)
        );
        // Never above the platform's; the platform's where it gives no working set, but never
        // past the cap; none where the platform answers none.
        assert_eq!(
            lane_max_buffer_length(Some(4096), Some(1 << 34)),
            Some(4096)
        );
        assert_eq!(lane_max_buffer_length(Some(4096), None), Some(4096));
        assert_eq!(lane_max_buffer_length(Some(1 << 40), None), Some(CAP));
        assert_eq!(lane_max_buffer_length(None, Some(1 << 34)), None);

        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        let mut identity = p.device().identity_caps();
        identity.sizes.max_buffer_length = Some(1 << 40);
        identity.sizes.recommended_max_working_set_size = Some(17_094_934_528);
        // The fake answers 16 for both alignments, and yes for every SPI flag.
        let info = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        assert_eq!(info.sizes[7], CAP);
        // device_linear_texture_alignment_bytes first, linear_texture_alignment_bytes fourth: the
        // fake's 16, as an M3 Max answers.
        assert_eq!(info.limits[0], 16);
        assert_eq!(info.limits[3], 16);
        // is_framebuffer_read_supported (2), supports_image_blocks (14),
        // supports_non_square_tile_shaders (17) and supports_tile_shaders (24) no; the others
        // the platform's, all yes on the fake but is_depth24_stencil8_pixel_format_supported (1),
        // where a guest reads them, supports_gl_raster_modes (7) among them. stores_srgb (8) is an
        // arm64 guest's alone.
        for (k, &flag) in info.flags.iter().enumerate() {
            let want = matches!(k, 0 | 7 | 10 | 18 | 21 | 23);
            assert_eq!(flag, u8::from(want), "flag {k}");
        }
        // NVIDIA's driver's 128 stays 128, not the 5300M's 256; a platform that needs more than
        // 256 bytes keeps its own as well.
        caps.limits.linear_texture_alignment_bytes = 128;
        caps.limits.device_linear_texture_alignment_bytes = 128;
        let info = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        assert_eq!(info.limits[0], 128);
        assert_eq!(info.limits[3], 128);
        caps.limits.linear_texture_alignment_bytes = 512;
        caps.limits.device_linear_texture_alignment_bytes = 1024;
        let info = device_info(&caps, identity, GuestArch::X86_64, None);
        assert_eq!(info.limits[0], 1024);
        assert_eq!(info.limits[3], 512);
    }

    /// `minimumLinearTextureAlignmentForPixelFormat:` is each format's own, the platform's: a
    /// 16-byte texel's 1024 bytes beside a 4-byte texel's 256, while the SPI linear alignments
    /// stay the largest of every format's; an answer past the blob's 65535 is none, where the
    /// guest answers the largest.
    #[test]
    fn each_format_carries_its_own_linear_alignment() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        caps.limits.linear_texture_alignment_bytes = 1024;
        caps.limits.device_linear_texture_alignment_bytes = 1024;
        let mut identity = p.device().identity_caps();
        let mut set = |format: u64, alignment: Option<u64>| {
            let answers = identity.formats.iter_mut().find(|f| f.format == format);
            answers.unwrap().linear_alignment = alignment;
        };
        set(70, Some(256)); // RGBA8Unorm
        set(125, Some(1024)); // RGBA32Float
        set(80, Some(1 << 16)); // BGRA8Unorm, past the blob's field
        let info = device_info(&caps, identity, GuestArch::X86_64, None);
        let at = |f: u32| info.formats.iter().find(|a| a.format == f).unwrap();
        assert_eq!(at(70).linear_alignment, 256);
        assert_eq!(at(125).linear_alignment, 1024);
        assert_eq!(at(80).linear_alignment, 0);
        assert_eq!(at(130).linear_alignment, 0); // BC1_RGBA: no buffer backs it
        assert_eq!(info.limits[0], 1024);
        assert_eq!(info.limits[3], 1024);
    }

    /// An x86-64 guest's textures over a buffer start at lines of their own: where the GPU writes
    /// back 64 bytes for a store and its driver rounds a row to the texel alone, the format's
    /// answer and the SPI ones are 64, and the alignment the bundle takes surfaces in place by is
    /// still the driver's. A driver that rounds to more keeps its answer, a format no buffer
    /// backs answers none, and an arm64 guest reads the driver's, as every guest does on a device
    /// that writes back a store's own bytes alone
    #[test]
    fn an_x86_guests_linear_textures_share_no_written_line() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        let mut identity = p.device().identity_caps();
        let mut set = |format: u64, alignment: u64| {
            let answers = identity.formats.iter_mut().find(|f| f.format == format);
            answers.unwrap().linear_alignment = Some(alignment);
        };
        set(10, 1); // R8Unorm
        set(125, 256); // RGBA32Float
        let mut answers = |guest, line| {
            caps.written_line = line;
            let info = device_info(&caps, identity.clone(), guest, None);
            let at = |f: u32| info.formats.iter().find(|a| a.format == f).unwrap();
            let formats = [10, 80, 125, 130].map(|f| at(f).linear_alignment);
            let spi = [info.limits[0], info.limits[3]];
            (formats, spi, info.min_linear_alignment_bgra8)
        };
        let whole_lines = ([64, 64, 256, 0], [64, 64], 16);
        assert_eq!(answers(GuestArch::X86_64, 64), whole_lines);
        let drivers_own = ([1, 16, 256, 0], [16, 16], 16);
        assert_eq!(answers(GuestArch::Arm64, 64), drivers_own);
        assert_eq!(answers(GuestArch::X86_64, 1), drivers_own);
    }

    /// On a GPU that shares the CPU's memory the working set is three quarters of the guest's RAM
    /// rounded down to 16 KiB, for an x86-64 and an arm64 guest alike, or the platform's where that
    /// is less or the host maps no RAM; on a GPU of its own memory it is the platform's;
    /// `maxBufferLength` follows the working set, up to 2 GiB
    #[test]
    fn a_unified_gpu_s_working_set_is_three_quarters_of_the_guest_s_ram() {
        const GIB: u64 = 1 << 30;
        // A Radeon 780M answers 11864629248 bytes; a guest of 8 GiB is told 6 GiB.
        let radeon = Some(11_864_629_248);
        assert_eq!(lane_working_set(radeon, true, Some(8 * GIB)), Some(6 * GIB));
        // Rounded down to 16 KiB: 8 GiB and 1 MiB give 6 GiB and 48 pages, 8 GiB and 4 KiB 6 GiB.
        assert_eq!(
            lane_working_set(Some(1 << 40), true, Some(8 * GIB + (1 << 20))),
            Some(6 * GIB + 786_432)
        );
        assert_eq!(
            lane_working_set(Some(1 << 40), true, Some(8 * GIB + 4096)),
            Some(6 * GIB)
        );
        // Never above the platform's; the platform's with no RAM, or no answer with none of its.
        assert_eq!(
            lane_working_set(Some(4 * GIB), true, Some(8 * GIB)),
            Some(4 * GIB)
        );
        assert_eq!(lane_working_set(radeon, true, None), radeon);
        assert_eq!(lane_working_set(None, true, Some(8 * GIB)), None);
        // A GPU of its own memory: an RTX 5080's 17094934528 bytes stand.
        let geforce = Some(17_094_934_528);
        assert_eq!(lane_working_set(geforce, false, Some(8 * GIB)), geforce);

        // In the blob: the working set first, and maxBufferLength three quarters of it, alike
        // for both architectures, but at most 2 GiB: three quarters of 6 GiB are 4831838208
        // bytes.
        const MAX_BUFFER_LENGTH: usize =
            reims_vgpu_graphics::wire::RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH;
        let p = Arc::new(FakePlatform::new());
        let caps = p.device().caps();
        let mut identity = p.device().identity_caps();
        identity.flags.has_unified_memory = Some(true);
        identity.sizes.recommended_max_working_set_size = radeon;
        identity.sizes.max_buffer_length = Some(1 << 40);
        for guest in [GuestArch::X86_64, GuestArch::Arm64] {
            let info = device_info(&caps, identity.clone(), guest, Some(8 * GIB));
            assert_eq!(info.sizes[0], 6 * GIB, "{guest:?}");
            assert_eq!(info.sizes[MAX_BUFFER_LENGTH], 2_147_483_648, "{guest:?}");
        }
        identity.flags.has_unified_memory = Some(false);
        identity.sizes.recommended_max_working_set_size = geforce;
        let info = device_info(&caps, identity.clone(), GuestArch::X86_64, Some(8 * GIB));
        assert_eq!(info.sizes[0], 17_094_934_528);
        assert_eq!(info.sizes[MAX_BUFFER_LENGTH], 2_147_483_648);
        // A guest of 3 GiB on a GPU that shares the CPU's memory: three quarters of its 2.25 GiB,
        // below the cap.
        identity.flags.has_unified_memory = Some(true);
        identity.sizes.recommended_max_working_set_size = radeon;
        let info = device_info(&caps, identity, GuestArch::X86_64, Some(3 * GIB));
        assert_eq!(info.sizes[0], 2_415_919_104);
        assert_eq!(info.sizes[MAX_BUFFER_LENGTH], 1_811_939_328);
    }

    /// `supportsTextureSampleCount:` follows the guest: where the platform answers yes for 1, 2, 4
    /// and 8 samples, an x86-64 guest's device answers yes for each, as the x86 Macs' AMD and
    /// Intel GPUs do, and an arm64 guest's no for 8, as an Apple silicon Mac's Metal does
    #[test]
    fn an_arm64_guest_s_device_answers_no_for_8_samples() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        let identity = p.device().identity_caps();
        caps.sample_counts = [Ok(true), Ok(true), Ok(true), Ok(true)];
        let x86 = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        let arm64 = device_info(&caps, identity, GuestArch::Arm64, None);
        assert_eq!(x86.sample_counts, [1, 1, 1, 1]);
        assert_eq!(arm64.sample_counts, [1, 1, 1, 0]);
    }

    /// `isFramebufferReadSupported` follows the guest: an x86-64 guest's device answers no, an
    /// arm64 guest's the platform's (the fake's yes, a platform's no as no). The arm64 guest's
    /// blob differs from the x86-64 guest's in that answer's byte, in OpenGL's raster modes
    /// ([`gl_raster_modes_follow_the_platform_and_the_guest`]), in the stores of the sRGB formats
    /// ([`srgb_stores_follow_the_platform_and_the_guest`]), in the answer of
    /// `macOS_ReadWriteTextureTier2` (10002, [`lane_feature_sets`]) and in where the device is
    /// ([`lane_location`]) alone; a config that names none serves an x86-64 guest
    #[test]
    fn framebuffer_read_follows_the_guest() {
        // is_framebuffer_read_supported, third of the flags.
        const FRAMEBUFFER_READ: usize = 2;
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        let identity = p.device().identity_caps();
        assert!(caps.flags.is_framebuffer_read_supported);
        let x86 = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        let arm64 = device_info(&caps, identity.clone(), GuestArch::Arm64, None);
        assert_eq!(x86.flags[FRAMEBUFFER_READ], 0);
        assert_eq!(arm64.flags[FRAMEBUFFER_READ], 1);
        let flags = std::mem::offset_of!(RgfxDeviceInfo, flags);
        let tier2 = FEATURE_SETS.iter().position(|&s| s == 10002).unwrap();
        let tier2 = std::mem::offset_of!(RgfxDeviceInfo, feature_set_answers) + tier2;
        let mut elsewhere = arm64;
        elsewhere.sizes[1..=3].copy_from_slice(&x86.sizes[1..=3]);
        let differ: Vec<usize> = (x86.as_bytes().iter().zip(elsewhere.as_bytes()))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(k, _)| k)
            .collect();
        // supports_gl_raster_modes, the eighth, and stores_srgb, the ninth.
        let mut expected = [flags + FRAMEBUFFER_READ, flags + 7, flags + 8, tier2];
        expected.sort_unstable();
        assert_eq!(differ, expected);
        // The tile and imageblock answers stay no for both.
        for k in [14, 17, 24] {
            assert_eq!(arm64.flags[k], 0, "flag {k}");
        }

        caps.flags.is_framebuffer_read_supported = false;
        let arm64 = device_info(&caps, identity, GuestArch::Arm64, None);
        assert_eq!(arm64.flags[FRAMEBUFFER_READ], 0);

        assert_eq!(GuestArch::default(), GuestArch::X86_64);
    }

    /// An x86-64 guest's OpenGL renderer is given AMD's settings, which leave its raster modes and
    /// its clip space to the host, where the platform draws them, and an arm64 guest's never. The
    /// guest's half of this test is gl_cases (`guest/bundle/tools/gl_cases.m`), whose ortho-* cases
    /// lose what lies nearer than z = 0 where the host clips there and the answer is yes
    #[test]
    fn gl_raster_modes_follow_the_platform_and_the_guest() {
        // supports_gl_raster_modes, the eighth of the flags.
        const GL_RASTER_MODES: usize = 7;
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        for draws in [true, false] {
            caps.flags.supports_gl_raster_modes = draws;
            let answer = |guest| {
                let info = device_info(&caps, p.device().identity_caps(), guest, None);
                info.flags[GL_RASTER_MODES]
            };
            assert_eq!(answer(GuestArch::X86_64), u8::from(draws));
            assert_eq!(answer(GuestArch::Arm64), 0);
        }
    }

    /// An arm64 guest is told that the host stores the 8-bit sRGB formats where the platform does,
    /// and an x86-64 guest never
    #[test]
    fn srgb_stores_follow_the_platform_and_the_guest() {
        // stores_srgb, the ninth of the flags.
        const STORES_SRGB: usize = 8;
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        for stores in [true, false] {
            caps.flags.stores_srgb = stores;
            let answer = |guest| {
                let info = device_info(&caps, p.device().identity_caps(), guest, None);
                info.flags[STORES_SRGB]
            };
            assert_eq!(answer(GuestArch::Arm64), u8::from(stores));
            assert_eq!(answer(GuestArch::X86_64), 0);
        }
    }

    /// `supportsTextureWriteRoundingMode:` answers no for modes 1 and 2 whatever the platform
    /// answers (the fake's yes, as an M3 Max's), for either guest, as the AMD Radeon Pro 5300M and
    /// the Intel UHD 630 answer: no pipeline create carries a rounding mode to the host
    #[test]
    fn no_texture_write_rounding_mode_is_carried() {
        let p = Arc::new(FakePlatform::new());
        let caps = p.device().caps();
        assert!(
            caps.write_rounding_modes
                .iter()
                .all(|m| matches!(m, Ok(true)))
        );
        for guest in [GuestArch::X86_64, GuestArch::Arm64] {
            let info = device_info(&caps, p.device().identity_caps(), guest, None);
            assert_eq!(info.write_rounding_modes, [0, 0], "{guest:?}");
        }
    }

    /// `maxComputeThreadgroupMemory` (SPI) is, for an x86-64 guest, the device's
    /// `maxThreadgroupMemoryLength`, as the AMD Radeon Pro 5300M and the Intel UHD 630 answer the
    /// two alike; for an arm64 guest it is the platform's, the M3 Max's 65536 against its 32768
    #[test]
    fn compute_threadgroup_memory_follows_the_guest() {
        // max_compute_threadgroup_memory, ninth of the limits; max_threadgroup_memory_length,
        // 19th.
        const COMPUTE: usize = 8;
        const LENGTH: usize = 18;
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        // rt's answer on a device of 32,768 bytes of shared memory.
        caps.limits.max_compute_threadgroup_memory = 65536;
        caps.limits.max_threadgroup_memory_length = 32752;
        let identity = p.device().identity_caps();
        let x86 = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        assert_eq!((x86.limits[COMPUTE], x86.limits[LENGTH]), (32752, 32752));
        let arm64 = device_info(&caps, identity, GuestArch::Arm64, None);
        assert_eq!(
            (arm64.limits[COMPUTE], arm64.limits[LENGTH]),
            (65536, 32752)
        );
    }

    /// An arm64 guest's device makes the Shared heaps its guest asks, as the M3 Max does; an
    /// x86-64 guest's none, as the AMD 5300M and the Intel 630 make none
    #[test]
    fn only_an_arm64_guest_s_device_makes_shared_heaps() {
        assert!(makes_shared_heaps(GuestArch::Arm64));
        assert!(!makes_shared_heaps(GuestArch::X86_64));
    }

    /// A present no reads 0, a present yes reads 1, and a platform gap (an `Err` or `None`)
    /// reads 0 — never a spurious yes; a name longer than the blob's is cut on a character
    #[test]
    fn a_platform_gap_is_reported_as_unsupported() {
        let p = Arc::new(FakePlatform::new());
        let mut caps = (*p.device().caps()).clone();
        let mut identity = p.device().identity_caps();
        // The fake answers sample count 8 (index 3) with a present no.
        assert_eq!(
            device_info(&caps, identity.clone(), GuestArch::X86_64, None).sample_counts[3],
            0
        );
        // A family the platform could not answer at all (a gap) also reads 0.
        caps.families[6] = Err(Raise::foreign("device_info_test_gap"));
        identity.families[8] = None;
        identity.feature_sets[0] = None;
        identity.flags.is_low_power = None;
        identity.sizes.peer_group_id = None;
        let info = device_info(&caps, identity.clone(), GuestArch::X86_64, None);
        assert_eq!(family(&info, -1009), Some(0));
        assert_eq!(family(&info, 1009), Some(0));
        assert_eq!(feature_set(&info, 0), Some(0));
        assert_eq!(info.identity_flags[0], 0);
        assert_eq!(info.sizes[4], 0);
        // A present yes still reads 1.
        caps.families[6] = Ok(true);
        assert_eq!(
            family(
                &device_info(&caps, identity.clone(), GuestArch::X86_64, None),
                -1009
            ),
            Some(1)
        );
        // 255 ASCII bytes and a two-byte character: the character does not fit, and is left out.
        caps.name = Some(format!("{}\u{e9}", "a".repeat(255)));
        let info = device_info(&caps, identity, GuestArch::X86_64, None);
        assert_eq!(info.name_len, 255);
    }
}
