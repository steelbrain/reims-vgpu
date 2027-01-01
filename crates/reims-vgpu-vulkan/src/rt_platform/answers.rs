//! The rt device's answers: its capabilities ([`caps`]) and its identity ([`identity()`]), from
//! what Vulkan answers for its physical device ([`Facts`]) and rt's own device answers. Its
//! memory's are the Vulkan platform's (`crate::gpu::identity`'s), read at the call.
//!
//! **Metal's answers, as the Vulkan platform gives them.** rt answers the device-level questions
//! only where they depend on the device (`hasUnifiedMemory`, `supportsTextureSampleCount:`,
//! `minimumLinearTextureAlignmentForPixelFormat:`, `minimumTextureBufferAlignmentForPixelFormat:`,
//! `maxThreadgroupMemoryLength`);
//! the rest of a Metal device's answers are the consumer's. So each is the Vulkan platform's answer where that answer is the platform's own
//! (its stand-ins, `crate::gpu::caps::stand_in`, and its fixed answers), and otherwise Metal's
//! answer on an Apple M3 Max, recorded on 2026-11-07 ([`metal`]), held to the
//! device's Vulkan limits where one bounds it ([`caps`]). The guest's device info is made from
//! them as from the Vulkan platform's (reims-vgpu's `graphics::device_info`), which caps the
//! families and the features the graphics lane does not offer.
//!
//! **Where the device's facts decide them**, the answers are these:
//! - the counts the runtime clamped to its device's descriptor and stage limits are Metal's here,
//!   and the device's Vulkan limits bound only sizes and threads;
//! - `maxThreadgroupMemoryLength` is rt's (its `Device::max_threadgroup_memory_length`): the
//!   device's `maxComputeSharedMemorySize` less the 4-byte vote word a kernel's
//!   partial-threadgroups variant may take beside its threadgroup memory, rounded down to 16, and
//!   at most Metal's 32 KiB. A guest that sizes its threadgroup memory by it runs its ragged
//!   grids, which rt refuses past it. On a device of 32,768 bytes it is 32,752, where a Mac
//!   answers 32,768; on a device of more it is Metal's 32,768;
//! - `gpuCoreCount` is none: Vulkan reports no core count;
//! - the families beyond `caps`' are their closure under containment
//!   (`crate::gpu::identity::closed`), not the runtime's `supportsFamily:`;
//! - the shader features of the runtime's family audit are Metal's answers where rt's translator
//!   lowers them, Vulkan's feature where one decides them (BC compression, barycentrics, 32-bit
//!   float filtering and MSAA), and no for what rt has none of (dynamic libraries, ray tracing);
//! - `supportsFunctionPointers` is rt's (its `Device::supports_function_pointers`), whose compute
//!   pipeline states make function handles and visible function tables
//!   (`super::function_table`), and `supportsFunctionPointersFromRender` no, as the AMD Radeon Pro
//!   5300M and the Intel UHD 630 answer: rt binds a vertex and a fragment function's tables, which
//!   no command of the guest's carries;
//! - `supportsMeshShaders` is whether rt makes mesh render pipeline states: where its device
//!   creation enabled `VK_EXT_mesh_shader`, which takes the extension with its task and mesh
//!   stages and multi-draw indirect. Metal3 and the families that hold mesh shading stay yes on a
//!   device without it, where an app that asks the family alone is answered the `NSError` of each
//!   mesh pipeline (docs/accuracy-ledger.md);
//! - `areRasterOrderGroupsSupported` is rt's: yes where its device creation enabled the fragment
//!   shader interlock (`VK_EXT_fragment_shader_interlock`'s `fragmentShaderPixelInterlock`), in
//!   which its translator orders a fragment function's raster order groups, and no elsewhere,
//!   where it refuses a pipeline of them, as Metal answers for a GPU without them (an RX 550 on
//!   RADV, Mesa 26.2.6, reports no pixel interlock). The AMD Radeon Pro 5300M, the Intel UHD 630
//!   (macOS 26.7.1, `oracle_caps`) and the M3 Max answer yes;
//! - `programmableSamplePositionsSupported` is rt's (its
//!   `Device::programmable_sample_positions_supported`): yes where the device lists
//!   `VK_EXT_sample_locations` with Metal's grid of positions at every sample count it renders
//!   and has unified image layouts (`unifiedImageLayouts`), without which no pass with a depth
//!   attachment could take them, and no elsewhere, where rt refuses a pass's positions other than
//!   the defaults, as Metal refuses them on a device that does not support them;
//! - whether the guest's OpenGL renderer is given the settings that leave its provoking vertex, its
//!   polygons drawn as points, its strips' restart index and its clip space's z to the driver
//!   (`Flags`' `supports_gl_raster_modes`) is rt's: yes where it draws all four
//!   ([`gl_raster_modes`]), and no elsewhere, where the renderer keeps the settings under which it
//!   rewrites the indices, and maps z, itself;
//! - whether a kernel may write the 8-bit sRGB formats (`Flags`' `stores_srgb`) is rt's: yes where
//!   the device's own answers say that rt stores each of those it makes a texture of
//!   ([`stores_srgb`]), and no elsewhere, where such a write is rt's refusal (Intel's Windows
//!   driver on the UHD 630);
//! - no sparse tile answers: rt has no sparse textures;
//! - no rasterization rate map layer count (the identity's
//!   `largest_rasterization_rate_map_layer_count` 0): rt makes no rate map (its
//!   `newRasterizationRateMapWithDescriptor:` refuses, `Unbuilt::RateMap`), so the guest's
//!   `supportsRasterizationRateMapWithLayerCount:` answers no for every count, as a device that
//!   supports none does, and never yes to a map that then comes back nil;
//! - a vertex amplification count of one ([`VERTEX_AMPLIFICATION_COUNT`]).
//! - `supportsPrimitiveType:` yes for the public types, the raw values 0 to 4, and no for the raw
//!   5 to 9, as the AMD Radeon Pro 5300M answers (macOS 26.7.1, `oracle_caps`): rt draws the
//!   public types alone, and refuses a draw of another as Metal's refusal of a primitive type it
//!   has none of (`super::render`'s `primitive`), so a guest told yes would encode nothing. The
//!   Intel UHD 630 answers yes for 5 to 9, and the M3 Max for 5 to 8;
//! - `maxBufferLength` is rt's [`MAX_BUFFER_LENGTH`](metal2vulkan_runtime::MAX_BUFFER_LENGTH), and
//!   `maxArgumentBufferSamplerCount` the indices of rt's sampler class;
//! - the linear texture alignments (the device's and a linear texture's) are the
//!   largest of rt's `minimumLinearTextureAlignmentForPixelFormat:` answers, as the runtime's were
//!   the largest of its, and BGRA8's is rt's;
//! - `minimumTextureBufferAlignmentForPixelFormat:` of each format Metal answers it of is rt's
//!   (its `Device::minimum_texture_buffer_alignment`: the device's texel-buffer offset alignment
//!   for the format's texel, which rt's `Buffer::new_texture` holds a texture buffer's offset to),
//!   so a guest that places a texture buffer by the answer is not refused. A format rt makes
//!   textures of but no texture buffer of answers the largest of rt's answers, never 0, which a
//!   guest may divide by: a texture buffer of it is rt's refusal at any offset.
//!
//! A feature answered here that rt does not build yet is refused where the guest uses it (a
//! pipeline of it is rt's `Gap`), counted (`super::unbuilt`).

use std::sync::Arc;

use ash::vk;

use crate::core::platform::caps::{
    DeviceCaps, FAMILIES, FEATURE_SETS, Flags, FormatAnswers, IdentityCaps, IdentityFlags,
    IdentitySizes, Limits, SDK_FAMILIES, SDK_PIXEL_FORMATS, TEXTURE_BUFFER_FORMATS,
};
use crate::core::platform::types::{MtlSize, SizeAndAlign};
use crate::core::raise::Raise;
use crate::gpu::caps::{METAL_LINEAR_ALIGNMENT, stand_in};
use crate::gpu::identity;

/// Metal's answers on an Apple M3 Max (macOS 27.0.1, recorded 2026-11-07), which the rt device
/// answers but where the module's docs say otherwise.
pub mod metal {
    use crate::core::platform::caps::{Flags, Limits};

    /// `maxThreadsPerThreadgroup`, each dimension.
    pub const MAX_THREADS_PER_THREADGROUP: u64 = 1024;
    /// The public primitive types, the raw values 0 to 4: `supportsPrimitiveType:` answers yes
    /// for them alone (the module docs), where the M3 Max answers yes for 5 to 8 too, which no
    /// public `MTLPrimitiveType` names.
    pub const PUBLIC_PRIMITIVE_TYPES: u64 = 5;

    /// The device's counts.
    pub const LIMITS: Limits = Limits {
        device_linear_texture_alignment_bytes: 16,
        linear_texture_alignment_bytes: 16,
        max_compute_textures: 128,
        max_compute_threadgroup_memory: 65536,
        max_fragment_textures: 128,
        max_texture_height_2d: 16384,
        max_texture_width_2d: 16384,
        max_threadgroup_memory_length: 32768,
        max_vertex_samplers: 16,
    };

    /// The device's flags.
    pub const FLAGS: Flags = Flags {
        are_raster_order_groups_supported: true,
        is_depth24_stencil8_pixel_format_supported: false,
        is_framebuffer_read_supported: true,
        stores_srgb: true,
        supports_dynamic_attribute_stride: true,
        supports_gl_raster_modes: true,
        supports_image_blocks: true,
        supports_non_square_tile_shaders: true,
        supports_programmable_sample_positions: true,
        supports_simd_reduction: true,
        supports_texture_2d_multisample_array: true,
        supports_tile_shaders: true,
    };

    /// `supportsTextureWriteRoundingMode:` of each of core's `WRITE_ROUNDING_MODES`
    /// (`crate::core::platform::caps::WRITE_ROUNDING_MODES`).
    pub const WRITE_ROUNDING_MODES: [bool; 2] = [true, true];
    /// `argumentBuffersSupport`: `MTLArgumentBuffersTier2`.
    pub const ARGUMENT_BUFFERS_TIER: u64 = 1;
    /// `readWriteTextureSupport`: `MTLReadWriteTextureTier2`.
    pub const READ_WRITE_TEXTURE_TIER: u64 = 2;
}

/// What the rt platform reads of its device's physical device from Vulkan and rt, once, as the
/// device is made: what its answers depend on beyond Metal's. Not `Debug`: Vulkan's limits are
/// not.
#[derive(Clone)]
pub struct Facts {
    /// `deviceName`.
    pub name: String,
    /// The device's registry ID, the platform's ([`registry_id`]).
    pub registry_id: u64,
    /// `vendorID`.
    pub vendor_id: u32,
    /// `deviceID`.
    pub device_id: u32,
    /// The driver's name and version for its user: `driverInfo`, or `driverName` where it gives
    /// none.
    pub driver: String,
    /// `pipelineCacheUUID`.
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    /// The device's limits.
    pub limits: vk::PhysicalDeviceLimits,
    /// rt's `hasUnifiedMemory`.
    pub unified_memory: bool,
    /// rt's `supportsTextureSampleCount:` of each of core's sample counts
    /// ([`SAMPLE_COUNTS`](crate::core::platform::caps::SAMPLE_COUNTS)).
    pub sample_counts: [bool; 4],
    /// `textureCompressionBC`.
    pub bc: bool,
    /// Whether rt enabled `VK_KHR_fragment_shader_barycentric`.
    pub barycentrics: bool,
    /// Whether the device filters `R32_SFLOAT`, `R32G32_SFLOAT` and `R32G32B32A32_SFLOAT` each
    /// linearly in an optimal image: Metal's `supports32BitFloatFiltering` answers for
    /// `R32Float`, `RG32Float` and `RGBA32Float` together (`MTLDevice.h`).
    pub float32_filtering: bool,
    /// Whether the device renders `R32G32B32A32_SFLOAT` at 4 samples.
    pub float32_msaa: bool,
    /// The bytes of its device-local memory heaps, summed.
    pub device_local: u64,
    /// On a GPU that shares the host's memory, the most of it the device may hold for the guest,
    /// rt's `DeviceOptions::host_memory_limit`, where it was opened with one.
    pub shared_limit: Option<u64>,
    /// Whether rt takes the Private blocks for buffers alone of another memory than those a heap
    /// lies in (its `Device::keeps_buffer_blocks_apart`): on a device whose driver may keep a
    /// buffer's memory compressed under a texture over it, and which has memory the driver never
    /// compresses on the same heap, as an NVIDIA card with resizable BAR on has.
    pub buffers_apart: bool,
    /// The host's page size.
    pub page_size: u64,
    /// rt's `heapBufferSizeAndAlignWithLength:options:` of a page of Private storage.
    pub heap_buffer_page_private: SizeAndAlign,
    /// The largest of rt's `minimumLinearTextureAlignmentForPixelFormat:` answers of the SDK's
    /// pixel formats, and Metal's 16 where every one is smaller.
    pub linear_alignment_largest: u64,
    /// rt's `minimumLinearTextureAlignmentForPixelFormat:` of BGRA8; none where rt refuses it.
    pub linear_alignment_bgra8: Option<u64>,
    /// The tokens a command of an indirect command buffer may take (`super::icb`), by rt's floor:
    /// `maxIndirectCommandsTokenCount` where the device runs them by
    /// `VK_EXT_device_generated_commands`, the largest number where it runs them as multi-draws,
    /// which bound none, and none where it runs neither, whose make answers nil.
    pub indirect_tokens: Option<u32>,
    /// rt's `supportsFunctionPointers`: whether its compute pipeline states make function handles
    /// and visible function tables (`super::function_table`).
    pub function_pointers: bool,
    /// rt's `maxThreadgroupMemoryLength` (its `Device::max_threadgroup_memory_length`).
    pub max_threadgroup_memory_length: u32,
    /// Whether rt makes mesh render pipeline states (`super::render_pipeline`'s
    /// `makes_mesh_states`).
    pub mesh_shaders: bool,
    /// rt's `programmableSamplePositionsSupported` (its
    /// `Device::programmable_sample_positions_supported`).
    pub programmable_sample_positions: bool,
    /// Whether rt's render encoder draws under all of the modes macOS's OpenGL sends it beside
    /// Metal's public ones ([`gl_raster_modes`]).
    pub gl_raster_modes: bool,
    /// Whether rt stores a kernel's writes of every 8-bit sRGB format it makes a texture of
    /// ([`stores_srgb`]).
    pub stores_srgb: bool,
    /// Whether rt's device creation enabled `fragmentShaderPixelInterlock`, of
    /// `VK_EXT_fragment_shader_interlock`, which it enables where the device lists the extension
    /// and reports the feature (its floor's `features`): its translator orders a fragment
    /// function's raster order groups inside that interlock, and refuses them on a device without
    /// it (`RasterOrderGroups`).
    pub raster_order_groups: bool,
}

/// The registry ID the rt platform gives the device of `uuid`, its `deviceUUID`: its two halves'
/// little-endian words, exclusive-or'ed. Stable across processes and boots for one device and
/// driver, as Metal's `registryID` is for one GPU.
pub fn registry_id(uuid: &[u8; vk::UUID_SIZE]) -> u64 {
    let (low, high) = uuid.split_at(8);
    let word = |half: &[u8]| u64::from_le_bytes(<[u8; 8]>::try_from(half).unwrap_or_default());
    word(low) ^ word(high)
}

/// `recommendedMaxWorkingSetSize`: less than the memory there is, as an app may fill what it is
/// told.
///
/// - **On a device that shares the host's memory** at most what the device may hold
///   ([`Facts::shared_limit`]) less 1 GiB, or less half of a limit under 2 GiB, and no more than its
///   heaps: that GiB is the desktop's, where at the limit the runtime refuses the next allocation,
///   any process's.
/// - **On a device of its own memory** its heaps less 1 GiB, or less an eighth under 8 GiB. The
///   host's desktop and the hardware video have theirs of the same memory, which no answer of the
///   guest's Metal counts, and the video's decoders have no other: one of a 4K 10-bit HEVC stream
///   holds 224 MiB of pictures, and an editor keeps several. A Mac's discrete GPU tells all but
///   16 MiB of its 4 GiB, its driver moving an app's memory out for the rest. An NVIDIA card
///   without resizable BAR lists the 246 MiB the host maps of its memory as a heap of its own
///   beside the whole, so its heaps are more than it has: 8438 MiB on an RTX 2080 of 8 GiB.
fn working_set(facts: &Facts) -> u64 {
    const KEPT_BACK: u64 = 1 << 30;
    let own = facts.device_local;
    match facts.shared_limit {
        Some(limit) => own.min(limit - KEPT_BACK.min(limit / 2)),
        None => own - KEPT_BACK.min(own / 8),
    }
}

/// `maxArgumentBufferSamplerCount`: the indices of rt's sampler class, each of which a sampler
/// state an argument buffer names takes.
fn sampler_count() -> u64 {
    let range = metal2vulkan_runtime::IndexClass::Sampler.range();
    u64::from(range.end.saturating_sub(range.start))
}

/// `maxVertexAmplificationCount`, and so the identity's `largest_vertex_amplification_count`:
/// one. rt draws one view (a pipeline of a larger maximum count is its refusal,
/// `rt-refused-gap`, and an encoder's `setVertexAmplificationCount:viewMappings:` of more than
/// one mapping `Unbuilt`), so the guest's `supportsVertexAmplificationCount:` answers no above
/// one, as a device that amplifies nothing does, and never yes to a count whose pipeline then
/// comes back nil. Metal answers 2 on the M3 Max.
pub const VERTEX_AMPLIFICATION_COUNT: u64 = 1;

/// `x` at most `bound`, a Vulkan limit.
fn held(x: u64, bound: u32) -> u64 {
    x.min(u64::from(bound))
}

/// The selector of a linear alignment's query.
const LINEAR_ALIGNMENT: &str = "minimumLinearTextureAlignmentForPixelFormat:";

/// The raise of `minimumLinearTextureAlignmentForPixelFormat:` of BGRA8 where rt refuses it.
fn bgra8_refused() -> Raise {
    Raise::platform(LINEAR_ALIGNMENT).with_detail("metal2vulkan-runtime refused BGRA8Unorm")
}

/// Whether rt draws what macOS's OpenGL renderer leaves to the driver of a device it gives AMD's
/// settings, once a process: a primitive's flat inputs from its last vertex (`provoking_vertex`, its
/// `Device::supports_provoking_vertex_mode`), triangles filled with points (`points`, its
/// `Device::supports_triangle_fill_mode`), strips that restart at any index (`restart_index`, its
/// `Device::supports_primitive_restart_index`), and z from -w to w in a pass in OpenGL's mode
/// (`depths`, its `Device::supports_open_gl_depth_mode`). All four, as the renderer has one set of
/// settings for them.
pub(super) fn gl_raster_modes(
    provoking_vertex: bool,
    points: bool,
    restart_index: bool,
    depths: bool,
) -> bool {
    provoking_vertex && points && restart_index && depths
}

/// What the device answers of an 8-bit sRGB format: whether it makes a texture of it, whether it
/// makes one that its UNORM twin's storage views may be of too, and whether it stores that twin.
#[derive(Clone, Copy)]
pub(super) struct SrgbFormat {
    /// The driver makes the format's image, for the uses rt gives a texture.
    pub made: bool,
    /// The driver makes that image with the storage usage as well, for a view of the twin.
    pub extended: bool,
    /// The twin's optimal images take storage writes from a function that names no format.
    pub twin_stored: bool,
}

/// Whether rt stores a kernel's writes of every one of `formats` that it makes a texture of: Metal
/// writes an 8-bit sRGB texture, and rt stores the write through a view in the UNORM twin (its
/// README, "Textures"), where the driver makes the image for one. A format the driver makes no
/// texture of is written by no kernel, and says nothing.
pub(super) fn stores_srgb(formats: &[SrgbFormat]) -> bool {
    let mut made = (formats.iter()).filter(|format| format.made).peekable();
    made.peek().is_some() && made.all(|format| format.extended && format.twin_stored)
}

/// The device's capabilities: Metal's answers ([`metal`]), held to `facts`' Vulkan limits where
/// one bounds them, with the Vulkan platform's own answers where they are its own (the module
/// docs).
///
/// - The Vulkan limits: 2D sizes to `maxImageDimension2D`, and a threadgroup's threads to
///   `maxComputeWorkGroupSize` and `maxComputeWorkGroupInvocations`.
/// - rt's: `maxThreadgroupMemoryLength` ([`Facts::max_threadgroup_memory_length`]), the device's
///   `maxComputeSharedMemorySize` less rt's vote word, at most Metal's (the module docs).
/// - The Vulkan platform's own: the stand-ins.
/// - rt's linear alignments: the device's and a linear texture's alignment are the largest of
///   every format's ([`Facts::linear_alignment_largest`]), and
///   `minimumLinearTextureAlignmentForPixelFormat:` of BGRA8 rt's
///   ([`Facts::linear_alignment_bgra8`]), raised where rt refuses it. So a guest that lays a
///   linear texture out by the device's alignment lays it as the device rounds rows.
/// - rt's: `supportsPrimitiveType:` yes for the public types alone, which rt draws, and
///   `areRasterOrderGroupsSupported` yes where rt enabled the pixel interlock (the module docs).
/// - rt's: the heap buffer query of a page of Private storage
///   ([`Facts::heap_buffer_page_private`]), Metal's answer on every device: the length unrounded,
///   at a multiple of 256 bytes.
pub fn caps(facts: &Facts) -> Arc<DeviceCaps> {
    let v = &facts.limits;
    let total = held(
        metal::MAX_THREADS_PER_THREADGROUP,
        v.max_compute_work_group_invocations,
    );
    let [width, height, depth] = v
        .max_compute_work_group_size
        .map(|bound| held(metal::MAX_THREADS_PER_THREADGROUP, bound).min(total));
    let limits = Limits {
        max_texture_height_2d: held(
            metal::LIMITS.max_texture_height_2d,
            v.max_image_dimension2_d,
        ),
        max_texture_width_2d: held(metal::LIMITS.max_texture_width_2d, v.max_image_dimension2_d),
        max_threadgroup_memory_length: u64::from(facts.max_threadgroup_memory_length),
        device_linear_texture_alignment_bytes: facts.linear_alignment_largest,
        linear_texture_alignment_bytes: facts.linear_alignment_largest,
        ..metal::LIMITS
    };
    let flags = Flags {
        are_raster_order_groups_supported: facts.raster_order_groups,
        stores_srgb: facts.stores_srgb,
        supports_gl_raster_modes: facts.gl_raster_modes,
        supports_image_blocks: stand_in::IMAGE_BLOCKS,
        supports_non_square_tile_shaders: stand_in::TILE_SHADERS,
        supports_programmable_sample_positions: facts.programmable_sample_positions,
        supports_texture_2d_multisample_array: stand_in::TEXTURE_2D_MULTISAMPLE_ARRAY,
        supports_tile_shaders: stand_in::TILE_SHADERS,
        ..metal::FLAGS
    };
    Arc::new(DeviceCaps {
        name: Some(facts.name.clone()),
        registry_id: facts.registry_id,
        max_threads_per_threadgroup: MtlSize::new(width, height, depth),
        max_vertex_amplification_count: VERTEX_AMPLIFICATION_COUNT,
        limits,
        flags,
        sample_counts: facts.sample_counts.map(Ok),
        primitive_types: std::array::from_fn(|t| {
            Ok(u64::try_from(t).is_ok_and(|t| t < metal::PUBLIC_PRIMITIVE_TYPES))
        }),
        families: stand_in::FAMILIES.map(Ok),
        write_rounding_modes: metal::WRITE_ROUNDING_MODES.map(Ok),
        heap_buffer_page_private: Ok(facts.heap_buffer_page_private),
        min_linear_alignment_bgra8: facts.linear_alignment_bgra8.ok_or_else(bgra8_refused),
        written_line: facts.limits.non_coherent_atom_size,
    })
}

/// The device's identity and the answers beyond [`caps`] (`GpuDevice::identity_caps`): the
/// families `caps` claims and every family they contain, the feature sets of those, the
/// architecture's name as the Vulkan platform makes it, each SDK format's alignments
/// (`linear` answers rt's `minimumLinearTextureAlignmentForPixelFormat:` of a raw format, `None`
/// where rt makes no texture of it; `texel` rt's `minimumTextureBufferAlignmentForPixelFormat:`,
/// `None` where rt makes no texture buffer of it), the sizes and the flags (the module docs).
///
/// A format of [`TEXTURE_BUFFER_FORMATS`] answers `texel`'s alignment. Where `texel` answers none
/// of it but `linear` answers, it answers the largest of `texel`'s answers of those formats
/// (Metal's 16 where `texel` answers none of them): never 0, which a guest may divide by. Any
/// other format answers none, as before: Metal asserts at it, or rt makes no texture of it.
pub fn identity(
    facts: &Facts,
    caps: &DeviceCaps,
    linear: impl Fn(u64) -> Option<u64>,
    texel: impl Fn(u64) -> Option<u64>,
) -> IdentityCaps {
    let mut claimed = [false; 20];
    for (&family, answer) in FAMILIES.iter().zip(&caps.families) {
        if let Some(at) = SDK_FAMILIES.iter().position(|&f| f == family) {
            claimed[at] = matches!(answer, Ok(true));
        }
    }
    let families = identity::closed(claimed);
    let texel_largest = (TEXTURE_BUFFER_FORMATS.iter())
        .filter_map(|&format| texel(format))
        .max()
        .unwrap_or(METAL_LINEAR_ALIGNMENT);
    let [half_fp_config, single_fp_config, double_fp_config] =
        identity::driver_sizes(facts.registry_id);
    IdentityCaps {
        families: families.map(Some),
        feature_sets: FEATURE_SETS.map(|set| Some(identity::feature_set(set, &families))),
        counter_sampling: [None; 5],
        architecture_name: Some(identity::architecture_name(
            facts.vendor_id,
            facts.device_id,
            facts.pipeline_cache_uuid,
        )),
        formats: SDK_PIXEL_FORMATS
            .iter()
            .map(|&format| {
                let linear_alignment = linear(format);
                let texture_buffer_alignment = match TEXTURE_BUFFER_FORMATS.contains(&format) {
                    true => texel(format).or(linear_alignment.map(|_| texel_largest)),
                    false => None,
                };
                FormatAnswers {
                    format,
                    texture_buffer_alignment,
                    linear_alignment,
                    sparse_tiles: None,
                }
            })
            .collect(),
        sizes: IdentitySizes {
            recommended_max_working_set_size: Some(working_set(facts)),
            max_buffer_length: Some(metal2vulkan_runtime::MAX_BUFFER_LENGTH),
            max_argument_buffer_sampler_count: Some(sampler_count()),
            argument_buffers_support: Some(metal::ARGUMENT_BUFFERS_TIER),
            read_write_texture_support: Some(metal::READ_WRITE_TEXTURE_TIER),
            largest_vertex_amplification_count: Some(caps.max_vertex_amplification_count),
            largest_rasterization_rate_map_layer_count: Some(0),
            half_fp_config,
            single_fp_config,
            double_fp_config,
            ..IdentitySizes::default()
        },
        flags: IdentityFlags {
            has_unified_memory: Some(facts.unified_memory),
            supports_32bit_float_filtering: Some(facts.float32_filtering),
            supports_32bit_msaa: Some(facts.float32_msaa),
            supports_query_texture_lod: Some(true),
            supports_bc_texture_compression: Some(facts.bc),
            supports_pull_model_interpolation: Some(true),
            are_barycentric_coords_supported: Some(facts.barycentrics),
            supports_shader_barycentric_coordinates: Some(facts.barycentrics),
            supports_dynamic_libraries: Some(false),
            supports_render_dynamic_libraries: Some(false),
            supports_raytracing: Some(false),
            supports_function_pointers: Some(facts.function_pointers),
            supports_raytracing_from_render: Some(false),
            supports_mesh_shaders: Some(facts.mesh_shaders),
            ..IdentityFlags::default()
        },
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Facts of a device with Metal's limits or more, and every feature.
    pub(crate) fn roomy() -> Facts {
        Facts {
            name: "a GPU".to_owned(),
            registry_id: 7,
            vendor_id: 0x1002,
            device_id: 0x15bf,
            driver: "a driver 1.0".to_owned(),
            pipeline_cache_uuid: [0xab; vk::UUID_SIZE],
            limits: vk::PhysicalDeviceLimits {
                max_image_dimension2_d: 32768,
                max_compute_shared_memory_size: 65536,
                max_compute_work_group_invocations: 1024,
                max_compute_work_group_size: [1024, 1024, 1024],
                ..vk::PhysicalDeviceLimits::default()
            },
            unified_memory: true,
            sample_counts: [true, true, true, false],
            bc: true,
            barycentrics: true,
            float32_filtering: true,
            float32_msaa: true,
            device_local: 8 << 30,
            shared_limit: None,
            buffers_apart: false,
            page_size: 4096,
            heap_buffer_page_private: SizeAndAlign {
                size: 4096,
                align: 256,
            },
            linear_alignment_largest: 16,
            linear_alignment_bgra8: Some(16),
            indirect_tokens: Some(128),
            function_pointers: true,
            max_threadgroup_memory_length: 32768,
            programmable_sample_positions: true,
            gl_raster_modes: true,
            stores_srgb: true,
            raster_order_groups: true,
            mesh_shaders: true,
        }
    }

    /// The line a store writes back is the device's own `nonCoherentAtomSize`, whatever the device
    /// is called: 64 of one that states 64, and 1 of one that states no more
    #[test]
    fn the_written_line_is_the_device_s_atom() {
        for atom in [1, 64] {
            let mut facts = roomy();
            facts.limits.non_coherent_atom_size = atom;
            assert_eq!(caps(&facts).written_line, atom);
        }
    }

    /// On a device of Metal's limits or more, the counts are Metal's, the primitive types the five
    /// public ones rt draws, and the heap buffer query answers rt's of the page.
    #[test]
    fn a_roomy_device_answers_metal_s_counts() {
        let caps = caps(&roomy());
        assert_eq!(caps.limits, metal::LIMITS);
        assert_eq!(
            caps.max_threads_per_threadgroup,
            MtlSize::new(1024, 1024, 1024)
        );
        assert_eq!(caps.name.as_deref(), Some("a GPU"));
        let f = caps.flags;
        assert!(!f.is_depth24_stencil8_pixel_format_supported);
        assert!(f.is_framebuffer_read_supported);
        assert_eq!(
            caps.sample_counts.clone().map(Result::unwrap),
            [true, true, true, false]
        );
        let primitives: Vec<bool> = (caps.primitive_types.iter())
            .map(|t| *t.as_ref().unwrap())
            .collect();
        assert_eq!(primitives, [[true; 5], [false; 5]].concat());
        assert_eq!(
            caps.heap_buffer_page_private,
            Ok(SizeAndAlign {
                size: 4096,
                align: 256
            })
        );
        assert_eq!(caps.min_linear_alignment_bgra8, Ok(16));
    }

    /// A device's Vulkan limits bound the sizes and threads it answers.
    #[test]
    fn vulkan_limits_bound_the_answers() {
        let mut facts = roomy();
        facts.limits.max_image_dimension2_d = 8192;
        facts.limits.max_compute_work_group_invocations = 512;
        facts.limits.max_compute_work_group_size = [1024, 1024, 64];
        let caps = caps(&facts);
        let l = caps.limits;
        assert_eq!(
            (l.max_texture_width_2d, l.max_texture_height_2d),
            (8192, 8192)
        );
        assert_eq!(caps.max_threads_per_threadgroup, MtlSize::new(512, 512, 64));
        assert_eq!(l.max_fragment_textures, metal::LIMITS.max_fragment_textures);
    }

    /// Facts of a device below Metal's limits, with none of the features the facts may lack: the
    /// limits `vulkan_limits_bound_the_answers` reads, 16 KiB of shared memory, rt's linear
    /// alignment of 256 and none of BGRA8.
    fn tight() -> Facts {
        let mut facts = roomy();
        facts.name = "a tight GPU".to_owned();
        facts.limits.max_image_dimension2_d = 8192;
        facts.limits.max_compute_shared_memory_size = 16384;
        facts.limits.max_compute_work_group_invocations = 512;
        facts.limits.max_compute_work_group_size = [1024, 1024, 64];
        facts.unified_memory = false;
        facts.bc = false;
        facts.barycentrics = false;
        facts.float32_filtering = false;
        facts.float32_msaa = false;
        facts.linear_alignment_largest = 256;
        facts.linear_alignment_bgra8 = None;
        facts.indirect_tokens = None;
        facts.function_pointers = false;
        facts.max_threadgroup_memory_length = 16368;
        facts.programmable_sample_positions = false;
        facts.gl_raster_modes = false;
        facts.stores_srgb = false;
        facts.raster_order_groups = false;
        facts
    }

    /// A compute function's threadgroup memory, which no document describes, is Metal's on every
    /// device.
    #[test]
    fn compute_threadgroup_memory_is_metal_s_on_every_device() {
        for facts in [roomy(), tight()] {
            let limits = caps(&facts).limits;
            assert_eq!(
                limits.max_compute_threadgroup_memory, 65536,
                "{}",
                facts.name
            );
        }
    }

    /// `maxThreadgroupMemoryLength` is rt's answer, not Metal's held to the device's shared
    /// memory: on a device of 32,768 bytes, where rt answers 32,752, the guest is told 32,752,
    /// where a Mac and Metal's 32 KiB held to the limit answer 32,768; on one of 16,384 bytes,
    /// 16,368; on one of more than 32 KiB, Metal's 32,768.
    #[test]
    fn threadgroup_memory_is_rt_s_answer() {
        for (shared, rt_answer) in [(32768, 32752), (16384, 16368), (65536, 32768)] {
            let mut facts = roomy();
            facts.limits.max_compute_shared_memory_size = shared;
            facts.max_threadgroup_memory_length = rt_answer;
            let told = caps(&facts).limits.max_threadgroup_memory_length;
            assert_eq!(told, u64::from(rt_answer), "{shared} bytes");
        }
        assert_eq!(metal::LIMITS.max_threadgroup_memory_length, 32768);
    }

    /// The linear texture alignments are the largest of rt's per-format answers, and BGRA8's is
    /// rt's: a refused one raises.
    #[test]
    fn the_linear_alignments_are_rt_s() {
        let mut facts = roomy();
        facts.linear_alignment_largest = 256;
        facts.linear_alignment_bgra8 = Some(128);
        let answered = caps(&facts);
        let l = answered.limits;
        let all = [
            l.device_linear_texture_alignment_bytes,
            l.linear_texture_alignment_bytes,
        ];
        assert_eq!(all, [256; 2]);
        assert_eq!(answered.min_linear_alignment_bgra8, Ok(128));
        facts.linear_alignment_bgra8 = None;
        assert_eq!(
            caps(&facts).min_linear_alignment_bgra8,
            Err(bgra8_refused())
        );
    }

    /// The identity claims the families caps claims and those they contain, their feature sets,
    /// none of what rt lacks, and each format's alignments as rt answers them.
    #[test]
    fn the_identity_claims_the_families_caps_contain() {
        let facts = roomy();
        let caps = caps(&facts);
        let id = identity(
            &facts,
            &caps,
            |format| (format == 80).then_some(64),
            |format| (format == 80).then_some(4),
        );
        let claimed: Vec<i64> = (SDK_FAMILIES.iter().zip(id.families))
            .filter_map(|(&f, yes)| (yes == Some(true)).then_some(f))
            .collect();
        assert_eq!(
            claimed,
            [
                1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 2001, 2002, 3001, 3002, 3003,
                5001
            ]
        );
        assert!(id.feature_sets.iter().all(Option::is_some));
        let bgra8 = id.formats.iter().find(|f| f.format == 80).unwrap();
        assert_eq!(
            (
                bgra8.texture_buffer_alignment,
                bgra8.linear_alignment,
                bgra8.sparse_tiles
            ),
            (Some(4), Some(64), None)
        );
        let rgba8 = id.formats.iter().find(|f| f.format == 70).unwrap();
        assert_eq!(
            (rgba8.texture_buffer_alignment, rgba8.linear_alignment),
            (None, None)
        );
        assert_eq!(id.formats.len(), SDK_PIXEL_FORMATS.len());
        assert_eq!(id.flags.supports_raytracing, Some(false));
        assert_eq!(id.flags.supports_dynamic_libraries, Some(false));
        assert_eq!(id.flags.supports_function_pointers, Some(true));
        assert_eq!(id.flags.has_unified_memory, Some(true));
        assert_eq!(id.sizes.max_buffer_length, Some(1 << 31));
        assert_eq!(id.sizes.max_argument_buffer_sampler_count, Some(3999));
        let rate_map_layers = id.sizes.largest_rasterization_rate_map_layer_count;
        assert_eq!(rate_map_layers, Some(0));
        assert_eq!(
            id.architecture_name.as_deref(),
            Some("vulkan_1002_15bf_abababababababababababababababab_g00x")
        );
    }

    /// On a GPU that shares the host's memory `recommendedMaxWorkingSetSize` leaves a GiB of what
    /// the device may hold, or half of a limit under 2 GiB, and never passes the device's heaps;
    /// a GPU with memory of its own leaves the host's video and desktop a GiB of it, or an eighth
    /// of less than 8 GiB, so that no card of 8 GiB is told more than it has, whose window of
    /// 246 MiB is listed beside it.
    #[test]
    fn a_gpu_tells_a_gib_less_than_it_may_hold() {
        const GIB: u64 = 1 << 30;
        let told = |device_local: u64, shared_limit: Option<u64>| {
            let facts = Facts {
                device_local,
                shared_limit,
                ..roomy()
            };
            let id = identity(&facts, &caps(&facts), |_| None, |_| None);
            id.sizes.recommended_max_working_set_size.unwrap()
        };
        assert_eq!(told(11 * GIB, Some(5 * GIB)), 4 * GIB);
        assert_eq!(told(11 * GIB, Some(13 * GIB / 4)), 9 * GIB / 4);
        assert_eq!(told(11 * GIB, Some(GIB)), GIB / 2);
        assert_eq!(told(2 * GIB, Some(5 * GIB)), 2 * GIB);
        assert_eq!(told(16 * GIB, None), 15 * GIB);
        assert_eq!(told(4 * GIB, None), 4 * GIB - GIB / 2);
        assert_eq!(told((8192 + 246) << 20, None), (8192 + 246 - 1024) << 20);
    }

    /// `supportsFunctionPointers` is rt's answer, on every device.
    #[test]
    fn function_pointers_are_rt_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                function_pointers: answer,
                ..roomy()
            };
            let id = identity(&facts, &caps(&facts), |_| None, |_| None);
            assert_eq!(id.flags.supports_function_pointers, Some(answer));
        }
    }

    /// `supportsMeshShaders` is whether rt makes mesh states on the device, whatever the device
    /// answers for Metal3, which it answers yes on both.
    #[test]
    fn mesh_shaders_are_rt_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                mesh_shaders: answer,
                ..roomy()
            };
            let id = identity(&facts, &caps(&facts), |_| None, |_| None);
            assert_eq!(id.flags.supports_mesh_shaders, Some(answer));
            let metal3 = SDK_FAMILIES.iter().position(|&family| family == 5001);
            assert_eq!(metal3.and_then(|i| id.families[i]), Some(true));
        }
    }

    /// `programmableSamplePositionsSupported` is rt's answer, on every device.
    #[test]
    fn programmable_sample_positions_are_rt_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                programmable_sample_positions: answer,
                ..roomy()
            };
            assert_eq!(
                caps(&facts).flags.supports_programmable_sample_positions,
                answer
            );
        }
        assert!(!caps(&tight()).flags.supports_programmable_sample_positions);
    }

    /// `supports_gl_raster_modes` is rt's answer, on every device.
    #[test]
    fn gl_raster_modes_are_rt_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                gl_raster_modes: answer,
                ..roomy()
            };
            assert_eq!(caps(&facts).flags.supports_gl_raster_modes, answer);
        }
        assert!(!caps(&tight()).flags.supports_gl_raster_modes);
    }

    /// The guest's OpenGL renderer is given the settings that leave its modes to the encoder where
    /// rt draws all four, and on a device that lacks any one it keeps the settings it has.
    #[test]
    fn gl_raster_modes_take_all_four_of_rt_s_answers() {
        for lacking in 0..16_u8 {
            let has = |bit: u8| lacking >> bit & 1 == 0;
            let answer = gl_raster_modes(has(0), has(1), has(2), has(3));
            assert_eq!(answer, lacking == 0, "lacking {lacking:#b}");
        }
    }

    /// `stores_srgb` is the device's answer, on every device.
    #[test]
    fn srgb_stores_are_the_device_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                stores_srgb: answer,
                ..roomy()
            };
            assert_eq!(caps(&facts).flags.stores_srgb, answer);
        }
    }

    /// One 8-bit sRGB format that is made and not stored, for want of the image or of the twin's
    /// storage, is a no; one that is not made is no answer, and nor is a device that makes none.
    #[test]
    fn srgb_stores_take_every_format_the_device_makes() {
        let of = |made, extended, twin_stored| SrgbFormat {
            made,
            extended,
            twin_stored,
        };
        let stored = of(true, true, true);
        assert!(stores_srgb(&[stored; 4]));
        for unstored in [of(true, false, true), of(true, true, false)] {
            assert!(!stores_srgb(&[stored, unstored]));
        }
        assert!(stores_srgb(&[of(false, false, true), stored]));
        assert!(!stores_srgb(&[of(false, false, true)]));
        assert!(!stores_srgb(&[]));
    }

    /// `areRasterOrderGroupsSupported` is rt's answer: yes where its device creation enabled the
    /// pixel interlock, and no on a device without it (an RX 550 on RADV), where rt refuses a
    /// pipeline of raster order groups.
    #[test]
    fn raster_order_groups_are_rt_s_answer() {
        for answer in [true, false] {
            let facts = Facts {
                raster_order_groups: answer,
                ..roomy()
            };
            assert_eq!(caps(&facts).flags.are_raster_order_groups_supported, answer);
        }
        assert!(!caps(&tight()).flags.are_raster_order_groups_supported);
    }

    /// On the GPU the test holds, `programmableSamplePositionsSupported` is what rt's device
    /// answers, which the test prints with the device's name.
    #[test]
    fn on_vulkan_programmable_sample_positions_are_the_device_s() {
        use crate::core::platform::device::GpuDevice as _;
        let platform = super::super::RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let answer = device.rt().programmable_sample_positions_supported();
        assert_eq!(device.facts().programmable_sample_positions, answer);
        assert_eq!(
            device.caps().flags.supports_programmable_sample_positions,
            answer
        );
        println!(
            "programmableSamplePositionsSupported {answer} on {} ({:04x}:{:04x})",
            device.facts().name,
            device.facts().vendor_id,
            device.facts().device_id
        );
    }

    /// The device amplifies one view, as rt draws: `maxVertexAmplificationCount` and the identity's
    /// largest count `supportsVertexAmplificationCount:` takes are one, below Metal's 2.
    #[test]
    fn vertex_amplification_answers_one_view() {
        let facts = roomy();
        let caps = caps(&facts);
        assert_eq!(caps.max_vertex_amplification_count, 1);
        let id = identity(&facts, &caps, |_| None, |_| None);
        assert_eq!(id.sizes.largest_vertex_amplification_count, Some(1));
    }

    /// A texture-buffer format answers rt's texture-buffer alignment of it; one rt makes textures
    /// of but no texture buffer of, the largest of rt's answers, never 0 (Metal's 16 where rt
    /// answers none); a format Metal answers no texture-buffer alignment of, none, whatever rt
    /// answers.
    #[test]
    fn the_texture_buffer_alignments_are_rt_s() {
        let facts = roomy();
        let caps = caps(&facts);
        let linear = |format: u64| matches!(format, 70 | 80 | 115 | 252).then_some(64);
        let texel = |format: u64| match format {
            80 => Some(4),
            125 => Some(16),
            252 => Some(4),
            _ => None,
        };
        let answer = |id: &IdentityCaps, format: u64| {
            let answers = id.formats.iter().find(|f| f.format == format).unwrap();
            answers.texture_buffer_alignment
        };
        let id = identity(&facts, &caps, linear, texel);
        assert_eq!(answer(&id, 80), Some(4));
        assert_eq!(answer(&id, 125), Some(16));
        assert_eq!(answer(&id, 115), Some(16));
        assert_eq!(answer(&id, 70), Some(16));
        assert_eq!(answer(&id, 252), None);
        assert_eq!(answer(&id, 10), None);
        let id = identity(&facts, &caps, linear, |_| None);
        assert_eq!(answer(&id, 80), Some(METAL_LINEAR_ALIGNMENT));
        assert_eq!(answer(&id, 125), None);
    }

    /// The registry ID folds the UUID's halves, so two devices of UUIDs that differ in either half
    /// differ.
    #[test]
    fn the_registry_id_folds_the_uuid() {
        let mut uuid = [0u8; vk::UUID_SIZE];
        uuid[0] = 1;
        uuid[8] = 2;
        assert_eq!(registry_id(&uuid), 3);
        uuid[15] = 0x80;
        assert_eq!(registry_id(&uuid), 3 | 0x80 << 56);
    }
}
