//! The rt platform's render pipeline states ([`RtRenderPipeline`]): rt's, made of the display's
//! value ([`RenderPipelineDesc`]), of core's whole descriptor ([`FullRenderPipelineDesc`]) or of
//! its mesh one ([`FullMeshRenderPipelineDesc`]), with the sampler indices their samplers take, as
//! a compute state's (`super::pipeline`).
//!
//! - **The descriptor** is rt's of core's values: each function as it was made
//!   (`super::library`), with the functions its stage links; the vertex descriptor's layouts and
//!   attributes as the value sets them; each colour attachment with its blend and write mask; the
//!   depth and stencil formats; the counts; the private state where the guest gave it; and the
//!   tessellation state, none where the value's is Metal's default. A raw value with no value of
//!   the translator's, a count past 32 bits, or a colour attachment past the eighth, is Metal's
//!   refusal: its setters end the process at one. The creator answers the `NSError`, counted
//!   (`rt-refused-metal`). So does a function made unspecialized that declares function constants,
//!   as a compute state's kernel does. The display's value is its two functions and colour 0's
//!   format. Its label is not rt's, and neither is its resource index, which a state answers only
//!   where it supports indirect command buffers: rt's commands set no pipeline state of their own
//!   (`super::icb`).
//! - **A layout the value does not set is none**: the guest's bundle sends a vertex descriptor's
//!   layouts of a stride other than 0, Metal's default, and an attribute of a buffer with none is
//!   Metal's assertion ("references a buffer ... that has no stride"), which the translator
//!   refuses (`rt-refused-translation`).
//! - **What rt refuses** is the creator's `NSError`, counted under its kind: a sample count Vulkan
//!   has no bit of, vertex amplification, and what of the functions rt does not draw yet
//!   (`rt-refused-gap`); the translator's refusals (`rt-refused-translation`). A state for
//!   indirect command buffers is rt's on every device: it pulls every vertex attribute its vertex
//!   function reads, and its vertex function skips the commands outside an execution's range.
//! - **A mesh descriptor** ([`of_mesh_descriptor`]) is rt's mesh descriptor in the same way, its
//!   object, mesh and fragment functions with those their stages link. A maximum, a payload length
//!   or a required threadgroup size of 0 is Metal's own, none in rt's. rt makes the state where
//!   device creation enabled `VK_EXT_mesh_shader` with its task and mesh stages
//!   ([`makes_mesh_states`], which the device's `supportsMeshShaders` answers), and elsewhere
//!   refuses every one (`rt-refused-translation`, `Unsupported` of `MeshShading`). An object or
//!   mesh function with a threadgroup memory argument is rt's gap (`rt-refused-gap`).
//! - **Its samplers' indices** are taken as a compute state's are, the vertex function's samplers
//!   first, then the fragment function's; a mesh state's, the object function's, the mesh
//!   function's, then the fragment function's.
//! - **Its answers** are a drawing state's. `maxTotalThreadsPerThreadgroup` is 0 and
//!   `threadgroupSizeMatchesTileSize` NO, as Metal's drawing state answers (metal2vulkan's
//!   measurement on an M3 Max and an M4). The object and mesh stages' maxima and execution widths
//!   are rt's: a mesh state's are Metal's, a stage's threads held to the device's limit of its
//!   Vulkan stage, below Metal's 1024 on some; 0 for a stage the state has none of, and for every
//!   one of a vertex function's state. `gpuResourceID` and `resourceIndex` are rt's,
//!   as a compute state's. `supportIndirectCommandBuffers` is rt's, the descriptor's.
//!   `uniqueIdentifier` is one of the compute states' count. `imageblockSampleLength` is rt's: the
//!   colour attachments' texels as Metal packs them. Where rt refuses it (`Gap::ImageblockLength`:
//!   a colour format with no measured place in Metal's record), the answer is 0, counted
//!   (`rt-refused-gap`).
//! - **Its slots' writes** are its functions' own, as a compute state's are its kernel's (rt's
//!   interface of each, `texture_accesses`). A state writes no slot of a stage it has no function
//!   of, and none has a tile function.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use metal2vulkan::Budget;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, PixelFormat, PrimitiveTopologyClass,
    TessellationControlPointIndexType, TessellationFactorFormat, TessellationFactorStepFunction,
    TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding,
};
use metal2vulkan::pipeline::{
    PrivateRenderState, Stage, TessellationDescriptor, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor,
};
use metal2vulkan_runtime as rt;

use crate::core::platform::resource::{RenderFunction, RenderPipeline};
use crate::core::platform::types::{MtlSize, NsErrorText};
use crate::core::platform::values::{
    ColorAttachmentDesc, FullMeshRenderPipelineDesc, FullRenderPipelineDesc, LinkedFunctionsDesc,
    MeshFields, PrivateRenderDesc, RenderFields, RenderPipelineDesc, TessellationDesc, VertexDesc,
};
use crate::core::trace;

use super::device::RtDevice;
use super::pipeline::{
    Lease, Taking, identified, linked_functions, specialized, writes, written_slots,
};
use super::state::value;
use super::unbuilt::{
    Named, RtRefusal, naming_functions, refused_error_as, rt_refused, stage_function,
};
use super::{RtFunction, RtObj, RtPlatform};

/// `newRenderPipelineStateWithDescriptor:error:`.
pub const WITH_DESCRIPTOR: &str = "newRenderPipelineStateWithDescriptor:error:";

/// `newRenderPipelineStateWithMeshDescriptor:options:reflection:error:`.
pub const WITH_MESH_DESCRIPTOR: &str =
    "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:";

/// `imageblockSampleLength`.
const IMAGEBLOCK_SAMPLE_LENGTH: &str = "imageblockSampleLength";

/// `MTLBufferLayoutStrideDynamic`: a layout whose stride the encoder binds the buffer with.
const STRIDE_DYNAMIC: u64 = u64::MAX;

/// `id<MTLRenderPipelineState>` on metal2vulkan-runtime.
pub struct RtRenderPipeline {
    /// rt's state. Declared before `lease`, so it goes first, as a compute state's.
    rt: rt::RenderPipelineState,
    /// Its samplers' indices.
    lease: Lease,
    /// Its `uniqueIdentifier`.
    unique_identifier: u64,
    /// The texture slots the vertex function may write (`written_slots`).
    vertex_written: Box<[u32]>,
    /// The texture slots the fragment function may write.
    fragment_written: Box<[u32]>,
    /// The texture slots the object function may write.
    object_written: Box<[u32]>,
    /// The texture slots the mesh function may write.
    mesh_written: Box<[u32]>,
    /// Whether it is a mesh state, which has a mesh function and no vertex function.
    mesh: bool,
    /// Its rasterization fields, for the first line of each kind of rt's refusals of a draw of it
    /// (`super::render`).
    raster: Raster,
    /// Its attachment formats and raster sample count, for the first line of rt's refusals of a
    /// draw of it into a pass of other formats (`super::render`).
    formats: Formats,
    /// Its functions' names, by their roles, which the first line of each
    /// kind of rt's refusals of a draw of it names (`super::render`): the names alone, which keep
    /// none of a library the guest released.
    functions: Named,
    /// What [`RenderPipeline::hold`] gave it.
    held: OnceLock<Arc<dyn Any + Send + Sync>>,
}

/// A render pipeline state's rasterization fields as its descriptor set them, for the first line
/// of each kind of rt's refusals of a draw of it (`super::render`): structure alone, no name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster {
    /// `rasterizationEnabled`.
    pub enabled: bool,
    /// `inputPrimitiveTopology`, which a mesh descriptor has none of: `Unspecified`.
    pub topology: PrimitiveTopologyClass,
    /// `rasterSampleCount`.
    pub samples: u32,
    /// `alphaToCoverageEnabled`.
    pub alpha_to_coverage: bool,
    /// `alphaToOneEnabled`.
    pub alpha_to_one: bool,
    /// The private state's OpenGL mode.
    pub open_gl_mode: bool,
}

impl Raster {
    /// The fields of rt's descriptor `d`.
    fn of(d: &rt::RenderPipelineDescriptor) -> Raster {
        Raster {
            enabled: d.rasterization_enabled,
            topology: d.input_primitive_topology,
            samples: d.raster_sample_count,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            open_gl_mode: d.private.open_gl_mode_enabled,
        }
    }

    /// The fields of rt's mesh descriptor `d`.
    fn of_mesh(d: &rt::MeshPipelineDescriptor) -> Raster {
        Raster {
            enabled: d.rasterization_enabled,
            topology: PrimitiveTopologyClass::Unspecified,
            samples: d.raster_sample_count,
            alpha_to_coverage: d.alpha_to_coverage,
            alpha_to_one: d.alpha_to_one,
            open_gl_mode: false,
        }
    }
}

impl std::fmt::Display for Raster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rasterization enabled {}, input primitive topology {:?}, raster sample count {}, \
             alpha to coverage {}, alpha to one {}, OpenGL mode {}",
            self.enabled,
            self.topology,
            self.samples,
            self.alpha_to_coverage,
            self.alpha_to_one,
            self.open_gl_mode
        )
    }
}

/// A render pipeline state's attachment formats and raster sample count as its descriptor set
/// them, for the first line of rt's refusals of a draw of it into a pass whose attachments are of
/// other formats or another sample count (`Draw-AttachmentFormats`, `super::render`): structure
/// alone, no name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Formats {
    /// Each colour attachment's pixel format, by index; `None` where the descriptor sets none
    /// (`MTLPixelFormatInvalid`).
    pub colors: [Option<PixelFormat>; 8],
    /// The depth attachment's pixel format; `None` where it sets none.
    pub depth: Option<PixelFormat>,
    /// The stencil attachment's pixel format; `None` where it sets none.
    pub stencil: Option<PixelFormat>,
    /// `rasterSampleCount`.
    pub samples: u32,
}

impl Formats {
    /// The formats of rt's descriptor `d`.
    fn of(d: &rt::RenderPipelineDescriptor) -> Formats {
        let depth_stencil = (d.depth_format, d.stencil_format);
        Formats::new(&d.color_attachments, depth_stencil, d.raster_sample_count)
    }

    /// The formats of rt's mesh descriptor `d`.
    fn of_mesh(d: &rt::MeshPipelineDescriptor) -> Formats {
        let depth_stencil = (d.depth_format, d.stencil_format);
        Formats::new(&d.color_attachments, depth_stencil, d.raster_sample_count)
    }

    /// The formats of `colors`, of the depth and stencil formats `(depth, stencil)`, and
    /// `samples`.
    fn new(
        colors: &[Option<rt::ColorAttachmentDescriptor>; 8],
        (depth, stencil): (Option<PixelFormat>, Option<PixelFormat>),
        samples: u32,
    ) -> Formats {
        Formats {
            colors: (colors.each_ref()).map(|c| c.as_ref().map(|c| c.pixel_format)),
            depth,
            stencil,
            samples,
        }
    }
}

impl std::fmt::Display for Formats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set = (self.colors.iter().enumerate()).filter_map(|(i, c)| c.map(|c| (i, c)));
        let mut any = false;
        for (index, format) in set {
            write!(f, "colour {index} {format:?}, ")?;
            any = true;
        }
        if !any {
            f.write_str("no colour, ")?;
        }
        for (what, format) in [("depth", self.depth), ("stencil", self.stencil)] {
            match format {
                Some(format) => write!(f, "{what} {format:?}, ")?,
                None => write!(f, "{what} none, ")?,
            }
        }
        write!(f, "raster sample count {}", self.samples)
    }
}

impl RtRenderPipeline {
    /// rt's state.
    pub fn rt(&self) -> &rt::RenderPipelineState {
        &self.rt
    }

    /// Its rasterization fields.
    pub fn raster(&self) -> Raster {
        self.raster
    }

    /// Its attachment formats and raster sample count.
    pub fn formats(&self) -> Formats {
        self.formats
    }

    /// Its functions, by their roles (`super::unbuilt::naming_functions`).
    pub(super) fn functions(&self) -> Named {
        self.functions.clone()
    }

    /// The buffer slots a draw of it may write, by stage. rt answers one mask for what runs before
    /// the fragments (`writable_buffer_masks`): the vertex function's, or those of a mesh state's
    /// object and mesh functions together, so a slot either of the two writes counts for both.
    pub(super) fn writable_buffers(&self) -> StageMasks {
        let (before, fragment) = self.rt.writable_buffer_masks();
        let (vertex, meshes) = match self.mesh {
            true => (0, before),
            false => (before, 0),
        };
        StageMasks {
            vertex,
            fragment,
            object: meshes,
            mesh: meshes,
        }
    }

    /// The samplers it numbers, in rt's order.
    pub fn samplers(&self) -> &[rt::NumberedSampler] {
        self.lease.samplers()
    }

    /// The index each of [`samplers`](Self::samplers) holds.
    pub fn sampler_indices(&self) -> &[u32] {
        self.lease.indices()
    }
}

/// A mask of buffer slots of each stage of a render encoder but the tile stage, bit `i` slot `i`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StageMasks {
    /// The vertex function's.
    pub vertex: u32,
    /// The fragment function's.
    pub fragment: u32,
    /// The object function's.
    pub object: u32,
    /// The mesh function's.
    pub mesh: u32,
}

/// Whether rt makes mesh states on `device`: where its device creation enabled the mesh extension,
/// which it does with the task and mesh stages and multi-draw indirect all there, and with none of
/// them otherwise (its README, "Mesh stages").
pub(super) fn makes_mesh_states(device: &rt::Device) -> bool {
    (device.extensions().iter()).any(|name| name.as_c_str() == ash::ext::mesh_shader::NAME)
}

#[cfg(test)]
impl RtRenderPipeline {
    /// The bytes of the libraries the state keeps whole of its own, past rt's state (test builds
    /// only).
    fn kept_library_bytes(&self) -> usize {
        use super::unbuilt::KeptLibrary as _;
        (self.functions.iter())
            .map(|(_, f)| f.kept_library_bytes())
            .sum()
    }
}

/// The state of the display's value `desc`: its two functions and colour 0's format, with
/// Metal's defaults elsewhere (the module's docs).
pub fn of_value(
    device: &RtObj<RtDevice>,
    desc: &RenderPipelineDesc<'_, RtPlatform>,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let (vertex, fragment) = (desc.vertex.stage(), desc.fragment.stage());
    specialized(WITH_DESCRIPTOR, &vertex)?;
    specialized(WITH_DESCRIPTOR, &fragment)?;
    let mut d = rt::RenderPipelineDescriptor::new(rt::StageSource::Function(vertex));
    d.fragment = Some(rt::StageSource::Function(fragment));
    let color0 = ColorAttachmentDesc {
        pixel_format: desc.color0_pixel_format,
        ..ColorAttachmentDesc::default()
    };
    d.color_attachments[0] =
        color_attachment(&color0).map_err(|why| refused(WITH_DESCRIPTOR, &why))?;
    make(device, &d)
}

/// The state of core's whole descriptor `desc` (the module's docs).
pub fn of_descriptor(
    device: &RtObj<RtDevice>,
    desc: &FullRenderPipelineDesc<'_, RtPlatform>,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let mut vertex = desc.vertex.stage();
    specialized(WITH_DESCRIPTOR, &vertex)?;
    vertex.linked = linked_functions(&desc.vertex_linked);
    let fragment = match desc.fragment {
        Some(function) => {
            let mut fragment = function.stage();
            specialized(WITH_DESCRIPTOR, &fragment)?;
            fragment.linked = linked_functions(&desc.fragment_linked);
            Some(rt::StageSource::Function(fragment))
        }
        None => None,
    };
    let mut d = rt::RenderPipelineDescriptor::new(rt::StageSource::Function(vertex));
    d.fragment = fragment;
    fields(&mut d, &desc.fields).map_err(|why| refused(WITH_DESCRIPTOR, &why))?;
    make(device, &d)
}

/// The mesh state of core's whole descriptor `desc` (the module's docs).
pub fn of_mesh_descriptor(
    device: &RtObj<RtDevice>,
    desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let mut d = rt::MeshPipelineDescriptor::new(mesh_stage(desc.mesh, &desc.mesh_linked)?);
    if let Some(object) = desc.object {
        d.object = Some(mesh_stage(object, &desc.object_linked)?);
    }
    if let Some(fragment) = desc.fragment {
        d.fragment = Some(mesh_stage(fragment, &desc.fragment_linked)?);
    }
    mesh_fields(&mut d, &desc.fields).map_err(|why| refused(WITH_MESH_DESCRIPTOR, &why))?;
    make_mesh(device, &d)
}

/// `function` as a stage of a mesh descriptor, with the functions the stage links.
fn mesh_stage(
    function: &RtObj<RtFunction>,
    linked: &LinkedFunctionsDesc<RtPlatform>,
) -> Result<rt::StageSource, NsErrorText> {
    let mut stage = function.stage();
    specialized(WITH_MESH_DESCRIPTOR, &stage)?;
    stage.linked = linked_functions(linked);
    Ok(rt::StageSource::Function(stage))
}

/// The `NSError` of Metal's refusal by the creator `sel` of the value named by `why`, counted.
fn refused(sel: &'static str, why: &str) -> NsErrorText {
    refused_error_as(sel, RtRefusal::Refused, &why)
}

/// Sets `d`'s fields past its functions from `desc` (the module's docs).
///
/// Err: the first value rt's descriptor has no value of, named.
fn mesh_fields(d: &mut rt::MeshPipelineDescriptor, desc: &MeshFields) -> Result<(), String> {
    color_attachments(&mut d.color_attachments, &desc.colors)?;
    d.depth_format = format("depth pixel format", desc.depth_pixel_format)?;
    d.stencil_format = format("stencil pixel format", desc.stencil_pixel_format)?;
    d.raster_sample_count = count("raster sample count", desc.raster_sample_count)?;
    d.alpha_to_coverage = desc.alpha_to_coverage;
    d.alpha_to_one = desc.alpha_to_one;
    d.rasterization_enabled = desc.rasterization_enabled;
    d.max_total_threads_per_object_threadgroup = set_count(
        "maximum total threads per object threadgroup",
        desc.max_total_threads_per_object_threadgroup,
    )?;
    d.max_total_threads_per_mesh_threadgroup = set_count(
        "maximum total threads per mesh threadgroup",
        desc.max_total_threads_per_mesh_threadgroup,
    )?;
    // Metal takes any count, and holds no draw to it: one past 32 bits is as good as the largest.
    d.max_total_threadgroups_per_mesh_grid =
        Some(u32::try_from(desc.max_total_threadgroups_per_mesh_grid).unwrap_or(u32::MAX))
            .filter(|&n| n != 0);
    d.object_threadgroup_size_is_multiple_of_thread_execution_width =
        desc.object_threadgroup_size_is_multiple_of_execution_width;
    d.mesh_threadgroup_size_is_multiple_of_thread_execution_width =
        desc.mesh_threadgroup_size_is_multiple_of_execution_width;
    d.payload_memory_length = set_count("payload memory length", desc.payload_memory_length)?;
    d.max_vertex_amplification_count = count(
        "maximum vertex amplification count",
        desc.max_vertex_amplification_count,
    )?;
    d.required_threads_per_object_threadgroup = set_size(
        "required threads per object threadgroup",
        desc.required_threads_per_object_threadgroup,
    )?;
    d.required_threads_per_mesh_threadgroup = set_size(
        "required threads per mesh threadgroup",
        desc.required_threads_per_mesh_threadgroup,
    )?;
    d.support_indirect_command_buffers = desc.support_indirect_command_buffers;
    Ok(())
}

/// Sets rt's `attachments` from `colors`, each at its index.
///
/// Err: the first index past the eighth or value rt's attachment has no value of, named.
fn color_attachments(
    attachments: &mut [Option<rt::ColorAttachmentDescriptor>; 8],
    colors: &[(u64, ColorAttachmentDesc)],
) -> Result<(), String> {
    for (index, c) in colors {
        let slot = usize::try_from(*index).ok();
        let Some(slot) = slot.and_then(|i| attachments.get_mut(i)) else {
            return Err(format!("colour attachment {index}"));
        };
        *slot = color_attachment(c)?;
    }
    Ok(())
}

/// Sets `d`'s fields past its functions from `desc`.
///
/// Err: the first value rt's descriptor has no value of, named.
fn fields(d: &mut rt::RenderPipelineDescriptor, desc: &RenderFields) -> Result<(), String> {
    if let Some(v) = &desc.vertex_descriptor {
        d.vertex_descriptor = Some(vertex_descriptor(v)?);
    }
    color_attachments(&mut d.color_attachments, &desc.colors)?;
    d.depth_format = format("depth pixel format", desc.depth_pixel_format)?;
    d.stencil_format = format("stencil pixel format", desc.stencil_pixel_format)?;
    d.raster_sample_count = count("raster sample count", desc.raster_sample_count)?;
    d.alpha_to_coverage = desc.alpha_to_coverage;
    d.alpha_to_one = desc.alpha_to_one;
    d.rasterization_enabled = desc.rasterization_enabled;
    d.input_primitive_topology =
        value::<PrimitiveTopologyClass>("input primitive topology", desc.input_primitive_topology)?;
    d.max_vertex_amplification_count = count(
        "maximum vertex amplification count",
        desc.max_vertex_amplification_count,
    )?;
    d.support_indirect_command_buffers = desc.support_indirect_command_buffers;
    if let Some(p) = &desc.private_state {
        private_state(&mut d.private, p);
    }
    d.tessellation = tessellation(&desc.tessellation)?;
    d.max_vertex_call_stack_depth = count(
        "maximum vertex call stack depth",
        desc.max_vertex_call_stack_depth,
    )?;
    d.max_fragment_call_stack_depth = count(
        "maximum fragment call stack depth",
        desc.max_fragment_call_stack_depth,
    )?;
    Ok(())
}

/// `raw` as a count rt holds in 32 bits, or the error naming it as `what`.
fn count(what: &str, raw: u64) -> Result<u32, String> {
    u32::try_from(raw).map_err(|_| format!("{what} {raw}"))
}

/// `raw` as [`count`], none for 0, which leaves Metal's own.
fn set_count(what: &str, raw: u64) -> Result<Option<u32>, String> {
    Ok(Some(count(what, raw)?).filter(|&n| n != 0))
}

/// `size` as [`count`]s, none for a size of zeros, which leaves none required.
fn set_size(what: &str, size: MtlSize) -> Result<Option<[u32; 3]>, String> {
    let size = [
        count(what, size.width)?,
        count(what, size.height)?,
        count(what, size.depth)?,
    ];
    Ok(Some(size).filter(|&size| size != [0; 3]))
}

/// The pixel format `raw` names: none for `MTLPixelFormatInvalid`.
///
/// Err: a value rt has no format of, named as `what`.
fn format(what: &str, raw: u64) -> Result<Option<PixelFormat>, String> {
    match raw {
        0 => Ok(None),
        raw => value::<PixelFormat>(what, raw).map(Some),
    }
}

/// rt's colour attachment of `c`: none for `MTLPixelFormatInvalid`.
///
/// Err: the first value rt's attachment has no value of, named.
fn color_attachment(
    c: &ColorAttachmentDesc,
) -> Result<Option<rt::ColorAttachmentDescriptor>, String> {
    let Some(pixel_format) = format("colour pixel format", c.pixel_format)? else {
        return Ok(None);
    };
    let mut a = rt::ColorAttachmentDescriptor::new(pixel_format);
    a.blending_enabled = c.blending_enabled;
    a.source_rgb_blend_factor = value::<BlendFactor>("blend factor", c.source_rgb_blend_factor)?;
    a.destination_rgb_blend_factor =
        value::<BlendFactor>("blend factor", c.destination_rgb_blend_factor)?;
    a.rgb_blend_operation = value::<BlendOperation>("blend operation", c.rgb_blend_operation)?;
    a.source_alpha_blend_factor =
        value::<BlendFactor>("blend factor", c.source_alpha_blend_factor)?;
    a.destination_alpha_blend_factor =
        value::<BlendFactor>("blend factor", c.destination_alpha_blend_factor)?;
    a.alpha_blend_operation = value::<BlendOperation>("blend operation", c.alpha_blend_operation)?;
    a.write_mask = value::<ColorWriteMask>("colour write mask", c.write_mask)?;
    Ok(Some(a))
}

/// rt's vertex descriptor of `v`: each layout and attribute the value sets, at its index (the
/// module's docs).
///
/// Err: the first value it has no value of, named.
fn vertex_descriptor(v: &VertexDesc) -> Result<rt::VertexDescriptor, String> {
    let mut out = rt::VertexDescriptor::new();
    for l in &v.layouts {
        let stride = match l.stride {
            STRIDE_DYNAMIC => None,
            stride => Some(count("stride", stride)?),
        };
        let mut layout = VertexBufferLayoutDescriptor::new(stride);
        layout.step_function = value::<VertexStepFunction>("step function", l.step_function)?;
        layout.step_rate = count("step rate", l.step_rate)?;
        out.layouts.insert(count("layout", l.buffer_index)?, layout);
    }
    for a in &v.attributes {
        let attribute = VertexAttributeDescriptor::new(
            value::<VertexFormat>("vertex format", a.format)?,
            count("offset", a.offset)?,
            count("attribute buffer", a.buffer_index)?,
        );
        let index = count("attribute", a.attribute_index)?;
        out.attributes.insert(index, attribute);
    }
    Ok(out)
}

/// The guest's private state `p` on rt's, whose other fields keep Metal's defaults.
fn private_state(private: &mut PrivateRenderState, p: &PrivateRenderDesc) {
    private.open_gl_mode_enabled = p.open_gl_mode_enabled;
    private.sample_mask = p.sample_mask;
    private.sample_coverage = p.sample_coverage;
    private.sample_coverage_invert = p.sample_coverage_invert;
    private.logic_operation_enabled = p.logic_operation_enabled;
    private.logic_operation = p.logic_operation;
    private.depth_stencil_write_disabled = p.depth_stencil_write_disabled;
}

/// rt's tessellation state of `t`: none for Metal's defaults.
///
/// Err: the first value it has no value of, named.
fn tessellation(t: &TessellationDesc) -> Result<Option<TessellationDescriptor>, String> {
    if *t == TessellationDesc::default() {
        return Ok(None);
    }
    let mut d = TessellationDescriptor::default();
    d.partition_mode =
        value::<TessellationPartitionMode>("tessellation partition mode", t.partition_mode)?;
    d.max_tessellation_factor = count("maximum tessellation factor", t.max_factor)?;
    d.factor_scale_enabled = t.factor_scale_enabled;
    d.factor_format =
        value::<TessellationFactorFormat>("tessellation factor format", t.factor_format)?;
    d.control_point_index_type = value::<TessellationControlPointIndexType>(
        "tessellation control point index type",
        t.control_point_index_type,
    )?;
    d.factor_step_function = value::<TessellationFactorStepFunction>(
        "tessellation factor step function",
        t.factor_step_function,
    )?;
    d.output_winding_order = value::<Winding>("output winding order", t.output_winding)?;
    Ok(Some(d))
}

/// rt's state of `descriptor`, its samplers' indices taken (the module's docs). `Err` is the
/// creator's `NSError`, counted under the refusal's kind, the first line of each kind naming its
/// functions (`super::unbuilt::naming_functions`).
fn make(
    device: &RtObj<RtDevice>,
    descriptor: &rt::RenderPipelineDescriptor,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let mut taking = Taking::new(device);
    let made = timed(|| (device.rt()).new_render_pipeline_state(descriptor, |all| taking.ids(all)));
    let functions = names([
        ("vertex", Some(&descriptor.vertex)),
        ("fragment", descriptor.fragment.as_ref()),
    ]);
    if let Err(error) = &made {
        super::diag::keep_refused_render(WITH_DESCRIPTOR, error, descriptor);
        vertex_input_detail(error, descriptor, &functions);
    }
    let shape = Shape {
        mesh: false,
        raster: Raster::of(descriptor),
        formats: Formats::of(descriptor),
        functions,
    };
    state(WITH_DESCRIPTOR, taking, made, shape)
}

/// Writes the first line of a refusal of `descriptor`'s vertex input, naming what its vertex
/// descriptor sets and its vertex function reads ([`VertexInput`]): the translator's `error` names
/// the attribute alone. Of any other error it writes nothing.
fn vertex_input_detail(
    error: &rt::Error,
    descriptor: &rt::RenderPipelineDescriptor,
    functions: &Named,
) {
    use metal2vulkan::error::{Error as Translator, Feature, LowerFamily};
    let of_input = match error {
        rt::Error::Translation { error, .. } => match error {
            Translator::InvalidDescriptor(_) => true,
            Translator::Unsupported(u) => {
                matches!(u.feature, Feature::Lowering(LowerFamily::StageIo))
            }
            _ => false,
        },
        _ => false,
    };
    if of_input {
        naming_functions(functions.clone(), || {
            super::unbuilt::refusal_detail(WITH_DESCRIPTOR, error, Some(&VertexInput(descriptor)));
        });
    }
}

/// The vertex input a render pipeline's descriptor asks for: the attributes its vertex function
/// reads, each with its type, and the attributes and layouts its vertex descriptor sets. Structure
/// alone: an attribute's name is the guest's.
struct VertexInput<'a>(&'a rt::RenderPipelineDescriptor);

impl std::fmt::Display for VertexInput<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let properties = match &self.0.vertex {
            rt::StageSource::Function(v) => v.function.properties(&Budget::standard()).ok(),
            rt::StageSource::Compiled(_) => None,
        };
        match &properties {
            Some(p) => {
                f.write_str("a vertex function that reads")?;
                let all = p.vertex_attributes().unwrap_or_default();
                let mut any = false;
                for a in all.iter().filter(|a| a.is_active()) {
                    let split = if any { "," } else { "" };
                    let (index, data_type) = (a.attribute_index(), a.attribute_type());
                    write!(f, "{split} attribute {index} as {data_type:?}")?;
                    any = true;
                }
                if !any {
                    f.write_str(" no attribute")?;
                }
            }
            None => f.write_str("a vertex function of unknown attributes")?,
        }
        let Some(set) = &self.0.vertex_descriptor else {
            return f.write_str(", and no vertex descriptor");
        };
        f.write_str(", and a vertex descriptor of")?;
        if set.attributes.is_empty() && set.layouts.is_empty() {
            return f.write_str(" nothing");
        }
        let mut split = "";
        for (index, a) in &set.attributes {
            write!(
                f,
                "{split} attribute {index} {:?} at offset {} of buffer {}",
                a.format, a.offset, a.buffer_index
            )?;
            split = ",";
        }
        for (buffer, l) in &set.layouts {
            write!(f, "{split} buffer {buffer}'s layout of ")?;
            match l.stride {
                Some(stride) => write!(f, "stride {stride}")?,
                None => f.write_str("dynamic stride")?,
            }
            write!(f, ", {:?} at rate {}", l.step_function, l.step_rate)?;
            split = ",";
        }
        Ok(())
    }
}

/// As [`make`], of a mesh descriptor.
fn make_mesh(
    device: &RtObj<RtDevice>,
    descriptor: &rt::MeshPipelineDescriptor,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let mut taking = Taking::new(device);
    let made =
        timed(|| (device.rt()).new_mesh_render_pipeline_state(descriptor, |all| taking.ids(all)));
    if let Err(error) = &made {
        super::diag::keep_refused_mesh_render(WITH_MESH_DESCRIPTOR, error, descriptor);
    }
    let shape = Shape {
        mesh: true,
        raster: Raster::of_mesh(descriptor),
        formats: Formats::of_mesh(descriptor),
        functions: names([
            ("object", descriptor.object.as_ref()),
            ("mesh", Some(&descriptor.mesh)),
            ("fragment", descriptor.fragment.as_ref()),
        ]),
    };
    state(WITH_MESH_DESCRIPTOR, taking, made, shape)
}

/// `make`'s answer, its time kept for what a late frame ran over (`super::overlap`), and traced.
fn timed<T>(make: impl FnOnce() -> T) -> T {
    let started = rt::host_time();
    let made = make();
    let ended = rt::host_time();
    super::overlap::render_made(started, ended);
    if trace::on() {
        // rtpso: the nanoseconds rt's make of the state took
        trace::event("rtpso", &[ended.saturating_sub(started)]);
    }
    made
}

/// The names of the functions of `stages`, by their roles.
fn names<const N: usize>(stages: [(&'static str, Option<&rt::StageSource>); N]) -> Named {
    (stages.into_iter())
        .filter_map(|(role, f)| f.and_then(stage_function).map(|f| (role, f)))
        .collect()
}

/// What a state keeps of its descriptor.
struct Shape {
    mesh: bool,
    raster: Raster,
    formats: Formats,
    functions: Named,
}

/// The state of rt's answer `made` of the creator `sel`, with the indices `taking` took and what
/// it keeps of its descriptor, `shape`. `Err` as [`make`]'s.
fn state(
    sel: &'static str,
    taking: Taking<'_>,
    made: Result<rt::RenderPipelineState, rt::Error>,
    shape: Shape,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let named = if made.is_err() {
        shape.functions.clone()
    } else {
        Vec::new()
    };
    let device = taking.device();
    let (rt, lease) = naming_functions(named, || taking.made(sel, made))?;
    super::precision::noted(sel, rt.precision_notes());
    let written = |stage| written_slots(rt.texture_accesses(stage));
    let unique_identifier = identified(device, |id| rt.set_gpu_resource_id(id));
    Ok(RtObj::new(RtRenderPipeline {
        vertex_written: written(rt::Stage::Vertex),
        fragment_written: written(rt::Stage::Fragment),
        object_written: written(rt::Stage::Object),
        mesh_written: written(rt::Stage::Mesh),
        rt,
        lease,
        unique_identifier,
        mesh: shape.mesh,
        raster: shape.raster,
        formats: shape.formats,
        functions: shape.functions,
        held: OnceLock::new(),
    }))
}

impl RenderPipeline for RtObj<RtRenderPipeline> {
    /// rt's number, as a compute state's. No function gives a command a render state by it yet:
    /// rt refuses `render_command`'s `set_render_pipeline_state`.
    fn gpu_resource_id(&self) -> u64 {
        crate::recorder::resource_id(self, || self.rt.gpu_resource_id())
    }

    /// rt's answer; 0 where rt refuses it, counted (`rt_refused`).
    fn imageblock_sample_length(&self) -> u64 {
        self.rt.imageblock_sample_length().map_or_else(
            |error| {
                rt_refused(IMAGEBLOCK_SAMPLE_LENGTH, &error);
                0
            },
            u64::from,
        )
    }

    /// 0, a drawing state's.
    fn max_total_threads_per_threadgroup(&self) -> u64 {
        0
    }

    /// rt's, 0 without an object function.
    fn max_total_threads_per_object_threadgroup(&self) -> u64 {
        self.rt.max_total_threads_per_object_threadgroup().into()
    }

    /// rt's, 0 without a mesh function.
    fn max_total_threads_per_mesh_threadgroup(&self) -> u64 {
        self.rt.max_total_threads_per_mesh_threadgroup().into()
    }

    /// rt's, 0 without an object function.
    fn object_thread_execution_width(&self) -> u64 {
        self.rt.object_thread_execution_width().into()
    }

    /// rt's, 0 without a mesh function.
    fn mesh_thread_execution_width(&self) -> u64 {
        self.rt.mesh_thread_execution_width().into()
    }

    /// rt's, 0 without a mesh function.
    fn max_total_threadgroups_per_mesh_grid(&self) -> u64 {
        self.rt.max_total_threadgroups_per_mesh_grid().into()
    }

    /// [`gpu_resource_id`](Self::gpu_resource_id)'s value, as Metal's.
    fn resource_index(&self) -> u64 {
        self.rt.gpu_resource_id()
    }

    fn support_indirect_command_buffers(&self) -> bool {
        self.rt.support_indirect_command_buffers()
    }

    /// NO, a drawing state's.
    fn threadgroup_size_matches_tile_size(&self) -> bool {
        false
    }

    fn unique_identifier(&self) -> u64 {
        self.unique_identifier
    }

    /// As a compute state answers of its kernel, of `function`'s slot `index`; `Some(false)` for a
    /// tile function's slot, which no state has.
    fn texture_slot_writes(&self, function: RenderFunction, index: u64) -> Option<bool> {
        let written = match function {
            RenderFunction::Vertex => &self.vertex_written,
            RenderFunction::Fragment => &self.fragment_written,
            RenderFunction::Object => &self.object_written,
            RenderFunction::Mesh => &self.mesh_written,
            RenderFunction::Tile => return Some(false),
        };
        Some(writes(written, index))
    }

    /// rt's answer, which its first call for the state and the stage takes from the function's
    /// AIR, on this thread: every slot for a mesh state, of whose functions it knows none, and
    /// none for a tile function, which no state has.
    fn kept_addresses(&self, function: RenderFunction) -> u32 {
        self.rt.kept_addresses(match function {
            RenderFunction::Vertex => Stage::Vertex,
            RenderFunction::Fragment => Stage::Fragment,
            RenderFunction::Object => Stage::Object,
            RenderFunction::Mesh => Stage::Mesh,
            RenderFunction::Tile => return 0,
        })
    }

    /// The driver's creates of the state's main pipelines (its content's triangle or patch
    /// class, and the line or point class its `inputPrimitiveTopology` names), which rt's make of
    /// the state (`make`) leaves to `RenderPipelineState::finish_pipeline`, on this thread, as a
    /// compute state's finish (`super::pipeline`, "Its main pipeline"); nothing where they are
    /// made. `Err` is rt's one error here, a Vulkan one, as its text
    /// (`super::pipeline::finished`): rt keeps nothing of the failed pipeline, makes the other
    /// still, and the state's first draw of the failed one's class makes it again, waiting for
    /// the make (rt's `Metrics::first_use_unfinished_waits`), failing as a draw rt refuses where
    /// that make fails too.
    fn finish(&self) -> Result<(), String> {
        super::pipeline::finished(self.rt.finish_pipeline())
    }

    /// Held beside rt's state, in the object every command buffer that set it keeps
    /// (`super::command`'s `Kept`).
    fn hold(&self, held: Arc<dyn Any + Send + Sync>) {
        let _first = self.held.set(held);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::Library as _;
    use crate::core::platform::values::{AttributeDesc, BufferLayoutDesc};
    use crate::rt_platform::unbuilt::IMAGEBLOCK_LENGTH;

    /// `numbered_samplers.metal`'s functions, compiled by build.rs.
    const NUMBERED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/numbered_samplers.metallib"));

    /// `rounding.metal`'s functions, compiled by build.rs: `write_fragment` writes texture 0.
    const ROUNDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rounding.metallib"));

    /// A vertex and a fragment function that each store the address of their buffer 2, and only
    /// read through their buffer 0.
    const KEPT: &[u8] = include_bytes!("../../../../tests/shaders/kept_address.metallib");

    /// A vertex function fed through a vertex descriptor: attribute 0 a `float2` position, 1 a
    /// normalized `uchar4` colour.
    const VDESC: &[u8] = include_bytes!("../../../../tests/shaders/render_vdesc.metallib");

    /// A fragment function that returns the interpolated colour.
    const COLOR: &[u8] = include_bytes!("../../../../tests/shaders/render_color.metallib");

    /// `mesh.metal`'s functions, compiled by build.rs.
    const MESH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.metallib"));

    /// The first line of a refusal of a vertex input names the attributes the vertex function
    /// reads and what the vertex descriptor sets, where the translator names an attribute alone,
    /// and no name of the guest's but its functions' (in a child, whose stderr is its own).
    #[test]
    fn a_refused_vertex_input_s_line_names_its_attributes_and_layouts() {
        use crate::core::testkit::child::said_by_a_child;
        use metal2vulkan::error::{DescriptorError, Error as Translator};
        let descriptor = |vertex_descriptor| {
            let library = rt::Library::from_metallib(VDESC).expect("a library");
            let vertex = library.function("render_vdesc").expect("the function");
            let vertex = rt::StageSource::Function(rt::FunctionDescriptor::new(vertex));
            let mut d = rt::RenderPipelineDescriptor::new(vertex);
            d.vertex_descriptor = vertex_descriptor;
            d
        };
        let reads = "a vertex function that reads attribute 0 as Float2, attribute 1 as Float4";
        assert_eq!(
            VertexInput(&descriptor(None)).to_string(),
            format!("{reads}, and no vertex descriptor")
        );
        let empty = descriptor(Some(rt::VertexDescriptor::new()));
        assert_eq!(
            VertexInput(&empty).to_string(),
            format!("{reads}, and a vertex descriptor of nothing")
        );
        let out = said_by_a_child(
            module_path!(),
            "a_refused_vertex_input_s_line_names_its_attributes_and_layouts",
            || {
                let layout = |buffer_index, stride| BufferLayoutDesc {
                    buffer_index,
                    stride,
                    step_function: 1,
                    step_rate: 1,
                };
                // Attribute 1 alone, of two layouts, one of a dynamic stride.
                let set = VertexDesc {
                    layouts: vec![layout(0, 12), layout(3, STRIDE_DYNAMIC)],
                    attributes: vec![AttributeDesc {
                        attribute_index: 1,
                        format: 9,
                        offset: 8,
                        buffer_index: 0,
                    }],
                };
                let d = descriptor(Some(vertex_descriptor(&set).expect("rt's")));
                let error = rt::Error::Translation {
                    error: Translator::InvalidDescriptor(DescriptorError::VertexAttribute {
                        attribute: 0,
                    }),
                    functions: Box::default(),
                };
                let functions = names([("vertex", Some(&d.vertex))]);
                vertex_input_detail(&error, &d, &functions);
            },
        );
        let Some(out) = out else { return };
        let line = format!(
            "(the translator refused it: InvalidDescriptor(VertexAttribute {{ attribute: 0 }})); \
             the first of Translation-InvalidDescriptor (rt-refused-translation): {reads}, and a \
             vertex descriptor of attribute 1 UChar4Normalized at offset 8 of buffer 0, buffer 0's \
             layout of stride 12, PerVertex at rate 1, buffer 3's layout of dynamic stride, \
             PerVertex at rate 1; vertex "
        );
        assert!(out.contains(&line), "{out}");
    }

    /// Each value of a whole descriptor is rt's, Metal's defaults where the value's are; a value
    /// rt has none of is named.
    #[test]
    fn descriptor_values_are_rt_s() {
        let v = VertexDesc {
            layouts: vec![BufferLayoutDesc {
                buffer_index: 0,
                stride: 12,
                step_function: 1,
                step_rate: 1,
            }],
            attributes: vec![
                AttributeDesc {
                    attribute_index: 0,
                    format: 29,
                    offset: 0,
                    buffer_index: 0,
                },
                AttributeDesc {
                    attribute_index: 1,
                    format: 9,
                    offset: 8,
                    buffer_index: 0,
                },
            ],
        };
        let out = vertex_descriptor(&v).expect("rt's vertex descriptor");
        let layout = out.layouts.get(&0).expect("buffer 0's layout");
        assert_eq!(layout.stride, Some(12));
        assert_eq!(layout.step_function, VertexStepFunction::PerVertex);
        let attribute = out.attributes.get(&1).expect("attribute 1");
        assert_eq!(attribute.format, VertexFormat::UChar4Normalized);
        assert_eq!((attribute.offset, attribute.buffer_index), (8, 0));
        let dynamic = VertexDesc {
            layouts: vec![BufferLayoutDesc {
                stride: u64::MAX,
                ..v.layouts[0]
            }],
            attributes: Vec::new(),
        };
        let out = vertex_descriptor(&dynamic).expect("rt's vertex descriptor");
        assert_eq!(out.layouts.get(&0).map(|l| l.stride), Some(None));
        let unknown = VertexDesc {
            attributes: vec![AttributeDesc {
                format: 999,
                ..v.attributes[0]
            }],
            ..v
        };
        assert_eq!(
            vertex_descriptor(&unknown).err().as_deref(),
            Some("vertex format 999")
        );

        assert_eq!(color_attachment(&ColorAttachmentDesc::default()), Ok(None));
        let blended = ColorAttachmentDesc {
            pixel_format: 80,
            blending_enabled: true,
            source_rgb_blend_factor: 4,
            destination_rgb_blend_factor: 5,
            write_mask: 0x3,
            ..ColorAttachmentDesc::default()
        };
        let a = color_attachment(&blended).expect("rt's attachment");
        let a = a.expect("an attachment of BGRA8Unorm");
        assert_eq!(a.pixel_format, PixelFormat::BGRA8Unorm);
        assert!(a.blending_enabled);
        assert_eq!(a.source_rgb_blend_factor, BlendFactor::SourceAlpha);
        assert_eq!(
            a.destination_rgb_blend_factor,
            BlendFactor::OneMinusSourceAlpha
        );
        assert_eq!(a.alpha_blend_operation, BlendOperation::Add);
        assert_eq!(a.write_mask.as_raw(), 0x3);
        let unknown = ColorAttachmentDesc {
            alpha_blend_operation: 99,
            ..blended
        };
        assert_eq!(
            color_attachment(&unknown).err().as_deref(),
            Some("blend operation 99")
        );

        assert_eq!(tessellation(&TessellationDesc::default()), Ok(None));
        let t = TessellationDesc {
            partition_mode: 2,
            max_factor: 64,
            output_winding: 1,
            ..TessellationDesc::default()
        };
        let d = tessellation(&t).expect("rt's tessellation state");
        let d = d.expect("a state other than Metal's defaults");
        assert_eq!(d.partition_mode, TessellationPartitionMode::FractionalOdd);
        assert_eq!(d.max_tessellation_factor, 64);
        assert_eq!(d.output_winding_order, Winding::CounterClockwise);
        let unknown = TessellationDesc {
            factor_format: 7,
            ..t
        };
        assert_eq!(
            tessellation(&unknown).err().as_deref(),
            Some("tessellation factor format 7")
        );

        let mut private = PrivateRenderState::new();
        let p = PrivateRenderDesc {
            open_gl_mode_enabled: true,
            sample_mask: 0x5,
            ..PrivateRenderDesc::default()
        };
        private_state(&mut private, &p);
        assert!(private.open_gl_mode_enabled);
        assert_eq!(private.sample_mask, 0x5);
        assert_eq!(private.clip_distance_enable_mask, 0xff);
        let past = count("raster sample count", 1 << 32);
        assert_eq!(
            past.err().as_deref(),
            Some("raster sample count 4294967296")
        );
    }

    /// On the GPU: the display's value and whole descriptors make rt's states, whose samplers take
    /// indices as compute states' do; what Metal refuses and what rt refuses is the creator's
    /// `NSError`, counted under its kind; a state answers a drawing state's answers, its
    /// imageblock lengths unbuilt.
    #[test]
    fn render_pipeline_states_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let function = |bytes: &[u8], name: &str| -> RtObj<RtFunction> {
            let library = device.new_library(bytes);
            let library = library.expect("a metallib").expect("a library");
            let made = library.new_function(name);
            made.expect("a function of the table")
        };
        let metal = RtRefusal::Refused.code();

        let shaders = device.new_shader_library().expect("our shaders");
        let shaders = shaders.expect("a library");
        let shader = |name: &str| {
            let made = shaders.new_function(name);
            made.expect("a function of our shaders")
        };
        let (present, present_fragment) = (
            shader("displayPresentVertex"),
            shader("displayPresentFragment"),
        );
        let display = RenderPipelineDesc {
            label: Some("display"),
            vertex: &present,
            fragment: &present_fragment,
            color0_pixel_format: 80,
            resource_index: None,
        };
        let made = device.new_render_pipeline_state(&display);
        let state = made.expect("a render state").expect("a render state");
        assert_eq!(state.max_total_threads_per_threadgroup(), 0);
        assert!(!state.threadgroup_size_matches_tile_size());
        assert_eq!((state.gpu_resource_id(), state.resource_index()), (0, 0));
        assert!(!state.support_indirect_command_buffers());
        assert_eq!(state.max_total_threads_per_object_threadgroup(), 0);
        assert_eq!(state.max_total_threads_per_mesh_threadgroup(), 0);
        assert_eq!(state.max_total_threadgroups_per_mesh_grid(), 0);
        assert_ne!(state.unique_identifier(), 0);
        // One BGRA8Unorm attachment, one sample: a texel of 4 bytes, as Metal packs it
        // (`metal2vulkan::metal::format::imageblock_sample_length`, measured on an M3 Max).
        let refusals = counted(IMAGEBLOCK_LENGTH);
        assert_eq!(state.imageblock_sample_length(), 4);
        assert_eq!(counted(IMAGEBLOCK_LENGTH), refusals);
        let before = counted(metal);
        let unknown = RenderPipelineDesc {
            color0_pixel_format: 0xdead,
            ..display
        };
        assert!(device.new_render_pipeline_state(&unknown).is_err());
        assert_eq!(counted(metal), before + 1);

        // The fragment function's texture read takes a sampler index, which a second state of the
        // same functions holds too, until both go.
        let (numbered, read) = (
            function(NUMBERED, "numbered_vertex"),
            function(NUMBERED, "numbered_fragment_read"),
        );
        let mut desc = FullRenderPipelineDesc::new(&numbered, Some(&read));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let held = device.numbering().held();
        let full = |desc: &FullRenderPipelineDesc<'_, RtPlatform>| {
            let made = device.new_render_pipeline_state_full(desc);
            made.expect("a render state").expect("a render state")
        };
        let (first, second) = (full(&desc), full(&desc));
        assert_eq!(first.samplers(), [rt::NumberedSampler::Read]);
        // The fragment function reads its slot 0, the vertex function uses none.
        for function in [
            RenderFunction::Vertex,
            RenderFunction::Fragment,
            RenderFunction::Tile,
            RenderFunction::Object,
            RenderFunction::Mesh,
        ] {
            assert_eq!(first.texture_slot_writes(function, 0), Some(false));
        }
        assert_eq!(first.sampler_indices(), second.sampler_indices());
        assert_eq!(device.numbering().held(), held + 1);
        assert_ne!(first.unique_identifier(), second.unique_identifier());
        drop((first, second));
        assert_eq!(device.numbering().held(), held);

        // A fragment function that writes its slot 0 may write it.
        let (sweep, write) = (
            function(ROUNDING, "sweep_vertex"),
            function(ROUNDING, "write_fragment"),
        );
        let writer = RenderPipelineDesc {
            label: None,
            vertex: &sweep,
            fragment: &write,
            color0_pixel_format: 80,
            resource_index: None,
        };
        let writer = device.new_render_pipeline_state(&writer);
        let writer = writer.expect("a render state").expect("a render state");
        let slot = |function, index| writer.texture_slot_writes(function, index);
        assert_eq!(slot(RenderFunction::Fragment, 0), Some(true));
        assert_eq!(slot(RenderFunction::Fragment, 1), Some(false));
        assert_eq!(slot(RenderFunction::Vertex, 0), Some(false));
        drop(writer);

        // A function that stores the address of its slot 2 may keep it, and no other's.
        let keeps = (
            function(KEPT, "kept_vertex"),
            function(KEPT, "kept_fragment"),
        );
        for (vertex, fragment, want) in [
            (&sweep, &write, [0, 0]),
            (&keeps.0, &write, [1 << 2, 0]),
            (&sweep, &keeps.1, [0, 1 << 2]),
        ] {
            let desc = RenderPipelineDesc {
                label: None,
                vertex,
                fragment,
                color0_pixel_format: 80,
                resource_index: None,
            };
            let made = device.new_render_pipeline_state(&desc);
            let made = made.expect("a render state").expect("a render state");
            let kept = [RenderFunction::Vertex, RenderFunction::Fragment];
            assert_eq!(kept.map(|function| made.kept_addresses(function)), want);
            assert_eq!(made.kept_addresses(RenderFunction::Tile), 0);
        }

        // A vertex descriptor, a blended attachment, a depth format and the guest's private state.
        let (vdesc, color) = (
            function(VDESC, "render_vdesc"),
            function(COLOR, "render_color"),
        );
        let layouts = vec![BufferLayoutDesc {
            buffer_index: 0,
            stride: 12,
            step_function: 1,
            step_rate: 1,
        }];
        let attributes = vec![
            AttributeDesc {
                attribute_index: 0,
                format: 29,
                offset: 0,
                buffer_index: 0,
            },
            AttributeDesc {
                attribute_index: 1,
                format: 9,
                offset: 8,
                buffer_index: 0,
            },
        ];
        let mut desc = FullRenderPipelineDesc::new(&vdesc, Some(&color));
        desc.fields.vertex_descriptor = Some(VertexDesc {
            layouts: layouts.clone(),
            attributes: attributes.clone(),
        });
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 80,
                blending_enabled: true,
                source_rgb_blend_factor: 4,
                destination_rgb_blend_factor: 5,
                ..ColorAttachmentDesc::default()
            },
        )];
        desc.fields.depth_pixel_format = 252;
        desc.fields.private_state = Some(PrivateRenderDesc {
            open_gl_mode_enabled: true,
            ..PrivateRenderDesc::default()
        });
        let drawn = full(&desc);
        assert!(drawn.samplers().is_empty());
        assert!(!drawn.support_indirect_command_buffers());

        // A state for indirect command buffers: rt's, answering the flag, on any device (an
        // execution, not the state, needs the device's indirect commands).
        desc.fields.support_indirect_command_buffers = true;
        let flagged = full(&desc);
        assert!(flagged.support_indirect_command_buffers());
        desc.fields.support_indirect_command_buffers = false;
        drop(flagged);

        // An attribute of a buffer the value sets no layout of: the translator's refusal.
        let translation = RtRefusal::Translation.code();
        let before = counted(translation);
        let mut unlaid = attributes.clone();
        unlaid[1].buffer_index = 1;
        let mut refused = FullRenderPipelineDesc::new(&vdesc, Some(&color));
        refused.fields.vertex_descriptor = Some(VertexDesc {
            layouts: layouts.clone(),
            attributes: unlaid,
        });
        assert!(device.new_render_pipeline_state_full(&refused).is_err());
        assert_eq!(counted(translation), before + 1);

        // Metal's refusals of values: a blend factor, a ninth attachment, a count past 32 bits.
        let before = counted(metal);
        let mut refused = FullRenderPipelineDesc::new(&vdesc, Some(&color));
        refused.fields.vertex_descriptor = desc.fields.vertex_descriptor.clone();
        refused.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 80,
                source_alpha_blend_factor: 99,
                ..ColorAttachmentDesc::default()
            },
        )];
        assert!(device.new_render_pipeline_state_full(&refused).is_err());
        refused.fields.colors = vec![(8, ColorAttachmentDesc::default())];
        assert!(device.new_render_pipeline_state_full(&refused).is_err());
        refused.fields.colors = Vec::new();
        refused.fields.raster_sample_count = 1 << 32;
        assert!(device.new_render_pipeline_state_full(&refused).is_err());
        assert_eq!(counted(metal), before + 3);

        // rt's gap: a sample count Vulkan has no bit of.
        let gap = RtRefusal::Gap.code();
        let before = counted(gap);
        refused.fields.raster_sample_count = 3;
        assert!(device.new_render_pipeline_state_full(&refused).is_err());
        assert_eq!(counted(gap), before + 1);
    }

    /// Each field of a whole mesh descriptor, of a function a device on the GPU the test holds
    /// made, is rt's, 0 and a size of zeros leaving Metal's own;
    /// a value rt has none of is named.
    #[test]
    fn mesh_descriptor_values_are_rt_s_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let library = device.new_library(MESH);
        let library = library.expect("a metallib").expect("a library");
        let made = library.new_function("m_plain");
        let plain = made.expect("a function of the table");
        let mut desc = MeshFields::default();
        let fresh = || rt::MeshPipelineDescriptor::new(rt::StageSource::Function(plain.stage()));
        let mut d = fresh();
        assert_eq!(mesh_fields(&mut d, &desc), Ok(()));
        assert_eq!(d, fresh());

        desc.colors = vec![(
            1,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        desc.depth_pixel_format = 252;
        desc.stencil_pixel_format = 253;
        desc.raster_sample_count = 4;
        desc.alpha_to_coverage = true;
        desc.alpha_to_one = true;
        desc.rasterization_enabled = false;
        desc.max_total_threads_per_object_threadgroup = 64;
        desc.max_total_threads_per_mesh_threadgroup = 32;
        desc.max_total_threadgroups_per_mesh_grid = 8;
        desc.object_threadgroup_size_is_multiple_of_execution_width = true;
        desc.payload_memory_length = 48;
        desc.required_threads_per_object_threadgroup = MtlSize::new(4, 2, 1);
        desc.required_threads_per_mesh_threadgroup = MtlSize::new(32, 1, 1);
        desc.support_indirect_command_buffers = true;
        assert_eq!(mesh_fields(&mut d, &desc), Ok(()));
        let mut want = fresh();
        want.color_attachments[1] =
            Some(rt::ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        want.depth_format = Some(PixelFormat::Depth32Float);
        want.stencil_format = Some(PixelFormat::Stencil8);
        want.raster_sample_count = 4;
        want.alpha_to_coverage = true;
        want.alpha_to_one = true;
        want.rasterization_enabled = false;
        want.max_total_threads_per_object_threadgroup = Some(64);
        want.max_total_threads_per_mesh_threadgroup = Some(32);
        want.max_total_threadgroups_per_mesh_grid = Some(8);
        want.object_threadgroup_size_is_multiple_of_thread_execution_width = true;
        want.payload_memory_length = Some(48);
        want.required_threads_per_object_threadgroup = Some([4, 2, 1]);
        want.required_threads_per_mesh_threadgroup = Some([32, 1, 1]);
        want.support_indirect_command_buffers = true;
        assert_eq!(d, want);
        desc.max_total_threadgroups_per_mesh_grid = u64::MAX;
        want.max_total_threadgroups_per_mesh_grid = Some(u32::MAX);
        assert_eq!(mesh_fields(&mut d, &desc), Ok(()));
        assert_eq!(d, want);

        desc.payload_memory_length = 1 << 32;
        assert_eq!(
            mesh_fields(&mut d, &desc).err().as_deref(),
            Some("payload memory length 4294967296")
        );
        desc.colors = vec![(8, ColorAttachmentDesc::default())];
        assert_eq!(
            mesh_fields(&mut d, &desc).err().as_deref(),
            Some("colour attachment 8")
        );
    }

    /// A mesh state, on the GPU the test holds: made where rt makes them, with the answers of a
    /// mesh state, an object stage's 0 without one, and its functions' slot writes; and elsewhere
    /// the creator's `NSError` for each, the translator's refusal, counted, as a device whose
    /// `supportsMeshShaders` is NO.
    #[test]
    fn mesh_states_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let library = device.new_library(MESH);
        let library = library.expect("a metallib").expect("a library");
        let function = |name: &str| {
            let made = library.new_function(name);
            made.expect("a function of the table")
        };
        let [plain, cells, payload, writes, object, memory, color] = [
            "m_plain",
            "m_cells",
            "m_payload",
            "m_writes",
            "o_cells",
            "o_fn",
            "f_col",
        ]
        .map(function);
        let make = |desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>| {
            let made = device.new_mesh_render_pipeline_state_full(desc);
            made.map(|state| state.expect("a state, or its error"))
        };
        let colored = |mesh, object| FullMeshRenderPipelineDesc {
            object,
            fragment: Some(&color),
            fields: MeshFields {
                colors: vec![(
                    0,
                    ColorAttachmentDesc {
                        pixel_format: 70,
                        ..ColorAttachmentDesc::default()
                    },
                )],
                ..MeshFields::default()
            },
            ..FullMeshRenderPipelineDesc::new(mesh)
        };
        let translation = RtRefusal::Translation.code();

        let makes = makes_mesh_states(device.rt());
        let answer = device.identity_caps().flags.supports_mesh_shaders;
        assert_eq!(answer, Some(makes));
        if !makes {
            println!("mesh states: the device has no mesh extension: each is refused");
            for desc in [colored(&plain, None), colored(&cells, Some(&object))] {
                let before = counted(translation);
                assert!(make(&desc).is_err());
                assert_eq!(counted(translation), before + 1);
            }
            return;
        }
        println!("mesh states: the device has the mesh extension");
        let alone = make(&colored(&plain, None)).expect("a mesh state");
        assert_eq!(alone.finish(), Ok(()));
        assert_eq!(alone.max_total_threads_per_threadgroup(), 0);
        assert_eq!(alone.max_total_threads_per_object_threadgroup(), 0);
        assert_eq!(alone.object_thread_execution_width(), 0);
        // Metal's 1024, or the device's limit of its mesh stage, which Vulkan holds to 128 or
        // more.
        let threads = alone.max_total_threads_per_mesh_threadgroup();
        assert!((128..=1024).contains(&threads), "{threads}");
        assert_eq!(alone.mesh_thread_execution_width(), 32);
        assert_eq!(alone.max_total_threadgroups_per_mesh_grid(), 1 << 20);
        assert!(!alone.support_indirect_command_buffers());

        let mut desc = colored(&cells, Some(&object));
        desc.fields.max_total_threads_per_object_threadgroup = 64;
        desc.fields.max_total_threads_per_mesh_threadgroup = 32;
        desc.fields.max_total_threadgroups_per_mesh_grid = 8;
        let under = make(&desc).expect("a mesh state with an object function");
        assert_eq!(under.finish(), Ok(()));
        assert_eq!(under.max_total_threads_per_object_threadgroup(), 64);
        assert_eq!(under.max_total_threads_per_mesh_threadgroup(), 32);
        assert_eq!(under.object_thread_execution_width(), 32);
        assert_eq!(under.max_total_threadgroups_per_mesh_grid(), 8);
        // The object function samples its slot 0.
        for function in [
            RenderFunction::Object,
            RenderFunction::Mesh,
            RenderFunction::Fragment,
            RenderFunction::Vertex,
            RenderFunction::Tile,
        ] {
            assert_eq!(under.texture_slot_writes(function, 0), Some(false));
        }
        // Neither of its functions writes a buffer; `m_writes` writes its slot 2, which counts for the
        // object stage too, and for no vertex function.
        assert_eq!(under.writable_buffers(), StageMasks::default());
        let writes = make(&colored(&writes, None)).expect("a mesh state that writes a buffer");
        let third = StageMasks {
            object: 1 << 2,
            mesh: 1 << 2,
            ..StageMasks::default()
        };
        assert_eq!(writes.writable_buffers(), third);

        // An object function with a threadgroup memory argument, whose length a draw's encoder
        // sets.
        let before = counted(RtRefusal::Gap.code());
        let sized = make(&colored(&payload, Some(&memory))).expect("a mesh state");
        assert_eq!(sized.finish(), Ok(()));
        assert_eq!(counted(RtRefusal::Gap.code()), before);
    }

    /// The `VkPipeline`s one finish of a render state makes on `device`: its main one, made
    /// twice on a device without the attachment feedback loop, once against each form of its
    /// render pass object, both in the one make rt counts as one finished pipeline. rt enables the
    /// loop's extensions where, and only where, the device takes the loop
    /// (`rt::floor::ATTACHMENT_READ_EXTENSIONS`).
    fn pipelines_a_finish_makes(device: &rt::Device) -> u64 {
        let enabled = device.extensions();
        let looped = (rt::floor::ATTACHMENT_READ_EXTENSIONS.iter())
            .all(|&name| enabled.iter().any(|on| on.as_c_str() == name));
        match looped {
            true => 1,
            false => 2,
        }
    }

    /// A render state's finish, on the GPU the test holds, is the driver's create of its main
    /// pipeline (rt's `finish_pipeline`): rt's make of a state whose descriptor names no
    /// primitive class makes no `VkPipeline`, its finish makes its triangle class's (one for each
    /// form of the render pass object without the feedback loop: [`pipelines_a_finish_makes`]),
    /// counted as one finished, and a second finish makes nothing
    #[test]
    fn a_finish_makes_the_render_state_s_main_pipeline_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let counters = device.rt().counters();
        let library = device.new_library(NUMBERED);
        let library = library.expect("a metallib").expect("a library");
        let function = |name: &str| {
            let made = library.new_function(name);
            made.expect("a function of the table")
        };
        let (vertex, fragment) = (
            function("numbered_vertex"),
            function("numbered_fragment_read"),
        );
        let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        // The pipelines made, and those the finishes made.
        let made = || {
            let m = counters.metrics();
            (m.pipelines_created, m.finished_pipelines)
        };
        let before = made();
        let state = device.new_render_pipeline_state_full(&desc);
        let state = state.expect("a render state").expect("a render state");
        assert_eq!(made(), before, "the state's make made a VkPipeline");
        let finish = pipelines_a_finish_makes(device.rt());
        assert_eq!(state.finish(), Ok(()));
        assert_eq!(made(), (before.0 + finish, before.1 + 1));
        assert_eq!(state.finish(), Ok(()));
        assert_eq!(made(), (before.0 + finish, before.1 + 1));
    }

    /// A render state, on the GPU the test holds, keeps none of a library the guest released: it
    /// keeps its functions' names (`FunctionName`), not the functions, each of which keeps its
    /// whole library, every function's bytes; and the names name the functions as the functions
    /// did, on the first lines of rt's refusals of its draws. What rt's own state keeps is rt's.
    #[test]
    fn a_render_state_keeps_no_released_library_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let library = device.new_library(NUMBERED);
        let library = library.expect("a metallib").expect("a library");
        let function = |name: &str| {
            let made = library.new_function(name);
            made.expect("a function of the table")
        };
        let (vertex, fragment) = (
            function("numbered_vertex"),
            function("numbered_fragment_read"),
        );
        let hash: String = (library.rt().content_hash().iter().take(8))
            .map(|b| format!("{b:02x}"))
            .collect();
        let said = |role, f: &RtObj<RtFunction>| {
            let function = &f.linked().function;
            let (index, name) = (function.index(), function.info().name);
            (role, format!("{hash}.metallib #{index} {name}"))
        };
        let names = vec![said("vertex", &vertex), said("fragment", &fragment)];
        let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let state = device.new_render_pipeline_state_full(&desc);
        let state = state.expect("a render state").expect("a render state");
        drop((vertex, fragment, library));
        assert_eq!(state.kept_library_bytes(), 0);
        let named: Vec<(&str, String)> = (state.functions().into_iter())
            .map(|(role, name)| (role, name.to_string()))
            .collect();
        assert_eq!(named, names);
    }

    /// The display's present pipeline, on the GPU the test holds: its finish, which the display
    /// asks for as it makes it, creates its main `VkPipeline` (one for each form of the render
    /// pass object without the feedback loop: [`pipelines_a_finish_makes`]), counted as one
    /// finished, so the display's first draw with it waits for no make; a second finish makes
    /// nothing
    #[test]
    fn the_display_s_pipeline_is_whole_once_finished_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let counters = device.rt().counters();
        // The pipelines made, and those the finishes made.
        let made = || {
            let m = counters.metrics();
            (m.pipelines_created, m.finished_pipelines)
        };
        let library = device.new_shader_library().expect("our shaders");
        let library = library.expect("a library");
        let function = |name: &str| {
            let made = library.new_function(name);
            made.expect("a function")
        };
        let finish = pipelines_a_finish_makes(device.rt());
        let before = made();
        let pipeline = device.new_render_pipeline_state(&RenderPipelineDesc {
            label: None,
            vertex: &function("displayPresentVertex"),
            fragment: &function("displayPresentFragment"),
            color0_pixel_format: 80,
            resource_index: None,
        });
        let pipeline = pipeline.expect("a render state").expect("a render state");
        for _ in 0..2 {
            assert_eq!(pipeline.finish(), Ok(()));
            assert_eq!(made(), (before.0 + finish, before.1 + 1));
        }
    }
}
