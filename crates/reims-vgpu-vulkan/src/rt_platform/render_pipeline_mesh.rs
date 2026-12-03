//! `MTLMeshRenderPipelineDescriptor` on the native task/mesh runtime.
use super::*;

/// A mesh state, using the same sampler leases and resource ownership as vertex states.
pub fn of_mesh_descriptor(
    device: &RtObj<RtDevice>,
    desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>,
) -> Result<RtObj<RtRenderPipeline>, NsErrorText> {
    let mut mesh = desc.mesh.stage();
    specialized(WITH_MESH_DESCRIPTOR, &mesh)?;
    mesh.linked = linked_functions(&desc.mesh_linked);
    let mut d = rt::MeshPipelineDescriptor::new(rt::StageSource::Function(mesh));
    d.object = match desc.object {
        Some(f) => {
            let mut f = f.stage();
            specialized(WITH_MESH_DESCRIPTOR, &f)?;
            f.linked = linked_functions(&desc.object_linked);
            Some(rt::StageSource::Function(f))
        }
        None => None,
    };
    d.fragment = match desc.fragment {
        Some(f) => {
            let mut f = f.stage();
            specialized(WITH_MESH_DESCRIPTOR, &f)?;
            f.linked = linked_functions(&desc.fragment_linked);
            Some(rt::StageSource::Function(f))
        }
        None => None,
    };
    fields(&mut d, desc)
        .map_err(|why| refused_error_as(WITH_MESH_DESCRIPTOR, RtRefusal::Refused, &why))?;
    let mut taking = Taking::new(device);
    let made = device
        .rt()
        .new_mesh_render_pipeline_state(&d, |s| taking.ids(s));
    let functions: Named = [
        ("object", d.object.as_ref().and_then(stage_function)),
        ("mesh", stage_function(&d.mesh)),
        ("fragment", d.fragment.as_ref().and_then(stage_function)),
    ]
    .into_iter()
    .filter_map(|(role, f)| f.map(|f| (role, f)))
    .collect();
    let named = if made.is_err() {
        functions.clone()
    } else {
        Vec::new()
    };
    let (rt, lease) = naming_functions(named, || taking.made(WITH_MESH_DESCRIPTOR, made))?;
    super::super::precision::noted(WITH_MESH_DESCRIPTOR, rt.precision_notes());
    let object_written = written_slots(rt.texture_accesses(rt::Stage::Object));
    let mesh_written = written_slots(rt.texture_accesses(rt::Stage::Mesh));
    let fragment_written = written_slots(rt.texture_accesses(rt::Stage::Fragment));
    let mut common = rt::RenderPipelineDescriptor::new(d.mesh.clone());
    common.color_attachments = d.color_attachments;
    common.depth_format = d.depth_format;
    common.stencil_format = d.stencil_format;
    common.raster_sample_count = d.raster_sample_count;
    common.rasterization_enabled = d.rasterization_enabled;
    common.alpha_to_coverage = d.alpha_to_coverage;
    common.alpha_to_one = d.alpha_to_one;
    let colors = common
        .color_attachments
        .map(|c| c.map_or(0, |c| c.pixel_format as u32));
    Ok(RtObj::new(RtRenderPipeline {
        rt,
        lease,
        unique_identifier: next_identifier(),
        vertex_written: Box::new([]),
        fragment_written,
        object_written,
        mesh_written,
        colors: (colors, d.raster_sample_count),
        raster: Raster::of(&common),
        formats: Formats::of(&common),
        functions,
    }))
}

fn fields(
    d: &mut rt::MeshPipelineDescriptor,
    desc: &FullMeshRenderPipelineDesc<'_, RtPlatform>,
) -> Result<(), String> {
    for (index, c) in &desc.colors {
        let slot = usize::try_from(*index)
            .ok()
            .and_then(|i| d.color_attachments.get_mut(i));
        let Some(slot) = slot else {
            return Err(format!("colour attachment {index}"));
        };
        *slot = color_attachment(c)?;
    }
    d.depth_format = format("depth pixel format", desc.depth_pixel_format)?;
    d.stencil_format = format("stencil pixel format", desc.stencil_pixel_format)?;
    d.raster_sample_count = count("raster sample count", desc.raster_sample_count)?;
    d.rasterization_enabled = desc.rasterization_enabled;
    d.alpha_to_coverage = desc.alpha_to_coverage;
    d.alpha_to_one = desc.alpha_to_one;
    let optional = |what, raw| count(what, raw).map(|n| (n != 0).then_some(n));
    d.max_total_threads_per_object_threadgroup = optional(
        "maximum object threads",
        desc.max_total_threads_per_object_threadgroup,
    )?;
    d.max_total_threads_per_mesh_threadgroup = optional(
        "maximum mesh threads",
        desc.max_total_threads_per_mesh_threadgroup,
    )?;
    d.max_total_threadgroups_per_mesh_grid = optional(
        "maximum mesh grid",
        desc.max_total_threadgroups_per_mesh_grid,
    )?;
    d.payload_memory_length = optional("payload memory length", desc.payload_memory_length)?;
    d.max_vertex_amplification_count = count(
        "maximum vertex amplification count",
        desc.max_vertex_amplification_count,
    )?;
    d.object_threadgroup_size_is_multiple_of_thread_execution_width =
        desc.object_threadgroup_size_is_multiple_of_execution_width;
    d.mesh_threadgroup_size_is_multiple_of_thread_execution_width =
        desc.mesh_threadgroup_size_is_multiple_of_execution_width;
    d.required_threads_per_object_threadgroup =
        required(desc.required_threads_per_object_threadgroup);
    d.required_threads_per_mesh_threadgroup = required(desc.required_threads_per_mesh_threadgroup);
    d.support_indirect_command_buffers = desc.support_indirect_command_buffers;
    Ok(())
}

fn required(size: MtlSize) -> Option<[u32; 3]> {
    let s = dimensions(size);
    (s != [0; 3]).then_some(s)
}
