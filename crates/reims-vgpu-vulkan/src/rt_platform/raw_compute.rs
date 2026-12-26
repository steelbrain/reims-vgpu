//! One dispatch of a SPIR-V module of our own, handed to the driver as it is ([`run`]): the GPU
//! check's look at the driver alone (`reims-vgpu`'s `graphics::gpu_check::raw`), beside its checks
//! through metal2vulkan's translation. Nothing of a guest's comes here.
//!
//! It runs on rt's device, submitted on rt's one queue under rt's lock (`Device::with_present_queue`),
//! as a window's present is, with a fence it waits for, and frees all it made before it returns.

use ash::vk;

use super::RtObj;
use super::device::RtDevice;

/// How long the dispatch's fence is waited for.
const WAIT_NANOS: u64 = 10_000_000_000;

/// What a run made, which goes in the reverse order as it ends.
struct Made<'a> {
    vk: &'a ash::Device,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    commands: vk::CommandPool,
    fence: vk::Fence,
    /// Submitted, and not known to be done: the driver may still read all of it.
    in_flight: bool,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        if self.in_flight {
            // The process is the check's own, which ends soon.
            return;
        }
        let vk = self.vk;
        // SAFETY: each object is this run's or null, and no work of the GPU's uses it.
        unsafe {
            vk.destroy_fence(self.fence, None);
            vk.destroy_command_pool(self.commands, None);
            vk.destroy_pipeline(self.pipeline, None);
            vk.destroy_shader_module(self.module, None);
            vk.destroy_descriptor_pool(self.pool, None);
            vk.destroy_pipeline_layout(self.layout, None);
            vk.destroy_descriptor_set_layout(self.set_layout, None);
            for &(buffer, memory) in &self.buffers {
                vk.destroy_buffer(buffer, None);
                vk.free_memory(memory, None);
            }
        }
    }
}

/// Dispatches one threadgroup of `module`, a SPIR-V compute shader `main` whose descriptor set 0
/// holds `buffers` as storage buffers from binding 0, with `word` its four bytes of push
/// constants, and answers in `buffers` what each holds then. `Err` says which call failed.
pub fn run(
    device: &RtObj<RtDevice>,
    module: &[u32],
    buffers: &mut [Vec<u32>],
    word: u32,
) -> Result<(), String> {
    let raw = device.rt().raw();
    let vk = raw.device;
    let failed = |call: &'static str| move |e: vk::Result| format!("{call}: {e}");
    let mut made = Made {
        vk,
        buffers: Vec::new(),
        set_layout: vk::DescriptorSetLayout::null(),
        layout: vk::PipelineLayout::null(),
        pool: vk::DescriptorPool::null(),
        module: vk::ShaderModule::null(),
        pipeline: vk::Pipeline::null(),
        commands: vk::CommandPool::null(),
        fence: vk::Fence::null(),
        in_flight: false,
    };
    // SAFETY: rt's instance and device live while `device` does; each call's parameters are this
    // function's, of live objects of that device, and what it makes goes with `made`.
    unsafe {
        let types = raw
            .instance
            .get_physical_device_memory_properties(raw.physical_device);
        let seen = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut mapped = Vec::new();
        for words in buffers.iter() {
            let bytes = u64::try_from(size_of_val(words.as_slice())).unwrap_or(u64::MAX);
            let info = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            let buffer = (vk.create_buffer(&info, None)).map_err(failed("vkCreateBuffer"))?;
            made.buffers.push((buffer, vk::DeviceMemory::null()));
            let needs = vk.get_buffer_memory_requirements(buffer);
            let index = (0u32..)
                .zip(types.memory_types_as_slice())
                .find(|(n, of)| {
                    needs.memory_type_bits & (1 << n) != 0 && of.property_flags.contains(seen)
                })
                .map(|(n, _)| n)
                .ok_or("no memory the CPU and the GPU both see")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index);
            let memory = (vk.allocate_memory(&info, None)).map_err(failed("vkAllocateMemory"))?;
            if let Some(last) = made.buffers.last_mut() {
                last.1 = memory;
            }
            (vk.bind_buffer_memory(buffer, memory, 0)).map_err(failed("vkBindBufferMemory"))?;
            let at = vk
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(failed("vkMapMemory"))?
                .cast::<u32>();
            std::ptr::copy_nonoverlapping(words.as_ptr(), at, words.len());
            mapped.push(at);
        }

        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let count = u32::try_from(buffers.len()).unwrap_or(u32::MAX);
        let bindings: Vec<_> = (0..count)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(storage)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        made.set_layout = (vk.create_descriptor_set_layout(&info, None))
            .map_err(failed("vkCreateDescriptorSetLayout"))?;
        let set_layouts = [made.set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(4)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push);
        made.layout =
            (vk.create_pipeline_layout(&info, None)).map_err(failed("vkCreatePipelineLayout"))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(storage)
            .descriptor_count(count)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        made.pool =
            (vk.create_descriptor_pool(&info, None)).map_err(failed("vkCreateDescriptorPool"))?;
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(made.pool)
            .set_layouts(&set_layouts);
        let sets =
            (vk.allocate_descriptor_sets(&info)).map_err(failed("vkAllocateDescriptorSets"))?;
        let set = *sets.first().ok_or("vkAllocateDescriptorSets gave no set")?;
        let ranges: Vec<_> = (made.buffers.iter())
            .map(|&(buffer, _)| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<_> = (0u32..)
            .zip(&ranges)
            .map(|(binding, range)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(storage)
                    .buffer_info(range)
            })
            .collect();
        vk.update_descriptor_sets(&writes, &[]);

        let info = vk::ShaderModuleCreateInfo::default().code(module);
        made.module =
            (vk.create_shader_module(&info, None)).map_err(failed("vkCreateShaderModule"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(made.module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(made.layout);
        let pipelines = vk
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| failed("vkCreateComputePipelines")(e))?;
        made.pipeline = *pipelines
            .first()
            .ok_or("vkCreateComputePipelines gave none")?;

        let info = vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
        made.commands =
            (vk.create_command_pool(&info, None)).map_err(failed("vkCreateCommandPool"))?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(made.commands)
            .command_buffer_count(1);
        let commands =
            (vk.allocate_command_buffers(&info)).map_err(failed("vkAllocateCommandBuffers"))?;
        let cb = *(commands.first()).ok_or("vkAllocateCommandBuffers gave none")?;
        (vk.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()))
            .map_err(failed("vkBeginCommandBuffer"))?;
        let compute = vk::PipelineBindPoint::COMPUTE;
        vk.cmd_bind_pipeline(cb, compute, made.pipeline);
        vk.cmd_bind_descriptor_sets(cb, compute, made.layout, 0, &[set], &[]);
        let stages = vk::ShaderStageFlags::COMPUTE;
        vk.cmd_push_constants(cb, made.layout, stages, 0, &word.to_le_bytes());
        vk.cmd_dispatch(cb, 1, 1, 1);
        let written = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        vk.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[written],
            &[],
            &[],
        );
        (vk.end_command_buffer(cb)).map_err(failed("vkEndCommandBuffer"))?;
        made.fence = (vk.create_fence(&vk::FenceCreateInfo::default(), None))
            .map_err(failed("vkCreateFence"))?;
        let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
        let fence = made.fence;
        made.in_flight = true;
        (device.rt())
            .with_present_queue(|queue| vk.queue_submit(queue, &submit, fence))
            .map_err(failed("vkQueueSubmit"))?;
        (vk.wait_for_fences(&[fence], true, WAIT_NANOS)).map_err(failed("vkWaitForFences"))?;
        made.in_flight = false;
        for (words, &at) in buffers.iter_mut().zip(&mapped) {
            std::ptr::copy_nonoverlapping(at, words.as_mut_ptr(), words.len());
        }
    }
    Ok(())
}
