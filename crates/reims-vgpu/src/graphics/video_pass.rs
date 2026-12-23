//! A compute pass of the video arms' over buffers of the runtime device's, which the kernels of
//! the platform's library run on Linux and Windows: the 4:4:4 gather's (`super::gather`), and
//! VA-API's encode fills and the copies of its decodes' pictures (`super::vaapi`'s `fill` and
//! `gpu_copy`). Here are what they share: a kernel's pipeline, made at its first use
//! ([`Pipeline`]); the buffer of the kernel's arguments ([`make_arguments`]); the pass's encoding, a
//! dispatch each of its arguments ([`encode`]); and how its command buffer ended ([`ended`]).

use std::sync::OnceLock;

use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Library as _};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlSize, NsRange};
use reims_vgpu_vulkan::core::raise::OnFault;

/// The threads of a dispatch's threadgroup, along a row.
pub(crate) const GROUP_WIDTH: u64 = 64;

/// The bytes between one dispatch's arguments and the next's in the arguments' buffer: a constant
/// buffer's binding offset is a multiple of 256 on any device.
pub(crate) const ARGUMENTS_APART: u64 = 256;

/// The dispatches of a pass at most, a plane's each.
const DISPATCHES: u64 = 2;

/// A kernel's pipeline on a device, made at its first use and kept for the device's sessions.
pub(crate) struct Pipeline<P: Platform> {
    pub(crate) device: P::Device,
    /// The kernel's name in the platform's library.
    kernel: &'static str,
    made: OnceLock<Result<P::ComputePipeline, String>>,
}

impl<P: Platform> Pipeline<P> {
    /// `kernel`'s pipeline on `device`, made at its first use.
    pub(crate) fn of(device: &P::Device, kernel: &'static str) -> Self {
        Self {
            device: device.clone_ref(),
            kernel,
            made: OnceLock::new(),
        }
    }

    /// The pipeline; `Err` says why the device makes none.
    pub(crate) fn get(&self) -> Result<P::ComputePipeline, String> {
        let kernel = self.kernel;
        let made = self.made.get_or_init(|| {
            let library = match self.device.new_shader_library() {
                Ok(Some(library)) => library,
                Ok(None) => return Err("the platform's library is not made".to_owned()),
                Err(error) => return Err(format!("the platform's library: {error}")),
            };
            let function = match library.new_function(OnFault::Return, kernel) {
                Ok(Some(function)) => function,
                Ok(None) => return Err(format!("the platform's library holds no {kernel}")),
                Err(raise) => return Err(format!("{kernel}: {raise}")),
            };
            match self
                .device
                .new_compute_pipeline_state_for_function(Some(&function))
            {
                Ok(Some(pipeline)) => Ok(pipeline),
                Ok(None) => Err(format!("{kernel}'s pipeline is refused")),
                Err(error) => Err(format!("{kernel}'s pipeline: {error}")),
            }
        });
        made.as_ref().map(|p| p.clone_ref()).map_err(Clone::clone)
    }
}

/// Makes the buffer of a pass's arguments on `device` in `slot`, where it holds none; `Err` says
/// why the device makes none.
pub(crate) fn make_arguments<P: Platform>(
    slot: &mut Option<P::Buffer>,
    device: &P::Device,
) -> Result<(), String> {
    if slot.is_none() {
        match device.new_buffer_of_length(OnFault::Return, DISPATCHES * ARGUMENTS_APART, 0) {
            Ok(Some(buffer)) => *slot = Some(buffer),
            Ok(None) => return Err("no buffer for the kernel's arguments".to_owned()),
            Err(raise) => return Err(format!("the arguments' buffer: {raise}")),
        }
    }
    Ok(())
}

/// One dispatch of a pass ([`encode`]).
pub(crate) struct Dispatch<'a, P: Platform> {
    /// What a refusal calls it.
    pub(crate) what: &'static str,
    /// The kernel's textures, from index 0.
    pub(crate) textures: &'a [Option<&'a P::Texture>],
    /// Its buffers, from index 0, each with the byte it is bound at; the arguments' comes next.
    pub(crate) buffers: &'a [(&'a P::Buffer, u64)],
    /// Its arguments' bytes, [`ARGUMENTS_APART`] at most.
    pub(crate) bytes: &'a [u8],
    /// Its threadgroups, of [`GROUP_WIDTH`] threads a row.
    pub(crate) groups: MtlSize,
}

/// Writes each of `dispatches`' arguments into `arguments`, [`ARGUMENTS_APART`] apart, and encodes
/// into `cb` the pass that runs them by `pipeline`. `Err` says why it could not, with nothing
/// committed: a command raised, or the platform refused it (on the rt platform,
/// metal2vulkan-runtime's refusal, counted under its kind), which records nothing, so the pass
/// would leave its destination unwritten. No GPU work reads `arguments`: the caller waited for the
/// pass before, or took its arguments out of use (`super::video_host::OutOfUse`).
pub(crate) fn encode<P: Platform>(
    cb: &P::CommandBuffer,
    pipeline: &P::ComputePipeline,
    arguments: &P::Buffer,
    dispatches: &[Dispatch<'_, P>],
) -> Result<(), String> {
    let contents = arguments.contents();
    let count = dispatches.len() as u64;
    if contents.is_null() || arguments.length() < count * ARGUMENTS_APART {
        return Err("the arguments' buffer has no host bytes for its dispatches".to_owned());
    }
    for (n, dispatch) in dispatches.iter().enumerate() {
        let bytes = &dispatch.bytes[..dispatch.bytes.len().min(ARGUMENTS_APART as usize)];
        let at = n * ARGUMENTS_APART as usize;
        // SAFETY: the buffer's host bytes, as many times 256 as there are dispatches at least,
        // hold each one's, 256 at most, at its multiple of 256; and no GPU work reads them, as
        // the caller says.
        unsafe {
            let to = contents.as_ptr::<u8>().add(at);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
        }
    }
    let compute = match cb.compute_encoder(OnFault::Return) {
        Ok(Some(compute)) => compute,
        Ok(None) => return Err("no compute encoder".to_owned()),
        Err(raise) => return Err(format!("its compute encoder: {raise}")),
    };
    let one =
        |command: ComputeCmd<'_, P>, what: &str| match compute.encode(OnFault::Return, command) {
            Ok(encoded) if encoded.recorded() => Ok(()),
            Ok(_) => Err(format!("{what}: refused by the platform")),
            Err(raise) => Err(format!("{what}: {raise}")),
        };
    let from_first = |length: usize| NsRange {
        location: 0,
        length: length as u64,
    };
    let state = Some(pipeline);
    one(
        ComputeCmd::SetComputePipelineState { state },
        "its pipeline",
    )?;
    for (n, dispatch) in dispatches.iter().enumerate() {
        let textures = match *dispatch.textures {
            [] => None,
            [texture] => Some(ComputeCmd::SetTexture { texture, index: 0 }),
            ref textures => Some(ComputeCmd::SetTextures {
                textures,
                range: from_first(textures.len()),
            }),
        };
        let own = (arguments, n as u64 * ARGUMENTS_APART);
        let (buffers, offsets): (Vec<_>, Vec<_>) = (dispatch.buffers.iter().chain([&own]))
            .map(|&(buffer, offset)| (Some(buffer), offset))
            .unzip();
        let buffers = ComputeCmd::SetBuffers {
            buffers: &buffers,
            offsets: &offsets,
            range: from_first(buffers.len()),
        };
        let run = ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: dispatch.groups,
            threads_per_threadgroup: MtlSize::new(GROUP_WIDTH, 1, 1),
        };
        for command in textures.into_iter().chain([buffers, run]) {
            one(command, dispatch.what)?;
        }
    }
    one(ComputeCmd::EndEncoding, "its compute end")
}

/// How a committed command buffer that was waited for did not end done ([`ended`]).
pub(crate) enum Undone {
    /// Its wait returned, and it ended in an error: the GPU is done with it.
    Failed(String),
    /// Its wait failed, or returned with it unfinished: the GPU may run it still.
    Running(String),
}

/// Waits for `cb`, committed, `what` of the GPU's; `Err` where it did not end done.
pub(crate) fn ended<P: Platform>(cb: &P::CommandBuffer, what: &str) -> Result<(), Undone> {
    if let Err(raise) = cb.wait_until_completed(OnFault::Return) {
        return Err(Undone::Running(format!("its wait: {raise}")));
    }
    match cb.status() {
        CommandBufferStatus::COMPLETED => Ok(()),
        CommandBufferStatus::ERROR => {
            let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
            Err(Undone::Failed(format!("{what} failed {error}")))
        }
        // The wait returned before it finished, as a wait rt refuses does
        // (`super::video_host::OutOfUse`).
        status => Err(Undone::Running(format!(
            "its wait returned with {what} unfinished, at status {}",
            status.raw()
        ))),
    }
}
