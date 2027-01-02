//! Programs: whose textures a shader may find in an argument buffer.
//!
//! In Metal an argument buffer's handles name what its own process made, and nothing of another's.
//! rt compiles a function that reads textures through handles for the kinds of texture it may
//! meet there, those held in two planes, swizzled texture buffers and extended-range ones among
//! them, each of which takes code of its own, and it counts what lives by program
//! ([`rt::Device::for_program`]). A guest's context is a program: its textures, views, samplers,
//! pipeline states and queues are made through its handle of rt's device, and a draw of its queues
//! runs the content for what that context made. Were they all made through one handle, a desktop
//! picture of two planes in the window server would have every pipeline of a game compiled for
//! such textures, in a content two to three times as long, and a second time, at its first draw,
//! where the create came before the picture.
//!
//! What crosses contexts is an image under views or the buffer over an IOSurface's memory: each
//! context's view or texture is made through a handle of it for that context's program
//! ([`rt::Texture::in_program`], [`rt::Buffer::in_program`]). The host's own objects, which shaders
//! reach at slots alone, are made through [`rt::Device::for_host`]'s handle and count for nobody.
//!
//! Every make of this platform takes an [`Owner`], and `RtDevice::rt_for` gives the handle of rt's
//! device that stands for it. An object holds its program's counts itself, so the program's last
//! handle may go before it.

use metal2vulkan_runtime as rt;

use super::device::RtDevice;
use super::{RtObj, RtPlatform};
use crate::core::platform::device::Owner;

/// One program of a device's, a guest context's (the module's docs).
pub struct RtProgram {
    /// rt's device, as the program's.
    rt: rt::Device,
}

impl RtProgram {
    /// A new program of `device`.
    pub(super) fn of(device: &rt::Device) -> RtProgram {
        RtProgram {
            rt: device.for_program(),
        }
    }
}

impl RtDevice {
    /// rt's device as the one `by` makes its textures, states and queues with.
    pub(super) fn rt_for<'a>(&'a self, by: Owner<'a, RtPlatform>) -> &'a rt::Device {
        match by {
            Owner::Program(program) => &program.rt,
            Owner::Host => self.rt_host(),
            #[cfg(any(test, feature = "testkit"))]
            Owner::Device => self.rt(),
        }
    }
}

/// A new program of `device` ([`GpuDevice::new_program`](crate::core::platform::device::GpuDevice::new_program)).
pub(super) fn new(device: &RtDevice) -> RtObj<RtProgram> {
    RtObj::new(RtProgram::of(device.rt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::Platform;
    use crate::core::platform::blit::ResourceRef;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::host_range::HostRange;
    use crate::core::platform::resource::{
        Buffer as _, ComputePipeline as _, Library as _, Texture as _,
    };
    use crate::core::platform::types::{MtlOrigin, MtlRegion, MtlSize, NsRange};
    use crate::core::platform::values::{SurfaceFacts, SurfacePlane, TextureDesc};
    use crate::rt_platform::pipeline::RtComputePipeline;
    use crate::rt_platform::texture::RtTexture;

    /// `texel_args`, which reads a texture its argument buffer holds.
    const TEXEL_ARGS: &[u8] = include_bytes!("../../../../tests/shaders/texture_argument.metallib");
    /// `MTLPixelFormatRGB8_420_2P`, held in two planes.
    const TWO_PLANE: u64 = 540;
    /// `MTLPixelFormatGBGR422`, whose pairs of texels share their chroma.
    const PAIRS: u64 = 240;

    /// A device on the GPU the test holds, which goes before its platform.
    struct Rig {
        device: RtObj<RtDevice>,
        platform: RtPlatform,
    }

    impl Rig {
        fn new() -> Rig {
            let platform = RtPlatform::new();
            let device = platform.system_default_device();
            let device = device.expect("an rt device on the GPU it holds");
            Rig { device, platform }
        }

        /// A texture held in two planes, made for `by`; `None` where the device holds none.
        fn two_plane(&self, by: Owner<'_, RtPlatform>) -> Option<RtObj<RtTexture>> {
            let bytes = self.device.new_buffer_of_length(4096, 0);
            let desc = self.platform.texture_descriptor(&TextureDesc {
                pixel_format: TWO_PLANE,
                width: 4,
                height: 2,
                usage: 1,
                ..TextureDesc::default()
            });
            let plane = SurfacePlane {
                plane: 0,
                offset: 0,
                bytes_per_row: 256,
                planar: true,
                facts: Some(SurfaceFacts {
                    pixel_format: u32::from_be_bytes(*b"420f"),
                    plane_count: 2,
                    width: 4,
                    height: 2,
                    chroma_offset: 512,
                    chroma_bytes_per_row: 256,
                    ycbcr_matrix: None,
                }),
            };
            bytes?.new_texture_over_surface_plane_for(by, &desc, plane)
        }

        /// `texel_args`'s state made for `by`, and finished.
        fn finished(&self, by: Owner<'_, RtPlatform>) -> RtObj<RtComputePipeline> {
            let library = self.device.new_library(TEXEL_ARGS);
            let library = library.expect("a metallib").expect("a library");
            let function = library.new_function("texel_args").expect("a kernel");
            let made =
                (self.device).new_compute_pipeline_state_for_function_for(by, Some(&function));
            let state = made.expect("a compute state").expect("a compute state");
            assert_eq!(state.finish(), Ok(()));
            state
        }

        /// The contents made for textures held in two planes, and the translations an encode
        /// waited for, so far.
        fn made(&self) -> [u64; 2] {
            let metrics = self.device.rt().counters().metrics();
            [metrics.two_plane_contents, metrics.translations_at_encode]
        }

        /// The first texel of a plain texture of `by`'s, of 1, 0, 1, 1, as [`Self::first`] reads
        /// it.
        fn reads(&self, by: Owner<'_, RtPlatform>, state: &RtObj<RtComputePipeline>) -> [f32; 4] {
            let desc = self.platform.texture_descriptor(&TextureDesc {
                pixel_format: 70, // RGBA8Unorm
                width: 1,
                height: 1,
                usage: 1,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            let texture = (self.device.new_texture_for(by, &desc)).expect("a texture");
            let origin = MtlOrigin { x: 0, y: 0, z: 0 };
            let region = MtlRegion::new(origin, MtlSize::new(1, 1, 1));
            (texture.replace_region(region, 0, 0, HostRange::of_slice(&[255, 0, 255, 255]), 4, 0))
                .go_on();
            self.first(by, state, &texture)
        }

        /// The first texel of `texture` as `state` reads it through an argument buffer on a queue
        /// of `by`'s.
        fn first(
            &self,
            by: Owner<'_, RtPlatform>,
            state: &RtObj<RtComputePipeline>,
            texture: &RtObj<RtTexture>,
        ) -> [f32; 4] {
            let shared = |length| (self.device.new_buffer_of_length(length, 0)).expect("a buffer");
            let (held, out) = (shared(8), shared(48));
            // SAFETY: a Shared buffer's contents are mapped, 8 bytes long, and no work reads them.
            unsafe { (held.contents().as_ptr::<u64>()).write(texture.gpu_resource_id()) };
            let queue = (self.device.new_command_queue_for(by)).expect("a command queue");
            let commands = queue.command_buffer().expect("a command buffer");
            let encoder = commands.compute_encoder().expect("a compute encoder");
            for cmd in [
                ComputeCmd::SetComputePipelineState { state: Some(state) },
                ComputeCmd::UseResources {
                    resources: &[Some(ResourceRef::Texture(texture))],
                    usage: 1,
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&held), Some(&out)],
                    offsets: &[0, 0],
                    range: NsRange::new(0, 2),
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(1, 1, 1),
                    threads_per_threadgroup: MtlSize::new(1, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ] {
                encoder.encode(cmd).go_on();
            }
            drop(encoder);
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            // SAFETY: the buffer's contents are mapped, 48 bytes long, and its work has ended.
            unsafe { (out.contents().as_ptr::<[f32; 4]>()).read() }
        }
    }

    /// On the GPU the test holds: a two-plane texture of one program makes no content of another
    /// program's state, at its finish or its dispatch, which reads its own texture right; the
    /// state of the program that holds it is finished with the content for it
    #[test]
    fn a_two_plane_texture_asks_nothing_of_another_program_on_vulkan() {
        let rig = Rig::new();
        let (holder, other) = (rig.device.new_program(), rig.device.new_program());
        let (holder, other) = (Owner::Program(&holder), Owner::Program(&other));
        let Some(held) = rig.two_plane(holder) else {
            eprintln!("SKIPPED: the device holds no second-plane array");
            return;
        };
        let before = rig.made();
        let state = rig.finished(other);
        assert_eq!(rig.reads(other, &state), [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(rig.made(), before, "another program's");
        let _own = rig.finished(holder);
        assert!(rig.made()[0] > before[0], "its own program's");
        drop(held);
    }

    /// On the GPU the test holds: a two-plane image the host made counts for no program, and a view
    /// of it for the program it was made for alone
    #[test]
    fn a_view_of_a_host_s_image_is_its_maker_s_on_vulkan() {
        let rig = Rig::new();
        let (viewer, other) = (rig.device.new_program(), rig.device.new_program());
        let (viewer, other) = (Owner::Program(&viewer), Owner::Program(&other));
        let Some(image) = rig.two_plane(Owner::Host) else {
            eprintln!("SKIPPED: the device holds no second-plane array");
            return;
        };
        let before = rig.made();
        let first = rig.finished(viewer);
        assert_eq!(rig.made(), before, "the host's alone");
        let view = image.new_texture_view_for(viewer, TWO_PLANE);
        let view = view.expect("a view of it");
        let second = rig.finished(other);
        assert_eq!(rig.reads(other, &second), [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(rig.made(), before, "another program's");
        assert_eq!(first.finish(), Ok(()), "finished again");
        assert!(rig.made()[0] > before[0], "the viewer's");
        drop(view);
    }

    /// On the GPU the test holds: a surface's 4:2:2 memory reads right through the textures two
    /// programs make over the one buffer, and goes on so once the buffer's own handle has gone. No
    /// 4:2:2 image of the host's is behind two programs' views: Metal makes no view of one
    #[test]
    fn a_surface_s_chroma_pairs_read_right_in_two_programs_on_vulkan() {
        let rig = Rig::new();
        let programs = [rig.device.new_program(), rig.device.new_program()];
        let surface = (rig.device.new_buffer_of_length(4096, 0)).expect("a buffer");
        // Two lumas with their blue and red chroma between: the first texel is its pair's red, its
        // own luma, its pair's blue.
        // SAFETY: a Shared buffer's contents are mapped, 4096 bytes long, and no work reads them.
        unsafe { (surface.contents().as_ptr::<[u8; 4]>()).write([51, 102, 204, 153]) };
        let first = [0.6, 0.2, 0.4, 1.0];
        let desc = rig.platform.texture_descriptor(&TextureDesc {
            pixel_format: PAIRS,
            width: 2,
            height: 1,
            usage: 1,
            resource_options: Some(0),
            ..TextureDesc::default()
        });
        let over = programs.each_ref().map(|program| {
            let over = surface.new_texture_for(Owner::Program(program), &desc, 0, 256);
            over.expect("a texture over the buffer")
        });
        let states = programs.each_ref().map(|p| rig.finished(Owner::Program(p)));
        let read = || [0, 1].map(|i| rig.first(Owner::Program(&programs[i]), &states[i], &over[i]));
        assert_eq!(read(), [first; 2], "two textures over one buffer");
        drop(surface);
        assert_eq!(read(), [first; 2], "the buffer's own handle gone");

        let image = (rig.device.new_texture_for(Owner::Host, &desc)).expect("the host's image");
        let view = image.new_texture_view_for(Owner::Program(&programs[0]), PAIRS);
        assert!(view.is_none(), "Metal's rule of the format");
    }
}
