//! An encoder session's source frames that lie in their surfaces' device caches
//! ([`LentFrame::Cache`](super::decode::LentFrame)), for the arm's encoder (`super::vt`): each is
//! copied within the GPU's own memory, out of the images of its planes, into a Private buffer laid
//! out as the surface, which the arm's GPU reads as it reads a buffer over a surface's pages. So
//! every arm takes such a frame, in every format, and none of its bytes cross to the host's memory
//! and back. An arm that reads a frame by the CPU after all has the buffer copied into host memory
//! as it asks for the bytes ([`Staged`]), and the session's later frames copied there at once; so are
//! all of a session's for whose buffer the GPU's own memory has no room, as the guest no longer
//! hears that its pages are to take the frame.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

use reims_vgpu_graphics::trip::now_ns;
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use reims_vgpu_video::core::surfaces::SurfaceError;
use reims_vgpu_vulkan::core::num::ToUsize as _;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, GpuResource as _};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};

use super::decode::LentPlane;
use super::decode::surface_cache::STORAGE_PRIVATE;
use super::video_blit::{Blits, Unblitted, blits};
use super::video_host::queue_in;

/// Counts the nanoseconds of the frames' copies, each from its make to its wait's end. No
/// degradation.
const STAGE_NS: &str = "vt-encode-stage-ns";

/// `MTLResourceStorageModeShared`, in `MTLResourceOptions`.
const STORAGE_SHARED: u64 = 0;

/// A session's stage: the buffer its frames go through, one at a time, as the encoder is done with
/// one before the next, and the queue of its copies.
pub(super) struct Stage<P: Platform> {
    device: P::Device,
    queue: Option<P::CommandQueue>,
    /// Made at the first frame, and again at one of another length, or storage (`for_cpu`).
    buffer: Option<P::Buffer>,
    /// Whether the encoder's CPU asked for a frame's bytes, or the GPU's own memory had no room for
    /// one: a later frame's buffer is then Shared.
    for_cpu: AtomicBool,
}

impl<P: Platform> Stage<P> {
    /// A stage on `device`, which makes nothing before its first frame.
    pub(super) fn new(device: &P::Device) -> Self {
        Self {
            device: device.clone_ref(),
            queue: None,
            buffer: None,
            for_cpu: AtomicBool::new(false),
        }
    }

    /// The frame whose planes are `planes`, of a surface of `length` bytes, in the stage's buffer.
    /// `Err` says why it is not there.
    pub(super) fn take(
        &mut self,
        planes: &[LentPlane<P>; 2],
        length: u64,
    ) -> Result<Staged<'_, P>, Unblitted> {
        let Self {
            device,
            queue,
            buffer,
            for_cpu,
        } = self;
        let label = "reims-vgpu.graphics-video-stage";
        let queue = queue_in::<P>(queue, device, label).map_err(Unblitted::Declined)?;
        let for_cpu_too = for_cpu.get_mut();
        let storage = match *for_cpu_too {
            true => STORAGE_SHARED,
            false => STORAGE_PRIVATE,
        };
        if (buffer.as_ref()).is_none_or(|b| b.length() != length || storage_of::<P>(b) != storage) {
            // The old one goes first: the GPU need not hold both.
            *buffer = None;
            *buffer = device.new_buffer_of_length(length, storage);
            if buffer.is_none() && storage == STORAGE_PRIVATE {
                *for_cpu_too = true;
                *buffer = device.new_buffer_of_length(length, STORAGE_SHARED);
            }
        }
        let Some(buffer) = buffer.as_ref() else {
            let why = format!("no buffer of {length} bytes");
            return Err(Unblitted::Declined(why));
        };
        let began = now_ns();
        blits::<P>(
            queue,
            "a frame's copy out of its surface's device cache",
            |blits| {
                planes
                    .iter()
                    .try_for_each(|plane| copy(blits, plane, buffer))
            },
        )?;
        let took = now_ns().saturating_sub(began);
        reims_vgpu_vulkan::answer::count_measure_by(STAGE_NS, took);
        Ok(Staged {
            device,
            queue,
            buffer,
            for_cpu,
            life: MemoryLife::new(),
        })
    }
}

/// `buffer`'s storage mode, as `MTLResourceOptions` have it.
fn storage_of<P: Platform>(buffer: &P::Buffer) -> u64 {
    buffer.storage_mode() << 4
}

/// Copies `plane` out of its image to its place in `buffer`.
fn copy<P: Platform>(
    blits: &Blits<'_, P>,
    plane: &LentPlane<P>,
    buffer: &P::Buffer,
) -> Result<(), Unblitted> {
    let place = &plane.place;
    let texels = MtlSize::new(place.row_bytes / plane.texel_bytes, place.rows, 1);
    let command = BlitCmd::CopyTextureToBuffer {
        source_texture: Some(&plane.image),
        source_slice: 0,
        source_level: 0,
        source_origin: MtlOrigin::default(),
        source_size: texels,
        destination_buffer: Some(buffer),
        destination_offset: place.offset,
        destination_bytes_per_row: place.bytes_per_row,
        destination_bytes_per_image: place.bytes_per_row * place.rows,
        options: None,
    };
    blits.one("a plane", command)
}

/// A frame in the stage's buffer, laid out as its surface: the surface's memory to an encoder, whose
/// bytes the host's CPU has once it asks for them, copied out of the buffer where it is Private.
pub(super) struct Staged<'a, P: Platform> {
    device: &'a P::Device,
    queue: &'a P::CommandQueue,
    pub(super) buffer: &'a P::Buffer,
    for_cpu: &'a AtomicBool,
    life: MemoryLife,
}

impl<P: Platform> Staged<'_, P> {
    /// The frame in a Shared buffer: the stage's own, or a copy of it. `Err` says why there is none.
    fn shared(&self) -> Result<P::Buffer, String> {
        if storage_of::<P>(self.buffer) == STORAGE_SHARED {
            return Ok(self.buffer.clone_ref());
        }
        let length = self.buffer.length();
        let host = (self.device.new_buffer_of_length(length, STORAGE_SHARED))
            .ok_or_else(|| format!("no Shared buffer of {length} bytes"))?;
        blits::<P>(self.queue, "a staged frame's copy for the CPU", |blits| {
            let command = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(self.buffer),
                source_offset: 0,
                destination_buffer: Some(&host),
                destination_offset: 0,
                size: length,
            };
            blits.one("the frame", command)
        })
        .map_err(|why| why.to_string())?;
        Ok(host)
    }
}

impl<P: Platform> DeviceMemory for Staged<'_, P> {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.buffer.length().to_usize()
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        self.for_cpu.store(true, Ordering::Relaxed);
        let host = self.shared().map_err(SurfaceError::Unreachable)?;
        let first = NonNull::new(host.contents().as_ptr::<u8>())
            .ok_or_else(|| SurfaceError::Unreachable("a Shared buffer with no bytes".to_owned()))?;
        Ok(HostView {
            first,
            size: self.length(),
            offset: 0,
            hold: Box::new(host),
        })
    }

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::platform::values::{PagesPlane, TextureDesc};
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
    use reims_vgpu_vulkan::core::testkit::script::Step;

    use super::*;
    use crate::platform::ApiPlatform as _;

    /// The byte of row `row` and column `x` of plane `n` the test's images hold.
    fn byte(n: u64, row: u64, x: u64) -> u8 {
        (1 + (n * 101 + row * 7 + x) % 251) as u8
    }

    /// An image of `size` texels of `texel` bytes in `format`, a plane's `n` ([`byte`]).
    fn image(
        (platform, device): (&RtPlatform, &<RtPlatform as Platform>::Device),
        n: u64,
        (format, texel): (u64, u64),
        (width, height): (u64, u64),
    ) -> <RtPlatform as Platform>::Texture {
        let desc = TextureDesc {
            pixel_format: format,
            width,
            height,
            resource_options: Some(STORAGE_PRIVATE),
            ..TextureDesc::default()
        };
        let image = platform.shape_image(device, &desc).expect("an image");
        let row = width * texel;
        let bytes: Vec<u8> = (0..row * height)
            .map(|at| byte(n, at / row, at % row))
            .collect();
        let from = device
            .new_buffer_of_length(row * height, STORAGE_SHARED)
            .expect("a buffer");
        let into = from.contents().as_ptr::<u8>();
        // SAFETY: the Shared buffer holds as many bytes, and no command uses it yet.
        unsafe { into.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        let queue = device.new_command_queue().expect("a queue");
        blits::<RtPlatform>(&queue, "the image's bytes", |blits| {
            let command = BlitCmd::CopyBufferToTexture {
                source_buffer: Some(&from),
                source_offset: 0,
                source_bytes_per_row: row,
                source_bytes_per_image: row * height,
                source_size: MtlSize::new(width, height, 1),
                destination_texture: Some(&image),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::default(),
                options: None,
            };
            blits.one("its rows", command)
        })
        .expect("written");
        image
    }

    /// Where the GPU's own memory has no room for the stage, the frame is staged in host memory, and
    /// so are the session's later ones, with no further ask.
    #[test]
    fn a_frame_with_no_room_in_the_gpu_s_memory_is_staged_in_host_memory() {
        const NEW_BUFFER: &str = "newBufferWithLength:options:";
        let platform = FakePlatform::new();
        // The stage waits for its copies, which the fake GPU finishes only where it is told to.
        platform.world().set_auto_complete(Some(CompleteOn::Thread));
        let device = platform.metal_device(None).expect("a device");
        let desc = TextureDesc {
            pixel_format: 10,
            width: 64,
            height: 16,
            resource_options: Some(STORAGE_PRIVATE),
            ..TextureDesc::default()
        };
        let place = PagesPlane {
            offset: 0,
            bytes_per_row: 64,
            row_bytes: 64,
            rows: 16,
        };
        let planes = [0, 1024].map(|offset| LentPlane {
            image: platform.shape_image(&device, &desc).expect("an image"),
            texel_bytes: 1,
            place: PagesPlane { offset, ..place },
        });
        let mut stage = Stage::<FakePlatform>::new(&device);
        platform.script().push(NEW_BUFFER, Step::Nil);
        for _ in 0..2 {
            let staged = stage.take(&planes, 4096).expect("staged");
            assert_eq!(storage_of::<FakePlatform>(staged.buffer), STORAGE_SHARED);
        }
        let asked = platform.call_log().count(NEW_BUFFER);
        assert_eq!(asked, 2, "one refused, one made, and that one kept");
    }

    /// A frame in the images of its surface's planes, of 8 and of 16 bits, is staged with each row
    /// at its place in the surface, which the CPU reads once it asks: the first out of the GPU's own
    /// memory, and the next, of another length, where the stage then put it. An image larger than
    /// its plane gives the plane's rows and columns alone.
    #[test]
    fn a_frame_is_staged_out_of_its_planes_images_as_its_surface_on_vulkan() {
        let platform = RtPlatform::process();
        let device = platform.metal_device(None).expect("a GPU device");
        let mut stage = Stage::<RtPlatform>::new(&device);
        // R8 and RG8 in 4:2:0, then R16 and RG16 in 4:4:4.
        for (sample, formats, halved) in [(1, [10, 30], 2), (2, [20, 60], 1)] {
            let (width, height, pitch) = (130, 50, 640);
            let luma = PagesPlane {
                offset: 1024,
                bytes_per_row: pitch,
                row_bytes: width * sample,
                rows: height,
            };
            let chroma = PagesPlane {
                offset: luma.offset + pitch * (height + 2),
                row_bytes: 2 * width * sample / halved,
                rows: height / halved,
                ..luma
            };
            let length = (chroma.offset + pitch * chroma.rows).next_multiple_of(4096);
            let mut n = 0;
            let planes = [luma, chroma].map(|place| {
                let texel_bytes = (n + 1) * sample;
                let format = formats[n.to_usize()];
                let size = (place.row_bytes / texel_bytes + 6 * n, place.rows + 2 * n);
                let image = image((&platform, &device), n, (format, texel_bytes), size);
                n += 1;
                LentPlane {
                    image,
                    texel_bytes,
                    place,
                }
            });
            let staged = stage.take(&planes, length).expect("staged");
            assert_eq!(staged.length(), length.to_usize());
            let view = staged.host_view().expect("its bytes");
            let in_place = staged.buffer.contents().as_ptr() == view.first.as_ptr();
            assert_eq!(in_place, sample == 2, "the second frame is in host memory");
            // SAFETY: the view's bytes, which it keeps and nothing writes.
            let bytes = unsafe { std::slice::from_raw_parts(view.first.as_ptr(), view.size) };
            for (n, place) in (0..).zip([luma, chroma]) {
                for row in 0..place.rows {
                    let first = (place.offset + row * pitch).to_usize();
                    let row_bytes = &bytes[first..first + place.row_bytes.to_usize()];
                    let wrong = (0..).zip(row_bytes).find(|&(x, &b)| b != byte(n, row, x));
                    assert_eq!(wrong, None, "{sample}-byte samples, plane {n}, row {row}");
                }
            }
        }
    }
}
