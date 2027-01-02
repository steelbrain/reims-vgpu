//! The checks of the host's video decoder: streams of our own, whose every sample is known
//! (`reims_vgpu_video::known_streams`), decoded on the arm a VM's video takes
//! (`video_choice`), into each kind of output a guest's decodes have, each read back the ways a
//! guest reads it. So a decode that is wrong everywhere is told from one that lands wrong in one
//! kind of output:
//!
//! - **the surface**: the exported surface an IOSurface's two planes lie in, which the arm writes
//!   through an import (`surface_cache::exported`), its planes sampled by a kernel, and copied out;
//! - **a buffer**: a device cache's own buffer, copied out;
//! - **the pages**: a surface's pages in host memory, as the CPU reads them;
//! - **a lent surface**: pages lent to VideoToolbox's paravirtual decoder, an arm64 guest's.
//!
//! Before them, on NVIDIA, comes the library's own check of the memory the hardware writes into
//! (`landing`), whose answer decides which of these a picture lands in.
//!
//! Each stream comes twice, its pictures varied and flat, as a GPU's memory compression takes the
//! flat ones alone.

use std::sync::Arc;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE,
    RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE, RGFX_VIDEO_HEVC_MAIN_10, RgfxVideoCodecCaps,
};
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::device_memory::{DeviceMemory, MemoryLife};
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceLayout};
use reims_vgpu_video::known_streams::{Sample, Stream, flat_sample, h264_of, hevc_of, sample};
use reims_vgpu_video::paravirt;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer as _, SurfaceDesc, SurfaceHandle, SurfacePlaneDesc, Texture as _,
};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::{HostRange, Platform as _};

use super::super::decode::{
    CacheImports, GraphicsVideo, GuestOutput, PlanePages, RegionMemory, SurfaceTarget, VideoDecode,
    VideoPlane,
};
use super::gpu::{Bound, Buffer, Gpu, PRIVATE, Texture, copy_out, words_of};
use super::{Answer, Check, NoWords, Read};
use crate::platform::ApiPlatform as _;

/// The pictures' size: past the least the hardware's decoders take.
const SIZE: (u32, u32) = (256, 144);
/// A size whose sides are both an odd number of 16 samples, as 720x400's are, rounded up. Mesa's
/// driver of the Radeons with UVD decodes 10-bit HEVC of such a size with wrong chroma, from the
/// second picture on, and that of every other size right (**measured**, Mesa 26.3.2, an RX 550).
/// Where the driver does, no VM is given such a stream, and the check says so ([`check`]).
const ODD_SIZE: (u32, u32) = (240, 240);
/// An output's rows' pitch, as VA-API's imports and CUDA's copies take it, and the multiple each
/// plane starts on.
const ALIGNMENT: u64 = 256;
/// The rows of a coded picture an exported surface's planes have room for: 64 luma, 32 chroma.
const CODED_ROWS: [u64; 2] = [64, 32];
/// The usage of an exported surface's planes (`surface_cache::exported`): sampled, written,
/// rendered into and viewed in another format.
const PLANE_USAGE: u64 = 0x17;
/// How long a decode may take, in milliseconds.
const DECODE_MS: u64 = 5_000;
/// The pictures of a stream that are read back: the one coded whole, and one predicted from a
/// predicted one.
const READ: [usize; 2] = [0, 2];

type Video = Arc<dyn GraphicsVideo<RtPlatform>>;

pub(super) fn checks() -> Vec<Check> {
    let codecs = [
        ("video-h264", RGFX_VIDEO_CODEC_H264, 8, SIZE),
        ("video-hevc", RGFX_VIDEO_CODEC_HEVC, 8, SIZE),
        ("video-hevc-10-bit", RGFX_VIDEO_CODEC_HEVC, 10, SIZE),
        (
            "video-hevc-10-bit-240x240",
            RGFX_VIDEO_CODEC_HEVC,
            10,
            ODD_SIZE,
        ),
    ];
    let landing: &[fn() -> Check] = &[
        #[cfg(any(target_os = "linux", windows))]
        || Check::new("driver-video-landing", landing),
    ];
    let decodes = (codecs.into_iter()).map(|(name, codec, bits, size)| {
        Check::new(name, move |gpu| check(gpu, codec, bits, size))
    });
    landing.iter().map(|of| of()).chain(decodes).collect()
}

/// Decodes the streams of `codec` at `bits` bits and of `width` by `height` in every way (the
/// module doc).
fn check(gpu: &Gpu, codec: u32, bits: u32, (width, height): (u32, u32)) -> Answer {
    let video = (gpu.video()).ok_or("the library has no hardware video on this GPU")?;
    // The ways the arm has: a session's, and an arm64 guest's.
    let decodes = |c: &RgfxVideoCodecCaps| {
        let ten_bit = bits <= 8 || c.profiles & RGFX_VIDEO_HEVC_MAIN_10 != 0;
        c.codec == codec && c.direction == RGFX_VIDEO_DECODE && ten_bit
    };
    // A stream the host refuses every guest (`vaapi::main10_flags`) is not checked.
    let odd = |side: u32| side.div_ceil(16) % 2 == 1;
    let declined = |c: &RgfxVideoCodecCaps| {
        video.decode_caps(c).flags & RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE != 0
    };
    if bits > 8
        && odd(width)
        && odd(height)
        && video.caps().iter().filter(|c| decodes(c)).any(declined)
    {
        return Err(
            "a VM is given no 10-bit HEVC of this size here, as the driver decodes it wrong".into(),
        );
    }
    // VideoToolbox's arm lists what it decodes and has no session: an arm64 guest's way alone.
    let session =
        video.caps().iter().any(decodes) && video.session(codec, RGFX_VIDEO_DECODE).is_some();
    let mut ways: Vec<(&str, Way)> = Vec::new();
    if session && lands_in_surfaces(&video) {
        ways.push(("the surface", surface));
    }
    if session {
        ways.extend([("a buffer", buffer as Way), ("the pages", pages)]);
    }
    if video.guest_decoder(codec).is_some() {
        ways.push(("a lent surface", lent));
    }
    if ways.is_empty() {
        return Err("the GPU's decoder takes no such stream".into());
    }
    let mut reads = Vec::new();
    let samples: [(&str, Sample); 2] = [("varied", sample), ("flat", flat_sample)];
    for (name, of) in samples {
        let stream = if codec == RGFX_VIDEO_CODEC_H264 {
            h264_of(width, height, of)
        } else {
            hevc_of(width, height, bits, of)
        };
        let pictures = Pictures { name, stream, of };
        for &(way, read) in &ways {
            match read(gpu, &video, codec, &pictures) {
                Ok(read) => reads.extend(read),
                Err(why) => reads.push(Read {
                    way: format!("{name} in {way}"),
                    words: Err(why),
                }),
            }
        }
    }
    Ok(reads)
}

/// A way a stream's pictures are landed and read.
type Way = fn(&Gpu, &Video, u32, &Pictures) -> Answer;

/// A stream, and what its pictures are.
struct Pictures {
    name: &'static str,
    stream: Stream,
    of: Sample,
}

impl Pictures {
    /// The bytes of a sample.
    fn sample_bytes(&self) -> u64 {
        if self.stream.bit_depth > 8 { 2 } else { 1 }
    }

    /// The samples of plane `plane` as a surface holds them, 10-bit ones in their words' high
    /// bits, each row's in order: the luma's, or the chroma's in pairs.
    fn plane(&self, plane: usize) -> Vec<u16> {
        let bits = self.stream.bit_depth;
        let shift = if bits > 8 { 16 - bits } else { 0 };
        let of = |plane, x, y| (self.of)(plane, x, y, bits) << shift;
        let rows = |height, row: &dyn Fn(u32) -> Vec<u16>| (0..height).flat_map(row).collect();
        if plane == 0 {
            rows(self.stream.height, &|y| {
                (0..self.stream.width).map(|x| of(0, x, y)).collect()
            })
        } else {
            rows(self.stream.height / 2, &|y| {
                (0..self.stream.width / 2)
                    .flat_map(|x| [of(1, x, y), of(2, x, y)])
                    .collect()
            })
        }
    }

    /// Both planes' samples as their bytes' words: what a copy of the picture holds.
    fn copied(&self) -> Vec<u32> {
        let samples = [self.plane(0), self.plane(1)].concat();
        let bytes: Vec<u8> = if self.sample_bytes() == 2 {
            samples.iter().flat_map(|of| of.to_le_bytes()).collect()
        } else {
            (samples.iter())
                .map(|&of| u8::try_from(of).unwrap_or(u8::MAX))
                .collect()
        };
        words_of(&bytes)
    }

    /// Both planes' texels as the shader answers them (`texture_codes`).
    fn sampled(&self) -> Vec<u32> {
        let alpha = if self.sample_bytes() == 2 {
            0xffff
        } else {
            0xff
        } << 16;
        let luma = self.plane(0);
        let luma = luma.iter().flat_map(|&y| [u32::from(y), alpha]);
        let chroma = self.plane(1);
        let chroma = chroma.chunks(2).flat_map(|pair| {
            let of = |at| pair.get(at).copied().map_or(0, u32::from);
            [of(0) | of(1) << 16, alpha]
        });
        luma.chain(chroma).collect()
    }

    /// The access unit of picture `n`, and the parameter sets that come before it.
    fn unit(&self, n: usize) -> (&[u8], &[u8]) {
        let unit = self.stream.units.get(n).map_or(&[][..], Vec::as_slice);
        if n == 0 {
            unit.split_at_checked(self.stream.parameter_sets)
                .unwrap_or_default()
        } else {
            (&[], unit)
        }
    }

    /// The name of picture `n` read by `way`.
    fn way(&self, n: usize, way: &str) -> String {
        format!("{} {way}, picture {}", self.name, n + 1)
    }
}

/// Where an output's planes lie in its memory: the bytes from a row to the next, the chroma
/// plane's first byte, and its bytes.
#[derive(Clone, Copy)]
struct Laid {
    pitch: u64,
    chroma: u64,
    bytes: u64,
}

impl Laid {
    fn new(pictures: &Pictures) -> Laid {
        let row = u64::from(pictures.stream.width) * pictures.sample_bytes();
        let pitch = row.next_multiple_of(ALIGNMENT);
        let rows = u64::from(pictures.stream.height);
        let chroma = pitch * rows.next_multiple_of(CODED_ROWS[0]);
        let bytes = chroma + pitch * (rows / 2).next_multiple_of(CODED_ROWS[1]);
        Laid {
            pitch,
            chroma,
            bytes,
        }
    }

    /// The picture's bytes in `bytes`, an output's, without what lies around its planes, as words.
    fn picture(&self, pictures: &Pictures, bytes: &[u8]) -> Vec<u32> {
        let at = |of: u64| usize::try_from(of).unwrap_or(usize::MAX);
        let row = at(u64::from(pictures.stream.width) * pictures.sample_bytes());
        let plane = |first: u64, rows: u32| {
            let plane = bytes.get(at(first)..).unwrap_or(&[]);
            let rows = plane
                .chunks(at(self.pitch).max(1))
                .take(at(u64::from(rows)));
            rows.flat_map(|of| of.iter().take(row).copied())
                .collect::<Vec<u8>>()
        };
        words_of(
            &[
                plane(0, pictures.stream.height),
                plane(self.chroma, pictures.stream.height / 2),
            ]
            .concat(),
        )
    }
}

/// Plane `plane` of a decode's output in `buffer`, laid out as `laid`.
fn video_plane<'a>(
    pictures: &Pictures,
    (buffer, laid): (&'a Buffer, Laid),
    plane: u32,
    cached: bool,
) -> VideoPlane<'a, RtPlatform> {
    VideoPlane {
        buffer,
        offset: if plane == 0 { 0 } else { laid.chroma },
        bytes_per_row: laid.pitch,
        row_bytes: u64::from(pictures.stream.width) * pictures.sample_bytes(),
        width: u64::from(pictures.stream.width >> plane),
        height: u64::from(pictures.stream.height >> plane),
        cached,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    }
}

/// Decodes the stream on a session of `video`'s, each picture into the planes `planes` answers,
/// and reads those of [`READ`] with `read`, whose picture's number it is given.
fn decoded<'a>(
    gpu: &Gpu,
    (video, codec): (&Video, u32),
    pictures: &Pictures,
    planes: impl Fn() -> [VideoPlane<'a, RtPlatform>; 2],
    mut read: impl FnMut(usize) -> Result<(), NoWords>,
) -> Result<(), NoWords> {
    let session = (video.session(codec, RGFX_VIDEO_DECODE))
        .ok_or("the video arm has no session of the codec")?;
    for n in 0..=READ[1] {
        let (sets, unit) = pictures.unit(n);
        if !sets.is_empty() {
            (session.parameter_sets(sets))
                .map_err(|e| NoWords::Failed(format!("the stream's parameter sets: {e:?}")))?;
        }
        let bitstream = gpu.bytes(unit)?;
        let [luma, chroma] = planes();
        let done = session.decode(&VideoDecode {
            bitstream: &bitstream,
            offset: 0,
            size: bitstream.length(),
            luma,
            chroma,
            output_rows: 0,
            uses: None,
        });
        let failed = |why: String| NoWords::Failed(format!("picture {}: {why}", n + 1));
        let done = done.map_err(|e| failed(format!("{e:?}")))?;
        let EventRef::Shared(event) = session.event() else {
            return Err("the session's event is no shared one".into());
        };
        if !event.wait_until_signaled_value(done.value, DECODE_MS) {
            return Err(failed(format!("not decoded after {DECODE_MS} ms")));
        }
        if done.skipped || done.landed.is_some_and(|landed| landed.failed()) {
            return Err(failed("it did not land".to_owned()));
        }
        if READ.contains(&n) {
            read(n)?;
        }
    }
    Ok(())
}

/// The handle an output's memory is shared with `video`'s hardware through, where it takes one.
fn handle(video: &Video) -> Option<SurfaceHandle> {
    if video.imports_device_caches() != CacheImports::None {
        Some(SurfaceHandle::Opaque)
    } else if video.writes_into_device_caches() {
        Some(SurfaceHandle::DmaBuf)
    } else {
        None
    }
}

/// Whether `video`'s pictures land in a cache's surface: not where the GPU reads one wrong that the
/// hardware wrote (`video_landing_check`).
fn lands_in_surfaces(video: &Video) -> bool {
    handle(video).is_some() && video.imports_device_caches() != CacheImports::Buffers
}

/// What the GPU reads of the bytes NVIDIA's hardware writes into memory it shares: the check the
/// library makes itself before a VM's first picture, which then lands clear of what is wrong.
#[cfg(any(target_os = "linux", windows))]
fn landing(gpu: &Gpu) -> Answer {
    let found = crate::graphics::video_landing_check(&gpu.platform, &gpu.device)?;
    let words = match found.right {
        true => Ok(super::Words::default()),
        false => Err(NoWords::Wrong(found.line)),
    };
    Ok(vec![Read {
        way: String::new(),
        words,
    }])
}

/// Into an exported surface, whose planes are sampled and copied out.
fn surface(gpu: &Gpu, video: &Video, codec: u32, pictures: &Pictures) -> Answer {
    let handle = handle(video).ok_or("this arm lands no picture there")?;
    let formats: [u64; 2] = if pictures.sample_bytes() == 2 {
        // R16Unorm and RG16Unorm, or R8Unorm and RG8Unorm.
        [20, 60]
    } else {
        [10, 30]
    };
    let plane = |plane: usize, shift: u32| {
        let height = u64::from(pictures.stream.height >> shift);
        let coded = height.next_multiple_of(CODED_ROWS[plane]);
        SurfacePlaneDesc {
            pixel_format: formats[plane],
            width: u64::from(pictures.stream.width >> shift),
            height,
            usage: PLANE_USAGE,
            rows_below: u32::try_from(coded - height).unwrap_or(0),
        }
    };
    let made = (gpu.device)
        .new_exported_surface(&SurfaceDesc {
            handle,
            pitch_multiple: match handle {
                SurfaceHandle::DmaBuf => ALIGNMENT,
                SurfaceHandle::Opaque => 1,
            },
            start_multiple: ALIGNMENT,
            planes: &[plane(0, 0), plane(1, 1)],
        })
        .ok_or("the GPU shares no such surface")?;
    let form = if made.memory.in_place() {
        ""
    } else {
        " (a copy)"
    };
    let life = MemoryLife::new();
    let laid = Laid::new(pictures);
    // The cache's own buffer, which the picture leaves as it is.
    let beside = private(gpu, laid.bytes)?;
    let target = |n: usize| {
        let (texture, at) = (made.planes.get(n)?, made.memory.layout().get(n)?);
        Some(SurfaceTarget {
            memory: Arc::clone(&made.memory),
            identity: life.identity(),
            texture: reims_vgpu_vulkan::core::platform::Handle::clone_ref(texture),
            offset: at.offset,
            bytes_per_row: at.row_pitch,
            rows: u64::from(pictures.stream.height >> n).next_multiple_of(CODED_ROWS[n]),
            zeros: false,
        })
    };
    let [Some(luma), Some(chroma)] = [&made.planes.first(), &made.planes.get(1)] else {
        return Err("the GPU's surface has no two planes".into());
    };
    // What a kernel binds of a plane is a view of it, as for a guest's draws.
    let view = |plane: &Texture, format| {
        (plane.new_texture_view_for(gpu.by(), format))
            .ok_or("the GPU makes no view of a surface's plane")
    };
    let views = [view(luma, formats[0])?, view(chroma, formats[1])?];
    let planes = || {
        [0u32, 1].map(|n| VideoPlane {
            cache: Some(life.identity()),
            surface: target(usize::try_from(n).unwrap_or(0)),
            ..video_plane(pictures, (&beside, laid), n, true)
        })
    };
    let mut reads = Vec::new();
    decoded(gpu, (video, codec), pictures, planes, |n| {
        let sampled = sample_planes(gpu, pictures, [&views[0], &views[1]])?;
        let way = pictures.way(n, &format!("in the surface{form}, sampled"));
        reads.push(Read::new(way, pictures.sampled(), sampled));
        let out = gpu.shared(usize::try_from(laid.bytes).unwrap_or(0))?;
        let origin = MtlOrigin::new(0, 0, 0);
        let copy = |texture, (shift, at): (u32, u64)| {
            let (width, height) = (
                u64::from(pictures.stream.width >> shift),
                u64::from(pictures.stream.height >> shift),
            );
            let to = (&out, at, laid.pitch, laid.pitch * height);
            copy_out(texture, (0, origin), (width, height), to)
        };
        gpu.run(|cb| gpu.blit(cb, vec![copy(luma, (0, 0)), copy(chroma, (1, laid.chroma))]))?;
        let got = laid.picture(pictures, &gpu.read_bytes(&out, usize::MAX));
        let way = pictures.way(n, &format!("in the surface{form}, copied out"));
        reads.push(Read::new(way, pictures.copied(), got));
        Ok(())
    })?;
    Ok(reads)
}

/// A Private buffer of `bytes` bytes.
fn private(gpu: &Gpu, bytes: u64) -> Result<Buffer, NoWords> {
    (gpu.device.new_buffer_of_length(bytes, PRIVATE))
        .ok_or_else(|| "the GPU refused a buffer".into())
}

/// The texels of the two planes as a kernel samples them (`texture_codes`).
fn sample_planes(
    gpu: &Gpu,
    pictures: &Pictures,
    planes: [&Texture; 2],
) -> Result<Vec<u32>, NoWords> {
    let scale: f32 = if pictures.sample_bytes() == 2 {
        65535.0
    } else {
        255.0
    };
    let mut read = Vec::new();
    for (shift, texture) in (0u32..).zip(planes) {
        let (width, height) = (
            pictures.stream.width >> shift,
            pictures.stream.height >> shift,
        );
        let codes = gpu.words(&[[scale.to_bits(); 4], [width, 0, 0, 0]].concat())?;
        let words = usize::try_from(width * height * 2).unwrap_or(0);
        let out = gpu.shared(words * 4)?;
        let bound = Bound {
            buffers: &[(0, &out), (1, &codes)],
            textures: &[(0, texture)],
            ..Bound::default()
        };
        let threads = MtlSize::new(u64::from(width), u64::from(height), 1);
        gpu.run_kernel("texture_codes", &bound, (threads, MtlSize::new(8, 8, 1)))?;
        read.extend(gpu.read(&out, words));
    }
    Ok(read)
}

/// Into a device cache's buffer, copied out.
fn buffer(gpu: &Gpu, video: &Video, codec: u32, pictures: &Pictures) -> Answer {
    let laid = Laid::new(pictures);
    let life = MemoryLife::new();
    let shared = handle(video).and_then(|handle| {
        (gpu.device).new_exportable_buffer_of_length(laid.bytes, PRIVATE, Some(0), handle, false)
    });
    let cache = shared.is_some().then(|| life.identity());
    let output = match shared {
        Some(shared) => shared,
        None => private(gpu, laid.bytes)?,
    };
    let planes = || {
        [0, 1].map(|n| VideoPlane {
            cache: cache.clone(),
            ..video_plane(pictures, (&output, laid), n, true)
        })
    };
    let mut reads = Vec::new();
    decoded(gpu, (video, codec), pictures, planes, |n| {
        let out = gpu.shared(usize::try_from(laid.bytes).unwrap_or(0))?;
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&output),
            source_offset: 0,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: laid.bytes,
        };
        gpu.run(|cb| gpu.blit(cb, vec![copy]))?;
        let got = laid.picture(pictures, &gpu.read_bytes(&out, usize::MAX));
        let way = pictures.way(n, "in a buffer");
        reads.push(Read::new(way, pictures.copied(), got));
        Ok(())
    })?;
    Ok(reads)
}

/// A surface's pages in host memory, and the device's buffer over them.
struct Pages {
    region: Arc<Region>,
    memory: Arc<RegionMemory>,
    buffer: Buffer,
    _life: MemoryLife,
}

impl Pages {
    fn new(gpu: &Gpu, laid: Laid) -> Result<Pages, NoWords> {
        let page = gpu.platform.vm().page_size();
        let bytes = laid.bytes.next_multiple_of(page);
        let length = usize::try_from(bytes).unwrap_or(0);
        let region = (gpu.platform.graphics_region(length, 0))
            .or_else(|| Region::new(length))
            .ok_or("the host refused the memory")?;
        let region = Arc::new(region);
        let life = MemoryLife::new();
        let memory = RegionMemory::new(&region, 0, bytes, page, life.identity())
            .ok_or("the host refused the memory")?;
        // SAFETY: the region's bytes, mapped while the region lives, which the deallocator holds.
        let range = unsafe {
            let first = reims_vgpu_vulkan::core::host::HostPtr::from_ptr(region.base());
            HostRange::new(first, bytes)
        };
        let hold = Arc::clone(&region);
        let buffer = (gpu.device)
            .new_buffer_over_host_memory(range, 0, Some(Box::new(move || drop(hold))))
            .ok_or("the GPU takes no host memory in place")?;
        Ok(Pages {
            region,
            memory: Arc::new(memory),
            buffer,
            _life: life,
        })
    }

    /// The bytes there, no work on them in flight.
    fn bytes(&self) -> Vec<u8> {
        let length = usize::try_from(self.buffer.length()).unwrap_or(0);
        // SAFETY: the region's own bytes, which the last decode, waited for, finished writing.
        unsafe { std::slice::from_raw_parts(self.region.base(), length) }.to_vec()
    }
}

/// Into a surface's pages in host memory.
fn pages(gpu: &Gpu, video: &Video, codec: u32, pictures: &Pictures) -> Answer {
    let laid = Laid::new(pictures);
    let output = Pages::new(gpu, laid)?;
    let planes = || {
        [0, 1].map(|n| VideoPlane {
            pages: Some(PlanePages {
                memory: Arc::clone(&output.memory) as Arc<dyn DeviceMemory>,
                buffer_offset: 0,
            }),
            ..video_plane(pictures, (&output.buffer, laid), n, false)
        })
    };
    let mut reads = Vec::new();
    decoded(gpu, (video, codec), pictures, planes, |n| {
        let got = laid.picture(pictures, &output.bytes());
        let way = pictures.way(n, "in the pages");
        reads.push(Read::new(way, pictures.copied(), got));
        Ok(())
    })?;
    Ok(reads)
}

/// Into pages lent as an arm64 guest's VideoToolbox lends a surface.
fn lent(gpu: &Gpu, video: &Video, codec: u32, pictures: &Pictures) -> Answer {
    let mut decoder = (video.guest_decoder(codec)).ok_or("this arm has no decoder for them")?;
    let laid = Laid::new(pictures);
    let output = Pages::new(gpu, laid)?;
    let at = |of: u64| usize::try_from(of).unwrap_or(0);
    let plane = |plane: u32, offset| PlaneLayout {
        offset,
        bytes_per_row: at(laid.pitch),
        width: pictures.stream.width >> plane,
        height: pictures.stream.height >> plane,
    };
    let layout = SurfaceLayout {
        pixel_format: FourCc::new(if pictures.sample_bytes() == 2 {
            *b"x420"
        } else {
            *b"420v"
        }),
        width: pictures.stream.width,
        height: pictures.stream.height,
        planes: vec![plane(0, 0), plane(1, at(laid.chroma))],
        bytes_per_row: 0,
    };
    let mut reads = Vec::new();
    for n in 0..=READ[1] {
        let (sets, unit) = pictures.unit(n);
        let output_of = GuestOutput {
            layout: layout.clone(),
            memory: &*output.memory,
            buffer: decoder.lands_by_gpu().then_some(&output.buffer),
            buffer_on_ask: Some(&|| Ok(&output.buffer)),
        };
        match decoder.decode(sets, unit, &output_of, None) {
            Ok(paravirt::Decoded::Landed(_)) => {}
            Ok(other) => return Err(NoWords::Failed(format!("picture {}: {other:?}", n + 1))),
            // What the arm turns down a guest's VideoToolbox decodes itself.
            Err(VideoError::Unsupported(why)) => return Err(why.into()),
            Err(e) => return Err(NoWords::Failed(format!("picture {}: {e}", n + 1))),
        }
        if READ.contains(&n) {
            let got = laid.picture(pictures, &output.bytes());
            let way = pictures.way(n, "in a lent surface");
            reads.push(Read::new(way, pictures.copied(), got));
        }
    }
    Ok(reads)
}
