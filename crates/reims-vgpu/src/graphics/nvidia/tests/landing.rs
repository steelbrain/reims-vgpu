//! Where a decoded picture lands by each answer of the open's check
//! ([`super::super::landing_check`]), on the NVIDIA host: a session's pictures read, through the
//! platform, as NVDEC's own read back of them, whichever way they land, the answer forced; the
//! check's own answer there; and what a picture's landing costs each way.

use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::resource::ExportedSurface;
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};

use super::super::landing_check;
use super::*;
use crate::graphics::decode::{
    SurfaceTarget, VideoDecode, VideoPlane, video_planes, video_surface,
};
use crate::graphics::video_host;
use crate::platform::counted;

type Rt = RtPlatform;
type RtDevice = <Rt as Platform>::Device;
type RtBuffer = <Rt as Platform>::Buffer;

/// A stream NVENC makes of frames with flat, sloped and busy parts: its parameter sets, its access
/// units, and its pictures' size, codec and bytes a sample.
struct Clip {
    name: &'static str,
    codec: u32,
    annex_b: AnnexBCodec,
    size: (u32, u32),
    sample: usize,
    sets: Vec<u8>,
    units: Vec<Vec<u8>>,
}

/// Frame `n` of a clip: `sample`-byte samples, a quarter of its rows flat, the next a slope, the
/// next blocks and the last a texture that moves.
fn picture((width, height): (usize, usize), sample: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
    let plane = |across: usize, rows: usize, chroma: bool| {
        let mut bytes = Vec::with_capacity(across * rows * sample);
        for y in 0..rows {
            for x in 0..across {
                let v = match y * 4 / rows {
                    0 => 90 + n,
                    1 => 40 + (x / 8 + y / 4 + n) % 160,
                    2 => 30 + ((x / 32 + y / 32 + n) % 5) * 40,
                    _ => 16 + (x * 7 + y * 13 + (x * y) % 31 + n * 9) % 200,
                };
                let v = if chroma { 64 + v / 2 } else { v };
                let v = u8::try_from(v % 256).expect("a byte");
                match sample {
                    1 => bytes.push(v),
                    // Ten bits, high in the word.
                    _ => bytes.extend(((u16::from(v) << 2 | 1) << 6).to_le_bytes()),
                }
            }
        }
        bytes
    };
    (plane(width, height, false), plane(width, height / 2, true))
}

impl Clip {
    fn new(
        video: &NvidiaVideo<Rt>,
        name: &'static str,
        profile: Profile,
        size: (u32, u32),
        frames: usize,
    ) -> Self {
        let (codec, annex_b) = match profile {
            Profile::H264High => (RGFX_VIDEO_CODEC_H264, AnnexBCodec::H264),
            _ => (RGFX_VIDEO_CODEC_HEVC, AnnexBCodec::Hevc),
        };
        let sample = if profile == Profile::HevcMain10 { 2 } else { 1 };
        let mut encoder = NvencEncoder::new(video.open_gpu(), &params(profile, size.0, size.1))
            .expect("an NVENC session");
        let (width, height) = (size.0 as usize, size.1 as usize);
        let units = (0..frames)
            .map(|n| {
                let (luma, chroma) = picture((width, height), sample, n % 8);
                let packet = encoder.encode(&RawFrame {
                    luma: (&luma, width * sample),
                    chroma: (&chroma, width * sample),
                    index: n as u64,
                    force_idr: n == 0,
                });
                packet.expect("a frame NVENC takes").expect("a packet").data
            })
            .collect();
        Clip {
            name,
            codec,
            annex_b,
            size,
            sample,
            sets: encoder.sequence_parameters().to_vec(),
            units,
        }
    }

    /// Each picture as NVDEC reads it back: its two planes, their rows packed.
    fn read_back(&self, video: &NvidiaVideo<Rt>, runtime: &Arc<dyn Runtime>) -> Vec<[Vec<u8>; 2]> {
        let mut decoder = AnnexBDecoder::new(video.lease(), self.annex_b, runtime);
        decoder.parameter_sets(&self.sets).expect("the sets");
        (self.units.iter())
            .map(|unit| {
                let picture = decoder.decode(unit).expect("a decode").expect("a picture");
                let read = picture.read_back(self.size).expect("a read back");
                let [luma, chroma] = &read.planes()[..] else {
                    panic!("a 4:2:0 picture's planes");
                };
                [luma, chroma].map(|plane| {
                    let rows = usize::try_from(plane.rows).expect("rows");
                    let row_bytes = self.size.0 as usize * self.sample;
                    (0..rows)
                        .flat_map(|row| &plane.bytes[row * plane.bytes_per_row..][..row_bytes])
                        .copied()
                        .collect()
                })
            })
            .collect()
    }
}

/// An output of a clip's pictures in a device cache made as `lands` has it, as the caches make one.
struct Output {
    lands: CacheImports,
    /// Its rows' pitch and its planes' first bytes in `cache`.
    pitch: u64,
    at: [u64; 2],
    size: (u64, u64),
    row_bytes: u64,
    cache: RtBuffer,
    life: MemoryLife,
    surface: Option<ExportedSurface<Rt>>,
    /// A Shared buffer the planes are read into, at `at`.
    read: RtBuffer,
}

impl Output {
    fn new(device: &RtDevice, clip: &Clip, lands: CacheImports) -> Self {
        let size = (u64::from(clip.size.0), u64::from(clip.size.1));
        let row_bytes = size.0 * clip.sample as u64;
        // A pitch past the rows, as CoreVideo's often is.
        let pitch = (row_bytes + 1).next_multiple_of(256);
        let at = [0, pitch * size.1];
        let len = pitch * (size.1 + size.1 / 2);
        let cache = match lands {
            CacheImports::None => device.new_buffer_of_length(len, STORAGE_PRIVATE),
            _ => device.new_exportable_buffer_of_length(
                len,
                STORAGE_PRIVATE,
                Some(0),
                SurfaceHandle::Opaque,
                false,
            ),
        };
        let surface = (lands == CacheImports::Surfaces).then(|| {
            let planes = video_planes(clip.sample as u64, [size, (size.0 / 2, size.1 / 2)])
                .expect("the planes");
            let desc = video_surface(SurfaceHandle::Opaque, &planes);
            device.new_exported_surface(&desc).expect("a surface")
        });
        Output {
            lands,
            pitch,
            at,
            size,
            row_bytes,
            cache: cache.expect("the cache"),
            life: MemoryLife::new(),
            surface,
            read: device.new_buffer_of_length(len, 0).expect("a buffer"),
        }
    }

    fn plane(&self, n: usize) -> VideoPlane<'_, Rt> {
        let surface = self.surface.as_ref().map(|made| {
            let laid = made.memory.layout()[n];
            SurfaceTarget {
                memory: Arc::clone(&made.memory),
                identity: self.life.identity(),
                texture: made.planes[n].clone_ref(),
                offset: laid.offset,
                bytes_per_row: laid.row_pitch,
                rows: self.size.1 >> n,
                zeros: false,
            }
        });
        VideoPlane {
            buffer: &self.cache,
            offset: self.at[n],
            bytes_per_row: self.pitch,
            row_bytes: self.row_bytes,
            width: self.size.0 >> n,
            height: self.size.1 >> n,
            cached: true,
            pages: None,
            cache: (self.lands != CacheImports::None).then(|| self.life.identity()),
            image: None,
            surface,
            #[cfg(windows)]
            drawn: None,
        }
    }

    /// The bytes of plane `n` as the platform's GPU reads them, its rows packed.
    fn read(&self, queue: &<Rt as Platform>::CommandQueue, n: usize) -> Vec<u8> {
        let rows = self.size.1 >> n;
        let cb = queue.command_buffer().expect("a command buffer");
        let blit = cb.blit_encoder().expect("a blit encoder");
        blit.encode(match &self.surface {
            Some(surface) => BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&surface.planes[n]),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(self.size.0 >> n, rows, 1),
                destination_buffer: Some(&self.read),
                destination_offset: self.at[n],
                destination_bytes_per_row: self.pitch,
                destination_bytes_per_image: self.pitch * rows,
                options: None,
            },
            None => BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&self.cache),
                source_offset: self.at[n],
                destination_buffer: Some(&self.read),
                destination_offset: self.at[n],
                size: self.pitch * (rows - 1) + self.row_bytes,
            },
        })
        .go_on();
        blit.encode(BlitCmd::EndEncoding).go_on();
        cb.commit().expect("its commit");
        cb.wait_until_completed();
        assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
        let at = |n: u64| usize::try_from(n).expect("a size");
        // SAFETY: the Shared buffer's bytes, which the copy above finished writing.
        let bytes = unsafe {
            let first = self.read.contents().as_ptr::<u8>();
            std::slice::from_raw_parts(first, at(self.read.length()))
        };
        (0..rows)
            .flat_map(|row| &bytes[at(self.at[n] + row * self.pitch)..][..at(self.row_bytes)])
            .copied()
            .collect()
    }
}

/// Decodes `clip` in a session of `video`'s into each of `outputs` in turn, waits for each
/// picture's landing and calls `landed` with its number and output.
fn play(
    device: &RtDevice,
    video: &Shared<Rt>,
    clip: &Clip,
    outputs: &[Output],
    mut landed: impl FnMut(usize, &Output),
) {
    let session = (video.session(clip.codec, RGFX_VIDEO_DECODE)).expect("a decode session");
    session.parameter_sets(&clip.sets).expect("the sets");
    for (n, unit) in clip.units.iter().enumerate() {
        let bitstream = device
            .new_buffer_of_length(unit.len() as u64, 0)
            .expect("a buffer");
        // SAFETY: the Shared buffer's `unit.len()` bytes, which no work reaches yet.
        unsafe {
            let to = bitstream.contents().as_ptr::<u8>();
            std::ptr::copy_nonoverlapping(unit.as_ptr(), to, unit.len());
        }
        let output = &outputs[n % outputs.len()];
        let decoded = session.decode(&VideoDecode {
            bitstream: &bitstream,
            offset: 0,
            size: unit.len() as u64,
            luma: output.plane(0),
            chroma: output.plane(1),
            output_rows: 0,
            uses: None,
        });
        let value = decoded.expect("a decode").value;
        let EventRef::Shared(event) = session.event() else {
            panic!("a session's shared event");
        };
        assert!(
            event.wait_until_signaled_value(value, 10_000),
            "picture {n}"
        );
        landed(n, output);
    }
}

/// The arm on the tested GPU, whatever its check answered, landing pictures as `lands` says.
fn landing_in(device: &RtDevice, runtime: &Arc<dyn Runtime>, lands: CacheImports) -> Shared<Rt> {
    let gpu = super::super::super::video_choice::rt_nvidia_gpu(device);
    let mut video = NvidiaVideo::<Rt>::new(device, gpu, runtime).expect("NVDEC on the GPU");
    let imports = || Arc::new(DeviceImports::new(runtime, "a test's caches", MOST_IMPORTS));
    video.imports = (lands != CacheImports::None).then(imports);
    video.lands = lands;
    Shared(Arc::new(video))
}

/// The code a picture lands under where `lands` says.
fn code(lands: CacheImports, in_place: bool) -> &'static str {
    match (lands, in_place) {
        (CacheImports::None, _) => "video-pictures-landed-staged",
        (CacheImports::Buffers, _) => "video-pictures-landed-cache-buffer",
        (CacheImports::Surfaces, true) => "video-pictures-landed-surface",
        (CacheImports::Surfaces, false) => "video-pictures-landed-surface-copied",
    }
}

/// Every picture of a session lands with every sample NVDEC's read back of it has, whichever
/// answer the check gives: in the caches' surfaces, in their buffers, and, where the device is
/// not to read what CUDA writes into its memory, through the host's pages, which the hardware
/// writes and the GPU copies into the cache, none by the CPU. H.264 and HEVC at 8 bits, HEVC at 10,
/// and HEVC of 512 by 512, a HEIC image's tile.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn each_way_a_picture_lands_reads_as_nvdecs_read_back() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let queue = device.new_command_queue().expect("a command queue");
        for lands in [
            CacheImports::None,
            CacheImports::Buffers,
            CacheImports::Surfaces,
        ] {
            let video = landing_in(&device, &runtime, lands);
            for (name, profile, size) in [
                ("H.264", Profile::H264High, (1920, 1080)),
                ("HEVC", Profile::HevcMain, (1920, 1080)),
                ("HEVC at 10 bits", Profile::HevcMain10, (1920, 1080)),
                ("a tile", Profile::HevcMain, (512, 512)),
                ("4K at 10 bits", Profile::HevcMain10, (3840, 2160)),
            ] {
                let clip = Clip::new(&video.0, name, profile, size, 8);
                let expected = clip.read_back(&video.0, &runtime);
                let outputs = [0, 1, 2].map(|_| Output::new(&device, &clip, lands));
                let in_place =
                    (outputs[0].surface.as_ref()).is_none_or(|made| made.memory.in_place());
                let code = code(lands, in_place);
                let before = counted(code);
                play(&device, &video, &clip, &outputs, |n, output| {
                    for (plane, expected) in expected[n].iter().enumerate() {
                        let read = output.read(&queue, plane);
                        assert_eq!(read.len(), expected.len());
                        let wrong = read.iter().zip(expected).filter(|(a, b)| a != b).count();
                        assert_eq!(wrong, 0, "{} {n}, plane {plane}, {lands}", clip.name);
                    }
                });
                assert_eq!(counted(code) - before, 8, "{} landed {lands}", clip.name);
                eprintln!("{}: 8 pictures landed {lands} ({code})", clip.name);
            }
        }
    });
}

/// On the tested GPU, whose driver reads right what CUDA writes, the check says so, pictures land in
/// the caches' surfaces as they did before it, and it takes a few milliseconds; and again and again,
/// it leaves nothing allocated.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_check_finds_the_tested_drivers_reads_right() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let facts = super::super::super::video_choice::rt_nvidia_gpu(&device);
        for n in 0..20 {
            let check = check_landing::<Rt>(&device, &facts, &runtime).expect("a check");
            if n < 3 {
                eprintln!("{check}");
            }
            assert_eq!(
                check.reads,
                landing_check::Reads {
                    image: Read::Right,
                    buffer: Read::Right,
                    cuda: Read::Right,
                }
            );
        }
        let video = NvidiaVideo::<Rt>::new(&device, facts, &runtime).expect("NVDEC");
        assert_eq!(video.lands, CacheImports::Surfaces);
    });
}

/// What a picture takes from its decode's take to its landing, each way, at 1080p and 4K: printed,
/// for docs/video/nvidia.md. The CPU's copy is the way pictures took before the staging pages.
#[test]
#[ignore = "a timing run: run alone on the NVIDIA host"]
fn time_each_way_a_picture_lands() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        for (name, profile, size) in [
            ("1080p NV12", Profile::HevcMain, (1920, 1080)),
            ("4K NV12", Profile::HevcMain, (3840, 2160)),
            ("4K P010", Profile::HevcMain10, (3840, 2160)),
        ] {
            let any = landing_in(&device, &runtime, CacheImports::None);
            let clip = Clip::new(&any.0, name, profile, size, 120);
            // Each way twice, one after the other, so that a drift of the clocks shows.
            for _ in 0..2 {
                for (lands, by_cpu) in [
                    (CacheImports::Surfaces, false),
                    (CacheImports::Buffers, false),
                    (CacheImports::None, false),
                    (CacheImports::None, true),
                ] {
                    video_host::REFUSE_PAGES.store(by_cpu, Ordering::SeqCst);
                    let video = landing_in(&device, &runtime, lands);
                    let outputs = [0, 1, 2].map(|_| Output::new(&device, &clip, lands));
                    let mut took = Vec::new();
                    let mut last = runtime.now();
                    play(&device, &video, &clip, &outputs, |_, _| {
                        took.push(runtime.elapsed_since(last));
                        last = runtime.now();
                    });
                    // Past the first pictures, which open the decoder and make the imports.
                    let mut took = took.split_off(20);
                    took.sort();
                    let ms = |at: usize| took[at].as_secs_f64() * 1e3;
                    let way = if by_cpu {
                        "by the CPU's copy"
                    } else {
                        "by the GPU"
                    };
                    eprintln!(
                        "{name}, landed {lands}, {way}: {:.2} ms at the median, {:.2} ms at the \
                         95th of 100",
                        ms(took.len() / 2),
                        ms(took.len() * 95 / 100)
                    );
                }
            }
            video_host::REFUSE_PAGES.store(false, Ordering::SeqCst);
        }
    });
}
