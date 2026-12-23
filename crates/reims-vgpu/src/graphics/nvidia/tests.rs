//! The NVIDIA arm on the NVIDIA host: a picture written by a copy within the GPU into a device
//! cache CUDA imported reads, through the runtime, as NVDEC's own read back of it; and
//! VideoToolbox's decoders of the arm land each picture in a lent surface's pages as NVDEC reads
//! it back. Off it: the CPU's copy of a picture read back into a surface's planes, and what a
//! VideoToolbox decoder sees of NVIDIA's errors.

use std::alloc::Layout;
use std::panic::Location;
use std::ptr::NonNull;
use std::sync::Arc;

use reims_vgpu_video::core::backend::{Chroma, PixelFormat};
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryLife};
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::{ExitStep, MonoTime, Rings, TimedOut};
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceError, SurfaceLayout};
use reims_vgpu_video::core::sync::{Condvar, MutexGuard};
use reims_vgpu_video::nvidia::{
    EncodeParams, EncodeProfile, EncodeRateControl, NvencEncoder, RawFrame, Tuning,
};
use reims_vgpu_video::paravirt::TileRegion;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;

use super::*;
use crate::graphics::video_choice::tested_gpu::Arm;
use crate::graphics::vt::region_layout;

/// What the GPU's copies must leave as it was: the bytes past each row.
const UNTOUCHED: u8 = 0xee;

/// A picture the GPU's gather wrote into the surface, as a decode answers it.
const GPU: Decoded = Decoded::Landed(LandedBy::Gpu);

/// A picture the CPU copied into the surface, as a decode answers it.
const CPU: Decoded = Decoded::Landed(LandedBy::Cpu);

/// A 1080p frame of NV12 that changes with `n`: the luma a ramp, the chroma a slower one.
fn frame(width: usize, height: usize, n: u64) -> (Vec<u8>, Vec<u8>) {
    let shift = usize::try_from(n).expect("a frame number") * 7;
    let luma = (0..width * height)
        .map(|i| u8::try_from((i % width + i / width + shift) % 256).expect("a byte"))
        .collect();
    let chroma = (0..width * height / 2)
        .map(|i| u8::try_from((i % width / 4 + i / width + shift) % 256).expect("a byte"))
        .collect();
    (luma, chroma)
}

/// NVENC's settings for `profile` at `width` by `height`: constant QP, low latency, no B-frames.
fn params(profile: EncodeProfile, width: u32, height: u32) -> EncodeParams {
    EncodeParams {
        profile,
        width,
        height,
        frame_rate: (30, 1),
        rate_control: EncodeRateControl::ConstantQp {
            intra: 22,
            predicted: 24,
            bidirectional: 26,
        },
        buffer_milliseconds: 1000,
        gop_length: Some(30),
        b_frames: 0,
        coding_order: false,
        level: None,
        cabac: None,
        full_range: false,
        colour: None,
        display_aspect: None,
        preset: 4,
        tuning: Tuning::LowLatency,
    }
}

/// Copies `length` bytes of `from` into `to` on `queue`, and waits for the copy.
fn copy<P: Platform>(queue: &P::CommandQueue, from: &P::Buffer, to: &P::Buffer, length: u64) {
    let cb = (queue.command_buffer(OnFault::Return))
        .expect("no raise")
        .expect("a command buffer");
    let blit = (cb.blit_encoder(OnFault::Return))
        .expect("no raise")
        .expect("a blit encoder");
    let copy = BlitCmd::CopyBufferToBuffer {
        source_buffer: Some(from),
        source_offset: 0,
        destination_buffer: Some(to),
        destination_offset: 0,
        size: length,
    };
    blit.encode(OnFault::Return, copy)
        .expect("the copy")
        .go_on();
    blit.encode(OnFault::Return, BlitCmd::EndEncoding)
        .expect("its end")
        .go_on();
    cb.commit(OnFault::Return).expect("its commit");
    cb.wait_until_completed(OnFault::Return).expect("its wait");
    assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
}

/// As [`a_picture_lands_in_an_imported_device_cache_as_it_reads_back`], on the rt platform: its
/// exportable buffers are blocks of their own, exported as opaque fds, which CUDA imports, and
/// the acquire is rt's (`rt_platform::export`).
/// The rt device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_picture_lands_in_an_imported_rt_cache_as_it_reads_back() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVDEC on the device's GPU");
        lands_in_an_imported_device_cache(&device, &video, &runtime);
    });
}

/// On the rt platform the guest's caps name each codec NVDEC decodes on the GPU, with the
/// profiles it decodes, then each NVENC encodes, as on the Vulkan platform (the input released
/// to CUDA after each frame's copy, `encode::fill`), and no other; VideoToolbox's encoders are
/// NVENC's. They say each picture lands in the device's caches, as every cache on rt is a
/// shape's (`video_caps`), and the arm imports the device's exportable caches, rt's exported
/// blocks, to write them in.
/// The rt device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_rt_platforms_caps_name_what_nvdec_decodes_and_nvenc_encodes() {
    use reims_vgpu_graphics::wire::RGFX_VIDEO_CAPS_OUTPUT_CACHED;
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let nvdec = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
            .expect("NVDEC on the device's GPU");
        let decodes = |codec, bit_depth| supported(&nvdec.gpu, codec, bit_depth).is_some();
        let mut expected = Vec::new();
        if decodes(NvdecCodec::H264, 8) {
            expected.push((RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH));
        }
        let hevc_profiles = (if decodes(NvdecCodec::Hevc, 8) {
            RGFX_VIDEO_HEVC_MAIN
        } else {
            0
        }) | (if decodes(NvdecCodec::Hevc, 10) {
            RGFX_VIDEO_HEVC_MAIN_10
        } else {
            0
        });
        if hevc_profiles != 0 {
            expected.push((RGFX_VIDEO_CODEC_HEVC, hevc_profiles));
        }
        let vp9_profiles = (if decodes(NvdecCodec::Vp9, 8) {
            RGFX_VIDEO_VP9_PROFILE_0
        } else {
            0
        }) | (if decodes(NvdecCodec::Vp9, 10) {
            RGFX_VIDEO_VP9_PROFILE_2
        } else {
            0
        });
        if vp9_profiles != 0 {
            expected.push((RGFX_VIDEO_CODEC_VP9, vp9_profiles));
        }
        assert!(!expected.is_empty(), "NVDEC decodes neither codec");
        let encodes: Vec<(u32, u32)> = (nvdec.encode.iter())
            .map(|caps| (caps.codec, caps.profiles))
            .collect();
        drop(nvdec);

        let video = (crate::graphics::rt_graphics_video(&device, Arc::clone(&runtime)))
            .expect("the rt platform's video on the NVIDIA GPU");
        let shapes = <RtPlatform as crate::platform::ApiPlatform>::SURFACE_SHAPES;
        let caps = super::super::video_caps(0, shapes, &*video);
        assert_ne!(caps.flags & RGFX_VIDEO_CAPS_OUTPUT_CACHED, 0);
        assert!(video.imports_device_caches(), "CUDA imports no rt export");
        let named = &caps.codecs[..usize::try_from(caps.codec_count).expect("a count")];
        assert_eq!(named.len(), expected.len() + encodes.len(), "{named:?}");
        let (decodes, encoded) = named.split_at(expected.len());
        for (caps, (codec, profiles)) in decodes.iter().zip(&expected) {
            assert_eq!((caps.codec, caps.direction), (*codec, RGFX_VIDEO_DECODE));
            assert_eq!(caps.profiles & profiles, *profiles, "codec {codec:#x}");
            if *codec != RGFX_VIDEO_CODEC_H264 {
                assert_eq!(caps.profiles, *profiles, "codec {codec:#x}'s profiles");
            }
        }
        for (caps, (codec, profiles)) in encoded.iter().zip(&encodes) {
            assert_eq!((caps.codec, caps.direction), (*codec, RGFX_VIDEO_ENCODE));
            assert_eq!(caps.profiles, *profiles, "codec {codec:#x}");
        }
        assert_eq!(
            video.guest_encoders().len(),
            encodes.len(),
            "VideoToolbox's encoders"
        );
        assert!(video.guest_decodes());
    });
}

/// The body of the imported cache's tests, on `P`'s `device`, NVDEC's arm on it `video`: each
/// picture, a 1080-row crop of a 1088-row coded one, lands with its coded rows below the crop,
/// as the read back has them, where the planes hold them (`take_rows`), as a Mac's decoder
/// writes its coded picture into its surface.
fn lands_in_an_imported_device_cache<P: Platform>(
    device: &P::Device,
    video: &NvidiaVideo<P>,
    runtime: &Arc<dyn Runtime>,
) {
    let imports = (video.imports.as_ref()).expect("CUDA's imports of exportable buffers");
    let (width, height, pitch) = (1920u32, 1088u32, 2048usize);
    let rows = usize::try_from(height).expect("rows");
    let luma_at = 0x20;
    let chroma_at = luma_at + pitch * rows;
    let len = u64::try_from(chroma_at + pitch * rows / 2).expect("a length");
    let aligned = Some(u64::try_from(luma_at).expect("a byte"));
    let made =
        device.new_exportable_buffer_of_length(OnFault::Return, len, STORAGE_PRIVATE, aligned);
    let cache = made.expect("no raise").expect("an exportable buffer");
    let life = MemoryLife::new();
    let imported = (imports.get_or_make(
        &life.identity(),
        0,
        || import::<P>(&cache, &video.gpu),
        || "gone".to_owned(),
    ))
    .expect("the cache's import");
    let read_back = (device.new_buffer_of_length(OnFault::Return, len, 0))
        .expect("no raise")
        .expect("a Shared buffer");
    let fill = (device.new_buffer_of_length(OnFault::Return, len, 0))
        .expect("no raise")
        .expect("a Shared buffer");
    let length = usize::try_from(len).expect("a length");
    // SAFETY: the Shared buffer's `len` bytes, which no GPU work reaches yet.
    unsafe { std::ptr::write_bytes(fill.contents().as_ptr::<u8>(), UNTOUCHED, length) };
    let queue = device.new_command_queue().expect("a command queue");
    for (profile, codec) in [
        (EncodeProfile::H264High, AnnexBCodec::H264),
        (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
    ] {
        let params = params(profile, width, 1080);
        let mut encoder =
            NvencEncoder::new(Arc::clone(&video.gpu), &params).expect("an NVENC session");
        let mut decoder = AnnexBDecoder::new(&video.gpu, codec, runtime);
        decoder
            .parameter_sets(encoder.sequence_parameters())
            .expect("the parameter sets");
        let mut pictures = 0;
        for n in 0..6 {
            let (luma, chroma) = frame(1920, 1080, n);
            let packets = (encoder.encode(&RawFrame {
                luma: (&luma, 1920),
                chroma: (&chroma, 1920),
                index: n,
                force_idr: n == 0,
            }))
            .expect("a frame NVENC takes");
            for packet in packets {
                let packet = packet.expect("a packet");
                let mut picture = (decoder.decode(&packet.data))
                    .expect("a decode")
                    .expect("a picture");
                assert_eq!(picture.crop(), (0, 0, 1920, 1080), "{codec:?} picture {n}");
                picture.take_rows(height);
                copy::<P>(&queue, &fill, &cache, len);
                let plane = |offset, rows| DevicePlane {
                    buffer: &imported,
                    offset,
                    bytes_per_row: pitch,
                    row_bytes: 1920,
                    rows,
                };
                // SAFETY: the planes lie apart in the cache, which no GPU work of the
                // runtime's reaches until the call returns.
                let written = unsafe {
                    picture.write_into_device(
                        (width, height),
                        plane(luma_at, height),
                        plane(chroma_at, height / 2),
                        Box::new(()),
                    )
                };
                written.expect("the decode").expect("the GPU's copy");
                cache.external_write_done().expect("the acquire");
                copy::<P>(&queue, &cache, &read_back, len);
                let read = picture.read_back((width, height)).expect("a read back");
                // H.264's coded picture is 1088 rows, its macroblocks' 16; HEVC's may be the
                // crop's 1080, its coding blocks' 8.
                let read_rows: Vec<u32> = read.planes().iter().map(|plane| plane.rows).collect();
                if codec == AnnexBCodec::H264 {
                    assert_eq!(
                        read_rows,
                        [1088, 544],
                        "{codec:?} picture {n}: the coded rows"
                    );
                } else {
                    assert!(
                        read_rows == [1088, 544] || read_rows == [1080, 540],
                        "{codec:?} picture {n}: {read_rows:?}"
                    );
                }
                // SAFETY: the Shared buffer's `len` bytes, which the copy above finished
                // writing.
                let bytes = unsafe {
                    std::slice::from_raw_parts(read_back.contents().as_ptr::<u8>(), length)
                };
                assert!(
                    bytes[..luma_at].iter().all(|&b| b == UNTOUCHED),
                    "{codec:?} picture {n}: the bytes before the planes"
                );
                for (read, at) in read.planes().iter().zip([luma_at, chroma_at]) {
                    assert_eq!(read.bytes_per_row, 1920);
                    for row in 0..usize::try_from(read.rows).expect("rows") {
                        let landed = &bytes[at + row * pitch..][..pitch];
                        assert_eq!(
                            &landed[..1920],
                            &read.bytes[row * 1920..][..1920],
                            "{codec:?} picture {n}, row {row} of the plane at {at}"
                        );
                        assert!(
                            landed[1920..].iter().all(|&b| b == UNTOUCHED),
                            "{codec:?} picture {n}: bytes past row {row} of the plane at {at}"
                        );
                    }
                }
                pictures += 1;
            }
        }
        assert_eq!(pictures, 6, "{codec:?}");
    }
    drop(imported);
    drop(life);
}

/// A runtime that records the name of each thread it starts, over the platform's.
struct Naming {
    platform: Arc<dyn Runtime>,
    started: Mutex<Vec<&'static str>>,
}

impl Runtime for Naming {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        self.started.lock().push(name);
        self.platform.spawn(name, body)
    }

    fn now(&self) -> MonoTime {
        self.platform.now()
    }

    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        self.platform.wait_until(cv, rings, deadline)
    }

    fn sleep_until(&self, deadline: MonoTime) {
        self.platform.sleep_until(deadline);
    }

    fn exit_step_at(&self, site: &'static Location<'static>) -> Option<ExitStep> {
        self.platform.exit_step_at(site)
    }

    fn arm_exit(&self) {
        self.platform.arm_exit();
    }
}

/// The child's role in [`an_encode_first_processs_waits_run_on_the_arms_runtime`].
const ENCODE_FIRST_CHILD: &str = "RVG_TEST_NVIDIA_ENCODE_FIRST_CHILD";

/// An encode made before any decode in a process, as a guest's first use of NVIDIA's video may
/// be, waits on the runtime the arm opened with: the open hands it to the NVIDIA crate, so the
/// thread NVENC's locks are made on is the runtime's, with its exit gate. Handed by the Annex B
/// decoder alone, an encode-first process's waits ran on std's runtime, with no gate. Run in a
/// child process of its own, in which nothing made the crate's runtime before the open.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn an_encode_first_processs_waits_run_on_the_arms_runtime() {
    if std::env::var_os(ENCODE_FIRST_CHILD).is_some() {
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|_| {
            let device = platform.system_default_device().expect("an rt device");
            crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
            let naming = Arc::new(Naming {
                platform: crate::video::runtime::PlatformRuntime::of(&platform),
                started: Mutex::new(Vec::new()),
            });
            let runtime: Arc<dyn Runtime> = Arc::<Naming>::clone(&naming);
            let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
            let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime)
                .expect("NVDEC on the device's GPU");
            let params = params(EncodeProfile::H264High, 1920, 1080);
            let mut encoder =
                NvencEncoder::new(Arc::clone(&video.gpu), &params).expect("an NVENC session");
            let (luma, chroma) = frame(1920, 1080, 0);
            let packets = (encoder.encode(&RawFrame {
                luma: (&luma, 1920),
                chroma: (&chroma, 1920),
                index: 0,
                force_idr: true,
            }))
            .expect("a frame NVENC takes");
            assert!(!packets.is_empty(), "no access unit for the IDR picture");
            for packet in packets {
                packet.expect("a packet");
            }
            let started = naming.started.lock().clone();
            assert!(
                started.contains(&"reims-vgpu-video.nvenc-locks"),
                "NVENC's lock thread was not the arm's runtime's: it started {started:?}"
            );
        });
        return;
    }
    let name = "graphics::nvidia::tests::an_encode_first_processs_waits_run_on_the_arms_runtime";
    let status = std::process::Command::new(std::env::current_exe().expect("the test"))
        .args([
            "--exact",
            name,
            "--nocapture",
            "--test-threads=1",
            "--ignored",
        ])
        .env(ENCODE_FIRST_CHILD, "1")
        .status()
        .expect("a child");
    assert!(status.success(), "the child's encode: {status:?}");
}

/// The alignment of a test surface's memory: whole pages on every host's page size.
const PAGE: usize = 64 << 10;

/// Whole pages of host memory, as the view of a surface the guest lent.
struct Pages {
    first: NonNull<u8>,
    len: usize,
}

// SAFETY: the memory is the test's own allocation, which any thread may reach; the test reads it
// only once the GPU's writes into it are done.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Pages {
    fn layout(len: usize) -> Layout {
        Layout::from_size_align(len, PAGE).expect("a layout")
    }

    fn new(len: usize) -> Arc<Self> {
        // SAFETY: the layout's size is not zero.
        let at = unsafe { std::alloc::alloc(Self::layout(len)) };
        Arc::new(Self {
            first: NonNull::new(at).expect("the test's memory"),
            len,
        })
    }

    /// Sets every byte to `byte`, with no write of the GPU's in flight.
    fn fill(&self, byte: u8) {
        // SAFETY: `len` bytes allocated from `first`, which nothing borrows and the GPU does not
        // write meanwhile.
        unsafe { std::ptr::write_bytes(self.first.as_ptr(), byte, self.len) };
    }

    /// Its bytes, which nothing writes while they are borrowed: a decode's writes are done when
    /// it returns.
    fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes allocated from `first`, initialised by `fill` first, with no write
        // in flight while borrowed.
        unsafe { std::slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout, freed once, after the registration that
        // held the view went.
        unsafe { std::alloc::dealloc(self.first.as_ptr(), Self::layout(self.len)) };
    }
}

/// The pages as the host's video takes a lent surface's: their identity lives as long as this.
struct PagesMemory {
    life: MemoryLife,
    pages: Arc<Pages>,
}

impl DeviceMemory for PagesMemory {
    fn identity(&self) -> MemoryIdentity {
        self.life.identity()
    }

    fn length(&self) -> usize {
        self.pages.len
    }

    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Ok(HostView {
            first: self.pages.first,
            size: self.pages.len,
            offset: 0,
            hold: Box::new(Arc::clone(&self.pages)),
        })
    }
}

/// A `width` by `height` surface of `format` in two planes, luma at `luma_at` and chroma on the
/// next 4 KiB, each row `pitch` bytes apart: as CoreVideo lays out a pool's IOSurface.
fn surface_layout(
    format: [u8; 4],
    (width, height): (u32, u32),
    luma_at: usize,
    pitch: usize,
) -> SurfaceLayout {
    let rows = usize::try_from(height).expect("rows");
    let chroma_at = (luma_at + pitch * rows).next_multiple_of(0x1000);
    SurfaceLayout {
        pixel_format: FourCc::new(format),
        width,
        height,
        planes: vec![
            PlaneLayout {
                offset: luma_at,
                bytes_per_row: pitch,
                width,
                height,
            },
            PlaneLayout {
                offset: chroma_at,
                bytes_per_row: pitch,
                width: width / 2,
                height: height / 2,
            },
        ],
        bytes_per_row: 0,
    }
}

/// Each picture of NVENC's H.264 and HEVC lands, through a VideoToolbox decoder of the arm, in a
/// lent `420v` surface's pages at CoreVideo's pitches, its planes past the surface's first byte,
/// by the GPU into the pages registered with CUDA, with no picture copied by the CPU: at 1080p
/// with 1984-byte rows, and at 640x360 with rows of 640 bytes, the pitch radeonsi's import check
/// refuses (`graphics::vaapi`), each a pitch not a multiple of 256. Each row is as a decoder of
/// the same access units reads its picture back, and the bytes before the planes, past each row
/// and past the chroma are as they were. The arm has a decoder of each codec it decodes and of
/// no other, and a picture of 8-bit samples takes no 10-bit surface.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_videotoolbox_picture_lands_in_the_lent_surfaces_pages_as_it_reads_back() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime);
        let video = Arc::new(video.expect("NVDEC on the device's GPU"));
        let shared = Shared(Arc::clone(&video));
        assert!(shared.guest_decodes());
        assert!(shared.guest_decoder(RGFX_VIDEO_CODEC_H264).is_some());
        assert!(shared.guest_decoder(RGFX_VIDEO_CODEC_HEVC).is_some());
        assert!(
            shared.guest_decoder(0x7f).is_none(),
            "a codec NVDEC has not"
        );
        for (width, height, pitch) in [(1920u32, 1080u32, 1984usize), (640, 360, 640)] {
            let luma_at = 0x400;
            let (columns, rows) = (
                usize::try_from(width).expect("columns"),
                usize::try_from(height).expect("rows"),
            );
            let layout = surface_layout(*b"420v", (width, height), luma_at, pitch);
            let [luma, chroma] = [layout.planes[0], layout.planes[1]];
            let wide = surface_layout(*b"x420", (width, height), luma_at, 2 * pitch);
            let len = (wide.planes[1].offset + pitch * rows).next_multiple_of(PAGE);
            for (profile, codec) in [
                (EncodeProfile::H264High, AnnexBCodec::H264),
                (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
            ] {
                let at = format!("{codec:?} at {width}x{height}, {pitch}-byte rows");
                let params = params(profile, width, height);
                let mut encoder =
                    NvencEncoder::new(Arc::clone(&video.gpu), &params).expect("an NVENC session");
                let mut guest = NvGuestDecoder::<RtPlatform> {
                    decoder: AnnexBDecoder::new(&video.gpu, codec, &runtime),
                    said: Vec::new(),
                    gathers: Err("a 4:2:0 stream's".to_owned()),
                    gathered: 0,
                };
                let mut reference = AnnexBDecoder::new(&video.gpu, codec, &runtime);
                reference
                    .parameter_sets(encoder.sequence_parameters())
                    .expect("the parameter sets");
                let memory = PagesMemory {
                    life: MemoryLife::new(),
                    pages: Pages::new(len),
                };
                let output = GuestOutput {
                    layout: layout.clone(),
                    memory: &memory,
                    buffer: None,
                    buffer_on_ask: None,
                };
                let mut pictures = 0;
                for n in 0..7 {
                    let (y, uv) = frame(columns, rows, n);
                    let packets = (encoder.encode(&RawFrame {
                        luma: (&y, columns),
                        chroma: (&uv, columns),
                        index: n,
                        force_idr: n == 0,
                    }))
                    .expect("a frame NVENC takes");
                    for packet in packets {
                        let packet = packet.expect("a packet");
                        let sets: &[u8] = if pictures == 0 {
                            encoder.sequence_parameters()
                        } else {
                            &[]
                        };
                        if n == 6 {
                            let output = GuestOutput {
                                layout: wide.clone(),
                                memory: &memory,
                                buffer: None,
                                buffer_on_ask: None,
                            };
                            let refused = guest.decode(sets, &packet.data, &output);
                            let said = match &refused {
                                Err(VideoError::Unsupported(why)) => why.as_str(),
                                _ => "",
                            };
                            assert!(
                                said.contains("1-byte samples for a 'x420' surface"),
                                "{at}: an 8-bit picture in an x420 surface: {refused:?}"
                            );
                            continue;
                        }
                        memory.pages.fill(UNTOUCHED);
                        let landed = guest.decode(sets, &packet.data, &output);
                        assert!(
                            matches!(landed, Ok(Decoded::Landed(_))),
                            "{at}: picture {n}: {landed:?}"
                        );
                        let picture = (reference.decode(&packet.data))
                            .expect("a decode")
                            .expect("a picture");
                        let read = picture.read_back((width, height)).expect("a read back");
                        let bytes = memory.pages.bytes();
                        assert!(
                            bytes[..luma_at].iter().all(|&b| b == UNTOUCHED),
                            "{at}: picture {n}: the bytes before the planes"
                        );
                        for (read, plane) in read.planes().iter().zip([luma, chroma]) {
                            assert_eq!(read.bytes_per_row, columns, "{at}");
                            for row in 0..usize::try_from(read.rows).expect("rows") {
                                let first = plane.offset + row * pitch;
                                assert_eq!(
                                    &bytes[first..][..columns],
                                    &read.bytes[row * columns..][..columns],
                                    "{at}: picture {n}, row {row} of the plane at {}",
                                    plane.offset
                                );
                                assert!(
                                    bytes[first + columns..first + pitch]
                                        .iter()
                                        .all(|&b| b == UNTOUCHED),
                                    "{at}: picture {n}: bytes past row {row} of the plane at {}",
                                    plane.offset
                                );
                            }
                        }
                        let chroma_end = chroma.offset + pitch * rows / 2;
                        assert!(
                            bytes[chroma_end..].iter().all(|&b| b == UNTOUCHED),
                            "{at}: picture {n}: the bytes past the chroma"
                        );
                        pictures += 1;
                    }
                }
                assert_eq!(pictures, 6, "{at}");
                assert_eq!(
                    guest.said,
                    Vec::<String>::new(),
                    "{at}: pictures copied by the CPU"
                );
            }
        }
    });
}

/// A `format` surface of 2048x1536, luma from its first byte and chroma right after it, rows
/// 2048 samples apart, and the part of it its 512x512 tile at (512, 1024), right of the first
/// column in the bottom row, lands in ([`region_layout`]): that part and the surface's bytes.
fn bottom_row_tile(format: [u8; 4]) -> (SurfaceLayout, usize) {
    let sample = if format == *b"x420" { 2 } else { 1 };
    let pitch = 2048 * sample;
    let surface = SurfaceLayout {
        pixel_format: FourCc::new(format),
        width: 2048,
        height: 1536,
        planes: vec![
            PlaneLayout {
                offset: 0,
                bytes_per_row: pitch,
                width: 2048,
                height: 1536,
            },
            PlaneLayout {
                offset: pitch * 1536,
                bytes_per_row: pitch,
                width: 1024,
                height: 768,
            },
        ],
        bytes_per_row: 0,
    };
    let region = TileRegion {
        source_x: 0,
        source_y: 0,
        width: 512,
        height: 512,
        x: 512,
        y: 1024,
    };
    let tile = region_layout(&surface, region).expect("the tile's part");
    (tile, pitch * (1536 + 768))
}

/// The surface's pages, `len` bytes of them, as the host's video takes a lent surface's.
fn pages_memory(len: usize) -> PagesMemory {
    PagesMemory {
        life: MemoryLife::new(),
        pages: Pages::new(len),
    }
}

/// A picture lands in a tile right of a surface's first column in its bottom row, of 8-bit and
/// of 10-bit samples, though its chroma's whole last row would run past the surface: every way
/// the arm lands a picture writes each row's samples alone, and the chroma's last row's samples
/// end inside the surface. Memory a byte shorter than those samples is refused, as a target
/// bounded by whole rows refuses the surface itself.
#[test]
fn a_tile_right_of_the_first_column_in_the_bottom_row_is_a_landing_target() {
    for format in [*b"420v", *b"x420"] {
        let at = String::from_utf8_lossy(&format).into_owned();
        let sample = if format == *b"x420" { 2 } else { 1 };
        let (tile, length) = bottom_row_tile(format);
        let [luma, chroma] = [tile.planes[0], tile.planes[1]];
        let pitch = 2048 * sample;
        assert_eq!(luma.offset, 1024 * pitch + 512 * sample, "{at}");
        assert_eq!(
            chroma.offset,
            1536 * pitch + 512 * pitch + 512 * sample,
            "{at}"
        );
        let rows_end = chroma.offset + 256 * pitch;
        let samples_end = rows_end - pitch + 512 * sample;
        assert!(rows_end > length && samples_end <= length, "{at}");
        let surface = pages_memory(length);
        let whole_rows = GuestTarget::new(&tile, &surface).map(|_| ());
        assert_eq!(
            whole_rows,
            Err(format!(
                "chroma: ends at {rows_end}, past the surface's {length} bytes"
            )),
            "{at}"
        );
        for memory in [surface, pages_memory(samples_end)] {
            let len = memory.length();
            let target = match landing_target(&tile, &memory) {
                Ok(target) => target,
                Err(error) => panic!("{at} over {len} bytes: {error:?}"),
            };
            let planes = target.planes().map(|plane| {
                let TargetPlane {
                    offset,
                    bytes_per_row,
                    row_bytes,
                    rows,
                } = plane;
                (offset, bytes_per_row, row_bytes, rows)
            });
            assert_eq!(
                planes,
                [
                    (luma.offset, pitch, 512 * sample, 512),
                    (chroma.offset, pitch, 512 * sample, 256),
                ],
                "{at} over {len} bytes"
            );
        }
        let short = pages_memory(samples_end - 1);
        let refused = landing_target(&tile, &short).map(|_| ());
        let said = match &refused {
            Err(VideoError::Unsupported(why)) => why.as_str(),
            _ => "",
        };
        assert_eq!(
            said,
            format!(
                "chroma: ends at {samples_end}, past the surface's {} bytes",
                samples_end - 1
            ),
            "{at}: {refused:?}"
        );
    }
}

/// Each picture of NVENC's H.264 and HEVC at 512x512 lands, through a VideoToolbox decoder of the
/// arm, as the tile right of the first column in the bottom row of a lent 2048x1536 `420v`
/// surface ([`bottom_row_tile`]), whose chroma's whole last row would run 512 bytes past the
/// surface: by the GPU into the pages registered with CUDA, with no picture copied by the CPU.
/// Each of the tile's rows is as a decoder of the same access units reads its picture back, and
/// every other byte of the surface is as it was.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_tile_right_of_the_first_column_in_the_bottom_row_lands_in_the_lent_surfaces_pages() {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime);
        let video = Arc::new(video.expect("NVDEC on the device's GPU"));
        let (tile, length) = bottom_row_tile(*b"420v");
        let pitch = tile.planes[0].bytes_per_row;
        let (width, height) = (tile.width, tile.height);
        let columns = usize::try_from(width).expect("columns");
        let rows = usize::try_from(height).expect("rows");
        for (profile, codec) in [
            (EncodeProfile::H264High, AnnexBCodec::H264),
            (EncodeProfile::HevcMain, AnnexBCodec::Hevc),
        ] {
            let at = format!("{codec:?}");
            let params = params(profile, width, height);
            let mut encoder =
                NvencEncoder::new(Arc::clone(&video.gpu), &params).expect("an NVENC session");
            let mut guest = NvGuestDecoder::<RtPlatform> {
                decoder: AnnexBDecoder::new(&video.gpu, codec, &runtime),
                said: Vec::new(),
                gathers: Err("a 4:2:0 stream's".to_owned()),
                gathered: 0,
            };
            let mut reference = AnnexBDecoder::new(&video.gpu, codec, &runtime);
            reference
                .parameter_sets(encoder.sequence_parameters())
                .expect("the parameter sets");
            let memory = pages_memory(length);
            let output = GuestOutput {
                layout: tile.clone(),
                memory: &memory,
                buffer: None,
                buffer_on_ask: None,
            };
            let mut pictures = 0;
            for n in 0..6 {
                let (y, uv) = frame(columns, rows, n);
                let packets = (encoder.encode(&RawFrame {
                    luma: (&y, columns),
                    chroma: (&uv, columns),
                    index: n,
                    force_idr: n == 0,
                }))
                .expect("a frame NVENC takes");
                for packet in packets {
                    let packet = packet.expect("a packet");
                    let sets: &[u8] = if pictures == 0 {
                        encoder.sequence_parameters()
                    } else {
                        &[]
                    };
                    memory.pages.fill(UNTOUCHED);
                    let region = [0, 0, width, height];
                    let landed = guest.decode_region(sets, &packet.data, &output, region);
                    assert!(
                        matches!(landed, Ok(Decoded::Landed(_))),
                        "{at}: picture {n}: {landed:?}"
                    );
                    let picture = (reference.decode(&packet.data))
                        .expect("a decode")
                        .expect("a picture");
                    let read = picture.read_back((width, height)).expect("a read back");
                    let mut expected = vec![UNTOUCHED; length];
                    for (read, plane) in read.planes().iter().zip(&tile.planes) {
                        assert_eq!(read.bytes_per_row, columns, "{at}");
                        for row in 0..usize::try_from(read.rows).expect("rows") {
                            expected[plane.offset + row * pitch..][..columns]
                                .copy_from_slice(&read.bytes[row * columns..][..columns]);
                        }
                    }
                    let bytes = memory.pages.bytes();
                    let first = bytes.iter().zip(&expected).position(|(a, b)| a != b);
                    assert_eq!(first, None, "{at}: picture {n}: the first byte off");
                    pictures += 1;
                }
            }
            assert_eq!(pictures, 6, "{at}");
            assert_eq!(
                guest.said,
                Vec::<String>::new(),
                "{at}: pictures copied by the CPU"
            );
        }
    });
}

/// The card test's streams ([`an_hevc_picture_lands_in_its_guest_format_as_the_software_decode_has_it`]):
/// each one's name in `RVG_NV_STREAMS`, its chroma format, depth and size. x265 wrote them from
/// ffmpeg's `testsrc2` with no reordering (`--bframes 0`), so that decode order is display order.
const CARD_STREAMS: [(&str, Chroma, u8, (u32, u32)); 13] = [
    ("main-360p", Chroma::Yuv420, 8, (640, 360)),
    ("main10-360p", Chroma::Yuv420, 10, (640, 360)),
    ("main12-360p", Chroma::Yuv420, 12, (640, 360)),
    ("main422-8-360p", Chroma::Yuv422, 8, (640, 360)),
    ("main422-10-360p", Chroma::Yuv422, 10, (640, 360)),
    ("main422-12-360p", Chroma::Yuv422, 12, (640, 360)),
    ("main422-10-1366x766", Chroma::Yuv422, 10, (1366, 766)),
    ("main422-8-1080p", Chroma::Yuv422, 8, (1920, 1080)),
    ("main422-10-1080p", Chroma::Yuv422, 10, (1920, 1080)),
    ("main422-12-1080p", Chroma::Yuv422, 12, (1920, 1080)),
    ("main444-360p", Chroma::Yuv444, 8, (640, 360)),
    ("main444-10-360p", Chroma::Yuv444, 10, (640, 360)),
    ("main444-12-360p", Chroma::Yuv444, 12, (640, 360)),
];

/// A `width` by `height` surface of `format` as CoreVideo lays out a pool's IOSurface: the luma at
/// `luma_at`, the chroma on the next 4 KiB after it, each plane's rows 64 bytes aligned.
fn pool_layout(format: PixelFormat, (width, height): (u32, u32), luma_at: usize) -> SurfaceLayout {
    let sample = format.bytes_per_sample();
    let columns = usize::try_from(width).expect("columns");
    let (pairs, chroma_rows) = format.chroma().plane_size(columns, height);
    let (luma_pitch, chroma_pitch) = (
        (columns * sample).next_multiple_of(64),
        (pairs * 2 * sample).next_multiple_of(64),
    );
    let rows = usize::try_from(height).expect("rows");
    let chroma_at = (luma_at + luma_pitch * rows).next_multiple_of(0x1000);
    SurfaceLayout {
        pixel_format: format.fourcc(),
        width,
        height,
        planes: vec![
            PlaneLayout {
                offset: luma_at,
                bytes_per_row: luma_pitch,
                width,
                height,
            },
            PlaneLayout {
                offset: chroma_at,
                bytes_per_row: chroma_pitch,
                width: u32::try_from(pairs).expect("pairs"),
                height: chroma_rows,
            },
        ],
        bytes_per_row: 0,
    }
}

/// The pictures the CPU converted into a surface's layout, process-wide, so far.
fn converted() -> u64 {
    (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
        .find(|(code, _)| *code == CONVERTED_CODE)
        .map_or(0, |(_, n)| n)
}

/// HEVC's pictures of 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits ([`CARD_STREAMS`], in
/// `RVG_NV_STREAMS`) land through a VideoToolbox decoder of the arm, its session taken where
/// NVDEC's caps decode the stream ([`declines`]), in the surface format a guest's pool has for
/// their chroma format and depth (`PixelFormat::of`, video range), laid out as CoreVideo lays out
/// a pool's IOSurface ([`pool_layout`]), as the software decode has them: the SHA-256 of each
/// frame's two planes, each row's samples alone, is its line of `NAME.sha256` (ffmpeg's decode
/// into the planes' layout), and the bytes before the planes, past each row and past the chroma
/// are as they were. A stream whose session the caps refuse is named with why, and not decoded.
/// Prints a row a stream (`CARD`): the frames compared, the reasons pictures were copied by the
/// CPU, and the CPU's conversions counted (`video-pictures-cpu-converted`), none at 4:2:2; and the
/// rate of each 1080p stream's pictures, each decoded and landed before the next is sent, as a
/// guest's session sends them.
#[test]
#[ignore = "needs an NVIDIA GPU and the card test's streams in RVG_NV_STREAMS: run on the NVIDIA host"]
fn an_hevc_picture_lands_in_its_guest_format_as_the_software_decode_has_it() {
    use reims_vgpu_video::codec::hevc;
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    use sha2::{Digest, Sha256};

    let dir = std::env::var_os("RVG_NV_STREAMS").expect("RVG_NV_STREAMS, the streams' directory");
    let dir = std::path::PathBuf::from(dir);
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime);
        let video = Arc::new(video.expect("NVDEC on the device's GPU"));
        let shared = Shared(Arc::clone(&video));
        let (mut wrong, mut decoded, mut refused) = (Vec::new(), 0, 0);
        for (name, chroma, bits, (width, height)) in CARD_STREAMS {
            let read = |kind: &str| std::fs::read(dir.join(format!("{name}.{kind}")));
            let file = read("265").expect("a stream");
            let want = String::from_utf8(read("sha256").expect("its hashes")).expect("text");
            let want: Vec<&str> = want.lines().collect();
            let range_extensions = chroma != Chroma::Yuv420 || bits > 10;
            let stream = Stream {
                codec: StreamCodec::Hevc,
                profile: if range_extensions {
                    4
                } else if bits > 8 {
                    2
                } else {
                    1
                },
                chroma_format_idc: chroma.chroma_format_idc(),
                luma_bits: bits,
                chroma_bits: bits,
                // x265's coded size: whole 8-sample blocks.
                width: width.next_multiple_of(8),
                height: height.next_multiple_of(8),
                range_extensions,
            };
            if let Some(why) = shared.guest_declines(RGFX_VIDEO_CODEC_HEVC, &stream) {
                println!("CARD {name}: refused at its start: {why}");
                refused += 1;
                continue;
            }
            let format = PixelFormat::of(chroma, bits, false).expect("a guest format");
            let luma_at = 0x400;
            let layout = pool_layout(format, (width, height), luma_at);
            let [luma, chroma_plane] = [layout.planes[0], layout.planes[1]];
            let sample = format.bytes_per_sample();
            let columns = usize::try_from(width).expect("columns");
            let (pairs, chroma_rows) = chroma.plane_size(columns, height);
            let planes = [
                (
                    luma,
                    columns * sample,
                    usize::try_from(height).expect("rows"),
                ),
                (
                    chroma_plane,
                    pairs * 2 * sample,
                    usize::try_from(chroma_rows).expect("rows"),
                ),
            ];
            let chroma_end = chroma_plane.offset + chroma_plane.bytes_per_row * planes[1].2;
            let len = (chroma_end + 1).next_multiple_of(PAGE);
            let memory = PagesMemory {
                life: MemoryLife::new(),
                pages: Pages::new(len),
            };
            let output = GuestOutput {
                layout: layout.clone(),
                memory: &memory,
                buffer: None,
                buffer_on_ask: None,
            };
            let mut decoder = AnnexBDecoder::new(&video.gpu, AnnexBCodec::Hevc, &runtime);
            decoder.lands_range_extensions();
            let mut guest = NvGuestDecoder::<RtPlatform> {
                decoder,
                said: Vec::new(),
                gathers: Err("the card test's".to_owned()),
                gathered: 0,
            };
            let before = converted();
            let (mut got, mut busy) = (Vec::new(), std::time::Duration::ZERO);
            for (n, unit) in hevc::nal::access_units(&file).into_iter().enumerate() {
                memory.pages.fill(UNTOUCHED);
                let start = runtime.now();
                let landed = guest.decode(&[], unit, &output);
                busy += runtime.now().saturating_duration_since(start);
                match landed {
                    Ok(Decoded::Landed(_)) => {}
                    Ok(Decoded::Skipped) => continue,
                    Ok(Decoded::ReferenceMissing) => {
                        panic!("{name}: access unit {n}: an arm's answer is no missing reference")
                    }
                    Err(error) => panic!("{name}: access unit {n}: {error:?}"),
                }
                let bytes = memory.pages.bytes();
                assert!(
                    bytes[..luma_at].iter().all(|&b| b == UNTOUCHED),
                    "{name}: picture {n}: the bytes before the planes"
                );
                assert!(
                    bytes[chroma_end..].iter().all(|&b| b == UNTOUCHED),
                    "{name}: picture {n}: the bytes past the chroma"
                );
                let mut hash = Sha256::new();
                for (plane, row_bytes, rows) in planes {
                    for row in 0..rows {
                        let first = plane.offset + row * plane.bytes_per_row;
                        hash.update(&bytes[first..][..row_bytes]);
                        assert!(
                            (bytes[first + row_bytes..first + plane.bytes_per_row].iter())
                                .all(|&b| b == UNTOUCHED),
                            "{name}: picture {n}: bytes past row {row} of the plane at {}",
                            plane.offset
                        );
                    }
                }
                let hash = hash.finalize();
                got.push(hash.iter().map(|b| format!("{b:02x}")).collect::<String>());
            }
            let conversions = converted() - before;
            let equal = got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| g == w);
            let first_wrong = (got.iter().zip(&want)).position(|(g, w)| g != w);
            let rate = if height >= 1080 {
                let pictures = u32::try_from(got.len()).expect("pictures");
                format!(
                    ", {:.1} pictures a second",
                    f64::from(pictures) / busy.as_secs_f64()
                )
            } else {
                String::new()
            };
            println!(
                "CARD {name}: '{}' {} of {} frames, {}, CPU copies {:?}, CPU conversions {conversions}{rate}",
                format.fourcc(),
                got.len(),
                want.len(),
                if equal { "equal" } else { "NOT EQUAL" },
                guest.said,
            );
            if !equal {
                wrong.push(format!(
                    "{name}: {} frames of {}, first differing {first_wrong:?}",
                    got.len(),
                    want.len()
                ));
            }
            if chroma == Chroma::Yuv422 {
                assert_eq!(
                    conversions, 0,
                    "{name}: a 4:2:2 picture converted by the CPU"
                );
            }
            decoded += 1;
        }
        println!(
            "CARD_DONE decoded {decoded} refused {refused} wrong {}",
            wrong.len()
        );
        assert_eq!(
            wrong,
            Vec::<String>::new(),
            "frames unlike the software decode's"
        );
    });
}

/// The pictures a process counted under `code`, so far.
fn counted(code: &str) -> u64 {
    (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
        .find(|(counted, _)| *counted == code)
        .map_or(0, |(_, n)| n)
}

/// Runs `test` on a VideoToolbox decoder of the arm on the rt device's NVIDIA GPU, whose 4:4:4
/// pictures the GPU writes, and `next`, which decodes the next picture of the 8-bit 4:4:4 stream
/// `main444-360p` of the card test's ([`CARD_STREAMS`], in `RVG_NV_STREAMS`) into a `444v`
/// surface's pages, which a Shared buffer of the device's lies over, the pages filled with
/// [`UNTOUCHED`] first, and answers how it landed. The stream holds as many pictures as `next`
/// is asked for.
#[allow(clippy::type_complexity)] // the decoder and its next picture's decode
fn with_a_4_4_4_decoder(
    test: impl FnOnce(
        &mut NvGuestDecoder<RtPlatform>,
        &mut dyn FnMut(&mut NvGuestDecoder<RtPlatform>) -> Result<Decoded, VideoError>,
    ),
) {
    use reims_vgpu_video::codec::hevc;
    use reims_vgpu_vulkan::core::host::HostPtr;
    use reims_vgpu_vulkan::core::platform::HostRange;

    let dir = std::env::var_os("RVG_NV_STREAMS").expect("RVG_NV_STREAMS, the streams' directory");
    let file = std::fs::read(std::path::Path::new(&dir).join("main444-360p.265"))
        .expect("the 8-bit 4:4:4 stream");
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = super::super::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime);
        let video = Arc::new(video.expect("NVDEC on the device's GPU"));
        assert!(video.imports.is_some(), "CUDA imports the device's buffers");
        let (width, height) = (640, 360);
        let format = PixelFormat::of(Chroma::Yuv444, 8, false).expect("a guest format");
        let layout = pool_layout(format, (width, height), 0x400);
        let rows = usize::try_from(height).expect("rows");
        let end = layout.planes[1].offset + layout.planes[1].bytes_per_row * rows;
        let len = (end + 1).next_multiple_of(PAGE);
        let memory = PagesMemory {
            life: MemoryLife::new(),
            pages: Pages::new(len),
        };
        let keep = Arc::clone(&memory.pages);
        // SAFETY: the pages stay allocated while the buffer's deallocator holds them.
        let bytes =
            unsafe { HostRange::new(HostPtr::from_ptr(memory.pages.first.as_ptr()), len as u64) };
        let surface = (device.new_buffer_over_host_memory(
            OnFault::Return,
            bytes,
            0,
            Some(Box::new(move || drop(keep))),
        ))
        .expect("no raise")
        .expect("a buffer over the pages");
        let output = GuestOutput {
            layout,
            memory: &memory,
            buffer: Some(&surface),
            buffer_on_ask: None,
        };
        let mut decoder = AnnexBDecoder::new(&video.gpu, AnnexBCodec::Hevc, &runtime);
        decoder.lands_range_extensions();
        let mut guest = NvGuestDecoder::<RtPlatform> {
            decoder,
            said: Vec::new(),
            gathers: Ok(Gathers {
                gpu: Arc::clone(&video.gpu),
                gatherer: Gatherer::new(Arc::clone(&video.gathers)),
                scratch: None,
                out_of_use: OutOfUse::new(),
            }),
            gathered: 0,
        };
        let mut units = hevc::nal::access_units(&file).into_iter();
        let mut next = |guest: &mut NvGuestDecoder<RtPlatform>| loop {
            memory.pages.fill(UNTOUCHED);
            let unit = units.next().expect("a picture more in the stream");
            match guest.decode(&[], unit, &output) {
                Ok(Decoded::Skipped) => continue,
                landed => return landed,
            }
        };
        test(&mut guest, &mut next);
    });
}

/// A 4:4:4 picture whose pass into the surface fails once submitted, its wait failing (the test
/// fails the pass's wait once it is done, as a lost device's wait fails, the pass perhaps still
/// running), fails, with no copy of the CPU's into the surface, and its scratch, which the pass
/// read, is kept out of use: the next picture is written by the GPU through a new one. At a
/// second such pass the decoder's GPU writes end: that picture fails as the first did, the one
/// scratch kept out of use stays the one, the second stays where it lies, the ending is counted
/// (`video-nvdec-gathers-ended`), the decoder no longer asks for a buffer over its 4:4:4
/// surfaces, and its later pictures are copied by the CPU, saying why.
#[test]
#[ignore = "needs an NVIDIA GPU and the card test's streams in RVG_NV_STREAMS: run on the NVIDIA host"]
fn a_4_4_4_picture_whose_wait_fails_fails_and_a_second_ends_the_gpu_s_writes() {
    with_a_4_4_4_decoder(|guest, next| {
        assert_eq!(next(guest), Ok(GPU), "the first picture");
        assert_eq!(guest.gathered, 1, "written by the GPU");
        let route = guest.gathers.as_mut().expect("the GPU's route");
        assert!(route.scratch.is_some(), "the scratch it made");
        route.gatherer.fail_next_wait();

        let before = converted();
        let failed = next(guest);
        assert!(
            matches!(&failed, Err(VideoError::Malfunction(why)) if why.contains("its wait")),
            "the second picture: {failed:?}"
        );
        assert_eq!(guest.said, Vec::<String>::new(), "no copy of the CPU's");
        assert_eq!(converted(), before, "no interleave of the CPU's");
        let route = guest.gathers.as_ref().expect("the route goes on");
        assert!(route.scratch.is_none(), "the scratch out of use");
        assert!(route.out_of_use.keeps(), "kept while the decoder lives");
        assert_eq!(route.out_of_use.ended(), None);
        assert!(guest.lands_4_4_4_by_gpu());

        assert_eq!(next(guest), Ok(GPU), "the third picture");
        assert_eq!(guest.gathered, 2, "written by the GPU");
        let route = guest.gathers.as_mut().expect("the route");
        assert!(route.scratch.is_some(), "a new scratch");
        assert_eq!(guest.said, Vec::<String>::new());
        route.gatherer.fail_next_wait();

        let ended = counted(GATHERS_ENDED_CODE);
        let failed = next(guest);
        assert!(
            matches!(&failed, Err(VideoError::Malfunction(why)) if why.contains("its wait")),
            "the fourth picture: {failed:?}"
        );
        assert_eq!(guest.said, Vec::<String>::new(), "no copy of the CPU's");
        assert_eq!(converted(), before, "no interleave of the CPU's");
        let route = guest.gathers.as_ref().expect("the route, ended");
        assert!(route.scratch.is_some(), "the second scratch where it lies");
        assert!(route.out_of_use.keeps(), "one kept out of use");
        assert_eq!(
            route.out_of_use.ended(),
            Some("its wait: a wait the test failed")
        );
        assert_eq!(counted(GATHERS_ENDED_CODE), ended + 1, "the ending counted");
        assert!(
            !guest.lands_4_4_4_by_gpu(),
            "no buffer over a 4:4:4 surface"
        );

        for n in 5..=6 {
            assert_eq!(next(guest), Ok(CPU), "picture {n}");
            assert_eq!(guest.gathered, 2, "picture {n}: not by the GPU");
        }
        assert_eq!(converted(), before + 2, "interleaved by the CPU");
        assert_eq!(
            guest.said,
            ["the GPU's writes ended: its wait: a wait the test failed"]
        );
        let route = guest.gathers.as_ref().expect("the route, ended");
        assert!(route.scratch.is_some() && route.out_of_use.keeps());
        assert_eq!(counted(GATHERS_ENDED_CODE), ended + 1, "counted once");
    });
}

/// A 4:4:4 picture whose pass into the surface ends in an error once submitted, its wait
/// returning (the test fails the pass once it is done, as the GPU fails one it is done with),
/// fails, with no copy of the CPU's into the surface, and keeps nothing out of use: the GPU is
/// done with the pass, and the next picture is written through the same scratch. Failures so in
/// a row keep nothing, and end nothing.
#[test]
#[ignore = "needs an NVIDIA GPU and the card test's streams in RVG_NV_STREAMS: run on the NVIDIA host"]
fn a_4_4_4_picture_whose_pass_ends_in_an_error_fails_and_its_scratch_is_taken_again() {
    with_a_4_4_4_decoder(|guest, next| {
        assert_eq!(next(guest), Ok(GPU), "the first picture");
        assert_eq!(guest.gathered, 1, "written by the GPU");
        let route = guest.gathers.as_ref().expect("the GPU's route");
        let made = Arc::clone(&route.scratch.as_ref().expect("the scratch it made").import);
        let before = converted();
        for n in 2..=4 {
            let route = guest.gathers.as_mut().expect("the route");
            route.gatherer.fail_next_pass();
            let failed = next(guest);
            assert!(
                matches!(&failed, Err(VideoError::Malfunction(why))
                    if why.contains("the GPU's pass failed")),
                "picture {n}: {failed:?}"
            );
            let route = guest.gathers.as_ref().expect("the route goes on");
            let scratch = route.scratch.as_ref().expect("the scratch");
            assert!(Arc::ptr_eq(&scratch.import, &made), "picture {n}: the same");
            assert!(!route.out_of_use.keeps(), "picture {n}: nothing kept");
            assert_eq!(route.out_of_use.ended(), None, "picture {n}: nothing ended");
            assert!(guest.lands_4_4_4_by_gpu());
        }
        assert_eq!(guest.said, Vec::<String>::new(), "no copy of the CPU's");
        assert_eq!(converted(), before, "no interleave of the CPU's");

        assert_eq!(next(guest), Ok(GPU), "the fifth picture");
        assert_eq!(guest.gathered, 2, "written by the GPU");
        let route = guest.gathers.as_ref().expect("the route");
        let scratch = route.scratch.as_ref().expect("the scratch");
        assert!(
            Arc::ptr_eq(&scratch.import, &made),
            "through the same scratch"
        );
    });
}

/// The CPU's copy of a picture read back lands each plane's rows at the surface's offset and
/// pitch, as many of each row's bytes as the plane's rows hold, and as many rows as both have,
/// leaving the bytes past each row as they were; a plane whose rows lie past the surface is
/// refused, with nothing written.
#[test]
fn a_read_back_picture_is_copied_into_the_surfaces_planes_at_their_pitch() {
    let (luma, chroma): (Vec<u8>, Vec<u8>) = ((0..6 * 4).collect(), (100..100 + 6 * 2).collect());
    let read = [
        ReadPlane {
            bytes: &luma,
            bytes_per_row: 6,
            rows: 4,
        },
        ReadPlane {
            bytes: &chroma,
            bytes_per_row: 6,
            rows: 2,
        },
    ];
    let planes = [
        TargetPlane {
            offset: 2,
            bytes_per_row: 8,
            rows: 4,
            row_bytes: 6,
        },
        TargetPlane {
            offset: 40,
            bytes_per_row: 8,
            rows: 3,
            row_bytes: 4,
        },
    ];
    let mut surface = vec![UNTOUCHED; 64];
    copy_planes(&read, &planes, &mut surface).expect("a copy");
    let mut expected = vec![UNTOUCHED; 64];
    for row in 0..4 {
        expected[2 + row * 8..][..6].copy_from_slice(&luma[row * 6..][..6]);
    }
    for row in 0..2 {
        expected[40 + row * 8..][..4].copy_from_slice(&chroma[row * 6..][..4]);
    }
    assert_eq!(surface, expected);
    let mut short = vec![UNTOUCHED; 49];
    let refused = copy_planes(&read, &planes, &mut short);
    assert_eq!(
        refused,
        Err("a plane at 40 of 2 rows 8 bytes apart past the surface's 49 bytes".to_owned())
    );
    assert!(
        short.iter().all(|&b| b == UNTOUCHED),
        "written when refused"
    );
}

/// A 4:4:4 picture read back, luma, Cb and Cr, lands its luma as it lies and its Cb and Cr
/// interleaved into the surface's chroma plane, Cb first, a pair a luma sample, at the plane's
/// pitch and as far as its rows hold them; Cb and Cr whose rows lie past the surface are
/// refused, with nothing written, and so are two planes.
#[test]
fn a_4_4_4_pictures_cb_and_cr_are_interleaved_into_the_surfaces_chroma_plane() {
    let luma: Vec<u8> = (0..4 * 3).collect();
    let (cb, cr): (Vec<u8>, Vec<u8>) = ((100..100 + 4 * 3).collect(), (200..200 + 4 * 3).collect());
    let plane = |bytes| ReadPlane {
        bytes,
        bytes_per_row: 4,
        rows: 3,
    };
    let read = [plane(&luma), plane(&cb), plane(&cr)];
    let planes = [
        TargetPlane {
            offset: 0,
            bytes_per_row: 8,
            rows: 3,
            row_bytes: 4,
        },
        TargetPlane {
            offset: 32,
            bytes_per_row: 10,
            rows: 3,
            row_bytes: 6,
        },
    ];
    let mut surface = vec![UNTOUCHED; 64];
    interleave_planes(&read, &planes, &mut surface, 1).expect("a copy");
    let mut expected = vec![UNTOUCHED; 64];
    for row in 0..3 {
        expected[row * 8..][..4].copy_from_slice(&luma[row * 4..][..4]);
        for x in 0..3 {
            expected[32 + row * 10 + 2 * x] = cb[row * 4 + x];
            expected[32 + row * 10 + 2 * x + 1] = cr[row * 4 + x];
        }
    }
    assert_eq!(surface, expected);
    let mut short = vec![UNTOUCHED; 57];
    let refused = interleave_planes(&read, &planes, &mut short, 1);
    assert_eq!(
        refused,
        Err("a plane at 32 of 3 rows 10 bytes apart past the surface's 57 bytes".to_owned())
    );
    assert!(
        short.iter().all(|&b| b == UNTOUCHED),
        "written when refused"
    );
    assert_eq!(
        interleave_planes(&read[..2], &planes, &mut surface, 1),
        Err("2 planes read back for 3".to_owned())
    );
}

/// An HEVC 4:2:2 stream's session is taken where NVDEC's caps decode HEVC 4:2:2 at its depth
/// into NV16 (8 bits) or P216 (past), at its size, and refused otherwise, naming why. The caps are
/// the cards' own answers (`nvidia-probe`): the RTX 5080 Laptop GPU's (615.71.09, 2026-11-27,
/// job m3-max-77563), HEVC 4:2:2 at 8 bits into NV16 and at 10 and 12 into P216, each from
/// 144x144 up to 8192x8192 and 262,144 macroblocks; and the RTX 3090's (620.70.06, 2026-11-22),
/// which lists no HEVC 4:2:2 (`cuvidGetDecoderCaps`'s `bIsSupported` 0).
#[test]
fn an_hevc_4_2_2_stream_is_taken_on_the_caps_that_decode_it_and_refused_on_the_rest() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    type Answer = Result<DecodeCapabilities, String>;
    let stream = |chroma_format_idc: u8, bits: u8, width: u32, height: u32| Stream {
        codec: StreamCodec::Hevc,
        profile: 4,
        chroma_format_idc,
        luma_bits: bits,
        chroma_bits: bits,
        width,
        height,
        range_extensions: true,
    };
    let rtx_5080 = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        let output = match (chroma, bits) {
            (ChromaFormat::Yuv422, 8) => SurfaceFormat::Nv16,
            (ChromaFormat::Yuv422, _) => SurfaceFormat::P216,
            (ChromaFormat::Yuv444, 8) => SurfaceFormat::Yuv444,
            (ChromaFormat::Yuv444, _) => SurfaceFormat::Yuv444_16Bit,
            _ => SurfaceFormat::P016,
        };
        Ok(DecodeCapabilities {
            output_formats: vec![output],
            ..nvdec_answer(codec, chroma, bits, (144, 144), (8192, 8192))
        })
    };
    let rtx_3090 = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        Ok(DecodeCapabilities {
            supported: chroma != ChromaFormat::Yuv422,
            ..rtx_5080(codec, chroma, bits)?
        })
    };
    for bits in [8, 10, 12] {
        for (width, height) in [(144, 144), (1920, 1080), (8192, 8192)] {
            let taken = stream(2, bits, width, height);
            assert_eq!(
                declines(&rtx_5080, RGFX_VIDEO_CODEC_HEVC, &taken),
                None,
                "{taken:?}"
            );
        }
        assert_eq!(
            declines(
                &rtx_3090,
                RGFX_VIDEO_CODEC_HEVC,
                &stream(2, bits, 1920, 1080)
            )
            .as_deref(),
            Some(format!("NVDEC does not decode HEVC 4:2:2 at {bits} bits").as_str())
        );
        // 4:4:4 is taken on both, as it was.
        assert_eq!(
            declines(
                &rtx_3090,
                RGFX_VIDEO_CODEC_HEVC,
                &stream(3, bits, 1920, 1080)
            ),
            None
        );
    }
    for (declined, why) in [
        (
            stream(2, 10, 128, 128),
            "NVDEC decodes HEVC 4:2:2 from 144x144, not 128x128",
        ),
        (
            stream(2, 12, 8200, 144),
            "NVDEC decodes HEVC 4:2:2 up to 8192x8192 (262144 macroblocks), not 8200x144",
        ),
    ] {
        assert_eq!(
            declines(&rtx_5080, RGFX_VIDEO_CODEC_HEVC, &declined).as_deref(),
            Some(why)
        );
    }
    // Caps that write 4:2:2 at 10 bits only as NV16, which the decoder does not make of it.
    let nv16_alone = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        Ok(DecodeCapabilities {
            output_formats: vec![SurfaceFormat::Nv16],
            ..rtx_5080(codec, chroma, bits)?
        })
    };
    assert_eq!(
        declines(
            &nv16_alone,
            RGFX_VIDEO_CODEC_HEVC,
            &stream(2, 10, 1920, 1080)
        )
        .as_deref(),
        Some("NVDEC writes HEVC 4:2:2 at 10 bits as [Nv16], not P216")
    );
}

/// What NVDEC answers of VP9 at `bit_depth`, up to `max` from `min`.
fn vp9_answer(bit_depth: u32, max: (u32, u32), min: (u32, u32)) -> DecodeCapabilities {
    DecodeCapabilities {
        codec: NvdecCodec::Vp9,
        chroma: ChromaFormat::Yuv420,
        bit_depth,
        supported: true,
        engines: 1,
        output_formats: vec![SurfaceFormat::Nv12, SurfaceFormat::P016],
        max_width: max.0,
        max_height: max.1,
        max_macroblocks: (max.0 / 16) * (max.1 / 16),
        min_width: min.0,
        min_height: min.1,
    }
}

/// VP9's entry is profile 0 where NVDEC decodes VP9 at 8 bits and profile 2 where it does at 10,
/// each into its format, at the least of their sizes, VP9's top level, and the eight slots and
/// the frame; a stream is declined by the profile and depth it lacks and by its size, and a
/// profile 2 stream at 12 bits by NVDEC's caps of VP9 at 12 bits, asked at its start
#[test]
fn vp9_s_caps_are_nvdec_s_answers_and_decline_what_they_lack() {
    assert_eq!(vp9_caps(None, None), None);
    let both = vp9_caps(
        Some(vp9_answer(8, (8192, 8192), (128, 128))),
        Some(vp9_answer(10, (8192, 4096), (144, 128))),
    )
    .expect("an entry");
    assert_eq!(
        (both.codec, both.direction),
        (RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE)
    );
    assert_eq!(
        both.profiles,
        RGFX_VIDEO_VP9_PROFILE_0 | RGFX_VIDEO_VP9_PROFILE_2
    );
    assert_eq!(
        both.formats,
        RGFX_VIDEO_FORMAT_NV12 | RGFX_VIDEO_FORMAT_P010
    );
    assert_eq!((both.min_size, both.max_size), ([144, 128], [8192, 4096]));
    assert_eq!(
        (both.max_level, both.max_dpb_pictures, both.max_references),
        (62, 9, 3)
    );
    let eight = vp9_caps(Some(vp9_answer(8, (32768, 32768), (128, 128))), None).expect("an entry");
    assert_eq!(eight.profiles, RGFX_VIDEO_VP9_PROFILE_0);
    assert_eq!(eight.max_size, [16384, 16384], "the codec crate's bound");

    // NVDEC's caps at a session's start: asked only of a 12-bit stream.
    let unasked = |_: NvdecCodec, _: ChromaFormat, _: u32| -> Result<DecodeCapabilities, String> {
        Err("not asked".to_owned())
    };
    let stream = |profile: u8, luma_bits: u8, width: u32, height: u32| Stream {
        codec: reims_vgpu_video::paravirt::Codec::Vp9,
        profile,
        chroma_format_idc: 1,
        luma_bits,
        chroma_bits: luma_bits,
        width,
        height,
        range_extensions: false,
    };
    let declines =
        |caps: Option<&RgfxVideoCodecCaps>, stream: &Stream| declines_vp9(caps, &unasked, stream);
    assert_eq!(declines(Some(&both), &stream(0, 8, 1920, 1080)), None);
    assert_eq!(declines(Some(&both), &stream(2, 10, 3840, 2160)), None);
    assert!(declines(Some(&eight), &stream(2, 10, 640, 360)).is_some());
    assert!(declines(Some(&both), &stream(0, 8, 64, 64)).is_some());
    assert!(declines(Some(&both), &stream(0, 8, 8192, 8192)).is_some());
    assert!(declines(None, &stream(0, 8, 640, 360)).is_some());
    // Profile 2 at 12 bits, 4:2:0: where NVDEC's caps of VP9 at 12 bits say it decodes it into
    // P016, at its size (the RTX 3090 lists it: m3-max-77186).
    let twelve = |codec: NvdecCodec,
                  chroma: ChromaFormat,
                  bits: u32|
     -> Result<DecodeCapabilities, String> {
        assert_eq!(
            (codec, chroma, bits),
            (NvdecCodec::Vp9, ChromaFormat::Yuv420, 12)
        );
        Ok(vp9_answer(bits, (8192, 8192), (128, 128)))
    };
    assert_eq!(
        declines_vp9(Some(&both), &twelve, &stream(2, 12, 640, 360)),
        None
    );
    assert_eq!(
        declines_vp9(Some(&both), &twelve, &stream(2, 12, 8192, 8704)).as_deref(),
        Some("NVDEC decodes VP9 profile 2 up to 8192x8192 (262144 macroblocks), not 8192x8704")
    );
    let unlisted =
        |_: NvdecCodec, _: ChromaFormat, bits: u32| -> Result<DecodeCapabilities, String> {
            Ok(DecodeCapabilities {
                supported: false,
                ..vp9_answer(bits, (0, 0), (0, 0))
            })
        };
    assert_eq!(
        declines_vp9(Some(&both), &unlisted, &stream(2, 12, 640, 360)).as_deref(),
        Some("NVDEC does not decode VP9 profile 2 at 12 bits")
    );
    let nv12_only =
        |_: NvdecCodec, _: ChromaFormat, bits: u32| -> Result<DecodeCapabilities, String> {
            Ok(DecodeCapabilities {
                output_formats: vec![SurfaceFormat::Nv12],
                ..vp9_answer(bits, (8192, 8192), (128, 128))
            })
        };
    assert!(declines_vp9(Some(&both), &nv12_only, &stream(2, 12, 640, 360)).is_some());
    assert_eq!(
        declines_vp9(None, &twelve, &stream(2, 12, 640, 360)).as_deref(),
        Some("NVDEC does not decode VP9")
    );
    // Profiles 1 and 3, which NVDEC's caps here never list (the RTX 3090 answers profiles 0 and
    // 2), are refused by those answers at every size and depth.
    for (profile, chroma, bits) in [(1, 3, 8), (1, 2, 8), (3, 3, 10), (3, 2, 12)] {
        let odd = Stream {
            chroma_format_idc: chroma,
            ..stream(profile, bits, 640, 360)
        };
        assert_eq!(
            declines(Some(&both), &odd).as_deref(),
            Some(
                format!(
                    "NVDEC does not decode VP9 profile {profile} at {bits} bits, \
                     chroma_format_idc {chroma}"
                )
                .as_str()
            )
        );
    }
}

/// A VideoToolbox decoder sees a picture whose reference the decoder does not hold as a missing
/// reference; a stream that does not decode, or a picture NVDEC failed, as bad data; what NVDEC
/// does not decode as unsupported; a skipped leading picture as skipped; and the rest, a picture
/// too small among them, as its malfunction.
#[test]
fn nvidia_errors_reach_videotoolbox_as_their_kind() {
    use reims_vgpu_video::nvidia::Error;
    let said = |what: &str| what.to_owned();
    assert_eq!(
        video_error(Error::Bitstream(said("a short slice"))),
        VideoError::BadData("bad bitstream: a short slice".to_owned())
    );
    assert_eq!(
        video_error(Error::MissingReference(said(
            "a reference frame is missing"
        ))),
        VideoError::MissingReference("bad bitstream: a reference frame is missing".to_owned())
    );
    assert_eq!(
        video_error(Error::Picture(said("a picture names too many references"))),
        VideoError::BadData("bad bitstream: a picture names too many references".to_owned())
    );
    assert_eq!(
        video_error(Error::DecodeFailed(said("slice data"))),
        VideoError::BadData("slice data".to_owned())
    );
    assert_eq!(
        video_error(Error::Unsupported(said("4:4:4"))),
        VideoError::Unsupported("4:4:4".to_owned())
    );
    assert_eq!(
        video_error(Error::SkippedLeadingPicture(said("RASL"))),
        VideoError::SkippedLeadingPicture("RASL".to_owned())
    );
    assert_eq!(
        video_error(Error::TooSmall(said("16x16"))),
        VideoError::Malfunction("too small: 16x16".to_owned())
    );
    assert_eq!(
        video_error(Error::OutOfSurfaces),
        VideoError::Malfunction("every decode surface is held".to_owned())
    );
}

/// What NVDEC answers of `codec` at `chroma` and `bits`: decoded into NV12 and P016, from `min`
/// up to `max` and the blocks `max` holds.
fn nvdec_answer(
    codec: NvdecCodec,
    chroma: ChromaFormat,
    bits: u32,
    min: (u32, u32),
    max: (u32, u32),
) -> DecodeCapabilities {
    DecodeCapabilities {
        codec,
        chroma,
        bit_depth: bits,
        supported: true,
        engines: 1,
        output_formats: vec![SurfaceFormat::Nv12, SurfaceFormat::P016],
        max_width: max.0,
        max_height: max.1,
        max_macroblocks: (max.0 / 16) * (max.1 / 16),
        min_width: min.0,
        min_height: min.1,
    }
}

/// A 4:2:0 stream of H.264, or of HEVC's Main or Main 10, is declined at its session's start
/// where NVDEC's caps of its codec at its depth leave its size out (each side from the least up
/// to the largest, and the blocks), or say NVDEC does not decode it, naming why; and taken within
/// them. The caps are the RTX 5080 Laptop GPU's least sizes, H.264 from 48x64 and HEVC from
/// 144x144 (`docs/video/bugs.md`, D14)
#[test]
fn a_4_2_0_stream_outside_nvdecs_caps_is_declined_at_its_start() {
    use reims_vgpu_video::paravirt::Codec as StreamCodec;
    type Answer = Result<DecodeCapabilities, String>;
    let (h264, hevc) = (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC);
    // The device's codec and a 4:2:0 stream of it.
    let stream = |codec: u32, luma_bits: u8, width: u32, height: u32| {
        let (of, profile) = if codec == h264 {
            (StreamCodec::H264, 100)
        } else {
            (StreamCodec::Hevc, 1)
        };
        let stream = Stream {
            codec: of,
            profile,
            chroma_format_idc: 1,
            luma_bits,
            chroma_bits: luma_bits,
            width,
            height,
            range_extensions: false,
        };
        (codec, stream)
    };
    let caps = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        Ok(match codec {
            NvdecCodec::H264 => nvdec_answer(codec, chroma, bits, (48, 64), (4096, 4096)),
            _ => nvdec_answer(codec, chroma, bits, (144, 144), (8192, 8192)),
        })
    };
    for (codec, taken) in [
        stream(h264, 8, 48, 64),
        stream(h264, 8, 1920, 1088),
        stream(h264, 8, 4096, 4096),
        stream(hevc, 8, 144, 144),
        stream(hevc, 8, 8192, 8192),
        stream(hevc, 10, 144, 144),
        stream(hevc, 10, 3840, 2160),
    ] {
        assert_eq!(declines(&caps, codec, &taken), None, "{taken:?}");
    }
    for ((codec, declined), why) in [
        (
            stream(h264, 8, 32, 64),
            "NVDEC decodes H.264 from 48x64, not 32x64",
        ),
        (
            stream(h264, 8, 48, 48),
            "NVDEC decodes H.264 from 48x64, not 48x48",
        ),
        (
            stream(h264, 8, 4112, 64),
            "NVDEC decodes H.264 up to 4096x4096 (65536 macroblocks), not 4112x64",
        ),
        (
            stream(hevc, 8, 128, 128),
            "NVDEC decodes HEVC 4:2:0 from 144x144, not 128x128",
        ),
        (
            stream(hevc, 10, 144, 136),
            "NVDEC decodes HEVC 4:2:0 from 144x144, not 144x136",
        ),
        (
            stream(hevc, 8, 8200, 144),
            "NVDEC decodes HEVC 4:2:0 up to 8192x8192 (262144 macroblocks), not 8200x144",
        ),
        (
            stream(hevc, 10, 144, 8200),
            "NVDEC decodes HEVC 4:2:0 up to 8192x8192 (262144 macroblocks), not 144x8200",
        ),
    ] {
        assert_eq!(declines(&caps, codec, &declined).as_deref(), Some(why));
    }
    let blocks = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        Ok(DecodeCapabilities {
            max_macroblocks: 8160,
            ..nvdec_answer(codec, chroma, bits, (144, 144), (4096, 4096))
        })
    };
    let (codec, fits) = stream(hevc, 8, 1920, 1080);
    assert_eq!(declines(&blocks, codec, &fits), None);
    let (codec, wider) = stream(hevc, 8, 2048, 1080);
    assert_eq!(
        declines(&blocks, codec, &wider).as_deref(),
        Some("NVDEC decodes HEVC 4:2:0 up to 4096x4096 (8160 macroblocks), not 2048x1080")
    );
    let eight_bits_alone = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| -> Answer {
        Ok(DecodeCapabilities {
            supported: bits == 8,
            ..nvdec_answer(codec, chroma, bits, (144, 144), (8192, 8192))
        })
    };
    let (codec, ten_bits) = stream(hevc, 10, 1920, 1080);
    assert_eq!(
        declines(&eight_bits_alone, codec, &ten_bits).as_deref(),
        Some("NVDEC does not decode HEVC 4:2:0 at 10 bits")
    );
    let refused =
        |_: NvdecCodec, _: ChromaFormat, _: u32| -> Answer { Err("no CUDA device".to_owned()) };
    let (codec, any) = stream(h264, 8, 1920, 1088);
    assert_eq!(
        declines(&refused, codec, &any).as_deref(),
        Some("NVDEC's caps of H.264 at 8 bits: no CUDA device")
    );
}

/// Each decoder whose GPU writes of 4:4:4 pictures end is counted ([`GATHERS_ENDED_CODE`]), and
/// the first of each kind of why is logged at WARN, the rest at debug (docs/conventions.md): two
/// whys of two kinds twice each make two lines.
#[test]
fn each_end_of_the_gathers_is_counted_and_logged_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = crate::platform::counted(GATHERS_ENDED_CODE);
    for _ in 0..2 {
        gathers_ended("its wait failed: the device was lost");
        gathers_ended("its wait returned with the pass unfinished");
    }
    logging::clear_hook();
    assert_eq!(crate::platform::counted(GATHERS_ENDED_CODE) - before, 4);
    let lines = lines.lock().clone();
    let said = (lines.iter())
        .filter(|line| line.contains("a second 4:4:4 pass whose wait failed"))
        .count();
    assert_eq!(said, 2, "{lines:?}");
}

/// A picture whose plane ran past what CUDA's registration of its memory pinned is counted
/// ([`PAST_REGISTRATION_CODE`]) and its first such refusal logged at WARN, the rest at debug,
/// while every other reason the GPU did not write a picture is neither: three of the one, of two
/// lengths, and one of another reason make one line and three counts, each why handed on for the
/// CPU's copy.
#[test]
fn a_picture_past_its_registration_is_counted_and_logged_once() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = crate::platform::counted(PAST_REGISTRATION_CODE);
    let past = |end: usize| Unwritten {
        why: format!("runs to {end}"),
        past_registration: true,
    };
    let whys = [
        unwritten_why(past(131_072)),
        unwritten_why(Unwritten::from("a plane past its memory".to_owned())),
        unwritten_why(past(131_072)),
        unwritten_why(past(262_144)),
    ];
    logging::clear_hook();
    let counted = crate::platform::counted(PAST_REGISTRATION_CODE) - before;
    assert_eq!(counted, 3);
    assert_eq!(whys[1], "a plane past its memory");
    assert_eq!(whys[3], "runs to 262144");
    let lines = lines.lock().clone();
    let said = (lines.iter())
        .filter(|line| line.contains(PAST_REGISTRATION_CODE))
        .count();
    assert_eq!(said, 1, "{lines:?}");
}
