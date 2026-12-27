//! The GPU's CUDA context on the hardware: open for the video's life by the lease the video holds;
//! and with that lease gone, active only while a session uses it, and the guest told the same
//! without it.

use std::collections::HashMap;
use std::time::Duration;

use reims_vgpu_video::nvidia::{context_is_active, decode_capabilities_now};
use reims_vgpu_video::paravirt::Codec;

use super::*;

/// How long the tests' contexts linger.
const LINGER: Duration = Duration::from_secs(1);

/// Runs `body` on NVDEC's arm of the rt platform's device, as the graphics device opens it. The rt
/// device must be of a GPU the arm runs on (`video_choice::tested_gpu::check_rt`).
fn on_the_open_arm(body: impl FnOnce(&<RtPlatform as Platform>::Device, NvidiaVideo<RtPlatform>)) {
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(&device, Arm::Nvidia);
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let gpu = crate::graphics::video_choice::rt_nvidia_gpu(&device);
        let video = NvidiaVideo::<RtPlatform>::new(&device, gpu, &runtime);
        body(&device, video.expect("NVDEC on the device's GPU"));
    });
}

/// Runs `body` on that arm without the lease the video holds, its context lingering for
/// [`LINGER`].
fn on_the_arm(body: impl FnOnce(&<RtPlatform as Platform>::Device, &Arc<NvidiaVideo<RtPlatform>>)) {
    on_the_open_arm(|device, mut video| {
        video.gpu.linger_for(LINGER);
        video._held = None;
        body(device, &Arc::new(video));
    });
}

/// Whether CUDA says the GPU's primary context is active, whoever in the process holds it.
fn active<P: Platform>(video: &NvidiaVideo<P>) -> bool {
    context_is_active(&video.address).expect("the context's state")
}

/// Whether the context goes within a minute: the open's own watch may still wait out its ten
/// seconds, and then the thread that lets it go asks NVDEC eight caps and has the driver release
/// the context, which may take long where the host is busy.
fn goes<P: Platform>(video: &NvidiaVideo<P>) -> bool {
    for _ in 0..6000 {
        if !active(video) && !video.gpu.is_open() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

/// CUDA's context stays active with no session ever made, past the minute an idle one lingers, so
/// that a guest's desktop has the clocks it holds up, and goes with the video.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_context_is_active_from_the_videos_open_to_its_end() {
    on_the_open_arm(|_, video| {
        std::thread::sleep(Duration::from_secs(65));
        assert!(active(&video), "a video with no session holds it");
        let address = video.address.clone();
        drop(video);
        let active = || context_is_active(&address).expect("the context's state");
        let gone = (0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            !active()
        });
        assert!(gone, "the video's end lets it go");
    });
}

/// Without the video's own lease, CUDA's context goes after the video opened with no session, is
/// active while a VideoToolbox session lives, however long it decodes nothing, and goes again after
/// its end, though the memory its pictures landed in, whose pages it registered, and a device cache
/// CUDA imported live on. The next session decodes as the first did.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_context_is_active_only_while_a_session_uses_it() {
    on_the_arm(|device, video| {
        let (width, height) = (1920u32, 1080u32);
        let (columns, rows) = (1920, 1080);
        let (sets, packets) = {
            let params = params(Profile::H264High, width, height);
            let mut encoder =
                NvencEncoder::new(video.open_gpu(), &params).expect("an NVENC session");
            let packets: Vec<Vec<u8>> = (0..4)
                .map(|n| {
                    let (y, uv) = frame(columns, rows, n);
                    let packet = (encoder.encode(&RawFrame {
                        luma: (&y, columns),
                        chroma: (&uv, columns),
                        index: n,
                        force_idr: n % 2 == 0,
                    }))
                    .expect("a frame NVENC takes");
                    packet.expect("a packet").data.clone()
                })
                .collect();
            // Asked while the encoder holds the context: after its end the context goes in a
            // second, which a busy host may take to get here.
            assert!(active(video), "the encoder's");
            (encoder.sequence_parameters().to_vec(), packets)
        };
        assert!(goes(video), "no session yet");

        let layout = surface_layout(*b"420v", (width, height), 0x400, 1984);
        let memory = pages_memory((layout.planes[1].offset + 1984 * 540).next_multiple_of(PAGE));
        let shared = Shared(Arc::clone(video));
        let mut landed = Vec::new();
        for session in 0..2 {
            let start = video.runtime.now();
            let mut guest = (shared.guest_decoder(RGFX_VIDEO_CODEC_H264)).expect("a decoder");
            let mut decode = |n: usize| {
                memory.pages.fill(UNTOUCHED);
                let output = GuestOutput {
                    layout: layout.clone(),
                    memory: &memory,
                    buffer: None,
                    buffer_on_ask: None,
                };
                let sets: &[u8] = if n == 0 { &sets } else { &[] };
                let decoded = guest.decode(sets, &packets[n], &output, None);
                assert!(
                    matches!(decoded, Ok(HARDWARE)),
                    "session {session}, picture {n}: {decoded:?}"
                );
                landed.push(memory.pages.bytes().to_vec());
            };
            decode(0);
            println!(
                "session {session}: its first picture {:.1} ms after its start",
                video.runtime.elapsed_since(start).as_secs_f64() * 1e3
            );
            decode(1);
            assert!(active(video));
            // A cache's import, as a device session's pictures land in.
            let cache = device
                .new_exportable_buffer_of_length(
                    1 << 20,
                    STORAGE_PRIVATE,
                    None,
                    SurfaceHandle::Opaque,
                    false,
                )
                .expect("an exportable buffer");
            let life = MemoryLife::new();
            let imports = video.imports().expect("CUDA's imports");
            let import = imports.get_or_make(
                &life.identity(),
                0,
                || import::<RtPlatform>(&cache, &video.open_gpu()),
                || "gone".to_owned(),
            );
            drop(import.expect("the cache's import"));
            std::thread::sleep(LINGER * 3);
            assert!(active(video), "a session that decodes nothing holds it");
            decode(2);
            decode(3);
            drop(guest);
            assert!(goes(video), "session {session} ended");
            assert!(imports.is_empty());
            drop((cache, life));
        }
        let (first, second) = landed.split_at(4);
        assert!(first == second, "the second session's pictures");
    });
}

/// Every answer the guest gets of a stream before its session (`guest_declines`) is, byte for byte,
/// what NVDEC's caps asked at that moment make of it, for every codec, chroma format and depth from
/// 8 to 16 bits, at sizes within and outside the caps; and no stream of a kind the codec modules
/// decode has the context opened for it once it is gone.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn the_guest_is_told_of_a_stream_as_nvdec_answers_it_with_the_context_gone() {
    on_the_arm(|_, video| {
        // NVDEC's own answers, each asked of it here, past what the crate keeps.
        let gpu = video.open_gpu();
        let asked = std::cell::RefCell::new(HashMap::new());
        let live = |codec: NvdecCodec, chroma: ChromaFormat, bits: u32| {
            (asked.borrow_mut())
                .entry(format!("{codec:?} {chroma:?} {bits}"))
                .or_insert_with(|| {
                    decode_capabilities_now(&gpu, codec, chroma, bits)
                        .map_err(|error| error.to_string())
                })
                .clone()
        };
        let mut streams = Vec::new();
        for codec in [Codec::H264, Codec::Hevc, Codec::Vp9] {
            for chroma_format_idc in 0..=3 {
                for bits in 8..=16 {
                    for (width, height) in [(16, 16), (1920, 1088), (8192, 4320), (16384, 16384)] {
                        for (profile, range_extensions) in [
                            (0, false),
                            (1, false),
                            (2, false),
                            (3, false),
                            (4, codec == Codec::Hevc),
                        ] {
                            streams.push(Stream {
                                codec,
                                profile,
                                chroma_format_idc,
                                luma_bits: bits,
                                chroma_bits: bits,
                                width,
                                height,
                                range_extensions,
                            });
                        }
                    }
                }
            }
        }
        let number = |stream: &Stream| match stream.codec {
            Codec::H264 => RGFX_VIDEO_CODEC_H264,
            Codec::Hevc => RGFX_VIDEO_CODEC_HEVC,
            _ => RGFX_VIDEO_CODEC_VP9,
        };
        let expected: Vec<Option<String>> = (streams.iter())
            .map(|stream| match stream.codec {
                Codec::Vp9 => declines_vp9(video.vp9.as_ref(), &live, stream),
                _ => declines(&live, number(stream), stream),
            })
            .collect();
        drop(gpu);
        assert!(goes(video), "no session");
        let shared = Shared(Arc::clone(video));
        // The kinds the codec modules decode first, which open nothing.
        let decoded = |stream: &Stream| match stream.codec {
            Codec::H264 => stream.luma_bits == 8,
            // Main 10's 9 bits, which no known encoder makes, are asked as such a stream comes.
            _ => matches!(stream.luma_bits, 8 | 10 | 12),
        };
        for known in [true, false] {
            for (stream, expected) in streams.iter().zip(&expected) {
                if decoded(stream) == known {
                    let answer = shared.guest_declines(number(stream), stream);
                    assert_eq!(&answer, expected, "{stream:?}");
                    let opened = known && video.gpu.is_open();
                    assert!(!opened, "it opened the context: {stream:?}");
                }
            }
        }
        let taken = expected.iter().filter(|answer| answer.is_none()).count();
        println!("{} streams, {taken} taken", streams.len());
        assert!(taken != 0, "NVDEC decodes some");
    });
}
