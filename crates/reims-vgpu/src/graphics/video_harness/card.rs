//! The harness's leg on a card: the rt platform, the guest's RAM as QEMU gives the device (a
//! sealed memfd's shared mapping, `decode::surface_pages::guest_ram::guest_ram`), and the arm the
//! test names, VA-API's or NVDEC's, on the rt device's GPU, which the test checks
//! (`video_choice::tested_gpu::check_rt`). The run's clock is the platform's, real time. Opt-in
//! (`#[ignore]`): run on the VA-API host or the NVIDIA host, holding its GPU, as
//!
//! ```sh
//! cargo nextest run -p reims-vgpu --run-ignored only \
//!   -E 'test(/video_harness::card::/)'
//! ```

use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_video::paravirt::Codec;
use reims_vgpu_video::video_delay::{Point, Schedule};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform as _};

use super::super::decode::GraphicsDecoder;
use super::super::decode::surface_pages::guest_ram::{RAM, guest_ram};
use super::super::video_choice::tested_gpu::{Arm, check_rt};
use super::super::vt::VtBackend;
use super::{
    CardBytes, RAM_BYTES, Rig, Run, Stream, Verdict, dropped_until_the_key_frame,
    failed_decodes_said_once_a_kind, host_of, run, run_suspended, seeds,
};
use crate::platform::ApiPlatform as _;

/// A rig of `codec` on the rt platform's device and `arm`, and what it keeps alive; the test fails
/// where the rt device's GPU runs no `arm`, as [`check_rt`] says. `None` for AV1 where its GPU
/// decodes none.
fn rig(arm: Arm, codec: Codec) -> Option<(Rig, Box<dyn Any>)> {
    let platform = crate::rt_test_end::platform();
    let device = platform.system_default_device().expect("an rt device");
    check_rt(&device, arm);
    let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
    let video = match arm {
        Arm::VaApi => super::super::vaapi::open_on_rt(&device, Arc::clone(&runtime)),
        Arm::Nvidia => super::super::nvidia::open::<RtPlatform>(
            &device,
            super::super::video_choice::rt_nvidia_gpu(&device),
            &runtime,
        ),
    };
    let video = video.unwrap_or_else(|| panic!("{arm:?} on the rt device's GPU"));
    assert!(
        video.guest_decodes(),
        "{arm:?} lands VideoToolbox's pictures"
    );
    if codec == Codec::Av1 && video.guest_av1().is_none() {
        return None;
    }
    let page = platform.vm().page_size().max(4096);
    let region = Arc::new(Region::new(0x10_0000).expect("a region"));
    let mut dec = GraphicsDecoder::<RtPlatform>::new(Arc::clone(&platform), region);
    let ram = Rc::new(guest_ram(RAM_BYTES, false));
    let lease = ram.lease(platform.guest_memory(&ram.map));
    let core = CoreMemoryMap::new(Arc::clone(&platform), &ram.map.to_core()).expect("a map");
    dec.set_guest_memory(core, lease);
    assert!(dec.surface_pages_available(), "views of guest RAM");
    let backend = VtBackend::new(
        video,
        dec.lent_views(),
        device.clone_ref(),
        Arc::clone(&runtime),
    );
    let host = host_of(codec, Arc::new(backend), Arc::clone(&runtime));
    let name = &device.facts().name;
    let rig = Rig {
        host,
        runtime,
        idle: Box::new(|_| {}),
        quiet: None,
        bytes: Box::new(CardBytes(Rc::clone(&ram))),
        ram: RAM,
        page,
        luma_at: 0,
        leg: format!("{arm:?} on {name}, the rt platform, real time"),
    };
    Some((rig, Box::new((dec, ram, device, platform))))
}

/// Plays the stream on `arm` under `schedule` for `frames` frames.
fn played(arm: Arm, frames: Option<usize>, schedule: Schedule) -> Run {
    played_at(arm, 0, frames, schedule)
}

/// [`played`], each surface's luma `luma_at` bytes into it ([`Rig::luma_at`](super::Rig)).
fn played_at(arm: Arm, luma_at: u64, frames: Option<usize>, schedule: Schedule) -> Run {
    played_of(arm, &Stream::vp9_profile_0(), luma_at, frames, schedule)
}

/// [`played_at`], the stream `stream`.
fn played_of(
    arm: Arm,
    stream: &Stream,
    luma_at: u64,
    frames: Option<usize>,
    schedule: Schedule,
) -> Run {
    crate::entry::run(|| {
        let (mut rig, keep) = rig(arm, stream.codec).expect("an arm that decodes the stream");
        rig.luma_at = luma_at;
        let played = run(&rig, stream, frames, schedule);
        drop(rig);
        drop(keep);
        played
    })
}

/// With no delay, each of the stream's pictures lands in the surface the guest lent as `vpxdec`
/// decodes it, each by the hardware's own write (VA-API's video processing, NVDEC's copies),
/// and every rule is kept.
fn every_picture_lands_as_the_stream_has_it(arm: Arm) {
    let played = played(arm, None, Schedule::new());
    played.assert_kept();
    let frames = played.frames.len();
    assert_eq!(frames, Stream::vp9_profile_0().samples.len());
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
    assert_eq!(
        played.reached(Point::WriteWait),
        frames,
        "a hardware write for each picture: {}",
        played.report()
    );
}

/// A session whose VM is suspended in the middle of a frame, three times over, goes on on `arm`
/// with every picture the stream's: after the first, between key frames and, of AV1's stream, at
/// one. AV1's is played where the GPU decodes it.
fn a_suspended_session_goes_on_with_every_picture_the_streams(arm: Arm) {
    let streams = [
        Stream::h264_high(),
        Stream::vp9_profile_0(),
        Stream::av1_main(),
    ];
    for stream in streams {
        crate::entry::run(|| match rig(arm, stream.codec) {
            Some((rig, _keep)) => run_suspended(&rig, &stream, &[1, 9, 16]),
            None => {
                assert_eq!(
                    stream.codec,
                    Codec::Av1,
                    "{arm:?} decodes no {}",
                    stream.name
                );
                eprintln!("not run: {arm:?} decodes no AV1 on this GPU");
            }
        });
    }
}

/// [`a_suspended_session_goes_on_with_every_picture_the_streams`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_suspended_session_goes_on_with_every_picture_the_streams_on_va_api() {
    a_suspended_session_goes_on_with_every_picture_the_streams(Arm::VaApi);
}

/// [`a_suspended_session_goes_on_with_every_picture_the_streams`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_suspended_session_goes_on_with_every_picture_the_streams_on_nvdec() {
    a_suspended_session_goes_on_with_every_picture_the_streams(Arm::Nvidia);
}

/// Each sample of a stream of spatial layers, a video call's, lands its largest picture on `arm`
/// as libvpx decodes it, and every rule is kept: the arm's decoder is made for the size the
/// session gives the stream, though its first frame is its smallest.
fn a_stream_of_spatial_layers_lands_its_largest_pictures(arm: Arm) {
    let stream = Stream::vp9_layers();
    let played = played_of(arm, &stream, 0, None, Schedule::new());
    played.assert_kept();
    assert_eq!(played.frames.len(), stream.samples.len());
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
}

/// [`a_stream_of_spatial_layers_lands_its_largest_pictures`] on VA-API, but on Windows, where the
/// arm refuses such a stream (`docs/video/bugs.md`, U39).
#[cfg(not(windows))]
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_stream_of_spatial_layers_lands_its_largest_pictures_on_va_api() {
    a_stream_of_spatial_layers_lands_its_largest_pictures(Arm::VaApi);
}

/// [`a_stream_of_spatial_layers_lands_its_largest_pictures`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_stream_of_spatial_layers_lands_its_largest_pictures_on_nvdec() {
    a_stream_of_spatial_layers_lands_its_largest_pictures(Arm::Nvidia);
}

/// Each point's seeds' runs, a few frames each, its delays short of the device's wait: every
/// picture the stream's and every rule kept.
fn seeded_delays_keep_the_rules(arm: Arm) {
    let menu = [0, 0, 0, 1, 40, 300, 1_500].map(Duration::from_millis);
    for point in Point::ALL {
        for seed in seeds(&[1, 2]) {
            let schedule = Schedule::seeded(seed, point, 8, &menu);
            let played = played(arm, Some(8), schedule);
            played.assert_kept();
            for frame in &played.frames {
                assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
            }
        }
    }
}

/// On VA-API, a surface whose luma lies 32 bytes into it, as CoreVideo lays a plane out where
/// the guest asks no alignment, which neither radeonsi (planes on 256 bytes) nor iHD (the luma
/// at the dma-buf's first byte) writes in place: each picture lands by the session's GPU copy
/// from a scratch the driver's video processing wrote (`vaapi`'s `VaGuestDecoder`, `gpu_copy`),
/// a hardware write for each, as the stream has it, counted (`video-vt-pictures-gpu-copied`),
/// and none by the CPU (`video-vt-pictures-cpu-copied`); every rule is kept. The fake leg has no
/// such test: the copy is the VA-API arm's own, from a dma-buf scratch the driver writes, and the
/// fake leg's arm is no VA-API arm, nor does the fake platform make a dma-buf.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_surface_no_driver_writes_in_place_lands_by_the_gpus_copy_on_va_api() {
    use super::super::vt::{CPU_COPIED, GPU_COPIED};

    let count = crate::platform::counted;
    let (gpu, cpu) = (count(GPU_COPIED), count(CPU_COPIED));
    let played = played_at(Arm::VaApi, 32, None, Schedule::new());
    played.assert_kept();
    let frames = played.frames.len();
    assert_eq!(frames, Stream::vp9_profile_0().samples.len());
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
    assert_eq!(
        played.reached(Point::WriteWait),
        frames,
        "a hardware write for each picture: {}",
        played.report()
    );
    assert_eq!(
        count(GPU_COPIED) - gpu,
        frames as u64,
        "{}",
        played.report()
    );
    assert_eq!(count(CPU_COPIED) - cpu, 0, "{}", played.report());
}

/// [`every_picture_lands_as_the_stream_has_it`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn every_picture_lands_as_the_stream_has_it_on_va_api() {
    every_picture_lands_as_the_stream_has_it(Arm::VaApi);
}

/// [`seeded_delays_keep_the_rules`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn seeded_delays_keep_the_rules_on_va_api() {
    seeded_delays_keep_the_rules(Arm::VaApi);
}

/// [`every_picture_lands_as_the_stream_has_it`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn every_picture_lands_as_the_stream_has_it_on_nvdec() {
    every_picture_lands_as_the_stream_has_it(Arm::Nvidia);
}

/// [`seeded_delays_keep_the_rules`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn seeded_delays_keep_the_rules_on_nvdec() {
    seeded_delays_keep_the_rules(Arm::Nvidia);
}

/// Audit row S12 on `arm`: the hardware's write into the surface the guest lent is answered done
/// 6 s after it began, past the device's 5 s wait (`DEVICE_WAIT`). The decode fails as a
/// malfunction, and its surface goes back to the guest (`rels`) only once the write is done.
/// Fails within the run's bounds, about 6 s, where the session answers at the wait's end.
fn a_stalled_writes_surface_goes_back_only_once_the_write_is_done(arm: Arm) {
    let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
    let played = played(arm, Some(3), schedule);
    assert!(
        played.reached(Point::WriteWait) > 0,
        "a hardware write: {}",
        played.report()
    );
    let first = &played.frames[0];
    assert!(
        first.emitted.is_some_and(|status| status != 0),
        "the stalled write's picture fails: {}",
        played.report()
    );
    played.assert_kept();
}

/// [`a_stalled_writes_surface_goes_back_only_once_the_write_is_done`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_stalled_writes_surface_goes_back_only_once_the_write_is_done_on_va_api() {
    a_stalled_writes_surface_goes_back_only_once_the_write_is_done(Arm::VaApi);
}

/// [`a_stalled_writes_surface_goes_back_only_once_the_write_is_done`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_stalled_writes_surface_goes_back_only_once_the_write_is_done_on_nvdec() {
    a_stalled_writes_surface_goes_back_only_once_the_write_is_done(Arm::Nvidia);
}

/// On VA-API, a decode whose wait is answered done 6 s after it began, past the device's 5 s wait
/// (`DEVICE_WAIT`), its picture's video-processing runs into the surface the guest lent issued
/// right behind it: the GPU finishes both as usual, a delay of the run's own alone, so the runs'
/// wait, asked once past the deadline, answers done. The runs are kept all the same (the VA
/// crate's `keep_runs_behind`), and the decode's answer, with the surface's return to the guest,
/// waits until they are let go (`vt-decode-stall-held`): within the hold, not at its end. The
/// stalled pool's own work holds nothing; each picture after it fails too, the decoder stalled;
/// and once the session ends, every work kept is let go. No GPU work is held: the GPU runs as it
/// would, and the leg runs the test alone on its card, an ordinary run after it.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_stalled_decodes_runs_hold_its_answer_until_they_are_let_go_on_va_api() {
    use reims_vgpu_video::core::device_wait::{DEVICE_WAIT, Lingering};

    use super::super::video_host::STALL_HOLD;
    use super::super::vt::VT_DECODE_STALL_HELD;

    let held = crate::platform::counted(VT_DECODE_STALL_HELD);
    let schedule = Schedule::new().with(Point::DecodeWait, 0, Duration::from_secs(6));
    let played = played(Arm::VaApi, Some(3), schedule);
    played.assert_kept();
    assert!(
        played.reached(Point::DecodeWait) > 0 && played.reached(Point::WriteWait) > 0,
        "a decode's wait, with a hardware write behind it: {}",
        played.report()
    );
    assert_eq!(played.frames.len(), 3, "{}", played.report());
    for frame in &played.frames {
        assert!(
            frame.emitted.is_some_and(|status| status != 0),
            "the stalled decode's picture fails, and each after it: {}",
            played.report()
        );
    }
    let first = &played.frames[0];
    let ((_, lent), rels) = (first.lent.unwrap(), first.rels.unwrap());
    let took = rels.saturating_duration_since(lent);
    assert!(
        took >= DEVICE_WAIT && took < STALL_HOLD,
        "answered once the runs were let go, within the hold: {took:?}, {}",
        played.report()
    );
    assert!(
        crate::platform::counted(VT_DECODE_STALL_HELD) > held,
        "the answer held for the runs behind the stalled decode: {}",
        played.report()
    );
    let kept = || Lingering::made().map_or(0, Lingering::count);
    for _ in 0..150 {
        if kept() == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(kept(), 0, "every work kept let go once the session ended");
}

/// Audit 3406 on `arm`: each decode a stalled write fails, the hardware's write into the surface
/// answered done 6 s after it began, is counted (`vt-decode-failed`), and said at WARN once for
/// each class of its reason, the rest at debug. A picture after it whose reference went with it
/// is dropped (`kVTVideoDecoderReferenceMissingErr`), and counted as that
/// (`vt-decode-reference-missing`), not as a failed decode.
fn a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind(arm: Arm) {
    use super::super::vt::VT_DECODE_REFERENCE_MISSING;
    use reims_vgpu_video::paravirt::status::VIDEO_DECODER_REFERENCE_MISSING;

    let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
    let before = crate::platform::counted(VT_DECODE_REFERENCE_MISSING);
    let (played, counted, _) = failed_decodes_said_once_a_kind(|| played(arm, Some(3), schedule));
    let dropped = crate::platform::counted(VT_DECODE_REFERENCE_MISSING) - before;
    let (missing, failed): (Vec<_>, Vec<_>) = (played.frames.iter())
        .filter_map(|frame| frame.emitted.filter(|&status| status != 0))
        .partition(|&status| status == VIDEO_DECODER_REFERENCE_MISSING);
    assert!(
        !failed.is_empty(),
        "the stalled write's picture fails: {}",
        played.report()
    );
    assert_eq!(
        (counted, dropped),
        (failed.len() as u64, missing.len() as u64),
        "failed and dropped, as counted and as emitted: {}",
        played.report()
    );
    played.assert_kept();
}

/// [`a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind_on_va_api() {
    a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind(Arm::VaApi);
}

/// [`a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind_on_nvdec() {
    a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind(Arm::Nvidia);
}

/// A session on `arm` whose first picture's work, at `point`, is answered done 6 s after it began,
/// past the device's 5 s wait (`DEVICE_WAIT`), its decoder stopped: that picture and the inter
/// frame after it fail, and from the stream's next key frame on each picture lands as `vpxdec`
/// decodes it, on a decoder made again once the late work was done. The first picture's answer,
/// which nothing may hold past the 5 s, is put off by 2 s more, so that the key frame comes once
/// the late work is done. Every rule is kept.
fn a_session_whose_late_work_is_done_starts_again_at_a_key_frame(arm: Arm, point: Point) {
    let stream = Stream::vp9_profile_0().behind_its_first(2);
    let schedule = Schedule::new().with(point, 0, Duration::from_secs(6)).with(
        Point::Answer,
        0,
        Duration::from_secs(2),
    );
    let played = played_of(arm, &stream, 0, Some(6), schedule);
    played.assert_kept();
    assert_eq!(played.frames.len(), 6, "{}", played.report());
    for frame in &played.frames[..2] {
        assert!(
            frame.emitted.is_some_and(|status| status != 0),
            "the late picture and the one after it fail: {}",
            played.report()
        );
    }
    for frame in &played.frames[2..] {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
}

/// [`a_session_whose_late_work_is_done_starts_again_at_a_key_frame`] on VA-API, its decode late.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_session_whose_late_work_is_done_starts_again_at_a_key_frame_on_va_api() {
    a_session_whose_late_work_is_done_starts_again_at_a_key_frame(Arm::VaApi, Point::DecodeWait);
}

/// [`a_session_whose_late_work_is_done_starts_again_at_a_key_frame`] on NVDEC, its copies late.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_session_whose_late_work_is_done_starts_again_at_a_key_frame_on_nvdec() {
    a_session_whose_late_work_is_done_starts_again_at_a_key_frame(Arm::Nvidia, Point::WriteWait);
}

/// A session that starts past the stream's key frame on `arm`, as a guest's second session of a
/// stream may: each frame before the key frame, which predicts from frames the session never
/// decoded, is told the guest as `kVTVideoDecoderReferenceMissingErr`, flagged dropped, with no
/// picture, and counted (`vt-decode-reference-missing`), no decode failed; from the key frame on,
/// each picture lands as `vpxdec` decodes it, and every rule is kept.
fn a_session_started_past_its_key_frame_drops_each_frame_until_it(arm: Arm) {
    let stream = Stream::vp9_profile_0().started_past_its_key_frame(2);
    dropped_until_the_key_frame(|| played_of(arm, &stream, 0, None, Schedule::new()), 2);
}

/// [`a_session_started_past_its_key_frame_drops_each_frame_until_it`] on VA-API.
#[test]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_session_started_past_its_key_frame_drops_each_frame_until_it_on_va_api() {
    a_session_started_past_its_key_frame_drops_each_frame_until_it(Arm::VaApi);
}

/// [`a_session_started_past_its_key_frame_drops_each_frame_until_it`] on NVDEC.
#[test]
#[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
fn a_session_started_past_its_key_frame_drops_each_frame_until_it_on_nvdec() {
    a_session_started_past_its_key_frame_drops_each_frame_until_it(Arm::Nvidia);
}
