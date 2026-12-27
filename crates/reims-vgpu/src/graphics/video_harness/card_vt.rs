//! The harness's leg on a Mac host's card: the rt platform, the guest's RAM as QEMU gives the
//! device on a Mac (anonymous memory, `decode::surface_pages::guest_ram::guest_ram`), and
//! VideoToolbox's arm (`graphics::videotoolbox`), whose hardware decoder decodes each picture
//! and whose GPU copy writes it into the surface the guest lent. The streams are H.264 High
//! ([`Stream::h264_high`]), VP9 Profile 0 ([`Stream::vp9_profile_0`]) and, on a Mac whose
//! hardware decodes AV1, its Main ([`Stream::av1_main`]). The run's clock is the platform's, real
//! time. Opt-in (`#[ignore]`): run on a Mac host, holding its GPU, as
//!
//! ```sh
//! cargo nextest run -p reims-vgpu --run-ignored only \
//!   -E 'test(/video_harness::card_vt::/)'
//! ```
//!
//! The arm's wait for its copy has no deadline, so the card legs' stall tests, which hold the
//! write past the device's wait, have no case here: a [`Point::WriteWait`] delay only holds the
//! copy longer, as a slow GPU would.

use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_video::paravirt::Codec;
use reims_vgpu_video::video_delay::{Point, Schedule};
use reims_vgpu_video::videotoolbox;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform as _};

use super::super::decode::GraphicsDecoder;
use super::super::decode::surface_pages::guest_ram::{RAM, guest_ram};
use super::super::vt::VtBackend;
use super::{CardBytes, RAM_BYTES, Rig, Run, Stream, Verdict, host_of, run, run_suspended, seeds};
use crate::platform::ApiPlatform as _;

/// A rig of `codec` on the rt platform's device and VideoToolbox's arm, and what it keeps alive;
/// the test fails where the host's VideoToolbox decodes nothing in hardware.
fn rig(codec: Codec) -> (Rig, Box<dyn Any>) {
    let platform = crate::rt_test_end::platform();
    let device = platform.system_default_device().expect("an rt device");
    let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
    let video = super::super::videotoolbox::open::<RtPlatform>(&device, Arc::clone(&runtime))
        .expect("VideoToolbox's hardware decoders");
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
        leg: format!("VideoToolbox on {name}, the rt platform, real time"),
    };
    (rig, Box::new((dec, ram, device, platform)))
}

/// The streams the leg plays: AV1's where the host's hardware decodes it.
fn streams() -> Vec<Stream> {
    let mut streams = vec![Stream::h264_high(), Stream::vp9_profile_0()];
    if videotoolbox::hardware_decodes(videotoolbox::Codec::Av1) {
        streams.push(Stream::av1_main());
    }
    streams
}

/// Plays `stream` under `schedule` for `frames` frames.
fn played(stream: &Stream, frames: Option<usize>, schedule: Schedule) -> Run {
    crate::entry::run(|| {
        let (rig, keep) = rig(stream.codec);
        let played = run(&rig, stream, frames, schedule);
        drop(rig);
        drop(keep);
        played
    })
}

/// With no delay, each of a stream's pictures lands in the surface the guest lent as ffmpeg or
/// libvpx decodes it, each by the GPU's copy from the hardware decoder's picture, and every rule is
/// kept.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder and the GPU: run on a Mac host"]
fn every_picture_lands_as_the_stream_has_it() {
    for stream in streams() {
        let played = played(&stream, None, Schedule::new());
        played.assert_kept();
        let frames = played.frames.len();
        assert_eq!(frames, stream.samples.len());
        for frame in &played.frames {
            assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
        }
        assert_eq!(
            played.reached(Point::WriteWait),
            frames,
            "a GPU copy for each picture: {}",
            played.report()
        );
    }
}

/// A session whose VM is suspended in the middle of a frame, three times over, goes on with every
/// picture the stream's: after the first, between key frames and, of AV1's stream, at one.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder and the GPU: run on a Mac host"]
fn a_suspended_session_goes_on_with_every_picture_the_streams() {
    for stream in streams() {
        crate::entry::run(|| {
            let (rig, _keep) = rig(stream.codec);
            run_suspended(&rig, &stream, &[1, 9, 16]);
        });
    }
}

/// Each point's seeds' runs, a few frames each: every picture the stream's and every rule kept.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder and the GPU: run on a Mac host"]
fn seeded_delays_keep_the_rules() {
    let menu = [0, 0, 0, 1, 40, 300, 1_500].map(Duration::from_millis);
    for (stream, point) in (streams().iter()).flat_map(|s| Point::ALL.map(|point| (s, point))) {
        for seed in seeds(&[1, 2]) {
            let schedule = Schedule::seeded(seed, point, 8, &menu);
            let played = played(stream, Some(8), schedule);
            played.assert_kept();
            for frame in &played.frames {
                assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
            }
        }
    }
}
