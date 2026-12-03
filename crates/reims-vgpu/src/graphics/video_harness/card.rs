//! The harness's leg on a card: the rt platform, the guest's RAM as QEMU gives the device (a
//! sealed memfd's shared mapping, `decode::surface_pages::costs::guest_ram`), and the arm the
//! test names, VA-API's or NVDEC's, on the rt device's GPU, which the test checks
//! (`video_choice::tested_gpu::check_rt`). The run's clock is the platform's, real time. Opt-in
//! (`#[ignore]`): run on the VA-API host or the NVIDIA host, holding its GPU, as
//!
//! ```sh
//! cargo nextest run -p reims-vgpu --features reims-vgpu/testkit --run-ignored only \
//!   -E 'test(/video_harness::card::/)'
//! ```

use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_video::video_delay::{Point, Schedule};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform as _};

use super::super::decode::GraphicsDecoder;
use super::super::decode::surface_pages::costs::{RAM, Ram, guest_ram};
use super::super::video_choice::tested_gpu::{Arm, check_rt};
use super::super::vt::VtBackend;
use super::{
    GuestBytes, RAM_BYTES, Rig, Run, Stream, Verdict, failed_decodes_said_once_a_kind, host_of,
    run, seeds,
};
use crate::platform::ApiPlatform as _;

/// The card leg's guest RAM, read and written through its mapping.
struct CardBytes(Rc<Ram>);

impl CardBytes {
    /// The `len` bytes at guest-physical `pa`, in the RAM's mapping.
    fn at(&self, pa: u64, len: usize) -> *mut u8 {
        let offset = pa.checked_sub(RAM).expect("an address of the RAM");
        assert!(offset + len as u64 <= RAM_BYTES, "bytes of the RAM");
        // SAFETY: inside the RAM's mapping, as checked above.
        unsafe { self.0.at.add(offset as usize) }
    }
}

impl GuestBytes for CardBytes {
    fn read(&self, pa: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0; len];
        // SAFETY: `len` bytes of the RAM's mapping, which `self.0` keeps mapped; a device may
        // write them meanwhile, as a guest's own read may see.
        unsafe { std::ptr::copy_nonoverlapping(self.at(pa, len), bytes.as_mut_ptr(), len) };
        bytes
    }

    fn fill(&self, pa: u64, len: usize, byte: u8) {
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(self.at(pa, len), byte, len) };
    }
}

/// A rig on the rt platform's device and `arm`, and what it keeps alive; the test fails where
/// the rt device's GPU runs no `arm`, as [`check_rt`] says.
fn rig(arm: Arm) -> (Rig, Box<dyn Any>) {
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
    let host = host_of(Arc::new(backend), Arc::clone(&runtime));
    let name = &device.facts().name;
    let rig = Rig {
        host,
        runtime,
        idle: Box::new(|_| {}),
        bytes: Box::new(CardBytes(Rc::clone(&ram))),
        ram: RAM,
        page,
        leg: format!("{arm:?} on {name}, the rt platform, real time"),
    };
    (rig, Box::new((dec, ram, device, platform)))
}

/// Plays the stream on `arm` under `schedule` for `frames` frames.
fn played(arm: Arm, frames: Option<usize>, schedule: Schedule) -> Run {
    crate::entry::run(|_| {
        let (rig, keep) = rig(arm);
        let played = run(&rig, &Stream::vp9_profile_0(), frames, schedule);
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

/// Audit 3406 on `arm`: each decode a stalled write fails, the hardware's write into the surface
/// answered done 6 s after it began, is counted (`vt-decode-failed`), and said at WARN once for
/// each class of its reason, the rest at debug.
fn a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind(arm: Arm) {
    let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
    let (played, counted, _) = failed_decodes_said_once_a_kind(|| played(arm, Some(3), schedule));
    let failed = (played.frames.iter())
        .filter(|frame| frame.emitted.is_some_and(|status| status != 0))
        .count();
    assert!(
        failed > 0,
        "the stalled write's picture fails: {}",
        played.report()
    );
    assert_eq!(counted, failed as u64, "{}", played.report());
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
