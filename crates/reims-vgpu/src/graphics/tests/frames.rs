//! The host's frames of a display ([`GraphicsDevice::display_frame_at`], `read`'s module doc):
//! which event makes the next one new, what one costs, whose memory it is and how long it lasts,
//! and, on the Vulkan platform, its bytes against [`GraphicsDevice::read_display`]'s.

use reims_vgpu_vulkan::core::testkit::Step;
use reims_vgpu_vulkan::core::testkit::impls::device::SCRATCH_BUFFER;

use super::*;

/// A frame's bytes at 1920 × 1080, a headless display's mode.
const LENGTH: usize = 1920 * 1080 * 4;

/// A display's screen with no window, whose mode a test changes.
#[derive(Debug)]
struct Resized(Mutex<(u32, u32)>);

impl Screen for Resized {
    fn mode(&self) -> Mode {
        let (width, height) = *self.0.lock();
        Mode {
            width,
            height,
            refresh_mhz: 60_000,
            scale_120ths: 0,
        }
    }
    fn scanout(&self, _scanout: Option<Scanout>) {}
    fn present(&self) {}
    fn cursor_image(&self, _image: Option<CursorImage>) {}
    fn cursor_moved(&self, _x: i32, _y: i32, _visible: bool) {}
    fn power(&self, _on: bool) {}
}

/// Of `sels`, what asks the platform for GPU work or for something to do it with.
fn asked(sels: Vec<&'static str>) -> Vec<&'static str> {
    const ASKS: [&str; 7] = [
        "commandBuffer",
        "renderCommandEncoderWithDescriptor:",
        BLIT_ENCODER,
        "commit",
        "waitUntilCompleted",
        "newTextureWithDescriptor:",
        SCRATCH_BUFFER,
    ];
    (sels.into_iter())
        .filter(|sel| ASKS.contains(sel))
        .collect()
}

/// `PRESENT_SURFACE` that keeps what the display shows, for the colour set before it.
fn keep() -> Vec<u8> {
    let mut present = RgfxPresentSurface::read_from_bytes(&present_surface(0)).unwrap();
    present.flags = RGFX_PRESENT_KEEP;
    present.as_bytes().to_vec()
}

/// A display that shows a presented surface gives one frame and then none, with nothing asked of
/// the platform, until an event changes what it shows: a present, a colour, the panel's going off
/// and on, and a recovery of the GPU device each make one new frame, whose count is one past the
/// last, and none after it. The device's reset makes one too, once its threads have taken it. A
/// host that names no frame, or an older one, has the frame again under its count
#[test]
fn a_frame_is_new_after_each_event_and_none_comes_between() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let (mut guest, _ring) = surface_and_queue(&device);
    let present = present_surface(0x77);
    assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);

    let mut has = 0;
    let mut one_new = |event: &str| {
        let frame = device.display_frame_at(0, has).unwrap().expect(event);
        assert_eq!(frame.count(), has + 1, "{event}");
        assert_eq!(frame.size(), (1920, 1080), "{event}");
        has = frame.count();
        drop(frame);
        let mark = log.mark();
        for _ in 0..3 {
            assert!(
                device.display_frame_at(0, has).unwrap().is_none(),
                "{event}"
            );
        }
        let asked = asked(log.sels_since(mark));
        assert!(asked.is_empty(), "{event}: {asked:?}");
        has
    };
    one_new("the first");
    let present = present_surface(0x77);
    assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
    one_new("a present of the surface it shows");
    guest.send(
        &device,
        color_matrix([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]),
    );
    assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
    one_new("a colour");
    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    one_new("the panel off");
    assert_eq!(
        answered(&device, &mut guest, display_power(1)),
        RGFX_STATUS_OK
    );
    one_new("the panel on");
    platform.world().recover();
    let last = one_new("a recovery");
    for older in [0, last - 1] {
        let again = device.display_frame_at(0, older).unwrap();
        assert_eq!(again.expect("a frame it does not have").count(), last);
    }
    // The device's threads take the reset, and what it changes, after the call.
    device.reset();
    let mut has = last;
    let settled = eventually(|| {
        let frame = device.display_frame_at(0, has).unwrap();
        has = frame.as_ref().map_or(has, DisplayFrame::count);
        frame.is_none() && has > last
    });
    assert!(settled, "the reset: {has} after {last}");
    assert_eq!(
        device.display_frame_at(1, 0).unwrap_err(),
        Error::InvalidArgument,
        "a display past the count"
    );
}

/// A mode of another size makes a new frame of that size, once; a frame the host has of the old
/// size keeps its bytes
#[test]
fn a_frame_is_new_after_a_resize() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let (mut guest, _ring) = surface_and_queue(&device);
    let present = present_surface(0x77);
    assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
    let screen = Arc::new(Resized(Mutex::new((64, 32))));
    let read = device.reads[0].at_screen(Arc::clone(&screen) as Arc<dyn Screen>);
    let small = read.frame(0, false).unwrap().unwrap();
    assert_eq!(
        (small.size(), small.pixels().len()),
        ((64, 32), 64 * 32 * 4)
    );
    assert!(read.frame(small.count(), false).unwrap().is_none());
    *screen.0.lock() = (128, 32);
    let large = read.frame(small.count(), false).unwrap().unwrap();
    assert_eq!(large.count(), small.count() + 1);
    assert_eq!(
        (large.size(), large.pixels().len()),
        ((128, 32), 128 * 32 * 4)
    );
    assert!(read.frame(large.count(), false).unwrap().is_none());
    assert_eq!(small.pixels().len(), 64 * 32 * 4);
}

/// While the display shows the guest's scanout, which the guest writes with no command, every
/// frame is a new one; once a present shows a surface in its place, none comes unasked
#[test]
fn a_scanout_s_frames_are_all_new() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let (mut guest, _ring) = surface_and_queue(&device);
    let scanout = set_scanout(1920, 1080, 1920 * 4);
    assert_eq!(answered(&device, &mut guest, scanout), RGFX_STATUS_OK);
    let mut has = 0;
    for _ in 0..3 {
        let frame = device.display_frame_at(0, has).unwrap().unwrap();
        assert_eq!(frame.count(), has + 1);
        has = frame.count();
    }
    let present = present_surface(0x77);
    assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
    has = device.display_frame_at(0, has).unwrap().unwrap().count();
    assert!(device.display_frame_at(0, has).unwrap().is_none());
}

/// A device made for a load shows black until it, with nothing asked of the platform, which a
/// block of the load's could then not have; the load makes a new frame
#[test]
fn a_frame_before_a_load_is_black_and_the_load_makes_a_new_one() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let bytes = saved(&device).unwrap();
    drop(platform);
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        loads_snapshot: true,
        ..GraphicsConfig::default()
    };
    let loader = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let mark = log.mark();
    let black = loader.display_frame_at(0, 0).unwrap().unwrap();
    assert!(black.in_host_memory());
    assert_eq!(black.pixels().len(), LENGTH);
    assert!(black.pixels().chunks(4).all(|p| p == [0, 0, 0, 0xff]));
    assert!(loader.display_frame_at(0, black.count()).unwrap().is_none());
    let asked = asked(log.sels_since(mark));
    assert!(asked.is_empty(), "{asked:?}");
    assert_eq!(kind(loaded(&loader, &bytes)), Ok(()));
    let frame = loader.display_frame_at(0, black.count()).unwrap();
    assert_eq!(frame.expect("the load's").count(), black.count() + 1);
}

/// A frame is one command buffer, of the draw and the copy into the frame's buffer, and one wait.
/// The GPU writes no frame the host holds: the next is made in another buffer, and the one after
/// in the first's, once the host let go of it
#[test]
fn a_frame_costs_one_wait_and_is_never_written_while_held() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let (mut guest, _ring) = surface_and_queue(&device);
    let mut next = |has: u64| {
        let present = present_surface(0x77);
        assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
        let mark = log.mark();
        let frame = device.display_frame_at(0, has).unwrap().unwrap();
        let sels = log.sels_since(mark);
        let count = |sel: &str| sels.iter().filter(|s| **s == sel).count();
        assert_eq!(count("renderCommandEncoderWithDescriptor:"), 1, "{sels:?}");
        assert_eq!(count(BLIT_ENCODER), 1, "{sels:?}");
        assert_eq!(count("commit"), 1, "{sels:?}");
        assert_eq!(count("waitUntilCompleted"), 1, "{sels:?}");
        assert!(!frame.in_host_memory());
        assert_eq!(frame.pixels().len(), LENGTH);
        (frame, count(SCRATCH_BUFFER))
    };
    let (first, made) = next(0);
    assert_eq!(made, 1);
    let (second, made) = next(first.count());
    assert_eq!(made, 1, "the frame the host holds was written");
    let at = first.pixels().as_ptr();
    assert_ne!(at, second.pixels().as_ptr());
    drop(first);
    let (third, made) = next(second.count());
    assert_eq!(made, 0, "a buffer was made with one to spare");
    assert_eq!(third.pixels().as_ptr(), at);
}

/// Where the platform refuses the frame's buffer, the CPU copies the frame into the host's memory,
/// counted, and the next has a buffer again; where it refuses the copy, the frame fails as a
/// refused draw does, with nothing committed, and the host's frame stays the one it has
#[test]
fn a_frame_whose_buffer_is_refused_is_copied_and_one_whose_copy_is_refused_fails() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let (mut guest, _ring) = surface_and_queue(&device);
    let mut present = || {
        let present = present_surface(0x77);
        assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
    };
    present();
    platform.script().push(SCRATCH_BUFFER, Step::Nil);
    let copied = device.display_frame_at(0, 0).unwrap().unwrap();
    assert!(copied.in_host_memory());
    assert_eq!(copied.pixels().len(), LENGTH);
    assert!(
        device
            .display_frame_at(0, copied.count())
            .unwrap()
            .is_none()
    );

    present();
    platform.script().push(BLIT_ENCODER, Step::Nil);
    let mark = log.mark();
    assert_eq!(
        device.display_frame_at(0, copied.count()).unwrap_err(),
        Error::Metal
    );
    assert!(!log.sels_since(mark).contains(&"commit"));
    let frame = device.display_frame_at(0, copied.count()).unwrap().unwrap();
    assert!(!frame.in_host_memory());
    assert_eq!(frame.count(), copied.count() + 1);
}

/// On the Vulkan platform, a frame is byte for byte what [`GraphicsDevice::read_display`] reads:
/// the guest's scanout at the mode's size, a smaller one scaled, a scanout through a colour, and
/// the black of a panel that is off. A frame the host holds keeps its bytes while later frames are
/// drawn, across a resize and past the device's release
#[test]
fn on_vulkan_a_frame_is_the_read_s_bytes_and_outlives_a_resize_and_the_device() {
    let platform = crate::singleton::platform();
    let device = GraphicsDevice::with_platform(platform, GraphicsConfig::default()).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let write = |width: usize, height: usize, seed: usize| {
        // SAFETY: the scanout lies in the device's region, mapped while the device lives.
        unsafe {
            let base = device.region_base().add(RGFX_ALLOCATIONS_OFFSET as usize);
            for y in 0..height {
                for x in 0..width {
                    let p = [(x + seed) as u8, y as u8, (x ^ y) as u8, 0xff - x as u8];
                    std::ptr::copy_nonoverlapping(p.as_ptr(), base.add((y * width + x) * 4), 4);
                }
            }
        }
    };
    // The frame, which has to be the read's bytes, with its bytes.
    let same = |has: u64, what: &str| {
        let mut read = vec![7u8; LENGTH];
        assert_eq!(
            device.read_display(&mut read),
            ((1920, 1080), Ok(())),
            "{what}"
        );
        let frame = device.display_frame_at(0, has).unwrap().expect(what);
        assert_eq!(frame.size(), (1920, 1080), "{what}");
        let differs = (frame.pixels().iter().zip(&read)).position(|(a, b)| a != b);
        assert_eq!((differs, frame.pixels().len()), (None, LENGTH), "{what}");
        (frame, read)
    };
    write(1920, 1080, 0);
    let scanout = set_scanout(1920, 1080, 1920 * 4);
    assert_eq!(answered(&device, &mut guest, scanout), RGFX_STATUS_OK);
    let (held, held_bytes) = same(0, "the mode's scanout");
    assert!(!held.in_host_memory(), "the platform gave no buffer");
    write(1920, 1080, 90);
    let (next, _) = same(held.count(), "the scanout written again");
    guest.send(
        &device,
        color_matrix([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]),
    );
    assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
    let (next, _) = same(next.count(), "through a colour");
    write(64, 32, 5);
    let small = set_scanout(64, 32, 256);
    assert_eq!(answered(&device, &mut guest, small), RGFX_STATUS_OK);
    let (next, _) = same(next.count(), "a smaller scanout");
    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    let (off, _) = same(next.count(), "the panel off");
    assert!(device.display_frame_at(0, off.count()).unwrap().is_none());
    assert_eq!(
        answered(&device, &mut guest, display_power(1)),
        RGFX_STATUS_OK
    );

    let screen = Arc::new(Resized(Mutex::new((64, 32))));
    let read = device.reads[0].at_screen(Arc::clone(&screen) as Arc<dyn Screen>);
    let before = read.frame(0, false).unwrap().unwrap();
    let before_bytes = before.pixels().to_vec();
    *screen.0.lock() = (1001, 7);
    let after = read.frame(before.count(), false).unwrap().unwrap();
    assert_eq!(
        (after.size(), after.pixels().len()),
        ((1001, 7), 1001 * 7 * 4)
    );
    let mut bytes = vec![7u8; 1001 * 7 * 4];
    assert_eq!(read.read(&mut bytes), ((1001, 7), Ok(())));
    assert!(
        after.pixels() == bytes,
        "the resized frame is not the read's bytes"
    );
    assert!(
        before.pixels() == before_bytes,
        "the frame before the resize changed"
    );
    let after_bytes = after.pixels().to_vec();

    drop(read);
    drop(device);
    assert!(held.pixels() == held_bytes, "the first frame changed");
    assert!(after.pixels() == after_bytes, "the last frame changed");
}
