//! Presents drawn behind their writers (`present`'s module doc, "Drawn behind its writers"): what
//! a window's draw shows before a present's writers have finished, what waits as before, and when
//! the guest is answered.

use reims_vgpu_vulkan::core::testkit::GuestRam;

use super::*;

/// The second queue's rings, past the first's.
const SECOND: (u64, u64) = (SUBMIT + 0x4_0000, COMPLETE + 0x4_0000);

/// Where a cached surface's writers lie in its block, below its runs.
const CACHED_WRITERS: u64 = 0x800;

/// The surfaces: two with a device cache, whose every write is the platform's work, 32 and 16
/// texels wide, and one with none, 64 wide, which the guest's CPU or the host's video may write.
#[derive(Clone, Copy)]
enum Surface {
    Cached32,
    Cached16,
    Uncached64,
}

impl Surface {
    fn id(self) -> u32 {
        match self {
            Surface::Cached32 => 0x77,
            Surface::Cached16 => 0x78,
            Surface::Uncached64 => 0x79,
        }
    }

    fn block(self) -> u64 {
        match self {
            Surface::Cached32 => SURFACE_BLOCK,
            Surface::Cached16 => SURFACE_BLOCK + SURFACE_BLOCK_SIZE,
            Surface::Uncached64 => SURFACE_BLOCK + 0x10_0000,
        }
    }

    fn writers(self) -> u64 {
        self.block()
            + match self {
                Surface::Uncached64 => WRITERS,
                _ => CACHED_WRITERS,
            }
    }
}

/// A device of windows that draw their presents behind the writers, as a window through a
/// swapchain does, context 1's two queues and the three surfaces, with each display showing its
/// scanout. Each command buffer is taken by the GPU's queue at its commit unless the test holds
/// it, and ends as the test says.
struct Rig {
    device: GraphicsDevice<FakePlatform>,
    platform: Arc<FakePlatform>,
    guest: Guest,
    rings: [QueueRing; 2],
    _ram: GuestRam,
}

impl Rig {
    fn new(displays: u32) -> Self {
        const RING_DATA: u32 = 0x1_0000;
        let platform = Arc::new(FakePlatform::new());
        let page = platform.vm().page_size();
        let ram = GuestRam::with_range(SURFACE_RAM, 8 * page).unwrap();
        platform.fake_vm().adopt(&ram);
        let mut map = crate::MemoryMap::new();
        for r in ram.ranges() {
            // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
            unsafe {
                map.push(
                    r.physical_address,
                    r.physical().physical_length,
                    r.host().as_ptr(),
                );
            }
        }
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks::default(),
            window: Some(WindowConfig::default()),
            display_count: displays,
            display_windows: (1..displays).map(|_| WindowConfig::default()).collect(),
            memory_map: Some(map),
            guest_arch: GuestArch::X86_64,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        let mut features =
            u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE) | pages_16k_here();
        if displays > 1 {
            features |= RGFX_FEATURE_MULTI_DISPLAY;
        }
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (features >> 32) as u32);
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), features as u32);
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        // The testkit's platform gives a window no sink, so the device has none draw its presents.
        for (display, presented) in device.control.presented.iter().enumerate() {
            *presented.window.lock() = device.window_of(display);
            presented.draw_behind(true);
        }
        platform.world().set_auto_complete(Some(CompleteOn::Thread));
        let mut guest = Guest::new(&device);
        for (n, rings) in [(1, (SUBMIT, COMPLETE)), (2, SECOND)] {
            assert_eq!(
                create_queue(&device, &mut guest, 1, n, rings, RING_DATA, 0),
                RGFX_STATUS_OK
            );
            handle_made(&device, rings.0);
        }
        guest.send(&device, resource_id_chunk(1, 0));
        for (n, surface) in [Surface::Cached32, Surface::Cached16]
            .into_iter()
            .enumerate()
        {
            let (n, at) = (n as u64, surface.block());
            let (buffer, texture) = (obj(1, 10 + n), obj(1, 20 + n));
            guest.send(&device, block_grant(1, at, SURFACE_BLOCK_SIZE));
            let mut pages = surface_pages_of(&device, 1, at, page, &[(1 + n, 1)]);
            pages.extend_from_slice(
                RgfxSurfacePagesCache {
                    flags: RGFX_SURFACE_PAGES_CACHED,
                    reserved_04: 0,
                }
                .as_bytes(),
            );
            guest.send(&device, pages);
            let seqno = guest.seqno;
            assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
            device.control.decoder().flush_surfaces();
            let mut over = RgfxBufferOverSurfacePages::read_from_bytes(
                buffer_over_surface_pages(buffer, page).as_slice(),
            )
            .unwrap();
            over.block_offset = at;
            guest.send(&device, over.as_bytes().to_vec());
            guest.send(
                &device,
                texture_from_iosurface(
                    texture,
                    1 + n,
                    buffer,
                    surface.id(),
                    32 >> n,
                    CACHED_WRITERS,
                ),
            );
        }
        let at = Surface::Uncached64.block();
        guest.send(&device, block_grant(1, at, 0x1_0000));
        guest.send(&device, buffer_over_host_memory(obj(1, 12), at, 0x1_0000));
        guest.send(
            &device,
            texture_from_iosurface(
                obj(1, 22),
                3,
                obj(1, 12),
                Surface::Uncached64.id(),
                64,
                WRITERS,
            ),
        );
        let rings = [(SUBMIT, COMPLETE), SECOND]
            .map(|(submit, complete)| QueueRing::new(&device, submit, complete, RING_DATA.into()));
        let mut rig = Rig {
            device,
            platform,
            guest,
            rings,
            _ram: ram,
        };
        // A queue's buffers say that the GPU's queue has them once a present that may be drawn
        // behind one waited for it: each queue's first does here, and the displays go back to their
        // scanouts.
        for (queue, surface) in [(1, Surface::Cached32), (2, Surface::Cached16)] {
            rig.publish(queue, 1);
            rig.present(0, Some(surface), &[(queue, 1)]);
            presents_waiting(&rig.device, 1);
            rig.doorbell(queue);
            rig.answered(1);
        }
        rig.present(0, None, &[]);
        rig.answered(1);
        rig.platform.world().set_auto_complete(None);
        assert_eq!(rig.width(0), None);
        rig
    }

    /// The guest commits the buffer at `seqno` on queue `queue`; the host has not taken it.
    fn publish(&mut self, queue: u64, seqno: u64) {
        let message = command_buffer_at(obj(1, queue), 100 * queue + seqno, seqno);
        self.rings[queue as usize - 1].publish(message);
    }

    fn doorbell(&self, queue: u64) {
        let ring = if queue == 1 { SUBMIT } else { SECOND.0 };
        self.device
            .mmio_write(RGFX_REG_DOORBELL.into(), ring as u32);
    }

    /// The guest commits the buffer at `seqno` on queue `queue`, and the host commits it to the
    /// platform: its command buffer there.
    fn commit(&mut self, queue: u64, seqno: u64) -> ObjId {
        let before = self.platform.world().committed();
        self.publish(queue, seqno);
        self.doorbell(queue);
        let after = committed(&self.platform, before.len() + 1);
        *after.iter().find(|id| !before.contains(id)).unwrap()
    }

    /// The guest presents `surface`, or the scanout, on `display`, `writers` (each a queue and a
    /// seqno) named in the surface's record.
    fn present(&mut self, display: u32, surface: Option<Surface>, writers: &[(u64, u64)]) {
        if let Some(surface) = surface {
            let writers: Vec<_> = (writers.iter()).map(|&(q, s)| (obj(1, q), s)).collect();
            write_writers(&self.device, surface.writers(), &writers);
        }
        let id = surface.map_or(0, Surface::id);
        let mut present = RgfxPresentSurface::read_from_bytes(&present_surface(id)).unwrap();
        present.display = display;
        self.guest.send(&self.device, present.as_bytes().to_vec());
    }

    /// The window of `display` draws, as its render thread does once its image is ready.
    /// How many of the frames asked for it answers.
    fn draw(&self, display: usize) -> Option<u64> {
        self.device.control.presented[display].show_behind()
    }

    /// The width of the surface `display` shows; `None` for the scanout.
    fn width(&self, display: usize) -> Option<u64> {
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        let shown = self.device.control.presented[display].shown()?;
        Some(shown.0.width())
    }

    /// Whether the plane may take what `display` shows: its writers have finished.
    fn finished(&self, display: usize) -> bool {
        let shown = self.device.control.presented[display].shown().unwrap();
        !shown.2.unfinished()
    }

    /// How many frames `display`'s window was asked for.
    fn asked(&self, display: usize) -> u64 {
        self.device.window_of(display).unwrap().frames_asked()
    }

    fn end(&self, buffer: ObjId, status: CommandBufferStatus) {
        let world = self.platform.world();
        assert!(world.complete(buffer, status, None, CompleteOn::Caller));
    }

    /// The guest's last `presents` commands, each a present, are answered OK, in their order.
    fn answered(&mut self, presents: u64) {
        for seqno in self.guest.seqno - presents + 1..=self.guest.seqno {
            assert_eq!(answer_of(&mut self.guest, seqno), RGFX_STATUS_OK);
        }
    }
}

/// A present waits while its writer is held back from the GPU's queue; once the queue has it, the
/// window is asked for a frame, and draws the surface, the writer still running. The guest is
/// answered, and the plane may take the surface, once the writer has finished, with no other frame
/// asked for. Shown so as the first picture since the VM's load, it is told of as that.
#[test]
fn a_present_is_drawn_once_the_gpu_has_its_writer_and_answered_at_the_writer_s_end() {
    let mut rig = Rig::new(1);
    rig.device.control.presented[0].answers.loaded();
    rig.platform.world().hold_submissions();
    let writer = rig.commit(1, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    let asked = rig.asked(0);
    rig.draw(0);
    assert_eq!(rig.width(0), None, "drawn ahead of its writer");

    assert_eq!(rig.platform.world().release_submissions(), 1);
    assert_eq!(rig.asked(0), asked + 1, "the window was not asked");
    rig.draw(0);
    assert_eq!(rig.width(0), Some(32));
    assert!(!rig.finished(0));
    let answers = &rig.device.control.presented[0].answers;
    let first = answers.first_since_load(answers.taken());
    assert_eq!(first, None, "the first picture was not told of");
    assert!(quiet(&rig.guest), "answered before its writer finished");

    rig.end(writer, CommandBufferStatus::COMPLETED);
    rig.answered(1);
    assert!(rig.finished(0));
    assert_eq!(rig.asked(0), asked + 1, "a second frame of one picture");
    presents_waiting(&rig.device, 0);
}

/// A writer the GPU's queue had before the guest's present came has the window asked for a frame
/// as the present comes, and two presents behind two buffers of one queue each have it asked.
#[test]
fn a_present_after_its_writer_went_and_each_of_two_on_a_queue_ask_for_a_frame() {
    let mut rig = Rig::new(1);
    let first = rig.commit(1, 2);
    let asked = rig.asked(0);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    assert!(eventually(|| rig.asked(0) == asked + 1));
    rig.draw(0);
    assert_eq!(rig.width(0), Some(32));
    rig.end(first, CommandBufferStatus::COMPLETED);
    rig.answered(1);

    let world = rig.platform.world();
    world.hold_submissions();
    let second = rig.commit(1, 3);
    rig.present(0, Some(Surface::Cached16), &[(1, 3)]);
    presents_waiting(&rig.device, 1);
    let third = rig.commit(1, 4);
    rig.present(0, Some(Surface::Cached32), &[(1, 4)]);
    presents_waiting(&rig.device, 2);
    let asked = rig.asked(0);
    assert_eq!(rig.platform.world().release_submissions(), 2);
    assert_eq!(rig.asked(0), asked + 2);
    assert_eq!(rig.draw(0), Some(asked + 2), "frames the draw answers");
    assert_eq!(rig.width(0), Some(32), "the newest the GPU's queue has");
    rig.end(second, CommandBufferStatus::COMPLETED);
    rig.end(third, CommandBufferStatus::COMPLETED);
    rig.answered(2);
    assert_eq!(rig.width(0), Some(32));
}

/// A present whose writer fails before the GPU's queue has it is shown then, as one whose writer
/// finished is, and one drawn behind a writer that fails later is answered at the failure, once.
#[test]
fn a_present_whose_writer_fails_is_shown_and_answered() {
    let mut rig = Rig::new(1);
    rig.platform.world().hold_submissions();
    let writer = rig.commit(1, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), None);
    rig.end(writer, CommandBufferStatus::ERROR);
    rig.answered(1);
    assert_eq!(rig.width(0), Some(32));
    assert!(rig.finished(0));
    rig.platform.world().release_submissions();

    let writer = rig.commit(1, 3);
    rig.present(0, Some(Surface::Cached16), &[(1, 3)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), Some(16));
    assert!(quiet(&rig.guest));
    rig.end(writer, CommandBufferStatus::ERROR);
    rig.answered(1);
    assert!(rig.finished(0));
    assert!(quiet(&rig.guest), "answered twice");
}

/// A queue's destroy ends what the presents wait for of it: one whose writer the GPU's queue has
/// not is shown, and one drawn behind its writer is answered.
#[test]
fn a_present_whose_writer_s_queue_goes_is_shown_and_answered() {
    for drawn in [false, true] {
        let mut rig = Rig::new(1);
        if !drawn {
            rig.platform.world().hold_submissions();
        }
        let writer = rig.commit(1, 2);
        rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
        let present = rig.guest.seqno;
        presents_waiting(&rig.device, 1);
        rig.draw(0);
        assert_eq!(rig.width(0), drawn.then_some(32));
        let destroy = object_destroy(obj(1, 1));
        rig.guest.send(&rig.device, destroy);
        assert_eq!(answer_of(&mut rig.guest, present), RGFX_STATUS_OK);
        assert_eq!(rig.width(0), Some(32), "drawn behind its writer: {drawn}");
        assert!(rig.finished(0));
        presents_waiting(&rig.device, 0);
        rig.platform.world().release_submissions();
        rig.end(writer, CommandBufferStatus::COMPLETED);
        assert_eq!(rig.width(0), Some(32));
    }
}

/// A present of a surface with no device cache, which the guest's CPU or the host's video may
/// write around the GPU's queue, is shown once its writer has finished, however often the window
/// draws before.
#[test]
fn a_surface_written_around_the_gpu_s_queue_waits_for_its_writer_s_end() {
    let mut rig = Rig::new(1);
    let writer = rig.commit(1, 2);
    let asked = rig.asked(0);
    rig.present(0, Some(Surface::Uncached64), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), None);
    assert_eq!(rig.asked(0), asked);
    rig.end(writer, CommandBufferStatus::COMPLETED);
    rig.answered(1);
    assert_eq!(rig.width(0), Some(64));
    assert!(rig.finished(0));
}

/// A present whose writer comes behind a buffer of the host's video on its queue is shown once
/// that buffer has finished: the writer may read a picture that the GPU's queue does not order.
#[test]
fn a_present_behind_a_video_buffer_waits_for_that_buffer_s_end() {
    let mut rig = Rig::new(1);
    let marks = rig.device.control.presents.queue_taken(obj(1, 1)).unwrap();
    drop(marks.handler(2, true).expect("the queue is named"));
    let (video, writer) = (rig.commit(1, 2), rig.commit(1, 3));
    rig.present(0, Some(Surface::Cached32), &[(1, 3)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), None);
    let asked = rig.asked(0);
    rig.end(video, CommandBufferStatus::COMPLETED);
    assert_eq!(rig.asked(0), asked + 1);
    rig.draw(0);
    assert_eq!(rig.width(0), Some(32));
    rig.end(writer, CommandBufferStatus::COMPLETED);
    rig.answered(1);
}

/// A present behind buffers of two queues has its window asked for one frame, once the GPU's queue
/// has the last of them: at the first there is nothing new to draw. Another display's window, whose
/// presents wait for neither, is asked for none.
#[test]
fn a_present_behind_two_queues_asks_its_own_window_for_one_frame() {
    let mut rig = Rig::new(2);
    let first = rig.commit(1, 2);
    rig.platform.world().hold_submissions();
    let second = rig.commit(2, 2);
    let asked = [rig.asked(0), rig.asked(1)];
    rig.present(0, Some(Surface::Cached32), &[(1, 2), (2, 2)]);
    presents_waiting(&rig.device, 1);
    assert_eq!(rig.asked(0), asked[0], "asked with a writer still to go");
    rig.platform.world().release_submissions();
    assert_eq!([rig.asked(0), rig.asked(1)], [asked[0] + 1, asked[1]]);
    rig.draw(0);
    assert_eq!(rig.width(0), Some(32));
    rig.end(first, CommandBufferStatus::COMPLETED);
    rig.end(second, CommandBufferStatus::COMPLETED);
    rig.answered(1);
    assert_eq!([rig.asked(0), rig.asked(1)], [asked[0] + 1, asked[1]]);
}

/// Presents are drawn in the order the guest made them. A later one whose writer the GPU's queue
/// has waits for an earlier one whose writer it has not; both are then drawn, the later staying as
/// the earlier's writer finishes last, and neither is answered before that.
#[test]
fn an_older_picture_never_comes_after_a_newer_one() {
    let mut rig = Rig::new(1);
    let newer = rig.commit(2, 2);
    rig.platform.world().hold_submissions();
    let older = rig.commit(1, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    rig.present(0, Some(Surface::Cached16), &[(2, 2)]);
    presents_waiting(&rig.device, 2);
    rig.draw(0);
    assert_eq!(rig.width(0), None, "the later overtook the earlier");
    rig.platform.world().release_submissions();
    rig.draw(0);
    assert_eq!(rig.width(0), Some(16));
    rig.end(newer, CommandBufferStatus::COMPLETED);
    assert!(quiet(&rig.guest), "answered ahead of the one before it");
    assert_eq!(rig.width(0), Some(16));
    rig.end(older, CommandBufferStatus::COMPLETED);
    rig.answered(2);
    assert_eq!(rig.width(0), Some(16), "the older picture came back");
}

/// A present that waits for its writers' ends, here the scanout's with none, is shown only once
/// the one drawn before it has finished, and one after it only then too.
#[test]
fn a_present_that_waits_for_the_end_keeps_its_place_among_those_drawn_behind() {
    let mut rig = Rig::new(1);
    let first = rig.commit(1, 2);
    let last = rig.commit(2, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    rig.present(0, None, &[]);
    rig.present(0, Some(Surface::Cached16), &[(2, 2)]);
    presents_waiting(&rig.device, 3);
    rig.draw(0);
    assert_eq!(rig.width(0), Some(32));
    rig.end(first, CommandBufferStatus::COMPLETED);
    assert_eq!(rig.width(0), None);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), Some(16));
    rig.end(last, CommandBufferStatus::COMPLETED);
    rig.answered(3);
}

/// Each display's window draws its own presents: one display's, whose writer the GPU's queue has,
/// is drawn and answered while another's waits for a writer held back, which is then drawn on its
/// own display.
#[test]
fn a_display_s_present_is_drawn_whatever_another_display_s_waits_for() {
    let mut rig = Rig::new(2);
    let second = rig.commit(2, 2);
    rig.platform.world().hold_submissions();
    let first = rig.commit(1, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    let on_first = rig.guest.seqno;
    presents_waiting(&rig.device, 1);
    rig.present(1, Some(Surface::Cached16), &[(2, 2)]);
    let on_second = rig.guest.seqno;
    presents_waiting(&rig.device, 2);
    rig.draw(0);
    rig.draw(1);
    assert_eq!((rig.width(0), rig.width(1)), (None, Some(16)));
    rig.end(second, CommandBufferStatus::COMPLETED);
    assert_eq!(answer_of(&mut rig.guest, on_second), RGFX_STATUS_OK);
    rig.platform.world().release_submissions();
    rig.draw(1);
    assert_eq!((rig.width(0), rig.width(1)), (None, Some(16)));
    rig.draw(0);
    assert_eq!((rig.width(0), rig.width(1)), (Some(32), Some(16)));
    rig.end(first, CommandBufferStatus::COMPLETED);
    assert_eq!(answer_of(&mut rig.guest, on_first), RGFX_STATUS_OK);
}

/// Where the window's frames go around the GPU's queue, or its plane takes them, a present waits
/// for its writer's end, and the window is not asked for a frame before.
#[test]
fn a_window_whose_frames_go_around_the_gpu_s_queue_shows_a_present_at_its_writer_s_end() {
    let mut rig = Rig::new(1);
    rig.device.control.presented[0].draw_behind(false);
    let writer = rig.commit(1, 2);
    let asked = rig.asked(0);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    assert_eq!(rig.width(0), None);
    assert_eq!(rig.asked(0), asked);
    rig.end(writer, CommandBufferStatus::COMPLETED);
    rig.answered(1);
    assert_eq!(rig.width(0), Some(32));
}

/// The device's reset with a present drawn behind its writer: nothing waits after it, and the
/// writer's end, later, changes nothing.
#[test]
fn a_reset_ends_the_wait_of_a_present_drawn_behind_its_writer() {
    let mut rig = Rig::new(1);
    let writer = rig.commit(1, 2);
    rig.present(0, Some(Surface::Cached32), &[(1, 2)]);
    presents_waiting(&rig.device, 1);
    rig.draw(0);
    let (_, _, hold) = rig.device.control.presented[0].shown().unwrap();
    assert!(hold.unfinished());
    let platform = Arc::clone(&rig.platform);
    std::thread::scope(|threads| {
        // The reset may wait for the writer's end.
        threads.spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let (world, end) = (platform.world(), CommandBufferStatus::COMPLETED);
            assert!(world.complete(writer, end, None, CompleteOn::Caller));
        });
        rig.device.reset();
    });
    assert!(!hold.unfinished());
    assert_eq!(rig.device.control.presents.waiting(), 0);
    assert_eq!(rig.width(0), None);
}
