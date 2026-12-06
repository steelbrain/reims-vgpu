//! The fake arm's copied mode, on Linux: its device writes each picture into a scratch of the
//! session's, which the device's GPU copies into the surface the guest lent, by the VA arm's GPU
//! copy into a lent surface (`vaapi`'s `ScratchCopier::copy_picture_into_lent`, which
//! `VaGuestDecoder` reaches where the driver declined to write the surface in place), through the
//! buffer over the surface's pages the session makes at the arm's ask
//! (`GuestOutput::buffer_on_ask`). A picture the copier declines the arm's device writes in place
//! (module `fake`'s way), as VA-API's CPU copies one. The copy's kernel runs on the CPU at its
//! command buffer's completion (`fill::stand_in_fills`), the scratch a dma-buf buffer whose memory
//! the fake platform makes and exports (`World::give_dma_buf_memory`).
//!
//! - **The device's GPU** ([`Gpu`]) completes the copy's command buffer once
//!   [`Point::WriteWait`]'s delay has passed since the arm began the picture, as a GPU that slow
//!   would, and every other command buffer committed since (the scratch's zero fill) at once: a
//!   thread of the fake's for each picture, on the run's clock.
//! - **Its faults**: a copy that ends in an error ([`Gpu::fail_copy`]), whose picture fails, and
//!   a wait that fails while the copy still runs ([`Gpu::lose_wait`], a raise of the copy's
//!   `waitUntilCompleted`, as a lost device answers), whose picture fails, the surface going back
//!   to the guest only once the copy is done (the copier keeps it on `Lingering`).
//! - **What it does not reach**: the copier's copy into an x86-64 guest's device caches
//!   (`GpuCopier::copy`, the video host's landing), which shares the scratch, the kernel and the
//!   waits with the lent path, and whose refusal of a plane in the guest's pages
//!   `vaapi::gpu_copy`'s `a_plane_in_the_guests_pages_is_declined_before_anything_is_written`
//!   holds.

use std::collections::BTreeSet;
use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reims_vgpu_video::core::backend::{BackendError as VideoError, DeviceWrite};
use reims_vgpu_video::core::device_memory::GuestTarget;
use reims_vgpu_video::core::device_wait::poll_until;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::video_delay::{Delay, Point, Schedule};
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::testkit::{CompleteOn, FakePlatform, Step};

use super::super::super::decode::GuestOutput;
use super::super::super::vaapi::{ScratchCopier, ScratchSource, stand_in_fills};
use super::super::super::video_host::BackendError;
use super::super::{Picture, Rig, Verdict, run, seeds};
use super::{FakeVideo, SEEDED_FRAMES, SEEDS, picture, rig_of, stream};

/// How long, on the run's clock, the device's GPU waits for a copy before it fails the copy and
/// any work it holds: past every delay a test asks for.
const GPU_BOUND: Duration = Duration::from_secs(60);

/// The device's GPU of the copied mode, and the faults it is to show, which the arm's decoders
/// share.
pub(super) struct Gpu {
    platform: Arc<FakePlatform>,
    faults: Mutex<Faults>,
}

/// The decodes, by number from a decoder's first, whose copy shows a fault.
#[derive(Default)]
struct Faults {
    /// Whose copy's wait fails while the copy still runs.
    lost_waits: BTreeSet<u64>,
    /// Whose copy ends in an error.
    failed: BTreeSet<u64>,
}

impl Gpu {
    /// The GPU of `platform`'s device: its copy kernel's stand-in run, and its dma-buf buffers
    /// given memory.
    pub(super) fn new(platform: Arc<FakePlatform>) -> Arc<Gpu> {
        stand_in_fills(platform.world());
        platform.world().give_dma_buf_memory(true);
        Arc::new(Gpu {
            platform,
            faults: Mutex::new(Faults::default()),
        })
    }

    /// Has decode `n`'s copy's wait fail while the copy still runs, until [`Gpu::clear_faults`].
    fn lose_wait(&self, n: u64) {
        self.faults.lock().lost_waits.insert(n);
    }

    /// Has decode `n`'s copy end in an error, until [`Gpu::clear_faults`].
    fn fail_copy(&self, n: u64) {
        self.faults.lock().failed.insert(n);
    }

    /// No fault from here on.
    fn clear_faults(&self) {
        *self.faults.lock() = Faults::default();
    }
}

/// One decoder's copies of its pictures (module doc).
pub(super) struct Arm {
    gpu: Arc<Gpu>,
    copier: ScratchCopier<FakePlatform>,
    runtime: Arc<dyn Runtime>,
    /// Whether the copier holds a scratch, so that its next copy makes none: a copy whose wait
    /// failed takes its scratch out of use, and the next makes one, with a zero fill and its wait
    /// first.
    scratch: bool,
}

impl Arm {
    /// A decoder's copies on `gpu`, timed on `runtime`'s clock.
    pub(super) fn new(gpu: &Arc<Gpu>, runtime: &Arc<dyn Runtime>) -> Arm {
        Arm {
            gpu: Arc::clone(gpu),
            copier: ScratchCopier::on(&gpu.platform.device(), Arc::clone(runtime)),
            runtime: Arc::clone(runtime),
            scratch: false,
        }
    }

    /// Lands picture `n` in `output`'s surface by the copy, done once `delay` has passed (module
    /// doc), as `VaGuestDecoder`'s copy by the GPU does: `None` once it is there, or why the
    /// copier declined it, nothing written. `Err` is a copy that failed once submitted, its
    /// picture failed.
    pub(super) fn land(
        &mut self,
        n: u64,
        output: &GuestOutput<'_, FakePlatform>,
        delay: Delay,
    ) -> Result<Option<String>, VideoError> {
        let layout = &output.layout;
        let picture = picture(n, (layout.width, layout.height));
        let (lost, failed) = {
            let faults = self.gpu.faults.lock();
            (faults.lost_waits.contains(&n), faults.failed.contains(&n))
        };
        if lost {
            let skip = u64::from(!self.scratch);
            (self.gpu.platform.script()).after("waitUntilCompleted", skip, lost_wait());
        }
        let status = if failed {
            CommandBufferStatus::ERROR
        } else {
            CommandBufferStatus::COMPLETED
        };
        let surface = || match (output.buffer, output.buffer_on_ask) {
            (Some(buffer), _) => Ok(buffer),
            (None, Some(ask)) => ask(),
            (None, None) => Err("the session makes no buffer over the surface".to_owned()),
        };
        let lent = (layout, output.memory.length().to_u64());
        let copy = GpuCopy::start(&self.gpu.platform, &self.runtime, delay, status);
        let source = Source { picture: &picture };
        let copied = self.copier.copy_picture_into_lent(&source, lent, &surface);
        copy.returned();
        match copied {
            Ok(DeviceWrite::Written) => {
                self.scratch = true;
                Ok(None)
            }
            Ok(DeviceWrite::Declined(why)) => Ok(Some(why)),
            Err(error) => {
                if lost {
                    self.scratch = false;
                }
                Err(VideoError::Malfunction(format!(
                    "the GPU's copy of a picture into its surface: {error}"
                )))
            }
        }
    }
}

/// The fake platform's raise of a wait on a lost device.
fn lost_wait() -> Step {
    Step::Raise {
        name: "NSInternalInconsistencyException".to_owned(),
        reason: "the device is lost".to_owned(),
    }
}

/// The fake arm's picture as the copier takes it: written by the device into the scratch through
/// its memory's dma-buf.
struct Source<'a> {
    picture: &'a Picture,
}

impl ScratchSource for Source<'_> {
    fn bit_depth(&self) -> u32 {
        8
    }

    fn crop_origin(&self) -> (u32, u32) {
        (0, 0)
    }

    fn coded_size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    fn width(&self) -> u32 {
        self.picture.width as u32
    }

    fn height(&self) -> u32 {
        self.picture.height as u32
    }

    fn write_into(&self, scratch: &GuestTarget<'_>) -> Result<DeviceWrite, BackendError> {
        let planes = scratch.planes();
        let ranges = planes.map(|plane| {
            let rows = plane.rows.saturating_sub(1) as usize;
            (plane.offset, rows * plane.bytes_per_row + plane.row_bytes)
        });
        let dma_buf = (scratch.memory())
            .dma_buf_of(&ranges)
            .map_err(|e| format!("the scratch's dma-buf: {e}"))?;
        let file = std::fs::File::from(dma_buf.fd);
        let width = self.picture.width;
        let rows = [self.picture.height, self.picture.height / 2];
        let bytes = [&self.picture.luma, &self.picture.chroma];
        for (((plane, at), bytes), rows) in planes.iter().zip(&dma_buf.offsets).zip(bytes).zip(rows)
        {
            for row in 0..rows {
                let to = at + (row * plane.bytes_per_row) as u64;
                let from = &bytes[row * width..(row + 1) * width];
                (file.write_all_at(from, to)).map_err(|e| format!("a row's write: {e}"))?;
            }
        }
        Ok(DeviceWrite::Written)
    }
}

/// A picture's copy as the device's GPU runs it (module doc): its thread completes the copy's
/// command buffer once the picture's delay has passed, with the status the picture's fault
/// asks, and every other command buffer committed since at once.
struct GpuCopy {
    /// Set once the copier returned: any copy it submitted is committed by then.
    returned: Arc<AtomicBool>,
}

impl GpuCopy {
    /// Starts the GPU's thread of a picture whose copy the copier is about to make on
    /// `platform`'s device, done once `delay` has passed, ending with `status`.
    fn start(
        platform: &Arc<FakePlatform>,
        runtime: &Arc<dyn Runtime>,
        delay: Delay,
        status: CommandBufferStatus,
    ) -> GpuCopy {
        let world = Arc::clone(platform.world());
        let before = world.committed();
        let returned = Arc::new(AtomicBool::new(false));
        let (copier_returned, clock) = (Arc::clone(&returned), Arc::clone(runtime));
        let run = move || {
            let mut left = Vec::new();
            let deadline = clock.deadline_in(GPU_BOUND);
            let ended = poll_until(&*clock, deadline, || {
                // Read first: a copy submitted is committed before the copier returns.
                let returned = copier_returned.load(Ordering::SeqCst);
                left = (world.committed().into_iter())
                    .filter(|id| !before.contains(id))
                    .collect();
                let mut copy = None;
                for &id in &left {
                    if !world.runs_stand_in(id) {
                        world.complete(
                            id,
                            CommandBufferStatus::COMPLETED,
                            None,
                            CompleteOn::Caller,
                        );
                    } else if copy.is_none() {
                        copy = Some(id);
                    }
                }
                match copy {
                    None => returned.then_some(()),
                    Some(_) if delay.holds() => None,
                    Some(id) => {
                        world.complete(id, status, None, CompleteOn::Caller);
                        Some(())
                    }
                }
            });
            if ended.is_none() {
                for id in left {
                    world.complete(id, CommandBufferStatus::ERROR, None, CompleteOn::Caller);
                }
            }
        };
        (runtime.spawn("rvg-fake-gpu", Box::new(run))).expect("the fake GPU's thread");
        GpuCopy { returned }
    }

    /// Says that the copier returned.
    fn returned(&self) {
        self.returned.store(true, Ordering::SeqCst);
    }
}

/// A rig of the fake arm in its copied mode, what it keeps alive, and its GPU.
fn copied_rig() -> (Rig, Box<dyn std::any::Any>, Arc<Gpu>) {
    let mut made = None;
    let (rig, keep) = rig_of(|p, runtime| {
        let gpu = Gpu::new(Arc::clone(p));
        made = Some(Arc::clone(&gpu));
        FakeVideo {
            runtime,
            missing_first: 0,
            copied: Some(gpu),
        }
    });
    (rig, keep, made.expect("the rig's GPU"))
}

/// Each of `seeds`' runs of [`SEEDED_FRAMES`] frames on one rig, its copies' delays drawn from
/// `menu`, with the faults `faults` puts on the GPU for that seed: every rule kept, and every
/// frame the stream's picture but those `failed` names, which fail.
fn each_seed_keeps_the_rules(
    menu: &[Duration],
    faults: impl Fn(u64, &Gpu),
    failed: impl Fn(u64) -> Vec<i64>,
) {
    let (rig, _keep, gpu) = copied_rig();
    let stream = stream();
    for seed in seeds(&SEEDS) {
        gpu.clear_faults();
        faults(seed, &gpu);
        let schedule = Schedule::seeded(seed, Point::WriteWait, SEEDED_FRAMES as u32, menu);
        let played = run(&rig, &stream, Some(SEEDED_FRAMES), schedule);
        played.assert_kept();
        assert_eq!(played.frames.len(), SEEDED_FRAMES, "{}", played.report());
        let failed = failed(seed);
        for frame in &played.frames {
            if failed.contains(&frame.frame) {
                assert!(
                    matches!(frame.verdict, Verdict::Failed(_)),
                    "frame {} fails: {}",
                    frame.frame,
                    played.report()
                );
            } else {
                assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
            }
        }
    }
}

/// The copies' delays the seeded tests draw from: up to 4.5 s, short of the device's 5 s wait.
const MENU_MS: [u64; 8] = [0, 0, 0, 1, 40, 300, 2_000, 4_500];

/// The frame of seed `seed`'s fault: one of the run's frames past its first, whose copy makes
/// the session's scratch.
fn fault_frame(seed: u64) -> u64 {
    1 + seed.wrapping_mul(5) % (SEEDED_FRAMES as u64 - 1)
}

/// With no delay, each picture the GPU copies into the surface the guest lent is the stream's,
/// and every rule is kept.
#[test]
fn every_copied_picture_lands_as_the_stream_has_it() {
    let (rig, _keep, _gpu) = copied_rig();
    let played = run(&rig, &stream(), None, Schedule::new());
    played.assert_kept();
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
    assert_eq!(played.reached(Point::WriteWait), played.frames.len());
}

/// The GPU's copies slowed by up to 4.5 s each: each picture still lands, and each surface goes
/// back to the guest only once its copy is done, the copier's wait for it what holds it.
#[test]
fn seeded_slow_copies_keep_the_rules() {
    let menu = MENU_MS.map(Duration::from_millis);
    each_seed_keeps_the_rules(&menu, |_, _| {}, |_| Vec::new());
}

/// A copy that ends in an error, at a seeded frame, the copies slowed as above: its picture
/// fails, its surface goes back once the GPU is done with it, and the session's later copies
/// land theirs.
#[test]
fn seeded_failed_copies_fail_their_pictures_alone() {
    let menu = MENU_MS.map(Duration::from_millis);
    each_seed_keeps_the_rules(
        &menu,
        |seed, gpu| gpu.fail_copy(fault_frame(seed)),
        |seed| vec![fault_frame(seed) as i64],
    );
}

/// A copy whose wait fails while the copy still runs, at a seeded frame, the copies slowed as
/// above: its picture fails, its surface goes back to the guest only once the copy is done (the
/// copier keeps the copy on `Lingering`), and the session's later copies, on a new scratch, land
/// theirs.
#[test]
fn seeded_lost_waits_hold_their_surfaces_until_their_copies_end() {
    let menu = MENU_MS.map(Duration::from_millis);
    each_seed_keeps_the_rules(
        &menu,
        |seed, gpu| gpu.lose_wait(fault_frame(seed)),
        |seed| vec![fault_frame(seed) as i64],
    );
}

/// At a second copy whose wait fails, the session's GPU copies end: both pictures fail, and the
/// later ones, which the copier declines, are written into their surfaces by the device in place,
/// each the stream's.
#[test]
fn a_second_lost_wait_ends_the_copies_and_the_rest_land_in_place() {
    let menu = MENU_MS.map(Duration::from_millis);
    each_seed_keeps_the_rules(
        &menu,
        |_, gpu| {
            gpu.lose_wait(2);
            gpu.lose_wait(5);
        },
        |_| vec![2, 5],
    );
}
