//! A video cache's planes over Direct3D 11 textures that the host's video draws its pictures
//! into, on Windows (`decode::surface_cache`'s `exported`, `vaapi`).
//!
//! A cache made for the host's video takes a surface at the first texture the guest makes over
//! one of its planes whole, as on Unix hosts. On Windows, the surface's planes are the platform's
//! textures over two shared Direct3D 11 textures: a luma texture of `R8_UNORM` (8-bit samples)
//! or `R16_UNORM` (16-bit samples), and a chroma texture of `R16_UINT` or `R32_UINT` whose
//! element is one packed pair. reims-vgpu-video's `PlaneDraw` makes them ([`DrawnPlanes::new`])
//! and the platform imports them (`GpuDevice::import_d3d11_surface`). A decode whose planes are
//! the surface's then lands its picture by one draw from the shared Direct3D 12 texture that
//! VA-API decoded it into ([`DrawnPlanes::draw`]). The landing waits for the decode, tells of it
//! done (`Landing::decode_done`), and then draws: a command buffer of the decode alone completes
//! as the decode is done, with the draw running behind it, and every reader of the output waits
//! for the draw (`decode`'s video module docs, "Completed at the decode"). The draw submits its
//! write and waits for it on the landing's thread, and the landing then says the writes are done
//! (`ImportedSurfaceMemory::external_writes_done`), before the session signals the decode. The
//! targets are shared with no keyed mutex: the wait and that acquire order the write before the
//! platform's reads.
//!
//! A new cache's plane shapes owe a fill from its buffer, its make's zeros. A decode that takes
//! the cache's first fill as met takes theirs as met too (`decode::surface_cache`'s
//! `exported`), so the textures are to read zeros wherever its picture's draw does not write
//! them, as that fill would have left them ([`DrawnPlanes::fill_taken`]): the draw clears them
//! to zeros first where its picture is smaller than the planes (reims-vgpu-video's
//! `PlaneTargets::owe_zeros`). Where no picture is drawn, they are cleared alone
//! ([`DrawnPlanes::unwritten`]): a draw that fails, before the CPU's copy, and a command buffer
//! whose decode answered nothing, at its finish. Each such clear is waited for and then said
//! written to the surface's memory (`ImportedSurfaceMemory::external_writes_done`), as a draw's
//! writes are, before the CPU's copy or the command buffer's commit that follows it, so that the
//! platform's later uses of the planes see the zeros. A fill of the shapes from the buffer since
//! leaves them owing nothing ([`DrawnPlanes::filled`]). A picture smaller than the planes owes
//! the zeros whatever the textures held, another picture's: its draw clears them first, so that
//! no texel past it keeps what it held (`video_host`'s module docs, "A short picture").
//!
//! Each draw is counted by picture ([`DRAWN_CODE`]) and by the KiB of its planes' crop
//! ([`DRAWN_KIB_CODE`]). A real Mac decodes straight into the surface the guest reads, so the
//! draw is one GPU pass per picture that a Mac does not make. Each picture not drawn, its draw
//! failed, is counted too ([`UNDRAWN_CODE`]): a degradation, since the CPU's copy then lands it
//! in the textures, read back and staged (`vaapi`'s third way), the first line of each kind of
//! failure logged (`vaapi`'s `copied_because`).
//!
//! **A wait that fails.** A draw or a clear fails only where nothing it submitted may still write
//! the textures (reims-vgpu-video's `DrawError::Failed`), since the CPU's copy, or the commit's
//! later work, writes them after it. Where a call of its wait on its fence's event fails, it
//! polls the fence instead (reims-vgpu-video's `d3d11` module doc, "When a wait fails"), and each
//! draw or clear that did is counted ([`POLLED_CODE`]); where the context's signal of its fence
//! is refused, it is flushed and waits on an event query instead, counted too
//! ([`QUERIED_CODE`]). Each is a degradation, the first failure of each call logged there. A
//! picture's draw, and a clear after a draw that failed, wait by the deadline of the picture's
//! frame, [`DEVICE_WAIT`] from its first wait, which its decode's sync waited by too
//! (`Frame::deadline`), so that the landing's work has one deadline; a clear at a commit, which
//! lands no frame, by `DEVICE_WAIT` from its start. The draws are made with [`DRAW_HOLD`] as
//! their hold: where the GPU has not finished one by its deadline, its fence or event query still
//! answering, its wait holds up to that long more, as a landing whose hardware work stalled does
//! (`super::video_host`), and each draw or clear the GPU finished only then is counted
//! ([`HELD_CODE`]), the first stall logged there. So a picture's landing ends within
//! [`DRAWN_LANDING`] of its frame's first wait. Where no wait answers that the GPU is done with
//! it by then (`DrawError::Unwaited`: the fence short of its value, on its event or by the poll,
//! or the event query not done; or at once, the event query refused too), the process ends at
//! that draw or clear ([`unwaited`]): the GPU may still write the textures, from a pool texture
//! that may by then hold another picture, so neither the CPU's copy nor the platform's reads may
//! follow it.

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::device_memory::MemoryIdentity;
use reims_vgpu_video::core::device_wait::DEVICE_WAIT;
use reims_vgpu_video::core::runtime::MonoTime;
use reims_vgpu_video::vaapi::{DrawError, Frame, PlaneDraw, PlaneTargets, Waited, WaitedOn};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::resource::ImportedSurfaceMemory;
use reims_vgpu_vulkan::core::raise::death::{DeathId, DeathKind, fatal_with_detail};

/// The code of a picture drawn into a cache's planes over Direct3D 11 textures (the module doc),
/// counted per picture. One GPU pass a picture that a Mac does not make.
pub(crate) const DRAWN_CODE: &str = "video-pictures-drawn";

/// The code of the KiB of the planes' crops drawn (the module doc), counted per picture. One GPU
/// pass a picture that a Mac does not make.
pub(crate) const DRAWN_KIB_CODE: &str = "video-drawn-kib";

/// The hold the draws into the textures are made with (`super::vaapi`'s `rt_windows`): how long a
/// draw's or a clear's wait holds past its deadline for the GPU still at it (the module doc, "A
/// wait that fails"), as a landing whose hardware work stalled holds:
/// [`STALL_HOLD`](super::video_host::STALL_HOLD).
pub(crate) const DRAW_HOLD: Duration = super::video_host::STALL_HOLD;

/// The longest a picture's landing into the textures takes from its frame's first wait: the
/// frame's deadline, [`DEVICE_WAIT`] from that wait, which its decode's sync, its draw and a clear
/// after a draw that failed all wait by, and [`DRAW_HOLD`] past it (the module doc, "A wait that
/// fails"): 15 s. A failure's post's wait for the work its sessions took, and a session's end,
/// outlast it (the assertion beside `super::decode`'s `HAND_OFF_WAIT`).
pub(crate) const DRAWN_LANDING: Duration = DEVICE_WAIT.saturating_add(DRAW_HOLD);

/// The code of a picture not drawn into a cache's planes over Direct3D 11 textures, its draw
/// failed, which the CPU's copy lands there instead (the module doc), counted per picture.
pub(crate) const UNDRAWN_CODE: &str = "video-pictures-undrawn";

/// The code of a draw or a clear into a cache's planes over Direct3D 11 textures whose wait on
/// its fence's event failed, which polled the fence instead (the module doc, "A wait that
/// fails"), counted per draw or clear.
pub(crate) const POLLED_CODE: &str = "video-drawn-waits-polled";

/// The code of a draw or a clear into a cache's planes over Direct3D 11 textures whose context's
/// signal of its fence was refused, which waited on an event query instead (the module doc, "A
/// wait that fails"), counted per draw or clear.
pub(crate) const QUERIED_CODE: &str = "video-drawn-waits-queried";

/// The code of a draw or a clear into a cache's planes over Direct3D 11 textures that the GPU
/// finished only past its device's deadline, in the hold after it,
/// [`STALL_HOLD`](super::video_host::STALL_HOLD) (the module
/// doc, "A wait that fails"), counted per draw or clear.
pub(crate) const HELD_CODE: &str = "video-drawn-waits-held";

/// What the process's death at a draw or a clear that no wait answered names (the module doc,
/// "A wait that fails"): `reims-vgpu: fatal: platform call <this>: <why>`.
const UNWAITED_CALL: &str = "the wait for the Direct3D 11 draws into a video cache's planes";

/// The Direct3D 11 textures under a cache's planes, and the draws that write a picture into them.
pub(crate) struct DrawnPlanes {
    /// The draws, one set per GPU's video.
    draw: Arc<PlaneDraw>,
    /// The textures.
    targets: PlaneTargets,
}

impl DrawnPlanes {
    /// The textures of a picture of `size`, of 16-bit samples where `ten_bit`, made by `draw`;
    /// `Err` says why none were made.
    pub(crate) fn new(
        draw: &Arc<PlaneDraw>,
        size: (u32, u32),
        ten_bit: bool,
    ) -> Result<DrawnPlanes, String> {
        Ok(DrawnPlanes {
            draw: Arc::clone(draw),
            targets: draw.targets(size, ten_bit)?,
        })
    }

    /// The textures.
    pub(crate) fn targets(&self) -> &PlaneTargets {
        &self.targets
    }

    /// Draws `frame`'s crop into the textures once its decode is done, telling `decoded` between
    /// the two (the module doc), over zeros where the crop is smaller than them, and counts it,
    /// and its wait where it polled ([`waited`]). `Err` says why it was not drawn, the textures
    /// cleared to the zeros they owe first and said written to `memory`, the surface's
    /// ([`Self::not_drawn`]); `decoded` is told only of a decode that is done. The process ends
    /// at a draw no wait answered ([`unwaited`]).
    pub(crate) fn draw(
        &self,
        frame: &Frame,
        memory: &dyn ImportedSurfaceMemory,
        decoded: &mut dyn FnMut(),
    ) -> Result<(), String> {
        // The frame's one deadline, which its decode's sync waits by (the module doc, "A wait
        // that fails").
        let due = frame.deadline();
        let drawn = frame
            .sync()
            .map_err(|error| DrawError::Failed(error.to_string()))
            .and_then(|()| {
                decoded();
                let texture = (frame.texture()).ok_or_else(|| {
                    DrawError::Failed("the picture lies in no shared texture".to_owned())
                })?;
                let extent = (frame.width(), frame.height());
                let size = self.targets.size();
                if extent.0 < size.0 || extent.1 < size.1 {
                    self.targets.owe_zeros();
                }
                (self.draw).draw(&texture, frame.crop_origin(), &self.targets, extent, due)
            });
        match drawn {
            Ok(how) => waited(how),
            Err(DrawError::Failed(why)) => return Err(self.not_drawn(memory, why, due)),
            Err(DrawError::Unwaited(why)) => unwaited(&why),
        }
        reims_vgpu_vulkan::answer::count_kind(DRAWN_CODE);
        reims_vgpu_vulkan::answer::count_kind_by(DRAWN_KIB_CODE, crop_bytes(frame) >> 10);
        Ok(())
    }

    /// A decode took the fill the cache's plane shapes owe as met: the textures are to read
    /// zeros wherever no picture's draw writes them (the module doc).
    pub(crate) fn fill_taken(&self) {
        self.targets.owe_zeros();
    }

    /// A fill of the plane shapes' images from the cache's buffer was made: the textures owe no
    /// zeros (the module doc).
    pub(crate) fn filled(&self) {
        self.targets.written();
    }

    /// Whether the textures owe zeros ([`Self::fill_taken`]).
    pub(crate) fn owes_zeros(&self) -> bool {
        self.targets.owes_zeros()
    }

    /// A picture whose draw failed, `why`: the textures cleared to the zeros they owe, by `due`,
    /// its frame's deadline, and the hold past it, and said written to `memory`
    /// ([`Self::unwritten_by`]) before the CPU's copy lands the picture, and the picture counted
    /// ([`UNDRAWN_CODE`]). Answers `why`.
    fn not_drawn(&self, memory: &dyn ImportedSurfaceMemory, why: String, due: MonoTime) -> String {
        self.unwritten_by(memory, due);
        undrawn(why)
    }

    /// Clears the textures to the zeros they owe, where no picture is drawn into them (the module
    /// doc), and returns once the GPU did, its wait counted where it polled ([`waited`]); nothing
    /// where they owe none. Then says them written to `memory`, the surface's, so that the
    /// platform's later uses of the planes see what the clear wrote. A failure of either is
    /// logged; a clear that failed is not said written. The process ends at a clear no wait
    /// answered ([`unwaited`]). Its wait's deadline is `DEVICE_WAIT` from its start: a clear at a
    /// commit, which lands no frame (the module doc, "A wait that fails").
    pub(crate) fn unwritten(&self, memory: &dyn ImportedSurfaceMemory) {
        self.unwritten_by(memory, self.draw.due_from_now());
    }

    /// Clears the textures to the zeros they owe as [`Self::unwritten`] does, its wait by `due`
    /// and the hold past it.
    fn unwritten_by(&self, memory: &dyn ImportedSurfaceMemory, due: MonoTime) {
        match self.draw.zero_owed(&self.targets, due) {
            Ok(how) => waited(how),
            Err(DrawError::Failed(why)) => {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = why;
                    "a video cache's Direct3D 11 textures were not cleared to the zeros they \
                     owe: {why}"
                );
                return;
            }
            Err(DrawError::Unwaited(why)) => unwaited(&why),
        }
        if let Err(why) = memory.external_writes_done() {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = why;
                "a video cache's Direct3D 11 textures, cleared to the zeros they owe, were not \
                 said written to the platform: {why}"
            );
        }
    }
}

/// A picture not drawn, `why`, counted by its code ([`UNDRAWN_CODE`]): the CPU's copy lands it
/// (the module doc). Answers `why`.
fn undrawn(why: String) -> String {
    reims_vgpu_vulkan::answer::count_kind(UNDRAWN_CODE);
    why
}

/// A draw's or a clear's wait, `how` it was made, counted by its code where it polled the fence
/// ([`POLLED_CODE`]) or an event query ([`QUERIED_CODE`]; the module doc, "A wait that fails").
fn waited(how: Waited) {
    match how.on {
        WaitedOn::Fence => {}
        WaitedOn::Polled => reims_vgpu_vulkan::answer::count_kind(POLLED_CODE),
        WaitedOn::Queried => reims_vgpu_vulkan::answer::count_kind(QUERIED_CODE),
    }
    if how.held {
        reims_vgpu_vulkan::answer::count_kind(HELD_CODE);
    }
}

/// The process's death at a draw or a clear into the textures that no wait answered, `why`
/// (the module doc, "A wait that fails"): the GPU may still write them, so nothing that would
/// write or read them may follow.
#[cold]
#[inline(never)]
fn unwaited(why: &str) -> ! {
    fatal_with_detail(
        DeathId::Platform {
            kind: DeathKind::Abort,
            call: UNWAITED_CALL,
        },
        why,
    )
}

/// The bytes of `frame`'s crop in its two planes: the luma's samples and the chroma's pairs.
fn crop_bytes(frame: &Frame) -> u64 {
    let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
    let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
    let luma = width * height * sample;
    let chroma = width.div_ceil(2) * height.div_ceil(2) * 2 * sample;
    luma + chroma
}

/// One plane of a video cache's surface over Direct3D 11 textures, as a decode's picture lands
/// in it (the module doc).
pub(crate) struct DrawnTarget<P: Platform> {
    /// The surface's memory, which says the draws' writes are done.
    pub(crate) memory: Arc<dyn ImportedSurfaceMemory>,
    /// The textures under both planes, and their draws.
    pub(crate) planes: Arc<DrawnPlanes>,
    /// The surface's identity, which lives as long as its cache.
    pub(crate) identity: MemoryIdentity,
    /// The plane's image, the cache's plane shape's, which the CPU's copy writes where the draw
    /// is not made.
    pub(crate) texture: P::Texture,
}

impl<P: Platform> DrawnTarget<P> {
    /// Another target of the same plane.
    pub(crate) fn clone_ref(&self) -> Self {
        DrawnTarget {
            memory: Arc::clone(&self.memory),
            planes: Arc::clone(&self.planes),
            identity: self.identity.clone(),
            texture: self.texture.clone_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A surface's memory: how many times its planes were said written.
    #[derive(Default)]
    struct Told(AtomicUsize);

    impl ImportedSurfaceMemory for Told {
        fn external_writes_done(&self) -> Result<(), String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    /// A picture whose draw failed has the textures cleared to the zeros they owe, and then says
    /// them written to the surface's memory, once, before the CPU's copy lands it (the module
    /// doc); the picture is counted not drawn, and its draw's why is what the landing logs.
    #[test]
    #[ignore = "needs Direct3D 11 on the default adapter: run on the Windows host"]
    fn a_picture_not_drawn_says_its_zeros_written_to_the_surface() {
        let runtime = reims_vgpu_video::core::runtime::StdRuntime::shared();
        let hold = crate::graphics::video_host::STALL_HOLD;
        let draw = Arc::new(PlaneDraw::new(None, runtime, hold).expect("the plane draws"));
        let drawn = DrawnPlanes::new(&draw, (64, 48), false).expect("the textures");
        drawn.fill_taken();
        assert!(drawn.owes_zeros(), "owed before");
        let memory = Told::default();
        let why = drawn.not_drawn(&memory, "the draw failed".to_owned(), draw.due_from_now());
        assert_eq!(why, "the draw failed");
        assert!(!drawn.owes_zeros(), "the zeros written");
        assert_eq!(memory.0.load(Ordering::SeqCst), 1, "said written once");
    }

    /// Each picture not drawn is counted by its code, one a picture, in the degradation counts,
    /// and its draw's why is what the landing logs (the module doc).
    #[test]
    fn a_picture_not_drawn_is_counted_by_its_code() {
        let counted = || {
            (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
                .find(|&(code, _)| code == UNDRAWN_CODE)
                .map_or(0, |(_, n)| n)
        };
        let before = counted();
        for n in 1..=2 {
            assert_eq!(
                undrawn(format!("draw {n} failed")),
                format!("draw {n} failed")
            );
            assert_eq!(counted(), before + n);
        }
        let in_counts = reims_vgpu_vulkan::answer::degradation_counts();
        assert!(
            (in_counts.iter()).any(|(code, n)| code == UNDRAWN_CODE && *n >= 2),
            "{in_counts:?}"
        );
    }

    /// Each draw or clear whose wait polled its fence, or an event query, or that the GPU
    /// finished only in the hold, is counted by its code, one a wait, in the degradation counts;
    /// one that waited on the fence's event in time is not (the module doc, "A wait that fails").
    #[test]
    fn a_wait_that_polled_is_counted_by_its_code() {
        let counted = |of: &str| {
            (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
                .find(|&(code, _)| code == of)
                .map_or(0, |(_, n)| n)
        };
        let waited_on = |on: WaitedOn, held: bool| Waited { on, held };
        for (how, code) in [
            (waited_on(WaitedOn::Polled, false), POLLED_CODE),
            (waited_on(WaitedOn::Queried, false), QUERIED_CODE),
            (waited_on(WaitedOn::Fence, true), HELD_CODE),
        ] {
            let before = counted(code);
            waited(waited_on(WaitedOn::Fence, false));
            assert_eq!(counted(code), before);
            for n in 1..=2 {
                waited(how);
                assert_eq!(counted(code), before + n);
            }
            let in_counts = reims_vgpu_vulkan::answer::degradation_counts();
            assert!(
                (in_counts.iter()).any(|(c, n)| c == code && *n >= 2),
                "{in_counts:?}"
            );
        }
    }

    /// A draw or a clear that no wait answered ends the process there, named by its wait, with
    /// why (the module doc, "A wait that fails").
    #[test]
    fn a_draw_no_wait_answered_ends_the_process_at_it() {
        use reims_vgpu_vulkan::core::testkit::capture::catch_death;
        let died = catch_death(|| unwaited("the fence's value did not answer"));
        let site = DeathId::Platform {
            kind: DeathKind::Abort,
            call: UNWAITED_CALL,
        }
        .site();
        assert_eq!(died, Err(site));
    }
}
