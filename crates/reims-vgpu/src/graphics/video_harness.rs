//! The host-only video harness: a guest's VideoToolbox decoder session played without a guest,
//! over the paravirtual host ([`Host`]), the device's backend of it (`super::vt`'s `VtBackend`)
//! and an arm, with a schedule of delays at named points ([`video_delay`]), so that a bug's
//! timing is reached in a test and not only by a boot.
//!
//! - **Its streams** are our own ([`Stream`]): libvpx's VP9 profile 0 stream of ffmpeg's
//!   `testsrc2`, with each frame's MD5 over its NV12 planes as `vpxdec` decodes it, which the
//!   video crate's VP9 tests read too; and, for a card's arm beside it, x264's H.264 High
//!   stream of the same source, with each frame's MD5 as ffmpeg decodes it
//!   ([`Stream::h264_high`]), and the video crate's AV1 stream of SVT-AV1's
//!   ([`Stream::av1_main`]). Never a guest's.
//! - **What it records** ([`Record`]): each message the guest sends the session and each the
//!   session sends the guest (kind, frame, status, buffer, the surfaces lent and let go of
//!   (`rels`)), at its time on the run's clock; each point a delay was asked at ([`Hit`]); and
//!   each picture's verdict ([`Verdict`]): the guest reads every picture emitted from the surface
//!   it lent and compares its MD5 with the stream's, so that a wrong or stale picture fails a run
//!   whose every status is noErr.
//! - **What a run must keep** ([`Run::faults`]): no surface goes back to the guest before the
//!   hardware's write into it is done ([`Point::WriteWait`]'s delays end); nothing writes a
//!   surface the guest has back (the guest fills it, and finds the fill as it left it); every
//!   picture emitted noErr is the stream's; every frame is answered within [`MESSAGE_BOUND`]
//!   of real time, so a run that would hang fails instead, but for one done once its guest is about
//!   to give the reply up ([`REPLIED_WITHIN`]).
//! - **A suspend** ([`run_suspended`]): as a frame's buffer is asked for, the VM is saved and the
//!   session goes on from the save as a new one, whose decoder starts anew; the rules above hold
//!   across it.
//! - **Seeds**: a seeded test draws its schedule from each seed of its own list
//!   ([`Schedule::seeded`]), or from `RVG_VIDEO_SEED` alone where it is set, read only here; a
//!   failure prints `RVG_VIDEO_SEED=<seed>` and the schedule, which replays the same delays at
//!   the same calls.
//! - **Two legs**: on a card ([`card`], `#[ignore]`d, a VA-API or NVIDIA host's; `card_vt`, a
//!   Mac host's, VideoToolbox's arm), the real arm on the rt platform, its device the run's
//!   clock; and with none ([`fake`], in the default suite),
//!   the fake platform and a fake arm on the platform's virtual clock, where a delay of seconds
//!   is a step of the clock. Each point has a seeded test on the fake leg.

use std::fmt::Write as _;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::rc::Rc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Weak};
use std::thread::ThreadId;
use std::time::Duration;

use reims_vgpu_graphics::VtSurface;
use reims_vgpu_graphics::wire::{RgfxVtSurface, RgfxVtSurfacePlane};
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::{ExitStep, MonoTime, Rings, Runtime, StdRuntime, TimedOut};
use reims_vgpu_video::core::sync::Mutex;
use reims_vgpu_video::paravirt::message::{
    GuestUuid, Message, MessageFlags, MessageHeader, MessageWriter, read_header,
};
use reims_vgpu_video::paravirt::sample_buffer::SampleBuffer;
use reims_vgpu_video::paravirt::status::OsStatus;
use reims_vgpu_video::paravirt::{Codec, Decoder, Host, LentSurface, Link, names};
use reims_vgpu_video::video_delay::{self, Hit, Point, Schedule};
use reims_vgpu_video_conformance::md5::Md5;

use super::GuestSurface;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use super::decode::surface_pages::guest_ram::{RAM, Ram};

#[cfg(target_os = "linux")]
mod card;
#[cfg(target_os = "macos")]
mod card_vt;
mod fake;

/// How long, in real time, the guest waits for each message of the host's before the run fails:
/// past the longest a test's schedule holds a frame (a write's 6 s past the device's 5 s wait,
/// held up to `STALL_HOLD`'s 10 s), well inside nextest's bounds.
pub(super) const MESSAGE_BOUND: Duration = Duration::from_secs(20);

/// How long after a frame, on the run's clock, the host may still reply to it: it leaves a second of
/// the 10 s for which the guest waits, and sends none past it.
const REPLIED_WITHIN: Duration = Duration::from_secs(9);
/// How long the host takes a frame that a save held to have waited for its reply as the VM goes on.
const WAITED_BEFORE: Duration = Duration::from_millis(350);

/// How long, in real time, a run's frames and its settling take before the run fails: twice
/// [`MESSAGE_BOUND`], well inside nextest's bounds.
pub(super) const RUN_BOUND: Duration = Duration::from_secs(40);

/// The real time the guest waits for a message before its rig's idle step.
const SLICE: Duration = Duration::from_millis(1);

/// The surfaces the guest lends, round robin.
const POOL: u64 = 4;

/// Each surface's slot of guest RAM, the first at the rig's RAM: whole pages of any host's.
pub(super) const SLOT: u64 = 0x8_0000;

/// The guest's RAM a rig gives the surfaces.
pub(super) const RAM_BYTES: u64 = POOL * SLOT;

/// The surfaces' rows: a multiple of 256 bytes, as radeonsi imports rows (`vaapi::zero_copy`).
const PITCH: u32 = 768;

/// The byte the guest fills a surface it has back with.
const FILL: u8 = 0x6d;

/// libvpx's VP9 profile 0 stream: 640x360, 30 frames of ffmpeg's `testsrc2`, in IVF.
const VP9P0_IVF: &[u8] = include_bytes!("../../../reims-vgpu-video/src/codec/vp9/tests/vp9p0.ivf");
/// Its frames' MD5s over their NV12 planes as `vpxdec` decodes them, one a line.
const VP9P0_MD5: &str = include_str!("../../../reims-vgpu-video/src/codec/vp9/tests/vp9p0.md5");

/// libvpx's VP9 profile 0 stream of three spatial layers, as a video call's: 640x360, 20 samples
/// of ffmpeg's `testsrc2`, each the picture at 160x90, 320x180 and 640x360, in IVF.
#[cfg(target_os = "linux")]
const VP9_LAYERS_IVF: &[u8] =
    include_bytes!("../../../reims-vgpu-video/src/codec/vp9/tests/vp9svc.ivf");
/// Each sample's largest picture's MD5 over its NV12 planes as libvpx decodes it, one a line.
#[cfg(target_os = "linux")]
const VP9_LAYERS_MD5: &str =
    include_str!("../../../reims-vgpu-video/src/codec/vp9/tests/vp9svc.md5");

/// x264's H.264 High stream: 640x360, 30 frames of ffmpeg's `testsrc2`, one IDR picture and no B
/// slices, so its decode order is its output order, in Annex B (ffmpeg 9.0.2's libx264, x264
/// core 165 r3222: `-profile:v high -pix_fmt yuv420p -crf 23`, `bframes=0:keyint=30`).
#[cfg(any(target_os = "linux", target_os = "macos"))]
const H264_HIGH: &[u8] = include_bytes!("video_harness/streams/high-640x360.264");
/// Each picture's MD5 of [`H264_HIGH`], over its NV12 planes as ffmpeg's decoder writes them
/// (`-pix_fmt nv12 -f framemd5`), in decode order.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const H264_HIGH_MD5: &str = include_str!("video_harness/streams/high-640x360.md5");

/// SVT-AV1's Main stream at 8 bits: 352x288, 17 frames, in IVF.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const AV1_MAIN_IVF: &[u8] =
    include_bytes!("../../../reims-vgpu-video/src/codec/av1/tests/streams/svt-main8.ivf");
/// Its frames' MD5s over their NV12 planes as dav1d decodes them, one a line.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const AV1_MAIN_MD5: &str =
    include_str!("../../../reims-vgpu-video/src/codec/av1/tests/streams/svt-main8.md5");

/// A stream the harness plays: our own, never a guest's.
pub(super) struct Stream {
    pub(super) name: &'static str,
    /// Its codec, which names its format description and its record's box.
    codec: Codec,
    pub(super) width: u32,
    pub(super) height: u32,
    /// Its configuration record: VP9's `vpcC`, H.264's `avcC`, AV1's `av1C`.
    record: Vec<u8>,
    pub(super) samples: Vec<Vec<u8>>,
    /// Each picture's MD5 over its NV12 planes (luma rows, then chroma rows, each row's samples
    /// alone), in decode order.
    pub(super) md5s: Vec<String>,
}

impl Stream {
    /// [`VP9P0_IVF`], its MD5s [`VP9P0_MD5`]'s.
    pub(super) fn vp9_profile_0() -> Stream {
        let samples = ivf_frames(VP9P0_IVF);
        let md5s: Vec<String> = VP9P0_MD5.lines().map(str::to_owned).collect();
        assert_eq!(samples.len(), md5s.len(), "a picture of each sample");
        Stream {
            name: "vp9p0 (libvpx, testsrc2, 640x360)",
            codec: Codec::Vp9,
            width: 640,
            height: 360,
            // Profile 0, level 3.1, 8 bits, 4:2:0 colocated, video range, BT.709.
            record: vec![1, 0, 0, 0, 0, 31, 0x82, 1, 1, 1, 0, 0],
            samples,
            md5s,
        }
    }

    /// [`VP9_LAYERS_IVF`], its MD5s [`VP9_LAYERS_MD5`]'s.
    #[cfg(target_os = "linux")]
    pub(super) fn vp9_layers() -> Stream {
        Stream {
            name: "vp9svc (libvpx, testsrc2, three layers up to 640x360)",
            samples: ivf_frames(VP9_LAYERS_IVF),
            md5s: VP9_LAYERS_MD5.lines().map(str::to_owned).collect(),
            ..Stream::vp9_profile_0()
        }
    }

    /// [`H264_HIGH`], its MD5s [`H264_HIGH_MD5`]'s: its `avcC` of its parameter sets, and each
    /// access unit's NAL units but those, each behind a four-byte length, as a sample carries
    /// them.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn h264_high() -> Stream {
        use reims_vgpu_video::codec::encode::{Codec as Encoded, record::Record};
        use reims_vgpu_video::codec::h264::nal::access_units;
        let mut record = Record::of_annex_b(Encoded::H264, H264_HIGH).expect("its parameter sets");
        let samples: Vec<Vec<u8>> = (access_units(H264_HIGH).into_iter())
            .map(|unit| record.sample_data(unit, false).expect("a sample"))
            .collect();
        let md5s: Vec<String> = H264_HIGH_MD5.lines().map(str::to_owned).collect();
        assert_eq!(samples.len(), md5s.len(), "a picture of each sample");
        Stream {
            name: "high-640x360 (x264, testsrc2, 640x360)",
            codec: Codec::H264,
            width: 640,
            height: 360,
            record: record.current().to_vec(),
            samples,
            md5s,
        }
    }

    /// [`AV1_MAIN_IVF`], its MD5s [`AV1_MAIN_MD5`]'s: its `av1C` of its first sample's sequence
    /// header, Main at 8 bits, 4:2:0.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn av1_main() -> Stream {
        let samples = ivf_frames(AV1_MAIN_IVF);
        let md5s: Vec<String> = AV1_MAIN_MD5.lines().map(str::to_owned).collect();
        assert_eq!(samples.len(), md5s.len(), "a picture of each sample");
        let sequence = reims_vgpu_video::codec::av1::obu::sequence_header_of(&samples[0]);
        Stream {
            name: "svt-main8 (SVT-AV1, 352x288)",
            codec: Codec::Av1,
            width: 352,
            height: 288,
            record: [vec![0x81, 0, 0x0c, 0], sequence.expect("a sequence header")].concat(),
            samples,
            md5s,
        }
    }

    /// The same stream started past its key frame, as a guest's second session of a stream may
    /// start: its samples 1 to `past` first, each predicting from a picture the session never
    /// decoded (no MD5: none lands), then the stream whole from its key frame.
    pub(super) fn started_past_its_key_frame(mut self, past: usize) -> Stream {
        let first: Vec<Vec<u8>> = self.samples[1..=past].to_vec();
        self.samples.splice(0..0, first);
        self.md5s.splice(0..0, vec![String::new(); past]);
        self
    }

    /// The stream's first `n` samples, then the stream whole from its key frame.
    #[cfg(target_os = "linux")]
    pub(super) fn behind_its_first(mut self, n: usize) -> Stream {
        let (samples, md5s) = (self.samples[..n].to_vec(), self.md5s[..n].to_vec());
        self.samples.splice(0..0, samples);
        self.md5s.splice(0..0, md5s);
        self
    }

    /// The same stream, its pictures `picture`'s, as a fake arm lands them: their MD5s.
    pub(super) fn with_pictures(mut self, picture: impl Fn(u64) -> Picture) -> Stream {
        self.md5s = (0..self.samples.len() as u64)
            .map(|n| picture(n).md5())
            .collect();
        self
    }

    /// Its format description, as a guest's VideoToolbox writes one.
    pub(super) fn description(&self) -> Vec<u8> {
        let (name, record_box): (&[u8], &[u8; 4]) = match self.codec {
            Codec::H264 => (b"\x05H.264", b"avcC"),
            Codec::Av1 => (b"\x03AV1", b"av1C"),
            _ => (b"\x03VP9", b"vpcC"),
        };
        let mut bytes = vec![0, 0, 0, 0];
        bytes.extend_from_slice(&self.codec.fourcc().to_be_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xff, 0xff]);
        bytes.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 2, 0, 0, 0, 2, 0]);
        bytes.extend_from_slice(&(self.width as u16).to_be_bytes());
        bytes.extend_from_slice(&(self.height as u16).to_be_bytes());
        bytes.extend_from_slice(&[0, 0x48, 0, 0, 0, 0x48, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 0, 0, 0, 1]);
        let mut compressor = [0; 32];
        compressor[..name.len()].copy_from_slice(name);
        bytes.extend_from_slice(&compressor);
        bytes.extend_from_slice(&[0, 24, 0xff, 0xff]);
        bytes.extend_from_slice(&(self.record.len() as u32 + 8).to_be_bytes());
        bytes.extend_from_slice(record_box);
        bytes.extend_from_slice(&self.record);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        let size = bytes.len() as u32;
        bytes[..4].copy_from_slice(&size.to_be_bytes());
        bytes
    }
}

/// The frames of an IVF stream.
fn ivf_frames(ivf: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&ivf[..4], b"DKIF");
    let mut at = usize::from(u16::from_le_bytes([ivf[6], ivf[7]]));
    let mut frames = Vec::new();
    while at + 12 <= ivf.len() {
        let size = u32::from_le_bytes(ivf[at..at + 4].try_into().unwrap()) as usize;
        at += 12;
        frames.push(ivf[at..at + size].to_vec());
        at += size;
    }
    frames
}

/// A picture's NV12 planes, each row's samples alone: what a fake arm writes.
pub(super) struct Picture {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) luma: Vec<u8>,
    pub(super) chroma: Vec<u8>,
}

impl Picture {
    /// Its MD5, as a stream's are: the luma's rows, then the chroma's.
    pub(super) fn md5(&self) -> String {
        let mut md5 = Md5::new();
        md5.update(&self.luma);
        md5.update(&self.chroma);
        md5.hex()
    }
}

/// The record of the guest's surface `n` of the pool: a `width` by `height` `420v` surface of
/// [`PITCH`]-byte rows, its luma `luma_at` bytes into it and its chroma on the next 16 KiB, in
/// its slot of the RAM from `ram`, in one run of whole pages of `page` bytes.
fn surface(n: u64, (width, height): (u32, u32), luma_at: u64, ram: u64, page: u64) -> VtSurface {
    let chroma_at = (luma_at + u64::from(PITCH) * u64::from(height)).next_multiple_of(0x4000);
    let length = (chroma_at + u64::from(PITCH) * u64::from(height / 2)).next_multiple_of(0x4000);
    assert!(length.next_multiple_of(page) <= SLOT);
    let plane = |offset: u64, width: u32, height: u32| RgfxVtSurfacePlane {
        offset,
        bytes_per_row: PITCH,
        width,
        height,
        reserved_14: 0,
    };
    let mut planes =
        [RgfxVtSurfacePlane::default(); reims_vgpu_graphics::wire::RGFX_VT_SURFACE_PLANES];
    planes[0] = plane(luma_at, width, height);
    planes[1] = plane(chroma_at, width / 2, height / 2);
    VtSurface {
        surface: RgfxVtSurface {
            lend: n + 1,
            length,
            surface_id: 100 + n as u32,
            pixel_format: u32::from_be_bytes(*b"420v"),
            width,
            height,
            plane_count: 2,
            run_count: 1,
            planes,
        },
        runs: vec![(ram + n * SLOT, length.next_multiple_of(page))],
        table: false,
        cache: None,
    }
}

/// The guest's RAM as a leg reaches it, by guest-physical address.
pub(super) trait GuestBytes {
    /// `len` bytes from `pa`.
    fn read(&self, pa: u64, len: usize) -> Vec<u8>;
    /// `len` bytes from `pa` set to `byte`.
    fn fill(&self, pa: u64, len: usize, byte: u8);
}

/// A card leg's guest RAM, read and written through its mapping.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) struct CardBytes(pub(super) Rc<Ram>);

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl CardBytes {
    /// The `len` bytes at guest-physical `pa`, in the RAM's mapping.
    fn at(&self, pa: u64, len: usize) -> *mut u8 {
        let offset = pa.checked_sub(RAM).expect("an address of the RAM");
        assert!(offset + len as u64 <= RAM_BYTES, "bytes of the RAM");
        // SAFETY: inside the RAM's mapping, as checked above.
        unsafe { self.0.at.add(offset as usize) }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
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

/// What a leg gives a run: the host its session opens on, the run's clock, a step of that clock
/// while the guest waits, and the guest's RAM, whose first [`RAM_BYTES`] from `ram` hold the
/// surfaces.
pub(super) struct Rig {
    pub(super) host: Host,
    pub(super) runtime: Arc<dyn Runtime>,
    /// Run while the guest waits, each [`SLICE`] of real time, with the time it waits for where
    /// it waits for one, and none where it waits for a message: a virtual clock's step
    /// ([`QuietClock`]); nothing on a real one.
    pub(super) idle: Box<dyn Fn(Option<MonoTime>)>,
    /// The virtual clock, which is told of what the guest tells the host
    /// ([`QuietClock::telling`]); none on a real one.
    pub(super) quiet: Option<Arc<QuietClock>>,
    pub(super) bytes: Box<dyn GuestBytes>,
    pub(super) ram: u64,
    /// The host's page, whole pages of which the surfaces' runs are.
    pub(super) page: u64,
    /// The luma plane's first byte in each surface the guest lends: 0, or 32 as CoreVideo lays a
    /// plane out where the guest asks no alignment, which no driver's video processing writes in
    /// place (`vaapi::zero_copy`).
    pub(super) luma_at: u64,
    /// The leg, for the record.
    pub(super) leg: String,
}

/// The host of a rig: one decoder of `codec` its list names, the profile and level of the
/// harness's stream of it (H.264 High (100) to level 5.2, VP9 profile 0 to level 6.2), the
/// sessions on `backend`.
pub(super) fn host_of(
    codec: Codec,
    backend: Arc<dyn reims_vgpu_video::paravirt::Backend>,
    runtime: Arc<dyn Runtime>,
) -> Host {
    let (profiles, max_level) = match codec {
        Codec::H264 => (vec![100], 52),
        _ => (vec![0], 62),
    };
    let decoders = vec![Decoder {
        codec,
        profiles,
        max_level,
    }];
    let host = Host::with_backend(decoders, backend, runtime);
    host.keep_for_save();
    host
}

/// A runtime over another's virtual clock that knows when its threads' timed waits and sleeps
/// last began or ended, and the deadlines they wait for, for a rig to move the clock only while
/// nothing moves on it ([`QuietClock::step`]). Every timed wait of the video crates and of the
/// device's backend is a [`Runtime::wait_until`] of their runtime's, and every poll's pause a
/// [`Runtime::sleep_until`]. It knows the sessions' threads too, which it starts: one that waits
/// for nothing has work, however long a busy host gives it no processor.
pub(super) struct QuietClock {
    this: Weak<QuietClock>,
    inner: Arc<dyn Runtime>,
    waits: Mutex<Waits>,
}

/// The waits and sleeps in progress on a [`QuietClock`], and a count of each one's start and end.
#[derive(Default)]
struct Waits {
    moves: u64,
    under_way: Vec<Wait>,
    /// The sessions' threads that have not ended.
    sessions: Vec<ThreadId>,
    /// Those started, which are not among them yet.
    starting: usize,
    /// Those that wait for another thread, which waits for a time of the clock itself
    /// ([`QuietClock::behind`]).
    behind: Vec<ThreadId>,
}

/// A thread's wait or sleep until a deadline.
struct Wait {
    thread: ThreadId,
    deadline: MonoTime,
    /// What the guest told the host since it began, which may be what it waits for.
    told: Option<Told>,
}

/// When the guest told the host something, for a wait under way.
#[derive(Clone, Copy)]
enum Told {
    /// The wait began before it, and ends by it: the guest answers what a session asks alone, and
    /// tells it of a frame as it waits for nothing.
    Since,
    /// The wait began as it was told, at this real time: it may end by it, or be the next one.
    As(MonoTime),
}

/// How long, in real time, a wait that began as the guest told the host something may end by it.
const TOLD_AS: Duration = Duration::from_millis(300);

impl Waits {
    /// Whether a session has work at `now`: its thread waits for nothing, or for a time that has
    /// come, or was told something it has not looked at.
    fn sessions_work(&self, now: MonoTime) -> bool {
        let looks = |wait: &Wait| match wait.told {
            None => false,
            Some(Told::Since) => true,
            Some(Told::As(at)) => StdRuntime.elapsed_since(at) < TOLD_AS,
        };
        let waits = |session: &ThreadId| {
            self.behind.contains(session)
                || (self.under_way.iter())
                    .any(|wait| wait.thread == *session && wait.deadline > now && !looks(wait))
        };
        self.starting > 0 || !self.sessions.iter().all(waits)
    }
}

/// A session's thread, among [`Waits::sessions`] until it ends.
struct SessionThread(Arc<QuietClock>);

impl SessionThread {
    fn started(clock: Arc<QuietClock>) -> Self {
        {
            let mut waits = clock.waits.lock();
            waits.starting -= 1;
            waits.sessions.push(std::thread::current().id());
        }
        Self(clock)
    }
}

impl Drop for SessionThread {
    fn drop(&mut self) {
        let this = std::thread::current().id();
        self.0.waits.lock().sessions.retain(|&of| of != this);
    }
}

/// The name of a decoder session's thread.
const SESSIONS_THREAD: &str = "reims-vgpu-video.vt-decoder";

/// The least virtual time a step moves the clock: a poll's pause (`DEVICE_WAIT`'s 1 ms) is then
/// asked again each 50 ms, so that a wait of seconds takes a hundred steps or so.
const STEP: Duration = Duration::from_millis(50);

impl QuietClock {
    /// `inner`, whose clock is virtual.
    pub(super) fn over(inner: Arc<dyn Runtime>) -> Arc<QuietClock> {
        Arc::new_cyclic(|this| QuietClock {
            this: Weak::clone(this),
            inner,
            waits: Mutex::new(Waits::default()),
        })
    }

    /// How far to move the clock now, given its waits' count `seen` at the last step (updated):
    /// nothing where a wait began or ended since, or none waits for a deadline and the guest for
    /// no time (`horizon`), or the guest waits for a message and a session has work, of which that
    /// message comes; else to the earliest of their deadlines and the horizon, at least
    /// [`STEP`] on.
    pub(super) fn step(&self, seen: &mut u64, horizon: Option<MonoTime>) -> Option<Duration> {
        let now = self.inner.now();
        let (moves, earliest, works) = {
            let waits = self.waits.lock();
            let earliest = (waits.under_way.iter().map(|wait| wait.deadline))
                .filter(|&d| d != MonoTime::END)
                .min();
            let works = horizon.is_none() && waits.sessions_work(now);
            (waits.moves, earliest, works)
        };
        if std::mem::replace(seen, moves) != moves || works {
            return None;
        }
        let target = [earliest, horizon]
            .into_iter()
            .flatten()
            .filter(|&t| t > now)
            .min()?;
        Some(target.saturating_duration_since(now).max(STEP))
    }

    /// Has the guest tell the host something, which `tell` does.
    pub(super) fn telling<T>(&self, tell: impl FnOnce() -> T) -> T {
        for wait in &mut self.waits.lock().under_way {
            wait.told = Some(Told::Since);
        }
        let told = tell();
        let now = StdRuntime.now();
        for wait in &mut self.waits.lock().under_way {
            wait.told.get_or_insert(Told::As(now));
        }
        told
    }

    /// Whether the thread `of` waits, by no wait of this runtime's, for this one, which waits for a
    /// time of the clock itself: a session's thread for its device's GPU.
    #[cfg(target_os = "linux")]
    pub(super) fn behind(&self, of: ThreadId, waits: bool) {
        let behind = &mut self.waits.lock().behind;
        behind.retain(|&thread| thread != of);
        if waits {
            behind.push(of);
        }
    }

    /// A wait or a sleep until `deadline` begins: a move, and its deadline waited for.
    fn begins(&self, deadline: MonoTime) {
        let mut waits = self.waits.lock();
        waits.moves += 1;
        waits.under_way.push(Wait {
            thread: std::thread::current().id(),
            deadline,
            told: None,
        });
    }

    /// This thread's wait or sleep ends: a move, and its deadline no longer waited for.
    fn ends(&self) {
        let mut waits = self.waits.lock();
        waits.moves += 1;
        let this = std::thread::current().id();
        if let Some(at) = waits.under_way.iter().position(|wait| wait.thread == this) {
            waits.under_way.swap_remove(at);
        }
    }
}

impl Runtime for QuietClock {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        let clock = (name == SESSIONS_THREAD)
            .then(|| self.this.upgrade())
            .flatten();
        let Some(clock) = clock else {
            return self.inner.spawn(name, body);
        };
        self.waits.lock().starting += 1;
        let body = move || {
            let _among = SessionThread::started(clock);
            body();
        };
        self.inner.spawn(name, Box::new(body))
    }

    fn now(&self) -> MonoTime {
        self.inner.now()
    }

    fn wait_until(
        &self,
        cv: &reims_vgpu_video::core::sync::Condvar,
        rings: &mut reims_vgpu_video::core::sync::MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        self.begins(deadline);
        let timed_out = self.inner.wait_until(cv, rings, deadline);
        self.ends();
        timed_out
    }

    fn sleep_until(&self, deadline: MonoTime) {
        self.begins(deadline);
        self.inner.sleep_until(deadline);
        self.ends();
    }

    fn exit_step_at(&self, site: &'static std::panic::Location<'static>) -> Option<ExitStep> {
        self.inner.exit_step_at(site)
    }

    fn arm_exit(&self) {
        self.inner.arm_exit();
    }
}

/// Whether a message went to the host or came from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    ToHost,
    ToGuest,
}

/// One message of a run.
#[derive(Clone, Debug)]
struct Entry {
    at: MonoTime,
    way: Way,
    /// Its type, or `rels`.
    kind: String,
    reply_id: u64,
    frame: Option<i64>,
    status: Option<i32>,
    buffer: Option<GuestUuid>,
    /// The surfaces it lends, or lets go of (`rels`).
    surfaces: Vec<u64>,
}

/// A picture's verdict: the guest's read of the surface it was emitted in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Its MD5 is the stream's.
    Matches,
    /// Another, `got`: the surface as the guest left it (`stale`), or another picture.
    Differs {
        got: String,
        want: String,
        stale: bool,
    },
    /// Emitted with an error, no picture.
    Failed(OsStatus),
    /// Not emitted.
    None,
}

/// What became of one frame.
#[derive(Clone, Debug)]
pub(super) struct FrameOutcome {
    pub(super) frame: i64,
    /// The surface it was lent, and when.
    lent: Option<(u64, MonoTime)>,
    /// Its `Demt`'s status.
    pub(super) emitted: Option<OsStatus>,
    /// Its `Demt`'s info flags (`kVTDecodeInfo_*`).
    pub(super) info: Option<u32>,
    pub(super) verdict: Verdict,
    /// When its surface went back.
    rels: Option<MonoTime>,
    /// Its `dfrm` reply's status; `None` where none came within [`MESSAGE_BOUND`], or
    /// [`Self::late`].
    pub(super) reply: Option<OsStatus>,
    /// Whether it was done past [`REPLIED_WITHIN`], so that no reply is to come.
    late: bool,
    /// The points reached while it was played, from its `dfrm` to its reply: their place in the
    /// run's [`Run::hits`].
    hits: std::ops::Range<usize>,
}

/// A run's record (module doc).
pub(super) struct Record {
    start: MonoTime,
    entries: Vec<Entry>,
}

/// A finished run: its record, its frames, the points reached, and the schedule.
pub(super) struct Run {
    pub(super) leg: String,
    pub(super) stream: &'static str,
    pub(super) schedule: Schedule,
    pub(super) record: Record,
    pub(super) frames: Vec<FrameOutcome>,
    pub(super) hits: Vec<Hit>,
    /// The surfaces the guest found written after it had them back: by their lend, when found.
    written_after_rels: Vec<(u64, MonoTime)>,
}

/// The link the session's messages come back on, each with its time on the run's clock.
struct RecordingLink {
    runtime: Arc<dyn Runtime>,
    sent: Mutex<mpsc::Sender<(MonoTime, Vec<u8>)>>,
}

impl Link for RecordingLink {
    fn send(&self, message: &[u8]) -> bool {
        let at = self.runtime.now();
        self.sent.lock().send((at, message.to_vec())).is_ok()
    }
}

/// The next run's session UUID's bytes: each run's session its own, on a rig's one host.
static SESSIONS: AtomicU8 = AtomicU8::new(0x10);

/// The guest's side of a run.
struct Guest<'a> {
    rig: &'a Rig,
    link: Arc<dyn Link>,
    sent: mpsc::Receiver<(MonoTime, Vec<u8>)>,
    uuid: GuestUuid,
    record: Record,
    /// Each surface of the pool: its record, and whether the host holds it.
    pool: Vec<(VtSurface, bool)>,
    next: u64,
    written_after_rels: Vec<(u64, MonoTime)>,
    width: u32,
    height: u32,
    /// When the run began, in real time ([`RUN_BOUND`]).
    began: MonoTime,
    /// The frames as whose buffer is asked for the VM is suspended and goes on
    /// ([`Self::suspend`]).
    suspends: Vec<i64>,
}

impl<'a> Guest<'a> {
    fn new(rig: &'a Rig, stream: &Stream, suspends: &[i64]) -> Self {
        let (sender, sent) = mpsc::channel();
        let link: Arc<dyn Link> = Arc::new(RecordingLink {
            runtime: Arc::clone(&rig.runtime),
            sent: Mutex::new(sender),
        });
        let pool = (0..POOL)
            .map(|n| {
                let size = (stream.width, stream.height);
                let surface = surface(n, size, rig.luma_at, rig.ram, rig.page);
                rig.bytes.fill(surface.runs[0].0, SLOT as usize, FILL);
                (surface, false)
            })
            .collect();
        Guest {
            rig,
            link,
            sent,
            uuid: GuestUuid([SESSIONS.fetch_add(1, Ordering::Relaxed); 16]),
            record: Record {
                start: rig.runtime.now(),
                entries: Vec::new(),
            },
            pool,
            next: 0,
            written_after_rels: Vec::new(),
            width: stream.width,
            height: stream.height,
            began: StdRuntime.now(),
            suspends: suspends.to_vec(),
        }
    }

    /// Whether `started`, a time of real time, is more than [`MESSAGE_BOUND`] ago, or the run
    /// began more than [`RUN_BOUND`] ago.
    fn past_bounds(&self, started: MonoTime) -> bool {
        let real = StdRuntime;
        real.elapsed_since(started) > MESSAGE_BOUND || real.elapsed_since(self.began) > RUN_BOUND
    }

    /// Sends the session a message of `kind`, lending `lent`, and records it.
    fn send(
        &mut self,
        kind: &[u8; 4],
        flags: MessageFlags,
        reply_id: u64,
        lent: Vec<VtSurface>,
        fill: impl FnOnce(&mut MessageWriter),
    ) -> reims_vgpu_video::paravirt::Answer {
        let mut message = MessageWriter::new(FourCc::new(*kind), flags, Some(self.uuid), reply_id);
        fill(&mut message);
        let bytes = message.finish();
        let mut entry = entry_of(self.rig.runtime.now(), Way::ToHost, &bytes);
        entry.surfaces = lent.iter().map(|s| s.surface.lend).collect();
        self.record.entries.push(entry);
        let surfaces = (lent.into_iter())
            .map(|s| Arc::new(GuestSurface::new(s)) as Arc<dyn LentSurface>)
            .collect();
        let link = Some(Arc::clone(&self.link));
        let deliver = || self.rig.host.deliver_lending(&bytes, surfaces, link);
        match &self.rig.quiet {
            Some(quiet) => quiet.telling(deliver),
            None => deliver(),
        }
    }

    /// The host's next message, waited for one [`SLICE`] where none is there. The wait is a sleep,
    /// not the channel's own timed wait, which Windows ends only at its timer's next tick, up to
    /// 15.6 ms later: a run that steps its clock hundreds of times took a minute there.
    fn take(&self) -> Result<(MonoTime, Vec<u8>), mpsc::TryRecvError> {
        match self.sent.try_recv() {
            Err(mpsc::TryRecvError::Empty) => {
                std::thread::sleep(SLICE);
                self.sent.try_recv()
            }
            taken => taken,
        }
    }

    /// The host's next message within [`MESSAGE_BOUND`] of real time, recorded, the rig's clock
    /// stepped while none comes. Where there is an `until`, by then on the run's clock, which is
    /// not stepped: the message is one the session sends without a wait, or no more.
    fn next(&mut self, until: Option<MonoTime>) -> Option<(MonoTime, Vec<u8>)> {
        let real = StdRuntime;
        let started = real.now();
        loop {
            let over = until.is_some_and(|until| self.rig.runtime.now() > until);
            match self.take() {
                Ok((at, bytes)) => {
                    self.record.entries.push(entry_of(at, Way::ToGuest, &bytes));
                    return Some((at, bytes));
                }
                Err(mpsc::TryRecvError::Empty) => {
                    if over || self.past_bounds(started) {
                        return None;
                    }
                    if until.is_none() {
                        (self.rig.idle)(None);
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => return None,
            }
        }
    }

    /// Opens the session and starts it on `stream`'s description: whether both were taken.
    fn open(&mut self, stream: &Stream) -> Result<(), String> {
        let answer = self.send(
            b"+dec",
            MessageFlags::GUEST_EXPECTS_REPLY,
            1,
            Vec::new(),
            |m| {
                m.s32(
                    names::CODEC,
                    i32::from_be_bytes(stream.codec.fourcc().to_be_bytes()),
                );
                m.u32(names::VERSION, 6);
            },
        );
        let created = (answer.replies.first())
            .and_then(|reply| Message::parse(reply).ok()?.s32(names::ERROR).ok()?);
        if created != Some(0) {
            return Err(format!("the create was answered {created:?}"));
        }
        let description = stream.description();
        self.send(
            b"dsta",
            MessageFlags::GUEST_EXPECTS_REPLY,
            2,
            Vec::new(),
            |m| {
                m.image_description(names::FORMAT_DESCRIPTION, &description);
                m.s32(names::GUEST_POOL, 0);
            },
        );
        loop {
            let (_, bytes) = self.next(None).ok_or("no reply to the start")?;
            let header = read_header(&bytes, 0).map_err(|e| format!("{e}"))?;
            if header.message_type == FourCc::new(*b"dsta") {
                let status = status_of(&bytes);
                return (status == Some(0))
                    .then_some(())
                    .ok_or(format!("the start was answered {status:?}"));
            }
        }
    }

    /// Plays frame `frame`, its sample `sample`, to its `dfrm` reply: lends a surface for its
    /// `Dbuf`, reads the picture its `Demt` emits against `md5`, answers both, and takes back
    /// the surface its `rels` names.
    fn frame(&mut self, frame: i64, sample: &[u8], md5: &str) -> FrameOutcome {
        let id = 100 + frame as u64;
        let sample = SampleBuffer {
            sample_count: 1,
            sizes: vec![sample.len() as u32],
            data: Some(sample.to_vec()),
            ..SampleBuffer::default()
        }
        .serialize();
        let (mut since, mut waited) = (self.rig.runtime.now(), Duration::ZERO);
        self.send(
            b"dfrm",
            MessageFlags::GUEST_EXPECTS_REPLY,
            id,
            Vec::new(),
            |m| {
                m.s64(names::FRAME, frame);
                m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, &sample);
                m.u32(names::DECODE_FLAGS, 0);
            },
        );
        let mut out = FrameOutcome {
            frame,
            lent: None,
            emitted: None,
            info: None,
            verdict: Verdict::None,
            rels: None,
            reply: None,
            late: false,
            hits: 0..0,
        };
        loop {
            // All but its reply has come: that comes in time, or not at all.
            let done = out.emitted.is_some() && (out.lent.is_none() || out.rels.is_some());
            let until = done.then(|| since.saturating_add(REPLIED_WITHIN.saturating_sub(waited)));
            let Some((at, bytes)) = self.next(until) else {
                out.late = until.is_some_and(|until| self.rig.runtime.now() > until);
                break;
            };
            if let Some(ids) = rels_of(&bytes) {
                for lend in ids {
                    self.took_back(lend, at, &mut out);
                }
                continue;
            }
            let Ok(header) = read_header(&bytes, 0) else {
                continue;
            };
            match &header.message_type.to_be_bytes() {
                b"Dbuf" => match self.suspends.iter().position(|&at| at == frame) {
                    // It is asked for again once the VM goes on.
                    Some(at) => {
                        self.suspends.remove(at);
                        self.suspend();
                        (since, waited) = (self.rig.runtime.now(), WAITED_BEFORE);
                    }
                    None => self.lend(&header, at, &mut out),
                },
                b"Demt" => {
                    out.emitted = status_of(&bytes);
                    out.info = info_of(&bytes);
                    out.verdict = match out.emitted {
                        Some(0) => self.picture(&out, md5),
                        Some(status) => Verdict::Failed(status),
                        None => Verdict::None,
                    };
                    self.answer(&header, 0, None);
                }
                b"dfrm" if header.reply_id == id => {
                    out.reply = status_of(&bytes);
                    break;
                }
                _ => {}
            }
        }
        out
    }

    /// Suspends the VM and has it go on: the session stands still and is saved, ends with its
    /// decoder as the process that ran it does, and is made again of the save.
    fn suspend(&mut self) {
        let host = &self.rig.host;
        assert_eq!(
            host.unsavable_sessions(),
            [],
            "a session a save can't write"
        );
        host.stand();
        let started = StdRuntime.now();
        while host.sessions_at_work() > 0 {
            assert!(!self.past_bounds(started), "a session that does not stand");
            (self.rig.idle)(None);
        }
        let saved = host.saved().expect("the session saved");
        host.end_sessions();
        assert_eq!(host.sessions_left(MESSAGE_BOUND), 0);
        assert!(host.restore(&saved, &self.link, &GuestSurface::lent_again));
        host.go_on();
    }

    /// Answers `Dbuf` `header` with the next surface the host does not hold, lent.
    fn lend(&mut self, header: &MessageHeader, at: MonoTime, out: &mut FrameOutcome) {
        let n = (0..POOL)
            .map(|k| (self.next + k) % POOL)
            .find(|&k| !self.pool[k as usize].1)
            .expect("a surface the host does not hold");
        self.next = n + 1;
        let (surface, held) = &mut self.pool[n as usize];
        *held = true;
        let lent = VtSurface {
            surface: surface.surface,
            runs: surface.runs.clone(),
            table: false,
            cache: None,
        };
        let lend = lent.surface.lend;
        // The fill the guest left must still be there: nothing wrote it while the guest had it.
        let (pa, length) = (lent.runs[0].0, lent.surface.length as usize);
        if self.rig.bytes.read(pa, length).iter().any(|&b| b != FILL) {
            self.written_after_rels.push((lend, at));
        }
        out.lent = Some((lend, at));
        self.answer(header, 0, Some((GuestUuid([0xb0 + n as u8; 16]), lent)));
    }

    /// Takes back surface `lend` at `at`, and fills it, as the guest's next use would write it.
    fn took_back(&mut self, lend: u64, at: MonoTime, out: &mut FrameOutcome) {
        let Some((surface, held)) = self.pool.iter_mut().find(|(s, _)| s.surface.lend == lend)
        else {
            return;
        };
        *held = false;
        let pa = surface.runs[0].0;
        self.rig
            .bytes
            .fill(pa, surface.surface.length as usize, FILL);
        if out.lent.is_some_and(|(lent, _)| lent == lend) {
            out.rels = Some(at);
        }
    }

    /// The verdict on the picture in the surface `out` lent, against `md5`.
    fn picture(&self, out: &FrameOutcome, md5: &str) -> Verdict {
        let Some((lend, _)) = out.lent else {
            return Verdict::None;
        };
        let (surface, _) = &self.pool[(lend - 1) as usize];
        // The surface's bytes, read once: a read of the fake leg's RAM brings its every alias up
        // to date first.
        let bytes = (self.rig.bytes).read(surface.runs[0].0, surface.surface.length as usize);
        let (width, height) = (self.width as usize, self.height as usize);
        let mut hash = Md5::new();
        let mut stale = true;
        for (plane, rows) in [(0, height), (1, height / 2)] {
            let at = surface.surface.planes[plane].offset as usize;
            for row in 0..rows {
                let start = at + row * PITCH as usize;
                let row = &bytes[start..start + width];
                stale &= row.iter().all(|&b| b == FILL);
                hash.update(row);
            }
        }
        let got = hash.hex();
        if got == md5 {
            Verdict::Matches
        } else {
            Verdict::Differs {
                got,
                want: md5.to_owned(),
                stale,
            }
        }
    }

    /// Answers host request `request` with `status`, lending `buffer`'s surface where given.
    fn answer(
        &mut self,
        request: &MessageHeader,
        status: OsStatus,
        buffer: Option<(GuestUuid, VtSurface)>,
    ) {
        let kind = request.message_type.to_be_bytes();
        let (uuid, lent) = match buffer {
            Some((uuid, surface)) => (Some(uuid), vec![surface]),
            None => (None, Vec::new()),
        };
        self.send(
            &kind,
            MessageFlags::REPLY_TO_HOST,
            request.reply_id,
            lent,
            |m| {
                m.s32(names::ERROR, status);
                if let Some(uuid) = uuid {
                    m.uuid(names::PIXEL_BUFFER_UUID, uuid);
                }
            },
        );
    }

    /// Ends the session, as the guest's VideoToolbox does at its session's end: `-dec`, which the
    /// host answers itself. Its thread then ends, and with it the views its decoder kept.
    fn close(&mut self) {
        self.send(
            b"-dec",
            MessageFlags::GUEST_EXPECTS_REPLY,
            3,
            Vec::new(),
            |_| {},
        );
    }

    /// Waits on the run's clock until `until`, stepping it, taking back what the host lets go
    /// of meanwhile; then checks each surface the guest has back.
    fn settle(&mut self, until: MonoTime) {
        let real = StdRuntime;
        let started = real.now();
        while self.rig.runtime.now() < until && !self.past_bounds(started) {
            if let Ok((at, bytes)) = self.take() {
                self.record.entries.push(entry_of(at, Way::ToGuest, &bytes));
                let mut none = FrameOutcome {
                    frame: -1,
                    lent: None,
                    emitted: None,
                    info: None,
                    verdict: Verdict::None,
                    rels: None,
                    reply: None,
                    late: false,
                    hits: 0..0,
                };
                for lend in rels_of(&bytes).unwrap_or_default() {
                    self.took_back(lend, at, &mut none);
                }
            } else {
                (self.rig.idle)(Some(until));
            }
        }
        let now = self.rig.runtime.now();
        for (surface, held) in &self.pool {
            let (pa, length) = (surface.runs[0].0, surface.surface.length as usize);
            if !held && self.rig.bytes.read(pa, length).iter().any(|&b| b != FILL) {
                self.written_after_rels.push((surface.surface.lend, now));
            }
        }
    }
}

/// The `rels` box's surfaces, where `bytes` is one.
fn rels_of(bytes: &[u8]) -> Option<Vec<u64>> {
    (bytes.get(4..8) == Some(b"rels")).then(|| {
        let (ids, _) = bytes[8..].as_chunks::<8>();
        ids.iter().map(|id| u64::from_be_bytes(*id)).collect()
    })
}

/// A message's `,err`.
fn status_of(bytes: &[u8]) -> Option<i32> {
    Message::parse(bytes).ok()?.s32(names::ERROR).ok()?
}

/// The info flags of message `bytes`, where it says them.
fn info_of(bytes: &[u8]) -> Option<u32> {
    Message::parse(bytes).ok()?.u32(names::INFO_FLAGS).ok()?
}

/// The record of message `bytes`, which went `way` at `at`.
fn entry_of(at: MonoTime, way: Way, bytes: &[u8]) -> Entry {
    if let Some(ids) = rels_of(bytes) {
        return Entry {
            at,
            way,
            kind: "rels".to_owned(),
            reply_id: 0,
            frame: None,
            status: None,
            buffer: None,
            surfaces: ids,
        };
    }
    let header = read_header(bytes, 0).ok();
    let message = Message::parse(bytes).ok();
    Entry {
        at,
        way,
        kind: header.map_or("?".to_owned(), |h| {
            String::from_utf8_lossy(&h.message_type.to_be_bytes()).into_owned()
        }),
        reply_id: header.map_or(0, |h| h.reply_id),
        frame: message.as_ref().and_then(|m| m.s64(names::FRAME).ok()?),
        status: message.as_ref().and_then(|m| m.s32(names::ERROR).ok()?),
        buffer: message
            .as_ref()
            .and_then(|m| m.uuid(names::PIXEL_BUFFER_UUID).ok()?),
        surfaces: Vec::new(),
    }
}

/// Plays `frames` frames of `stream` (all, where `None`) on `rig` under `schedule`, then waits
/// until every delay it gave has passed, and a second more for what the host lets go of then,
/// and ends the session.
pub(super) fn run(rig: &Rig, stream: &Stream, frames: Option<usize>, schedule: Schedule) -> Run {
    played(rig, stream, frames, schedule, &[])
}

/// [`run`] of `stream` whole with no delay, the VM suspended and going on in the middle of each of
/// the frames `suspends` ([`Guest::suspend`]): asserts that every picture is the stream's and every
/// rule is kept.
pub(super) fn run_suspended(rig: &Rig, stream: &Stream, suspends: &[i64]) {
    let played = played(rig, stream, None, Schedule::new(), suspends);
    played.assert_kept();
    assert_eq!(played.frames.len(), stream.samples.len());
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
    }
}

/// [`run`], suspended at each of `suspends` ([`run_suspended`]).
fn played(
    rig: &Rig,
    stream: &Stream,
    frames: Option<usize>,
    schedule: Schedule,
    suspends: &[i64],
) -> Run {
    let installed = video_delay::install(schedule.clone(), Arc::clone(&rig.runtime));
    let mut guest = Guest::new(rig, stream, suspends);
    let mut outcomes = Vec::new();
    match guest.open(stream) {
        Ok(()) => {
            let count = frames.unwrap_or(stream.samples.len());
            for (n, (sample, md5)) in stream.samples.iter().zip(&stream.md5s).enumerate() {
                if n == count {
                    break;
                }
                let from = installed.hits().len();
                let mut outcome = guest.frame(n as i64, sample, md5);
                outcome.hits = from..installed.hits().len();
                let hung = outcome.reply.is_none() && !outcome.late;
                outcomes.push(outcome);
                if hung {
                    break;
                }
            }
        }
        Err(why) => panic!("{}: the session did not open: {why}", rig.leg),
    }
    let last = (installed.hits().iter())
        .map(Hit::until)
        .max()
        .unwrap_or_default()
        .max(rig.runtime.now());
    guest.settle(last.saturating_add(Duration::from_secs(1)));
    guest.close();
    Run {
        leg: rig.leg.clone(),
        stream: stream.name,
        schedule,
        hits: installed.hits(),
        record: guest.record,
        frames: outcomes,
        written_after_rels: guest.written_after_rels,
    }
}

/// The seeds a seeded test plays: `RVG_VIDEO_SEED`'s alone where it is set (a failure's replay),
/// else `default`.
pub(super) fn seeds(default: &[u64]) -> Vec<u64> {
    match std::env::var("RVG_VIDEO_SEED") {
        Ok(seed) => vec![seed.trim().parse().expect("RVG_VIDEO_SEED is a number")],
        Err(_) => default.to_vec(),
    }
}

impl Run {
    /// Seconds from the run's start to `at`.
    fn secs(&self, at: MonoTime) -> f64 {
        at.saturating_duration_since(self.record.start)
            .as_secs_f64()
    }

    /// What the run broke of what it must keep (module doc): none where it kept it all.
    pub(super) fn faults(&self) -> Vec<String> {
        let mut faults = Vec::new();
        for frame in &self.frames {
            let n = frame.frame;
            if frame.reply.is_none() && !frame.late {
                faults.push(format!(
                    "frame {n}: no reply within {MESSAGE_BOUND:?} of real time, or the run's \
                     {RUN_BOUND:?}"
                ));
            }
            if let Verdict::Differs { got, want, stale } = &frame.verdict {
                faults.push(format!(
                    "frame {n}: emitted noErr, its picture {got} where the stream's is {want}{}",
                    if *stale {
                        " (the surface as the guest left it)"
                    } else {
                        ""
                    }
                ));
            }
            let (Some((lend, _)), Some(rels)) = (frame.lent, frame.rels) else {
                continue;
            };
            // The frame's own writes: those its decode asked for, from its `dfrm` to its reply.
            let own = self.hits.get(frame.hits.clone()).unwrap_or_default();
            for hit in own {
                if hit.point == Point::WriteWait && rels < hit.until() {
                    faults.push(format!(
                        "frame {n}: surface {lend} went back (rels) at {:.3} s, while the \
                         hardware's write into it begun at {:.3} s was not done until {:.3} s",
                        self.secs(rels),
                        self.secs(hit.at),
                        self.secs(hit.until())
                    ));
                }
            }
        }
        for &(lend, at) in &self.written_after_rels {
            faults.push(format!(
                "surface {lend}: written after it went back to the guest (found at {:.3} s)",
                self.secs(at)
            ));
        }
        faults
    }

    /// The run as text: the leg, the stream, the schedule (with the line that replays a seed's),
    /// each message, each point reached and each frame's verdict.
    pub(super) fn report(&self) -> String {
        let mut text = String::new();
        let _ = writeln!(text, "leg: {}; stream: {}", self.leg, self.stream);
        let _ = writeln!(text, "schedule: {}", self.schedule);
        if let Some(seed) = self.schedule.seed() {
            let _ = writeln!(text, "replay: RVG_VIDEO_SEED={seed}");
        }
        let _ = writeln!(text, "messages:");
        for e in &self.record.entries {
            let way = match e.way {
                Way::ToHost => "guest->host",
                Way::ToGuest => "host->guest",
            };
            let _ = write!(text, "  {:>9.4} s  {way}  {}", self.secs(e.at), e.kind);
            if e.reply_id != 0 {
                let _ = write!(text, " #{}", e.reply_id);
            }
            if let Some(frame) = e.frame {
                let _ = write!(text, " frame {frame}");
            }
            if let Some(status) = e.status {
                let _ = write!(text, " status {status}");
            }
            if let Some(buffer) = e.buffer {
                let _ = write!(text, " buffer {:02x}..", buffer.0[0]);
            }
            if !e.surfaces.is_empty() {
                let _ = write!(text, " surfaces {:?}", e.surfaces);
            }
            let _ = writeln!(text);
        }
        let _ = writeln!(text, "points:");
        for hit in &self.hits {
            let _ = writeln!(
                text,
                "  {:>9.4} s  {}#{} delay {:?}",
                self.secs(hit.at),
                hit.point.name(),
                hit.call,
                hit.delay
            );
        }
        let _ = writeln!(text, "pictures:");
        for frame in &self.frames {
            let _ = writeln!(
                text,
                "  frame {}: {:?}, reply {:?}{}",
                frame.frame,
                frame.verdict,
                frame.reply,
                if frame.late { ", too late for one" } else { "" }
            );
        }
        text
    }

    /// Panics with the run's faults and its report where it has any.
    pub(super) fn assert_kept(&self) {
        let faults = self.faults();
        if !faults.is_empty() {
            panic!(
                "{} fault(s):\n  {}\n{}",
                faults.len(),
                faults.join("\n  "),
                self.report()
            );
        }
    }

    /// How many points of `point` were reached.
    pub(super) fn reached(&self, point: Point) -> usize {
        self.hits.iter().filter(|h| h.point == point).count()
    }
}

/// What a run's failed decodes logged and counted (docs/conventions.md, "Each degradation is
/// logged once per boot, then counted"), the run played by `play` with the logger's lines kept:
/// each decode `super::vt` answered failed is counted once (`vt-decode-failed`) and has its line,
/// the first of each class of its reason at WARN and the rest at debug, none held back. The run,
/// how many were counted, and how many classes their reasons were of.
pub(super) fn failed_decodes_said_once_a_kind(play: impl FnOnce() -> Run) -> (Run, u64, usize) {
    use reims_vgpu_vulkan::core::logging;

    use super::vt::VT_DECODE_FAILED;

    const SAID: &str = "a VideoToolbox decode failed (";
    const CODE: &str = " (vt-decode-failed;";
    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Debug,
        Box::new(move |level, _, message| {
            if message.contains(SAID) && message.contains(CODE) {
                seen.lock().push((level, message.to_owned()));
            }
        }),
    ));
    let before = crate::platform::counted(VT_DECODE_FAILED);
    let played = play();
    logging::clear_hook();
    let counted = crate::platform::counted(VT_DECODE_FAILED) - before;
    let lines = lines.lock().clone();
    assert_eq!(lines.len() as u64, counted, "a line of each: {lines:?}");
    // The class of each line's reason, the text between its status and its code.
    let class = |message: &str| {
        let (_, after) = message.split_once(SAID).expect("the line");
        let (_, why) = after.split_once("): ").expect("its status");
        let (why, _) = why.split_once(CODE).expect("its code");
        logging::class(why).to_owned()
    };
    let mut classes: Vec<String> = lines.iter().map(|(_, message)| class(message)).collect();
    classes.sort();
    classes.dedup();
    let warned: Vec<String> = (lines.iter())
        .filter(|(level, _)| *level == log::Level::Warn)
        .map(|(_, message)| class(message))
        .collect();
    let mut once = warned.clone();
    once.sort();
    once.dedup();
    assert_eq!(once.len(), warned.len(), "one WARN a class: {lines:?}");
    assert_eq!(once, classes, "a WARN for each class: {lines:?}");
    (played, counted, classes.len())
}

/// `kVTDecodeInfo_FrameDropped`.
const INFO_FRAME_DROPPED: u32 = 1 << 1;

/// The run of a stream [`Stream::started_past_its_key_frame`] by `past` samples, read as the
/// guest reads it, and the counts' moves in it: each of the first `past` frames emitted
/// `kVTVideoDecoderReferenceMissingErr`, flagged dropped, with no picture, its `dfrm` answered
/// noErr, each counted as `vt-decode-reference-missing`, and no decode failed
/// (`vt-decode-failed` does not move); from the key frame on each picture as the stream has it;
/// every rule kept.
pub(super) fn dropped_until_the_key_frame(play: impl FnOnce() -> Run, past: usize) {
    use super::vt::{VT_DECODE_FAILED, VT_DECODE_REFERENCE_MISSING};
    use reims_vgpu_video::paravirt::status::VIDEO_DECODER_REFERENCE_MISSING;

    let counted = crate::platform::counted;
    let (missing, failed) = (
        counted(VT_DECODE_REFERENCE_MISSING),
        counted(VT_DECODE_FAILED),
    );
    let played = play();
    played.assert_kept();
    assert!(played.frames.len() > past + 1, "{}", played.report());
    for frame in &played.frames {
        assert_eq!(frame.reply, Some(0), "{}", played.report());
        if (frame.frame as usize) < past {
            let told = (frame.emitted, frame.info, &frame.verdict);
            let dropped = Verdict::Failed(VIDEO_DECODER_REFERENCE_MISSING);
            let want = (
                Some(VIDEO_DECODER_REFERENCE_MISSING),
                Some(INFO_FRAME_DROPPED),
                &dropped,
            );
            assert_eq!(told, want, "frame {}: {}", frame.frame, played.report());
        } else {
            assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
        }
    }
    assert_eq!(
        counted(VT_DECODE_REFERENCE_MISSING) - missing,
        past as u64,
        "{}",
        played.report()
    );
    assert_eq!(counted(VT_DECODE_FAILED), failed, "{}", played.report());
}
