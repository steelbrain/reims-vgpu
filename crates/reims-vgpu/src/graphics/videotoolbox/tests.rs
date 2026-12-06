use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;

use reims_vgpu_video::codec::encode::nal::split_annex_b;
use reims_vgpu_video::codec::{h264, hevc};
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryIdentity, MemoryLife};
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceError, SurfaceLayout};
use reims_vgpu_video::paravirt::{self, Stream};
use reims_vgpu_video::videotoolbox::{Codec, Decoder, Destination, Offer, Picture, SurfacePlane};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::{Handle as _, HostRange};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::testkit::FakePlatform;

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, RGFX_VIDEO_FORMAT_NV12,
    RGFX_VIDEO_FORMAT_P010, RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH,
    RGFX_VIDEO_HEVC_MAIN_10, RgfxVideoCodecCaps,
};

use reims_vgpu_video::codec::encode::{
    Codec as EncodeCodec, EncoderSettings, InputFormat, Profile,
};
use reims_vgpu_video::codec::h264::avcc;
use reims_vgpu_video::codec::h264::nal::LengthPrefixed;
use reims_vgpu_video::codec::hevc::hvcc;
use reims_vgpu_video::core::runtime::StdRuntime;
use reims_vgpu_video::paravirt::encoder::TICKS_PER_SECOND;
use reims_vgpu_video::paravirt::{Decoded, EncoderConfig, LandedBy, SourceFrame};
use reims_vgpu_video::videotoolbox as vt;

use super::super::decode::GuestSource;
use super::{
    CPU_COPIED, GPU_COPIED, GPU_COPIED_KIB, GraphicsVideo as _, GuestDecoder as _,
    GuestEncoder as _, GuestOutput, IMPORTS_KEPT, IMPORTS_MADE, IMPORTS_REUSED, Imports, PlaneCopy,
    VtGuestDecoder, VtGuestEncoder, VtVideo, caps_of, copied_by_cpu, declines, decode_error,
    decoder_list, encode, make_error, plane_copies,
};

/// Each picture the CPU copies is counted ([`CPU_COPIED`]), and the first of each kind of why is
/// logged at WARN, whatever decoder copied it, the rest at debug (docs/conventions.md): two whys
/// of two kinds twice each make two lines.
#[test]
fn each_cpu_copy_is_counted_and_logged_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = crate::platform::counted(CPU_COPIED);
    for _ in 0..2 {
        copied_by_cpu("the session handed no buffer over the guest's surface");
        copied_by_cpu("the pictures' copies: no command queue");
    }
    logging::clear_hook();
    assert_eq!(crate::platform::counted(CPU_COPIED) - before, 4);
    let lines = lines.lock().clone();
    let said = (lines.iter())
        .filter(|line| line.contains("a VideoToolbox picture copied by the CPU ("))
        .count();
    assert_eq!(said, 2, "{lines:?}");
}

fn offer(codec: Codec, profile_idc: u8, chroma_format_idc: u8, bit_depth: u8) -> Offer {
    Offer {
        codec,
        profile_idc,
        chroma_format_idc,
        bit_depth,
    }
}

fn stream(codec: paravirt::Codec, profile: u8, chroma: u8, bits: u8) -> Stream {
    Stream {
        codec,
        profile,
        chroma_format_idc: chroma,
        luma_bits: bits,
        chroma_bits: bits,
        width: 1920,
        height: 1080,
        range_extensions: false,
    }
}

/// The decoder list names each codec the host answers once, its profiles in ascending order
/// whatever the host's order, at the codec's top level; a codec it answers none of is not
/// listed.
#[test]
fn the_decoder_list_names_what_the_host_answers() {
    let offers = [
        offer(Codec::H264, 110, 1, 10),
        offer(Codec::H264, 100, 1, 8),
        offer(Codec::H264, 66, 1, 8),
    ];
    assert_eq!(
        decoder_list(&offers),
        [paravirt::Decoder {
            codec: paravirt::Codec::H264,
            profiles: vec![66, 100, 110],
            max_level: 62,
        }]
    );
    let offers = [offer(Codec::Hevc, 2, 1, 10), offer(Codec::Hevc, 1, 1, 8)];
    assert_eq!(
        decoder_list(&offers),
        [paravirt::Decoder {
            codec: paravirt::Codec::Hevc,
            profiles: vec![1, 2],
            max_level: 186,
        }]
    );
}

/// The caps hold a decode entry of each codec of which the host answers a profile the caps name,
/// with those profiles' bits, the 4:2:0 formats the host answers and the codec's top level, and
/// no sizes; High 10 and Main 4:2:2 10, which no caps bit names, add none, and a codec answered at
/// them alone has no entry, as an arm64 guest's kext then serves no decoder of it.
#[test]
fn the_caps_name_each_codec_the_host_answers_a_profile_of() {
    let offers = [
        offer(Codec::H264, 66, 1, 8),
        offer(Codec::H264, 100, 1, 8),
        offer(Codec::H264, 110, 1, 10),
        offer(Codec::Hevc, 2, 1, 10),
        offer(Codec::Hevc, 4, 2, 10),
    ];
    let entry = |codec, profiles, max_level, formats| RgfxVideoCodecCaps {
        codec,
        direction: RGFX_VIDEO_DECODE,
        profiles,
        max_level,
        formats,
        bitstream_alignment: 1,
        ..RgfxVideoCodecCaps::default()
    };
    assert_eq!(
        caps_of(&offers),
        [
            entry(
                RGFX_VIDEO_CODEC_H264,
                RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_HIGH,
                62,
                RGFX_VIDEO_FORMAT_NV12 | RGFX_VIDEO_FORMAT_P010
            ),
            entry(
                RGFX_VIDEO_CODEC_HEVC,
                RGFX_VIDEO_HEVC_MAIN_10,
                186,
                RGFX_VIDEO_FORMAT_P010
            ),
        ]
    );
    let alone = [offer(Codec::H264, 110, 1, 10), offer(Codec::Hevc, 4, 2, 10)];
    assert_eq!(caps_of(&alone), []);
}

/// A stream of a profile, chroma format and depth the host answers is taken; one of a depth,
/// chroma format or profile it answers none of, of its codec, is declined, saying so: HEVC's
/// range extensions profile at 4:2:0, 8 bits, with Main answered at those.
#[test]
fn a_stream_the_host_answers_none_of_is_declined() {
    let offers = [
        offer(Codec::H264, 100, 1, 8),
        offer(Codec::Hevc, 1, 1, 8),
        offer(Codec::Hevc, 4, 2, 10),
    ];
    let h264 = |chroma, bits| stream(paravirt::Codec::H264, 100, chroma, bits);
    assert_eq!(declines(&offers, Codec::H264, &h264(1, 8)), None);
    let why = declines(&offers, Codec::H264, &h264(1, 10)).expect("declined");
    assert!(why.contains("at 10 and 10 bits"), "{why}");
    assert!(declines(&offers, Codec::H264, &h264(2, 8)).is_some());
    let hevc = |profile, chroma, bits| stream(paravirt::Codec::Hevc, profile, chroma, bits);
    assert_eq!(declines(&offers, Codec::Hevc, &hevc(1, 1, 8)), None);
    assert_eq!(declines(&offers, Codec::Hevc, &hevc(4, 2, 10)), None);
    let why = declines(&offers, Codec::Hevc, &hevc(4, 1, 8)).expect("declined");
    assert!(why.contains("profile 4, chroma format 1"), "{why}");
}

/// The arm asks its output buffers in the pictures' own alignments, rows of 64 bytes and planes of
/// 256, at every size and depth and for tiles, not in those the host's drivers write in place at
/// (the module doc, "Its output buffers"): its own copy lands a picture at any pitch.
#[test]
fn the_arm_asks_the_output_buffers_in_the_pictures_own_alignments() {
    let video = VtVideo::<FakePlatform> {
        offers: Vec::new(),
        encoders: Vec::new(),
        device: FakePlatform::new().device(),
        runtime: StdRuntime::shared(),
    };
    let own = paravirt::OutputAlignment {
        row: 64,
        plane: 256,
    };
    for (width, height, sample_bytes) in [
        (1920, 1080, 1),
        (1920, 1080, 2),
        (3840, 2160, 1),
        (240, 135, 1),
    ] {
        assert_eq!(
            video.guest_output_alignment(width, height, sample_bytes),
            own,
            "{width}x{height}, {sample_bytes}-byte samples"
        );
    }
    assert_eq!(video.guest_tile_alignment(), own);
}

fn source(offset: usize, pitch: usize, width: usize, height: usize, bpe: usize) -> SurfacePlane {
    SurfacePlane {
        offset,
        bytes_per_row: pitch,
        width,
        height,
        bytes_per_element: bpe,
    }
}

fn destination(offset: usize, pitch: usize, width: u32, height: u32) -> PlaneLayout {
    PlaneLayout {
        offset,
        bytes_per_row: pitch,
        width,
        height,
    }
}

/// A 1080p `420v` picture laid out as the guest's surface (rows of 1920 bytes, chroma at the
/// next 256-byte boundary) is one copy a plane, each from its first row's first byte to its
/// last row's last.
#[test]
fn planes_at_the_surfaces_pitch_copy_whole() {
    let chroma = 1920 * 1080;
    let source = [
        source(0, 1920, 1920, 1080, 1),
        source(chroma, 1920, 960, 540, 2),
    ];
    let target = [
        destination(0, 1920, 1920, 1080),
        destination(chroma, 1920, 960, 540),
    ];
    let copies = plane_copies(&source, &target, chroma * 3 / 2, chroma * 3 / 2).unwrap();
    let runs: Vec<_> = copies.iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs, [(0, 0, 1920 * 1080), (chroma, chroma, 1920 * 540)]);
    let bytes: usize = copies.iter().map(PlaneCopy::bytes).sum();
    assert_eq!(bytes, 3_110_400, "a 1080p 8-bit picture's rows");
}

/// Planes at another pitch than the surface's copy a row at a time, each row's texels alone,
/// so the bytes past them in the surface's rows stay.
#[test]
fn planes_at_another_pitch_copy_by_rows() {
    let source = [source(0, 2048, 1920, 2, 1)];
    let target = [destination(512, 1984, 1920, 2)];
    let copies = plane_copies(&source, &target, 4096, 512 + 1984 * 2).unwrap();
    let runs: Vec<_> = copies.iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs, [(0, 512, 1920), (2048, 512 + 1984, 1920)]);
}

/// A picture whose planes pass the guest's surface, or that has another number of planes, is
/// not copied.
#[test]
fn a_picture_that_does_not_fit_its_surface_is_refused() {
    let source = [source(0, 1920, 1920, 1080, 1)];
    let target = [destination(0, 1920, 1920, 1080)];
    assert!(plane_copies(&source, &target, 1920 * 1080, 1920 * 1079).is_err());
    assert!(plane_copies(&source, &[], 1920 * 1080, 1920 * 1080).is_err());
    let wide = [destination(0, 1024, 1920, 1080)];
    assert!(plane_copies(&source, &wide, 1920 * 1080, 1 << 24).is_err());
}

/// A 1080p `420v` frame in a guest surface laid out as the pool buffer's IOSurface (rows of 1920
/// bytes, chroma at the next 256-byte boundary) is one copy a plane, of the stream's rows.
#[test]
fn a_frame_at_the_pool_buffers_pitch_copies_whole() {
    let chroma = 1920 * 1080;
    let guest = [
        destination(0, 1920, 1920, 1080),
        destination(chroma, 1920, 960, 540),
    ];
    let pool = [
        source(0, 1920, 1920, 1080, 1),
        source(chroma, 1920, 960, 540, 2),
    ];
    let length = chroma * 3 / 2;
    let copies = encode::source_copies(
        &guest,
        &pool,
        (1920, 1080),
        InputFormat::Nv12,
        length,
        length,
    );
    let copies = copies.unwrap();
    let runs: Vec<_> = copies.iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs, [(0, 0, 1920 * 1080), (chroma, chroma, 1920 * 540)]);
    let bytes: usize = copies.iter().map(PlaneCopy::bytes).sum();
    assert_eq!(bytes, 3_110_400, "a 1080p 8-bit frame's rows");
}

/// A 720p `x420` frame in a guest surface whose rows are 256 bytes wider than the pool buffer's,
/// its planes elsewhere, copies a row at a time, each row the stream's samples' bytes alone:
/// luma's 720 rows and chroma's 360.
#[test]
fn a_frame_at_another_pitch_copies_by_rows() {
    let (pitch, wide) = (2560, 2560 + 256);
    let chroma = (0x400 + wide * 720usize).next_multiple_of(0x1000);
    let guest = [
        destination(0x400, wide, 1280, 720),
        destination(chroma, wide, 640, 360),
    ];
    let pool = [
        source(0, pitch, 1280, 720, 2),
        source(pitch * 720, pitch, 640, 360, 4),
    ];
    let lengths = (chroma + wide * 360, pitch * 1080);
    let copies = encode::source_copies(
        &guest,
        &pool,
        (1280, 720),
        InputFormat::P010,
        lengths.0,
        lengths.1,
    );
    let runs: Vec<_> = copies.unwrap().iter().flat_map(PlaneCopy::runs).collect();
    assert_eq!(runs.len(), 720 + 360);
    assert_eq!(runs[0], (0x400, 0, pitch));
    assert_eq!(runs[1], (0x400 + wide, pitch, pitch));
    assert_eq!(runs[720], (chroma, pitch * 720, pitch));
    assert_eq!(runs[720 + 359], (chroma + wide * 359, pitch * 1079, pitch));
}

/// A frame whose rows pass a plane of the pool buffer, or the guest's surface, or a pool buffer of
/// another number of planes, is not copied.
#[test]
fn a_frame_that_does_not_fit_the_pool_buffer_is_refused() {
    let chroma = 1920 * 1080;
    let guest = [
        destination(0, 1920, 1920, 1080),
        destination(chroma, 1920, 960, 540),
    ];
    let pool = [
        source(0, 1920, 1920, 1080, 1),
        source(chroma, 1920, 960, 540, 2),
    ];
    let length = chroma * 3 / 2;
    let copies =
        |guest: &[PlaneLayout; 2], pool: &[SurfacePlane], size, lengths: (usize, usize)| {
            encode::source_copies(guest, pool, size, InputFormat::Nv12, lengths.0, lengths.1)
        };
    assert!(copies(&guest, &pool, (1920, 1080), (length, length)).is_ok());
    assert!(
        copies(&guest, &pool, (2048, 1080), (length, length)).is_err(),
        "wider"
    );
    assert!(
        copies(&guest, &pool, (1920, 1088), (length, length)).is_err(),
        "taller"
    );
    assert!(
        copies(&guest, &pool, (1920, 1080), (length - 1, length)).is_err(),
        "the guest's"
    );
    assert!(
        copies(&guest, &pool, (1920, 1080), (length, length - 1)).is_err(),
        "the pool's"
    );
    assert!(
        copies(&guest, &pool[..1], (1920, 1080), (length, length)).is_err(),
        "one plane"
    );
}

/// Each frame the CPU copies is counted ([`encode::CPU_COPIED`]), and the first of each kind of
/// why is logged at WARN, whatever encoder copied it, the rest at debug: two whys of two kinds
/// twice each make two lines.
#[test]
fn each_frame_copied_by_the_cpu_is_counted_and_logged_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = crate::platform::counted(encode::CPU_COPIED);
    for _ in 0..2 {
        encode::copied_by_cpu("the session handed no buffer over the guest's surface");
        encode::copied_by_cpu("the frames' copies: no command queue");
    }
    logging::clear_hook();
    assert_eq!(crate::platform::counted(encode::CPU_COPIED) - before, 4);
    let lines = lines.lock().clone();
    let said = (lines.iter())
        .filter(|line| line.contains("a VideoToolbox source frame copied by the CPU ("))
        .count();
    assert_eq!(said, 2, "{lines:?}");
}

/// A session's make that VideoToolbox refuses (-12906, -12910, -12911) is a stream the arm does
/// not take; a picture's decode answers as the host's VideoToolbox did, which the guest's then
/// answers: -12909 bad data, -17694 a missing reference (the guest's frame dropped), -12910 a
/// format it does not take, and -12911, as any other status, a malfunction.
#[test]
fn a_make_and_a_decode_take_videotoolboxs_statuses_each_its_own_way() {
    use reims_vgpu_video::core::backend::BackendError;
    use reims_vgpu_video::videotoolbox::VtError;

    let kind = |error: BackendError| match error {
        BackendError::BadData(_) => "bad data",
        BackendError::Unsupported(_) => "unsupported",
        BackendError::Malfunction(_) => "malfunction",
        BackendError::SkippedLeadingPicture(_) => "skipped",
        BackendError::MissingReference(_) => "missing reference",
    };
    let error = |status| VtError {
        call: "a call",
        status,
    };
    for (status, make, decode) in [
        (-12909, "bad data", "bad data"),
        (-17694, "malfunction", "missing reference"),
        (-12906, "unsupported", "malfunction"),
        (-12910, "unsupported", "unsupported"),
        (-12911, "unsupported", "malfunction"),
        (-12903, "malfunction", "malfunction"),
        (-1, "malfunction", "malfunction"),
    ] {
        assert_eq!(kind(make_error(error(status))), make, "a make's {status}");
        assert_eq!(
            kind(decode_error(error(status))),
            decode,
            "a decode's {status}"
        );
    }
}

/// The imports of IOSurfaces' memory are kept by each surface's ID and base address, the newest
/// last and the oldest let go past [`IMPORTS_KEPT`], and each asked for is counted, as made or
/// reused; a make that fails keeps and counts nothing.
#[test]
fn an_import_is_kept_by_its_surface_and_counted_as_made_or_reused() {
    let p = FakePlatform::new();
    let buffer = || {
        (p.device().new_buffer_of_length(OnFault::Return, 64, 0))
            .expect("no raise")
            .expect("a buffer")
    };
    let count = |code| {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    };
    let counts = || (count(IMPORTS_MADE), count(IMPORTS_REUSED));
    let key = |id: u32| (id, 0x4000 * id as usize);
    let kept = u32::try_from(IMPORTS_KEPT).expect("a count");
    let k = u64::from(kept);
    let mut imports = Imports::<FakePlatform>::default();
    for id in 0..kept {
        (imports.kept_or_made(key(id), || Ok(buffer()))).expect("an import made");
    }
    for id in 0..kept {
        (imports.kept_or_made(key(id), || panic!("surface {id} kept"))).expect("an import kept");
    }
    assert_eq!(counts(), (k, k), "each made once, then reused");
    (imports.kept_or_made(key(kept), || Ok(buffer()))).expect("one past those kept");
    (imports.kept_or_made(key(0), || Ok(buffer()))).expect("the oldest, let go, made again");
    (imports.kept_or_made((1, 0x1000), || Ok(buffer()))).expect("another base address");
    assert_eq!(counts(), (k + 3, k));
    let refused = imports.kept_or_made(key(20), || Err("refused".to_owned()));
    assert!(refused.is_err());
    assert_eq!(counts(), (k + 3, k), "a make that fails is not counted");
    assert_eq!(imports.kept.len(), IMPORTS_KEPT, "no more than those kept");
}

/// What a picture's copy must leave as it was: the bytes outside its planes' rows.
const UNTOUCHED: u8 = 0xee;

/// The alignment and size multiple of a test surface's memory: whole pages on every host.
const TEST_PAGE: usize = 64 << 10;

/// Whole pages of host memory, as the view of a surface the guest lent.
struct Pages {
    first: NonNull<u8>,
    len: usize,
}

// SAFETY: the memory is the test's own allocation, which any thread may reach; the test reads it
// only once a picture's copy into it is done.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Pages {
    fn layout(len: usize) -> Layout {
        Layout::from_size_align(len, TEST_PAGE).expect("a layout")
    }

    fn new(len: usize) -> Arc<Self> {
        // SAFETY: the layout's size is not zero.
        let at = unsafe { std::alloc::alloc(Self::layout(len)) };
        Arc::new(Self {
            first: NonNull::new(at).expect("the test's memory"),
            len,
        })
    }

    /// Sets every byte to `byte`, with no copy into them in flight.
    fn fill(&self, byte: u8) {
        // SAFETY: `len` bytes allocated from `first`, which no copy writes meanwhile.
        unsafe { std::ptr::write_bytes(self.first.as_ptr(), byte, self.len) };
    }

    /// Writes `bytes` at `at`, with no copy from or into them in flight.
    fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.len, "inside the pages");
        // SAFETY: inside the `len` bytes allocated from `first` (checked above), which no copy
        // reads or writes meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.first.as_ptr().add(at), bytes.len());
        }
    }

    /// Its bytes, which nothing writes while they are borrowed: a decode's copy is done when it
    /// returns.
    fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes allocated from `first`, initialised by `fill` first, with no write
        // in flight while borrowed.
        unsafe { std::slice::from_raw_parts(self.first.as_ptr(), self.len) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout, freed once, after the buffer over them went.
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

/// Whether `unit` is a parameter set: H.264's SPS (7) and PPS (8), HEVC's VPS (32), SPS (33)
/// and PPS (34).
fn parameter_set(codec: Codec, unit: &[u8]) -> bool {
    let first = unit.first().copied().unwrap_or(0);
    match codec {
        Codec::H264 => matches!(first & 0x1f, 7 | 8),
        Codec::Hevc => matches!((first >> 1) & 0x3f, 32..=34),
    }
}

/// `units` in Annex B, each after a four-byte start code.
fn annex_b(units: &[&[u8]]) -> Vec<u8> {
    units
        .iter()
        .flat_map(|unit| [&[0, 0, 0, 1], *unit].concat())
        .collect()
}

/// A picture's planes as VideoToolbox lays them out, and each plane's rows, its texels' bytes
/// alone.
fn rows_of(picture: &Picture) -> (Vec<SurfacePlane>, Vec<Vec<Vec<u8>>>) {
    let surface = picture.surface().expect("an IOSurface");
    let _lock = surface.lock_read().expect("a read lock");
    let base = surface.base_address().expect("a base address").as_ptr();
    let planes = surface.planes().expect("its planes");
    let rows = (planes.iter())
        .map(|plane| {
            (0..plane.height)
                .map(|y| {
                    // SAFETY: the row lies inside the locked surface's plane.
                    unsafe {
                        std::slice::from_raw_parts(
                            base.add(plane.offset + y * plane.bytes_per_row),
                            plane.width * plane.bytes_per_element,
                        )
                    }
                    .to_vec()
                })
                .collect()
        })
        .collect();
    (planes, rows)
}

/// A guest surface of `format` laid out as `planes`, the picture's, each plane moved to `offset`
/// with rows `pitch` bytes apart.
fn guest_layout(
    format: FourCc,
    (width, height): (usize, usize),
    planes: &[(usize, usize, &SurfacePlane)],
) -> SurfaceLayout {
    SurfaceLayout {
        pixel_format: format,
        width: u32::try_from(width).expect("a width"),
        height: u32::try_from(height).expect("a height"),
        planes: (planes.iter())
            .map(|&(offset, pitch, plane)| PlaneLayout {
                offset,
                bytes_per_row: pitch,
                width: u32::try_from(plane.width).expect("a width"),
                height: u32::try_from(plane.height).expect("a height"),
            })
            .collect(),
        bytes_per_row: 0,
    }
}

/// The stream `RVG_VT_STREAM` names (Annex B: H.264 for a name ending `.264`, else HEVC) lands
/// in a lent surface of `RVG_VT_FORMAT` (`420v`, or `x420` for a 10-bit stream) as
/// VideoToolbox's own session of it reads each picture back, by the device's GPU, with no
/// picture copied by the CPU: in a surface laid out as VideoToolbox's (one copy a plane), and in
/// one whose planes start elsewhere with rows 256 bytes wider (one copy a row). Every byte
/// outside the planes' rows is as it was. With no buffer handed over, each picture lands as well
/// by the CPU's copy, its reason said once. Each picture is counted as the GPU's copy or the
/// CPU's, the GPU's with its rows' KiB.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder, the GPU and a stream: run on a Mac host"]
fn a_stream_lands_in_the_lent_surfaces_pages_as_videotoolbox_reads_it() {
    let path = std::env::var("RVG_VT_STREAM").expect("RVG_VT_STREAM names a stream");
    let codec = if path.ends_with(".264") {
        Codec::H264
    } else {
        Codec::Hevc
    };
    let stream = std::fs::read(&path).expect("the stream");
    let format = std::env::var("RVG_VT_FORMAT").unwrap_or_else(|_| "420v".to_owned());
    let format = FourCc(u32::from_be_bytes(
        format.as_bytes().try_into().expect("4 bytes"),
    ));
    let sets: Vec<&[u8]> = (split_annex_b(&stream).into_iter())
        .filter(|unit| parameter_set(codec, unit))
        .collect();
    let aus: Vec<Vec<&[u8]>> = match codec {
        Codec::H264 => h264::nal::access_units(&stream),
        Codec::Hevc => hevc::nal::access_units(&stream),
    }
    .into_iter()
    .map(|au| {
        (split_annex_b(au).into_iter())
            .filter(|unit| !parameter_set(codec, unit))
            .collect()
    })
    .filter(|units: &Vec<&[u8]>| !units.is_empty())
    .collect();
    let destination = Destination {
        pixel_format: format,
        width: 0,
        height: 0,
        bytes_per_row_alignment: 64,
        plane_alignment: 256,
    };
    let mut reference = Decoder::new(codec, &sets, &destination, true).expect("a session");
    let mut size = (0, 0);
    let mut planes = Vec::new();
    let mut want = Vec::new();
    for units in &aus {
        let picture = (reference.decode(units))
            .expect("a decode")
            .expect("a picture each access unit");
        size = picture.size();
        let (laid, rows) = rows_of(&picture);
        planes = laid;
        want.push(rows);
    }
    assert!(!want.is_empty(), "the stream's pictures");
    let sets = annex_b(&sets);
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        let own: Vec<_> = (planes.iter())
            .map(|p| (p.offset, p.bytes_per_row, p))
            .collect();
        let mut at = 0x400;
        let wide: Vec<_> = (planes.iter())
            .map(|p| {
                let (offset, pitch) = (at, p.bytes_per_row + 256);
                at = (offset + pitch * p.height).next_multiple_of(0x1000);
                (offset, pitch, p)
            })
            .collect();
        let cpu_copies = || crate::platform::counted(CPU_COPIED);
        for (what, laid, by_gpu) in [
            ("VideoToolbox's layout", &own, true),
            ("rows 256 bytes wider", &wide, true),
            ("no buffer", &own, false),
        ] {
            let cpu = cpu_copies();
            let layout = guest_layout(format, size, laid);
            let end = (laid.iter())
                .map(|&(offset, pitch, p)| offset + pitch * p.height)
                .max()
                .expect("planes");
            let len = end.next_multiple_of(TEST_PAGE);
            let memory = PagesMemory {
                life: MemoryLife::new(),
                pages: Pages::new(len),
            };
            let buffer = by_gpu.then(|| {
                let keep = Arc::clone(&memory.pages);
                // SAFETY: the pages stay allocated while the buffer's deallocator holds them.
                let bytes = unsafe {
                    HostRange::new(HostPtr::from_ptr(memory.pages.first.as_ptr()), len as u64)
                };
                (device.new_buffer_over_host_memory(
                    OnFault::Return,
                    bytes,
                    0,
                    Some(Box::new(move || drop(keep))),
                ))
                .expect("no raise")
                .expect("a buffer over the pages")
            });
            let output = GuestOutput::<RtPlatform> {
                layout,
                memory: &memory,
                buffer: buffer.as_ref(),
                buffer_on_ask: None,
            };
            let mut guest = VtGuestDecoder::<RtPlatform> {
                codec,
                device: device.clone_ref(),
                parameter_sets: Vec::new(),
                session: None,
                imports: Imports::default(),
                queue: None,
                fail_makes: 0,
            };
            for (n, (units, want)) in aus.iter().zip(&want).enumerate() {
                memory.pages.fill(UNTOUCHED);
                let sets: &[u8] = if n == 0 { &sets } else { &[] };
                let landed = guest.decode(sets, &annex_b(units), &output);
                let by = if by_gpu { LandedBy::Gpu } else { LandedBy::Cpu };
                assert_eq!(landed, Ok(Decoded::Landed(by)), "{what}: picture {n}");
                let mut expected = vec![UNTOUCHED; len];
                for (&(offset, pitch, _), rows) in laid.iter().zip(want) {
                    for (y, row) in rows.iter().enumerate() {
                        let first = offset + y * pitch;
                        expected[first..first + row.len()].copy_from_slice(row);
                    }
                }
                let bytes = memory.pages.bytes();
                let wrong = (0..len).find(|&i| bytes[i] != expected[i]);
                assert_eq!(
                    wrong, None,
                    "{what}: picture {n}: the first byte unlike the read back"
                );
            }
            let by_cpu = if by_gpu { 0 } else { want.len() as u64 };
            assert_eq!(
                cpu_copies() - cpu,
                by_cpu,
                "{what}: the pictures copied by the CPU"
            );
            drop(guest);
            drop(buffer);
        }
        let count = |code| {
            (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
                .find(|&(c, _)| c == code)
                .map_or(0, |(_, n)| n)
        };
        let pictures = want.len() as u64;
        let bytes: usize = (planes.iter())
            .map(|p| p.height * p.width * p.bytes_per_element)
            .sum();
        assert_eq!(count(GPU_COPIED), 2 * pictures, "the GPU's copies");
        assert_eq!(
            count(GPU_COPIED_KIB),
            2 * pictures * bytes.div_ceil(1024) as u64,
            "their KiB"
        );
        assert_eq!(count(CPU_COPIED), pictures, "the CPU's copies");
        let (made, reused) = (count(IMPORTS_MADE), count(IMPORTS_REUSED));
        eprintln!("{pictures} pictures a surface: IOSurface imports {made} made, {reused} reused");
        assert_eq!(
            made + reused,
            2 * pictures,
            "an import asked for each GPU's copy"
        );
    });
}

/// A session not made at a change of surface is made at the next picture from the guest's last
/// parameter sets, which the decoder keeps apart from its session: the first picture of the
/// stream `RVG_VT_STREAM` names (Annex B: H.264 for a name ending `.264`, else HEVC; 8-bit 4:2:0)
/// lands in a `420v` surface, its session's make for a `420f` surface then fails (the test's
/// hook), and the same picture, given no parameter sets, lands in that surface at the next
/// decode, by the CPU's copy, with no device of the platform's in use.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder and a stream: run on a Mac host"]
fn a_session_not_made_is_made_at_the_next_picture_from_the_kept_sets() {
    let path = std::env::var("RVG_VT_STREAM").expect("RVG_VT_STREAM names a stream");
    let codec = if path.ends_with(".264") {
        Codec::H264
    } else {
        Codec::Hevc
    };
    let stream = std::fs::read(&path).expect("the stream");
    let sets: Vec<&[u8]> = (split_annex_b(&stream).into_iter())
        .filter(|unit| parameter_set(codec, unit))
        .collect();
    let first: Vec<&[u8]> = match codec {
        Codec::H264 => h264::nal::access_units(&stream),
        Codec::Hevc => hevc::nal::access_units(&stream),
    }
    .into_iter()
    .map(|au| {
        (split_annex_b(au).into_iter())
            .filter(|unit| !parameter_set(codec, unit))
            .collect::<Vec<_>>()
    })
    .find(|units| !units.is_empty())
    .expect("a first picture");
    let au = annex_b(&first);
    let destination = Destination {
        pixel_format: FourCc::new(*b"420v"),
        width: 0,
        height: 0,
        bytes_per_row_alignment: 64,
        plane_alignment: 256,
    };
    let mut reference = Decoder::new(codec, &sets, &destination, true).expect("a session");
    let picture = (reference.decode(&first))
        .expect("a decode")
        .expect("a picture");
    let size = picture.size();
    let (planes, _) = rows_of(&picture);
    let own: Vec<_> = (planes.iter())
        .map(|p| (p.offset, p.bytes_per_row, p))
        .collect();
    let sets = annex_b(&sets);
    let platform = FakePlatform::new();
    let mut guest = VtGuestDecoder::<FakePlatform> {
        codec,
        device: platform.device().clone_ref(),
        parameter_sets: Vec::new(),
        session: None,
        imports: Imports::default(),
        queue: None,
        fail_makes: 0,
    };
    let land = |guest: &mut VtGuestDecoder<FakePlatform>, format: &[u8; 4], sets: &[u8]| {
        let layout = guest_layout(FourCc::new(*format), size, &own);
        let end = (own.iter())
            .map(|&(offset, pitch, p)| offset + pitch * p.height)
            .max()
            .expect("planes");
        let memory = PagesMemory {
            life: MemoryLife::new(),
            pages: Pages::new(end.next_multiple_of(TEST_PAGE)),
        };
        memory.pages.fill(UNTOUCHED);
        let output = GuestOutput::<FakePlatform> {
            layout,
            memory: &memory,
            buffer: None,
            buffer_on_ask: None,
        };
        guest.decode(sets, &au, &output)
    };
    assert_eq!(
        land(&mut guest, b"420v", &sets),
        Ok(Decoded::Landed(LandedBy::Cpu)),
        "the first picture"
    );
    guest.fail_makes = 1;
    assert!(
        land(&mut guest, b"420f", &[]).is_err(),
        "the make for another surface, failed"
    );
    assert_eq!(
        land(&mut guest, b"420f", &[]),
        Ok(Decoded::Landed(LandedBy::Cpu)),
        "the next picture, its session made from the kept sets"
    );
}

/// A picture whose GPU copy into the guest's surface fails once committed (its wait answers an
/// error, as a lost device's does on the rt platform, the copy perhaps still running) fails as a
/// malfunction, with no copy of the CPU's into the surface; the next picture is copied by the GPU
/// as any. The first two pictures of the stream `RVG_VT_STREAM` names (Annex B: H.264 for a name
/// ending `.264`, else HEVC; 8-bit 4:2:0) in a `420v` surface at VideoToolbox's layout, over
/// whose pages the stand-in device's buffer lies.
#[test]
#[ignore = "needs VideoToolbox's hardware decoder and a stream: run on a Mac host"]
fn a_picture_whose_copy_fails_once_committed_fails_with_no_copy_of_the_cpus() {
    use reims_vgpu_video::core::backend::BackendError;
    use reims_vgpu_vulkan::core::testkit::{CompleteOn, Step};

    let path = std::env::var("RVG_VT_STREAM").expect("RVG_VT_STREAM names a stream");
    let codec = if path.ends_with(".264") {
        Codec::H264
    } else {
        Codec::Hevc
    };
    let stream = std::fs::read(&path).expect("the stream");
    let sets: Vec<&[u8]> = (split_annex_b(&stream).into_iter())
        .filter(|unit| parameter_set(codec, unit))
        .collect();
    let aus: Vec<Vec<&[u8]>> = match codec {
        Codec::H264 => h264::nal::access_units(&stream),
        Codec::Hevc => hevc::nal::access_units(&stream),
    }
    .into_iter()
    .map(|au| {
        (split_annex_b(au).into_iter())
            .filter(|unit| !parameter_set(codec, unit))
            .collect::<Vec<_>>()
    })
    .filter(|units| !units.is_empty())
    .take(2)
    .collect();
    assert_eq!(aus.len(), 2, "two pictures");
    let destination = Destination {
        pixel_format: FourCc::new(*b"420v"),
        width: 0,
        height: 0,
        bytes_per_row_alignment: 64,
        plane_alignment: 256,
    };
    let mut reference = Decoder::new(codec, &sets, &destination, true).expect("a session");
    let picture = (reference.decode(&aus[0]))
        .expect("a decode")
        .expect("a picture");
    let size = picture.size();
    let (planes, _) = rows_of(&picture);
    let own: Vec<_> = (planes.iter())
        .map(|p| (p.offset, p.bytes_per_row, p))
        .collect();
    let layout = guest_layout(FourCc::new(*b"420v"), size, &own);
    let end = (own.iter())
        .map(|&(offset, pitch, p)| offset + pitch * p.height)
        .max()
        .expect("planes");
    let len = end.next_multiple_of(TEST_PAGE);
    let memory = PagesMemory {
        life: MemoryLife::new(),
        pages: Pages::new(len),
    };
    let platform = FakePlatform::new();
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let keep = Arc::clone(&memory.pages);
    // SAFETY: the pages stay allocated while the buffer's deallocator holds them.
    let bytes =
        unsafe { HostRange::new(HostPtr::from_ptr(memory.pages.first.as_ptr()), len as u64) };
    let buffer = (platform.device().new_buffer_over_host_memory(
        OnFault::Return,
        bytes,
        0,
        Some(Box::new(move || drop(keep))),
    ))
    .expect("no raise")
    .expect("a buffer over the pages");
    let output = GuestOutput::<FakePlatform> {
        layout,
        memory: &memory,
        buffer: Some(&buffer),
        buffer_on_ask: None,
    };
    let mut guest = VtGuestDecoder::<FakePlatform> {
        codec,
        device: platform.device().clone_ref(),
        parameter_sets: Vec::new(),
        session: None,
        imports: Imports::default(),
        queue: None,
        fail_makes: 0,
    };
    let count = |code| {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    };
    let sets = annex_b(&sets);
    platform.script().push(
        "waitUntilCompleted",
        Step::Raise {
            name: "NSInternalInconsistencyException".to_owned(),
            reason: "the device is lost".to_owned(),
        },
    );
    let failed = guest.decode(&sets, &annex_b(&aus[0]), &output);
    assert!(
        matches!(&failed, Err(BackendError::Malfunction(why)) if why.contains("its wait")),
        "the first picture: {failed:?}"
    );
    assert_eq!(platform.call_log().count("commit"), 1, "the copy committed");
    assert_eq!(count(CPU_COPIED), 0, "no copy of the CPU's");
    assert_eq!(count(GPU_COPIED), 0);

    let landed = guest.decode(&[], &annex_b(&aus[1]), &output);
    assert_eq!(
        landed,
        Ok(Decoded::Landed(LandedBy::Gpu)),
        "the next picture"
    );
    assert_eq!(platform.call_log().count("commit"), 2);
    assert_eq!(count(GPU_COPIED), 1, "copied by the GPU");
    assert_eq!(count(CPU_COPIED), 0);
}

/// The side of the bright square each encode test frame carries.
const SQUARE: usize = 64;

/// Frame `n` of an encode test's stream of `format` at `width` by `height`, each plane's rows
/// packed: a smooth gradient in luma and in each chroma, and a bright square [`SQUARE`] samples
/// on a side that moves 12 samples right and 6 down a frame; and the square's top left.
fn test_frame(
    format: InputFormat,
    (width, height): (usize, usize),
    n: usize,
) -> ([Vec<u8>; 2], (usize, usize)) {
    let square = (
        (40 + 12 * n) % (width - SQUARE),
        (40 + 6 * n) % (height - SQUARE),
    );
    let ten = format.bytes_per_sample() == 2;
    let push = |plane: &mut Vec<u8>, level: f64| {
        if ten {
            let value = (level * 1023.0).round() as u16;
            plane.extend_from_slice(&(value << 6).to_le_bytes());
        } else {
            plane.push((level * 255.0).round() as u8);
        }
    };
    let (w, h) = (width as f64, height as f64);
    let mut luma = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let inside = (square.0..square.0 + SQUARE).contains(&x)
                && (square.1..square.1 + SQUARE).contains(&y);
            let level = match inside {
                true => 0.85,
                false => 0.2 + 0.25 * (x as f64 / w) + 0.2 * (y as f64 / h),
            };
            push(&mut luma, level);
        }
    }
    let rows = format.chroma_rows(height as u32) as usize;
    let mut chroma = Vec::new();
    for y in 0..rows {
        for x in 0..width / 2 {
            push(&mut chroma, 0.5 + 0.2 * (x as f64 / (w / 2.0) - 0.5));
            push(&mut chroma, 0.5 + 0.2 * (y as f64 / rows as f64 - 0.5));
        }
    }
    ([luma, chroma], square)
}

/// `bytes`, samples of `format` (10 bits at the top of a 16-bit word), on an 8-bit scale.
fn eight_bit(bytes: &[u8], format: InputFormat) -> Vec<f64> {
    match format.bytes_per_sample() {
        2 => (bytes.as_chunks::<2>().0.iter())
            .map(|&pair| f64::from(u16::from_le_bytes(pair) >> 6) / 4.0)
            .collect(),
        _ => bytes.iter().map(|&b| f64::from(b)).collect(),
    }
}

/// The mean signed difference of `decoded` from `source`, and its PSNR, on an 8-bit scale.
fn mean_and_psnr(decoded: &[f64], source: &[f64]) -> (f64, f64) {
    let n = decoded.len().min(source.len()).max(1) as f64;
    let (mut sum, mut square) = (0.0, 0.0);
    for (d, s) in decoded.iter().zip(source) {
        sum += d - s;
        square += (d - s) * (d - s);
    }
    let mse = (square / n).max(1e-9);
    (sum / n, 10.0 * (255.0 * 255.0 / mse).log10())
}

/// The centre of the luma samples above 200 on an 8-bit scale: the bright square's.
fn bright_centre(luma: &[f64], width: usize) -> (f64, f64) {
    let (mut x, mut y, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for (i, &level) in luma.iter().enumerate() {
        if level > 200.0 {
            x += (i % width) as f64;
            y += (i / width) as f64;
            n += 1.0;
        }
    }
    (x / n.max(1.0), y / n.max(1.0))
}

/// The parameter sets of `record`, a stream of `codec`'s configuration record, and the bytes
/// before its samples' NAL units.
fn record_sets(codec: EncodeCodec, record: &[u8]) -> (Vec<Vec<u8>>, u8) {
    match codec {
        EncodeCodec::H264 => {
            let r = avcc::DecoderConfiguration::parse(record).expect("an avcC");
            let sets = (r.sequence_parameter_sets.iter())
                .chain(&r.picture_parameter_sets)
                .map(|set| set.to_vec())
                .collect();
            (sets, r.length_size)
        }
        EncodeCodec::Hevc => {
            let r = hvcc::DecoderConfiguration::parse(record).expect("an hvcC");
            let sets = r.nal_units.iter().map(|u| u.to_vec()).collect();
            (sets, r.length_size)
        }
    }
}

/// The profiles [`frames_in_the_lent_pages_encode_as_written_and_decode_back`] runs, where the
/// host's hardware encodes them: an 8-bit and a 10-bit source.
const ENCODED: [Profile; 2] = [Profile::H264High, Profile::HevcMain10];

/// Thirty frames at 1280x720 of each profile of [`ENCODED`] the host's hardware encodes, written
/// in a lent surface's pages, are encoded through the arm by the device's GPU's copy into
/// VideoToolbox's pool buffer, from a surface at a pitch of its rows rounded up to 64 bytes and
/// from one whose planes start elsewhere with rows 256 bytes wider, and by the CPU's copy where no
/// buffer is handed over: each encode gives its own frame's sample back, at its frame's times,
/// the first a sync sample with the configuration record; each sample decoded back on the
/// hardware decoder is its frame on values (no bias, a PSNR floor, the moving square where the
/// frame put it); the pages are as they were; each frame is counted as the GPU's copy, with its
/// rows' KiB and an import made or kept, or the CPU's; and the three surfaces give the same
/// samples, byte for byte past the first, which is of the same size, as VideoToolbox's hardware
/// encoder gives the same frames from session to session.
#[test]
#[ignore = "needs VideoToolbox's hardware encoder and decoder and the GPU: run on a Mac host"]
fn frames_in_the_lent_pages_encode_as_written_and_decode_back() {
    let runtime = StdRuntime::shared();
    let offered: Vec<Profile> = (vt::encoder_offers(&runtime).iter())
        .map(|o| o.profile)
        .collect();
    let (width, height) = (1280usize, 720usize);
    let frame_ticks = i64::from(TICKS_PER_SECOND / 30);
    let platform = crate::rt_test_end::platform();
    let count = |code| {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    };
    let mut ran = Vec::new();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        for profile in ENCODED.into_iter().filter(|p| offered.contains(p)) {
            let mut settings = EncoderSettings::new(profile, width as u32, height as u32);
            settings.timescale = TICKS_PER_SECOND;
            let config = EncoderConfig {
                settings,
                quality: None,
            };
            let format = config.settings.input_format();
            let fourcc = FourCc(u32::from_be_bytes(match format.bytes_per_sample() {
                2 => *b"x420",
                _ => *b"420v",
            }));
            let row_bytes = width * format.bytes_per_sample();
            let rows = [height, format.chroma_rows(height as u32) as usize];
            let frames: Vec<_> = (0..30)
                .map(|n| test_frame(format, (width, height), n))
                .collect();
            let pitch = row_bytes.next_multiple_of(64);
            let wide = row_bytes + 256;
            let wide_chroma = (0x400 + wide * rows[0]).next_multiple_of(0x1000);
            let (gpu, cpu) = (count(encode::GPU_COPIED), count(encode::CPU_COPIED));
            let mut routes = Vec::new();
            for (what, at, by_gpu) in [
                (
                    "rows of a pitch rounded up to 64 bytes",
                    [(0, pitch), (pitch * rows[0], pitch)],
                    true,
                ),
                (
                    "rows 256 bytes wider",
                    [(0x400, wide), (wide_chroma, wide)],
                    true,
                ),
                ("no buffer", [(0, pitch), (pitch * rows[0], pitch)], false),
            ] {
                let end = at[1].0 + at[1].1 * rows[1];
                let len = end.next_multiple_of(TEST_PAGE);
                let memory = PagesMemory {
                    life: MemoryLife::new(),
                    pages: Pages::new(len),
                };
                let buffer = by_gpu.then(|| {
                    let keep = Arc::clone(&memory.pages);
                    // SAFETY: the pages stay allocated while the buffer's deallocator holds them.
                    let bytes = unsafe {
                        HostRange::new(HostPtr::from_ptr(memory.pages.first.as_ptr()), len as u64)
                    };
                    (device.new_buffer_over_host_memory(
                        OnFault::Return,
                        bytes,
                        0,
                        Some(Box::new(move || drop(keep))),
                    ))
                    .expect("no raise")
                    .expect("a buffer over the pages")
                });
                let layout = SurfaceLayout {
                    pixel_format: fourcc,
                    width: width as u32,
                    height: height as u32,
                    planes: (at.iter().zip(rows))
                        .zip([width, width / 2])
                        .map(|((&(offset, bytes_per_row), rows), samples)| PlaneLayout {
                            offset,
                            bytes_per_row,
                            width: samples as u32,
                            height: rows as u32,
                        })
                        .collect(),
                    bytes_per_row: 0,
                };
                let mut guest = VtGuestEncoder::<RtPlatform>::new(&device, &runtime, &config)
                    .expect("a session");
                let mut samples = Vec::new();
                for (n, (planes, _)) in frames.iter().enumerate() {
                    memory.pages.fill(UNTOUCHED);
                    for ((&(offset, stride), plane), count) in at.iter().zip(planes).zip(rows) {
                        for y in 0..count {
                            let row = &plane[y * row_bytes..(y + 1) * row_bytes];
                            memory.pages.write(offset + y * stride, row);
                        }
                    }
                    let before = memory.pages.bytes().to_vec();
                    let source = GuestSource::<RtPlatform> {
                        layout: layout.clone(),
                        memory: &memory,
                        buffer: buffer.as_ref(),
                    };
                    let frame = SourceFrame {
                        id: n as u64,
                        pts: n as i64 * frame_ticks,
                        duration: frame_ticks,
                        force_key_frame: false,
                    };
                    let coded = guest.encode(&source, &frame).expect("an encode");
                    assert!(
                        memory.pages.bytes() == before.as_slice(),
                        "{profile:?}, {what}: frame {n}: the pages as they were"
                    );
                    let [sample] = &coded[..] else {
                        panic!("{profile:?}, {what}: frame {n}: one sample back: {coded:?}");
                    };
                    let sample = sample.as_ref().expect("a sample");
                    assert_eq!(sample.id, n as u64, "{profile:?}, {what}: its frame's");
                    assert_eq!(
                        sample.pts, frame.pts,
                        "{profile:?}, {what}: its frame's time"
                    );
                    assert!(
                        !sample.data.is_empty(),
                        "{profile:?}, {what}: frame {n} dropped"
                    );
                    samples.push(sample.clone());
                }
                let rest = guest.flush().expect("a flush");
                assert!(
                    rest.is_empty(),
                    "{profile:?}, {what}: nothing held back: {rest:?}"
                );
                drop(guest);
                drop(buffer);
                routes.push((what, samples));
            }
            for (what, samples) in &routes {
                assert!(
                    samples[0].is_sync,
                    "{profile:?}, {what}: the first sample is sync"
                );
                let record = (samples[0].configuration.clone()).expect("the first sample's record");
                let (sets, length_size) = record_sets(profile.codec(), &record);
                let sets: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
                let codec = match profile.codec() {
                    EncodeCodec::H264 => Codec::H264,
                    EncodeCodec::Hevc => Codec::Hevc,
                };
                let destination = Destination {
                    pixel_format: fourcc,
                    width: 0,
                    height: 0,
                    bytes_per_row_alignment: 64,
                    plane_alignment: 256,
                };
                let mut decoder =
                    Decoder::new(codec, &sets, &destination, true).expect("a hardware decoder");
                let mut worst = f64::INFINITY;
                for (n, (sample, (planes, square))) in samples.iter().zip(&frames).enumerate() {
                    let units: Vec<&[u8]> = (LengthPrefixed::new(&sample.data, length_size))
                        .map(|unit| unit.expect("a length-prefixed unit"))
                        .collect();
                    let picture = (decoder.decode(&units))
                        .expect("a decode")
                        .expect("a picture a sample");
                    let (_, decoded) = rows_of(&picture);
                    let mut luma = Vec::new();
                    for (p, (laid, source)) in decoded.iter().zip(planes).enumerate() {
                        let got = eight_bit(&laid.concat(), format);
                        let (mean, psnr) = mean_and_psnr(&got, &eight_bit(source, format));
                        worst = worst.min(psnr);
                        assert!(
                            mean.abs() <= 0.5 && psnr >= 38.0,
                            "{profile:?}, {what}: frame {n} plane {p}: mean {mean:.2}, \
                             PSNR {psnr:.1}"
                        );
                        if p == 0 {
                            luma = got;
                        }
                    }
                    let want = (
                        square.0 as f64 + (SQUARE as f64 - 1.0) / 2.0,
                        square.1 as f64 + (SQUARE as f64 - 1.0) / 2.0,
                    );
                    let got = bright_centre(&luma, width);
                    assert!(
                        (got.0 - want.0).abs() <= 1.0 && (got.1 - want.1).abs() <= 1.0,
                        "{profile:?}, {what}: frame {n}: the square at {got:?}, not {want:?}"
                    );
                }
                let sizes: Vec<usize> = samples.iter().map(|s| s.data.len()).collect();
                eprintln!("{profile:?}, {what}: worst PSNR {worst:.1} dB, sizes {sizes:?}");
            }
            let frames = frames.len() as u64;
            assert_eq!(
                count(encode::GPU_COPIED) - gpu,
                2 * frames,
                "{profile:?}: the GPU's copies"
            );
            assert_eq!(
                count(encode::CPU_COPIED) - cpu,
                frames,
                "{profile:?}: the CPU's copies"
            );
            // The same samples from every route: VideoToolbox's hardware encoder gives the same
            // frames the same samples from session to session but for one byte of the first
            // (`reims_vgpu_video::videotoolbox`'s round trip, potluck job m3-max-85262), so the
            // first is held to its size.
            let samples: Vec<Vec<&[u8]>> = (routes.iter())
                .map(|(_, samples)| samples.iter().map(|s| s.data.as_slice()).collect())
                .collect();
            for (route, what) in [(1, "from either pitch"), (2, "by the CPU's copy")] {
                assert_eq!(
                    samples[route][0].len(),
                    samples[0][0].len(),
                    "{profile:?}: the first sample's size {what}"
                );
                assert!(
                    samples[route][1..] == samples[0][1..],
                    "{profile:?}: the samples past the first {what}, byte for byte"
                );
            }
            ran.push(profile);
        }
    });
    let kib: u64 = (ran.iter())
        .map(|p| {
            let format = p.input_format();
            let rows = height + format.chroma_rows(height as u32) as usize;
            2 * 30 * (rows * width * format.bytes_per_sample()).div_ceil(1024) as u64
        })
        .sum();
    assert_eq!(count(encode::GPU_COPIED_KIB), kib, "the GPU's copies' KiB");
    let (made, reused) = (count(encode::IMPORTS_MADE), count(encode::IMPORTS_REUSED));
    eprintln!("{ran:?}: pool buffer imports {made} made, {reused} reused");
    assert_eq!(
        made + reused,
        count(encode::GPU_COPIED),
        "an import asked for each GPU's copy"
    );
    assert_eq!(count(encode::OUTPUTS_LATE), 0, "no output late");
    assert!(
        ran.len() == 2,
        "the host encodes both in hardware: {offered:?}"
    );
}
