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

use super::{
    CPU_COPIED, GPU_COPIED, GPU_COPIED_KIB, GraphicsVideo as _, GuestDecoder as _, GuestOutput,
    IMPORTS_KEPT, IMPORTS_MADE, IMPORTS_REUSED, Imports, PlaneCopy, VtGuestDecoder, VtVideo,
    caps_of, copied_by_cpu, declines, decode_error, decoder_list, make_error, plane_copies,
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
        device: FakePlatform::new().device(),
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

/// A session's make that VideoToolbox refuses (-12906, -12910, -12911) is a stream the arm does
/// not take; a picture's decode answers as the host's VideoToolbox did, which the guest's then
/// answers: -12909 bad data, -12910 a format it does not take, and -12911, as any other status,
/// a malfunction.
#[test]
fn a_make_and_a_decode_take_videotoolboxs_statuses_each_its_own_way() {
    use reims_vgpu_video::core::backend::BackendError;
    use reims_vgpu_video::videotoolbox::VtError;

    let kind = |error: BackendError| match error {
        BackendError::BadData(_) => "bad data",
        BackendError::Unsupported(_) => "unsupported",
        BackendError::Malfunction(_) => "malfunction",
        BackendError::SkippedLeadingPicture(_) => "skipped",
    };
    let error = |status| VtError {
        call: "a call",
        status,
    };
    for (status, make, decode) in [
        (-12909, "bad data", "bad data"),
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
    assert_eq!(imports.0.len(), IMPORTS_KEPT, "no more than those kept");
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
                assert_eq!(landed, Ok(true), "{what}: picture {n}");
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
        };
        guest.decode(sets, &au, &output)
    };
    assert_eq!(
        land(&mut guest, b"420v", &sets),
        Ok(true),
        "the first picture"
    );
    guest.fail_makes = 1;
    assert!(
        land(&mut guest, b"420f", &[]).is_err(),
        "the make for another surface, failed"
    );
    assert_eq!(
        land(&mut guest, b"420f", &[]),
        Ok(true),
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
    assert_eq!(landed, Ok(true), "the next picture");
    assert_eq!(platform.call_log().count("commit"), 2);
    assert_eq!(count(GPU_COPIED), 1, "copied by the GPU");
    assert_eq!(count(CPU_COPIED), 0);
}
