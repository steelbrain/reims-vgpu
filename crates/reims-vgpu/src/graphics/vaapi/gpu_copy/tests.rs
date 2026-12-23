use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_vulkan::core::platform::ObjId;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::SurfaceHandle;
use reims_vgpu_vulkan::core::platform::types::NsRange;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::testkit::FakePlatform;

use super::super::super::video_pass::ARGUMENTS_APART;
use super::super::fill::fill_pipeline;
use super::super::{CacheMemory, CacheOf, STORAGE_PRIVATE};
use super::*;

/// A plane of `height` rows of `row_bytes`, `bytes_per_row` apart from `offset`, in a buffer of
/// `length` bytes.
fn plane(length: u64, offset: u64, bytes_per_row: u64, row_bytes: u64, height: u64) -> Source {
    Source {
        length,
        offset,
        bytes_per_row,
        row_bytes,
        height,
        rows_held: height,
    }
}

/// CoreVideo's 1080p NV12 output, as the guest's video driver hands it (`docs/video/devices.md`,
/// "The caps"): rows of 1,920 bytes, the luma plane 32 bytes into its surface and the
/// chroma plane 1,088 rows after it.
fn core_video_1080p() -> [Source; 2] {
    let chroma_at = 32 + 1920 * 1088;
    let length = chroma_at + 1920 * 544;
    [
        plane(length, 32, 1920, 1920, 1080),
        plane(length, chroma_at, 1920, 1920, 540),
    ]
}

/// A picture's scratch holds its even width's bytes at a pitch on 256 bytes, its chroma plane
/// right after its even rows of luma; a 10-bit picture's samples are two bytes, and a picture of
/// another depth, or of no size, has none. The driver writes it as `in_place_layout` lays a
/// picture out.
#[test]
fn a_scratch_holds_the_pictures_even_size_at_a_pitch_on_256() {
    let nv12 = ScratchLayout::of(1920, 1080, 8).expect("a scratch");
    assert_eq!(
        nv12,
        ScratchLayout {
            width: 1920,
            height: 1080,
            sample: 1,
            pitch: 2048,
            chroma_at: 2048 * 1080,
            length: 2048 * 1080 + 2048 * 540,
        }
    );
    let odd = ScratchLayout::of(1279, 719, 8).expect("a scratch");
    assert_eq!((odd.width, odd.height, odd.pitch), (1280, 720, 1280));
    assert_eq!(odd.chroma_at, 1280 * 720);
    let p010 = ScratchLayout::of(1920, 1080, 10).expect("a scratch");
    assert_eq!((p010.sample, p010.pitch), (2, 3840));
    assert_eq!(p010.length, 3840 * 1080 + 3840 * 540);
    assert!(ScratchLayout::of(1920, 1080, 12).is_err());
    assert!(ScratchLayout::of(0, 1080, 8).is_err());
    let surface = nv12.surface(8).expect("a layout");
    assert_eq!(surface.pixel_format, FourCc::new(*b"420v"));
    assert_eq!((surface.width, surface.height), (1920, 1080));
    let planes: Vec<_> = (surface.planes.iter())
        .map(|p| (p.offset, p.bytes_per_row, p.width, p.height))
        .collect();
    assert_eq!(
        planes,
        [(0, 2048, 1920, 1080), (2048 * 1080, 2048, 960, 540)]
    );
    let surface = p010.surface(10).expect("a layout");
    assert_eq!(surface.pixel_format, FourCc::new(*b"x420"));
}

/// A 1080p picture is copied from its scratch into CoreVideo's planes: each plane's crop rows
/// whole, bound from the scratch's plane and the output's first byte, with no margin, at the
/// output's own pitch. So is a picture whose rows end inside a word, 1366 wide: each row's last
/// word holds its last 2 bytes.
#[test]
fn a_pictures_crop_is_copied_from_its_scratch_into_core_videos_planes() {
    let scratch = ScratchLayout::of(1920, 1080, 8).expect("a scratch");
    let expected = |bound, at, rows| PlaneFill {
        bound,
        at,
        plane: FillPlane {
            first: 0,
            source_pitch: 2048,
            row_bytes: 1920,
            rows,
            unit: 0,
            coded_words: 480,
            coded_rows: rows,
            pitch_words: 480,
            tiling: TILING_LINEAR,
            sample: 1,
        },
    };
    let fills = plane_copies(scratch, (1920, 1080), core_video_1080p()).expect("the copies");
    assert_eq!(
        fills,
        [
            expected(0, 32, 1080),
            expected(2048 * 1080, 32 + 1920 * 1088, 540),
        ]
    );
    assert_eq!(copied_kib(&fills), (1920 * 1080 + 1920 * 540) >> 10);
    // CoreVideo's 1366x768 NV12: rows of 1,376 bytes, the chroma plane 768 rows after the luma.
    let wxga = ScratchLayout::of(1366, 768, 8).expect("a scratch");
    let chroma_at = 32 + 1376 * 768;
    let length = chroma_at + 1376 * 384;
    let outputs = [
        plane(length, 32, 1376, 1366, 768),
        plane(length, chroma_at, 1376, 1366, 384),
    ];
    let expected = |bound, at, rows| PlaneFill {
        bound,
        at,
        plane: FillPlane {
            first: 0,
            source_pitch: 1536,
            row_bytes: 1366,
            rows,
            unit: 0,
            coded_words: 342,
            coded_rows: rows,
            pitch_words: 344,
            tiling: TILING_LINEAR,
            sample: 1,
        },
    };
    assert_eq!(
        plane_copies(wxga, (1366, 768), outputs).expect("the copies"),
        [expected(0, 32, 768), expected(1536 * 768, chroma_at, 384)]
    );
    let p010 = ScratchLayout::of(1280, 720, 10).expect("a scratch");
    let chroma_at = 32 + 2560 * 736;
    let length = chroma_at + 2560 * 368;
    let outputs = [
        plane(length, 32, 2560, 2560, 720),
        plane(length, chroma_at, 2560, 2560, 360),
    ];
    let fills = plane_copies(p010, (1280, 720), outputs).expect("the copies");
    assert_eq!(
        fills.map(|f| (
            f.bound,
            f.at,
            f.plane.source_pitch,
            f.plane.pitch_words,
            f.plane.unit
        )),
        [(0, 32, 2560, 640, 0), (2560 * 720, chroma_at, 2560, 640, 0)]
    );
}

/// A picture's coded rows below its crop that its planes hold (CoreVideo's 1080p planes hold 1088
/// and 544 rows) are copied too, as far as its scratch holds them: H.264's 1088 coded rows, from
/// a scratch the picture's coded rows lay out 1088 rows tall; a scratch of the crop's rows alone
/// (HEVC's 1080 coded rows) copies those, and planes that hold no more rows than the crop take
/// the crop's alone from a taller scratch.
#[test]
fn a_pictures_coded_rows_below_its_crop_are_copied_from_its_scratch() {
    let [luma, chroma] = core_video_1080p();
    let held = [
        Source {
            rows_held: 1088,
            ..luma
        },
        Source {
            rows_held: 544,
            ..chroma
        },
    ];
    let coded = ScratchLayout::of(1920, 1088, 8).expect("a scratch");
    assert_eq!((coded.height, coded.chroma_at), (1088, 2048 * 1088));
    let rows =
        |fills: [PlaneFill; 2]| fills.map(|f| (f.bound, f.at, f.plane.rows, f.plane.coded_rows));
    let fills = plane_copies(coded, (1920, 1080), held).expect("the copies");
    assert_eq!(
        rows(fills),
        [
            (0, 32, 1088, 1088),
            (2048 * 1088, 32 + 1920 * 1088, 544, 544)
        ]
    );
    assert_eq!(copied_kib(&fills), (1920 * 1088 + 1920 * 544) >> 10);
    let crop = ScratchLayout::of(1920, 1080, 8).expect("a scratch");
    let fills = plane_copies(crop, (1920, 1080), held).expect("the copies");
    assert_eq!(
        rows(fills),
        [
            (0, 32, 1080, 1080),
            (2048 * 1080, 32 + 1920 * 1088, 540, 540)
        ]
    );
    let fills = plane_copies(coded, (1920, 1080), core_video_1080p()).expect("the copies");
    assert_eq!(
        rows(fills),
        [
            (0, 32, 1080, 1080),
            (2048 * 1088, 32 + 1920 * 1088, 540, 540)
        ]
    );
}

/// A picture is copied only where the CPU's copy's crop fills its planes' rows, from a first
/// byte and at a pitch on words, each row's last word within the planes' buffer: otherwise the
/// copy declines, and the CPU's copy lands it. Rows that end inside a word are copied.
#[test]
fn a_crop_that_does_not_fill_its_planes_rows_on_words_is_declined() {
    let scratch = ScratchLayout::of(1920, 1080, 8).expect("a scratch");
    let [luma, chroma] = core_video_1080p();
    let declined = |outputs: [Source; 2], size: (u64, u64)| {
        plane_copies(scratch, size, outputs).expect_err("a decline")
    };
    // Planes that hold more rows than the crop, or wider rows.
    let taller = Source {
        height: 1088,
        ..luma
    };
    declined([taller, chroma], (1920, 1080));
    let wider = Source {
        row_bytes: 1984,
        bytes_per_row: 1984,
        ..luma
    };
    declined([wider, chroma], (1920, 1080));
    // A smaller picture than its planes.
    declined([luma, chroma], (1280, 720));
    // A first byte or a pitch off a word.
    declined([Source { offset: 34, ..luma }, chroma], (1920, 1080));
    let off_word = Source {
        bytes_per_row: 1922,
        ..chroma
    };
    declined([luma, off_word], (1920, 1080));
    // Rows that end inside a word are copied, each row's last word taking its last 2 bytes; but
    // not where the last row's last word ends past the planes' buffer, though the row does not.
    let odd = ScratchLayout::of(1918, 1080, 8).expect("a scratch");
    let narrow = [
        Source {
            row_bytes: 1918,
            ..luma
        },
        Source {
            row_bytes: 1918,
            ..chroma
        },
    ];
    let fills = plane_copies(odd, (1918, 1080), narrow).expect("the copies");
    assert_eq!(
        fills.map(|f| (f.plane.row_bytes, f.plane.coded_words, f.plane.unit)),
        [(1918, 480, 0), (1918, 480, 0)]
    );
    let [narrow_luma, narrow_chroma] = narrow;
    let ends_in_its_last_word = Source {
        length: narrow_chroma.offset + 1920 * 539 + 1918,
        ..narrow_chroma
    };
    let outputs = [narrow_luma, ends_in_its_last_word];
    plane_copies(odd, (1918, 1080), outputs).expect_err("a decline");
    // Rows past the planes' buffer.
    let short = [
        luma,
        Source {
            length: chroma.offset + 1920 * 539,
            ..chroma
        },
    ];
    declined(short, (1920, 1080));
}

/// A 1366x768 `420v` surface an arm64 guest lent, as its VideoToolbox lays one out where the
/// guest's decoder asks rows on 512 bytes and planes on pages (`paravirt`'s `Dpba`): rows of
/// 1,536 bytes, the luma plane on the surface's second page and the chroma plane right after the
/// luma's rows, which iHD's video processing declines to write in place (rows of 1,366 bytes,
/// not whole 64s). [`lent_planes`] answers the rows the CPU's copy writes into it, each plane's
/// crop, the chroma's of its pairs, and no row below, in the one buffer over the surface; the
/// copy's dispatches bind each plane's first byte there, at the surface's pitch. So for a
/// 10-bit `x420` surface, its samples two bytes; a surface of one plane, or of three, has none.
#[test]
fn a_lent_surfaces_planes_are_the_rows_the_cpus_copy_writes() {
    let surface = |format: &[u8; 4], (width, height): (u32, u32), pitch: u64| {
        let luma_at = 4096;
        let chroma_at = luma_at + pitch * u64::from(height);
        let length = (chroma_at + pitch * u64::from(height / 2)).next_multiple_of(4096);
        let plane = |offset: u64, width: u32, height: u32| PlaneLayout {
            offset: offset as usize,
            bytes_per_row: pitch as usize,
            width,
            height,
        };
        let layout = SurfaceLayout {
            pixel_format: FourCc::new(*format),
            width,
            height,
            planes: vec![
                plane(luma_at, width, height),
                plane(chroma_at, width.div_ceil(2), height / 2),
            ],
            bytes_per_row: 0,
        };
        (layout, length, chroma_at)
    };
    let (layout, length, chroma_at) = surface(b"420v", (1366, 768), 1536);
    let [luma, chroma] = lent_planes(&layout, length, 8).expect("two planes");
    let fields = |p: Source| {
        (
            p.offset,
            p.bytes_per_row,
            p.row_bytes,
            p.height,
            p.rows_held,
        )
    };
    assert_eq!(fields(luma), (4096, 1536, 1366, 768, 768));
    assert_eq!(fields(chroma), (chroma_at, 1536, 1366, 384, 384));
    assert_eq!((luma.length, chroma.length), (length, length));
    let scratch = ScratchLayout::of(1366, 768, 8).expect("a scratch");
    let fills = plane_copies(scratch, (1366, 768), [luma, chroma]).expect("the copies");
    let bound = |f: &PlaneFill| {
        let p = &f.plane;
        (
            f.bound,
            f.at,
            p.row_bytes,
            p.rows,
            p.pitch_words,
            p.source_pitch,
        )
    };
    assert_eq!(bound(&fills[0]), (0, 4096, 1366, 768, 384, 1536));
    assert_eq!(
        bound(&fills[1]),
        (scratch.chroma_at, chroma_at, 1366, 384, 384, 1536)
    );

    let (layout, length, chroma_at) = surface(b"x420", (1366, 766), 4096);
    let [luma, chroma] = lent_planes(&layout, length, 10).expect("two planes");
    assert_eq!(fields(luma), (4096, 4096, 2732, 766, 766));
    assert_eq!(fields(chroma), (chroma_at, 4096, 2732, 383, 383));
    let scratch = ScratchLayout::of(1366, 766, 10).expect("a scratch");
    assert!(plane_copies(scratch, (1366, 766), [luma, chroma]).is_ok());

    let mut one = layout.clone();
    one.planes.truncate(1);
    assert!(lent_planes(&one, length, 10).is_err());
    let mut three = layout;
    three.planes.push(three.planes[1]);
    assert!(lent_planes(&three, length, 10).is_err());
}

/// A scratch of the copier's on the stand-in device `device`, laid out as `layout`, which no
/// picture is written into: its buffer the device's, its memory's descriptor `/dev/null`'s.
fn stand_in_scratch(
    device: &<FakePlatform as Platform>::Device,
    layout: ScratchLayout,
) -> Scratch<FakePlatform> {
    let buffer = device
        .new_buffer_of_length(OnFault::Return, layout.length, STORAGE_PRIVATE)
        .expect("no raise")
        .expect("a buffer");
    let file = std::fs::File::open("/dev/null").expect("/dev/null");
    let life = MemoryLife::new();
    let bytes = CacheBytes {
        memory: Arc::new(CacheMemory {
            dma_buf: file.into(),
            size: layout.length,
            offset: 0,
            cache: CacheOf::Buffer(buffer.clone_ref()),
            last: Mutex::new(None),
        }),
        identity: life.identity(),
    };
    Scratch {
        layout,
        buffer,
        bytes,
        _life: life,
    }
}

/// A copy on the fake platform, with `videoEncodeFill`'s stand-in (`fill::stand_in_fills`),
/// writes what the kernel would: each plane's rows of a 1366x8 picture from its scratch, at the
/// output's offsets and pitch, and keeps the output's bytes past each row, which the kernel's last
/// word of a row takes from the output as it was (an NV12 row 2 bytes past a word).
#[test]
fn a_copy_on_the_fake_platform_writes_the_kernels_bytes() {
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    const KEPT: u8 = 0xab;
    let platform = FakePlatform::new();
    super::super::fill::stand_in_fills(platform.world());
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let device = platform.device();
    let pipeline = fill_pipeline::<FakePlatform>(&device);
    let made = pipeline
        .get()
        .expect("the fake makes the kernel's pipeline");
    let runtime: Arc<dyn Runtime> = Arc::new(reims_vgpu_video::core::runtime::StdRuntime);
    let mut copier = ScratchCopier::new(pipeline, runtime);
    let layout = ScratchLayout::of(1366, 8, 8).expect("a scratch");
    let mut scratch = stand_in_scratch(&device, layout);
    scratch.buffer = (device.new_buffer_of_length(OnFault::Return, layout.length, 0))
        .expect("no raise")
        .expect("a buffer with host bytes");
    let source: Vec<u8> = (0..layout.length).map(|i| (i * 7 + 3) as u8).collect();
    // SAFETY: the scratch's host bytes, `layout.length` of them.
    unsafe {
        let at = scratch.buffer.contents().as_ptr::<u8>();
        std::ptr::copy_nonoverlapping(source.as_ptr(), at, source.len());
    }
    let chroma_at = 32 + 1376 * 8;
    let length = chroma_at + 1376 * 4;
    let outputs = [
        plane(length, 32, 1376, 1366, 8),
        plane(length, chroma_at, 1376, 1366, 4),
    ];
    let fills = plane_copies(layout, (1366, 8), outputs).expect("the copies");
    let output = (device.new_buffer_of_length(OnFault::Return, length, 0))
        .expect("no raise")
        .expect("a buffer");
    let output_at = output.contents().as_ptr::<u8>();
    // SAFETY: the output's `length` host bytes.
    unsafe { std::ptr::write_bytes(output_at, KEPT, length as usize) };
    let from = scratch.buffer.clone_ref();
    copier.scratch = Some(scratch);
    let written = copier.copy_from(&made, &from, [&output, &output], &fills);
    assert!(matches!(written, Ok(None)), "{written:?}");
    let mut expected = vec![KEPT; length as usize];
    for (at, from, rows) in [(32, 0, 8), (chroma_at, layout.chroma_at, 4)] {
        for y in 0..rows {
            let (to, from) = ((at + 1376 * y) as usize, (from + 1536 * y) as usize);
            expected[to..to + 1366].copy_from_slice(&source[from..from + 1366]);
        }
    }
    // SAFETY: as above.
    let got = unsafe { std::slice::from_raw_parts(output_at, length as usize) };
    let first = got.iter().zip(&expected).position(|(g, e)| g != e);
    assert_eq!(
        first, None,
        "the output's first byte other than the kernel's"
    );
}

/// Where the fake platform gives dma-buf buffers memory (`World::give_dma_buf_memory`), the
/// copier makes its scratch as on the rt platform: a private dma-buf buffer, exported and zeroed
/// (`ScratchCopier::scratch_for`), with no host contents; and what is written through its memory
/// as the driver's video processing reaches it ([`CacheBytes`], its dma-buf) is what the kernel
/// copies from it, each plane's rows at the output's pitch.
#[cfg(target_os = "linux")]
#[test]
fn a_scratch_on_the_fake_platform_is_an_exported_dma_buf_the_kernel_reads() {
    use std::os::unix::fs::FileExt as _;

    use reims_vgpu_video::core::device_memory::DeviceMemory as _;
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    use reims_vgpu_vulkan::core::testkit::objects::{BufferModel, Model};
    let platform = FakePlatform::new();
    super::super::fill::stand_in_fills(platform.world());
    platform.world().give_dma_buf_memory(true);
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let mut rig = Rig::new(&platform);
    assert_eq!(rig.copier.scratch_for(rig.layout), Ok(None));
    let scratch = rig.copier.scratch.as_ref().expect("a scratch");
    assert!(scratch.buffer.contents().is_null(), "a private scratch");
    let length = rig.layout.length;
    let dma_buf = (scratch.bytes)
        .dma_buf_of(&[(0, length as usize)])
        .expect("its dma-buf");
    let source: Vec<u8> = (0..length).map(|i| (i * 7 + 3) as u8).collect();
    let file = std::fs::File::from(dma_buf.fd);
    (file.write_all_at(&source, dma_buf.offsets[0])).expect("a write through its dma-buf");
    scratch.buffer.external_write_done().expect("its acquire");
    assert_eq!(rig.copy(), Ok(None));
    let got = match &rig.output.state().model {
        Model::Buffer(BufferModel { mem: Some(mem), .. }) => mem.read_vec(0, 1 << 16),
        _ => None,
    };
    let got = got.expect("the output's bytes");
    let pitch = rig.layout.pitch as usize;
    for (at, from, rows) in [(0, 0, 48), (64 * 48, rig.layout.chroma_at as usize, 24)] {
        for y in 0..rows {
            let (to, from) = (at + 64 * y, from + pitch * y);
            assert_eq!(
                got[to..to + 64],
                source[from..from + 64],
                "row {y} from {from}"
            );
        }
    }
}

/// A picture none of whose source's bytes the copier may write: its write is never reached.
struct Unwritten;

impl ScratchSource for Unwritten {
    fn bit_depth(&self) -> u32 {
        8
    }

    fn crop_origin(&self) -> (u32, u32) {
        (0, 0)
    }

    fn coded_size(&self) -> (u32, u32) {
        (64, 48)
    }

    fn width(&self) -> u32 {
        64
    }

    fn height(&self) -> u32 {
        48
    }

    fn write_into(&self, _: &GuestTarget<'_>) -> Result<DeviceWrite, BackendError> {
        unreachable!("a declined picture written into its scratch")
    }
}

/// A picture either of whose planes lies in the guest's pages, not in a device cache, is
/// declined before anything is written (the module doc's refusals): its source writes nothing, no
/// scratch is made and nothing is submitted, and the CPU copies it.
#[test]
fn a_plane_in_the_guests_pages_is_declined_before_anything_is_written() {
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    let plane = |offset: u64, width: u64, height: u64, cached: bool| OutputPlane {
        buffer: rig.output.clone_ref(),
        offset,
        bytes_per_row: 64,
        row_bytes: 64,
        width,
        height,
        rows_held: height,
        cached,
        host: None,
        pages: None,
        cache: None,
        image: None,
        surface: None,
    };
    for (luma, chroma) in [(false, false), (true, false), (false, true)] {
        let luma = plane(0, 64, 48, luma);
        let chroma = plane(64 * 48, 32, 24, chroma);
        let declined = rig.copier.copy_picture(&Unwritten, &luma, &chroma);
        assert!(
            matches!(&declined, Ok(DeviceWrite::Declined(why)) if why == "a plane in the guest's pages"),
            "{declined:?}"
        );
    }
    assert_eq!(platform.call_log().count("commit"), 0, "nothing submitted");
    assert!(rig.copier.scratch.is_none(), "no scratch made");
}

/// A rig of the copier's tests of a copy that fails once submitted, on the stand-in device: a
/// session's copier, the kernel's pipeline, and the copies of a 64x48 picture from its scratch
/// into an output's planes.
struct Rig {
    device: <FakePlatform as Platform>::Device,
    copier: ScratchCopier<FakePlatform>,
    pipeline: <FakePlatform as Platform>::ComputePipeline,
    output: <FakePlatform as Platform>::Buffer,
    layout: ScratchLayout,
    fills: [PlaneFill; 2],
}

impl Rig {
    fn new(platform: &FakePlatform) -> Self {
        let device = platform.device();
        let pipeline = fill_pipeline::<FakePlatform>(&device);
        let made = pipeline
            .get()
            .expect("the fake makes the kernel's pipeline");
        let runtime: Arc<dyn Runtime> = Arc::new(reims_vgpu_video::core::runtime::StdRuntime);
        let copier = ScratchCopier::new(pipeline, runtime);
        let output = (device.new_buffer_of_length(OnFault::Return, 1 << 16, 0))
            .expect("no raise")
            .expect("a buffer");
        let layout = ScratchLayout::of(64, 48, 8).expect("a scratch");
        let outputs = [
            plane(1 << 16, 0, 64, 64, 48),
            plane(1 << 16, 64 * 48, 64, 64, 24),
        ];
        let fills = plane_copies(layout, (64, 48), outputs).expect("the copies");
        Self {
            device,
            copier,
            pipeline: made,
            output,
            layout,
            fills,
        }
    }

    /// The picture's copy from the copier's scratch, a new one where it has none, as the next
    /// picture's makes one (`ScratchCopier::scratch_for`).
    fn copy(&mut self) -> Result<Option<String>, String> {
        if self.copier.scratch.is_none() {
            self.copier.scratch = Some(stand_in_scratch(&self.device, self.layout));
        }
        let scratch = self.copier.scratch.as_ref().expect("a scratch");
        let source = scratch.buffer.clone_ref();
        let destinations = [&self.output, &self.output];
        (self.copier)
            .copy_from(&self.pipeline, &source, destinations, &self.fills)
            .map_err(|error| error.to_string())
    }

    /// The identities of the copier's scratch and arguments, where it holds them.
    fn held(&self) -> (Option<ObjId>, Option<ObjId>) {
        (
            self.copier.scratch.as_ref().map(|s| s.buffer.id()),
            self.copier.arguments.as_ref().map(|a| a.id()),
        )
    }
}

/// The stand-in device's answer to a wait on a lost device.
fn lost_wait() -> reims_vgpu_vulkan::core::testkit::Step {
    reims_vgpu_vulkan::core::testkit::Step::Raise {
        name: "NSInternalInconsistencyException".to_owned(),
        reason: "the device is lost".to_owned(),
    }
}

/// The sessions a process counted under the GPU copies' ending ([`ENDED_CODE`]), so far.
fn ended_count() -> u64 {
    (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
        .find(|&(code, _)| code == ENDED_CODE)
        .map_or(0, |(_, n)| n)
}

const NEW_BUFFER: &str = "newBufferWithLength:options:";

/// A copy whose wait fails once it was submitted (on the rt platform, a lost device), which the
/// GPU may run still, reading its scratch and the kernel's arguments, fails its picture; both are
/// kept out of use while the session lives, and the next picture's copy makes a new scratch and
/// new arguments and is waited for as any.
#[test]
fn a_copy_whose_wait_fails_keeps_its_scratch_and_arguments_out_of_use() {
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    platform.script().push("waitUntilCompleted", lost_wait());
    let failed = rig.copy();
    assert!(
        matches!(&failed, Err(why) if why.contains("its wait: ")),
        "{failed:?}"
    );
    assert_eq!(platform.call_log().count("commit"), 1, "the copy submitted");
    assert_eq!(
        rig.held(),
        (None, None),
        "its scratch and arguments out of use"
    );
    assert!(
        rig.copier.out_of_use.keeps(),
        "kept while the session lives"
    );
    assert_eq!(rig.copier.declines(), None, "the session's copies go on");

    let made = platform.call_log().count(NEW_BUFFER);
    assert_eq!(rig.copy(), Ok(None));
    assert_eq!(platform.call_log().count("commit"), 2);
    assert_eq!(
        platform.call_log().count(NEW_BUFFER) - made,
        2,
        "a new scratch and new arguments"
    );
    assert!(matches!(rig.held(), (Some(_), Some(_))));
}

/// A second copy whose wait fails ends the session's GPU copies (module doc): its picture fails,
/// its scratch and arguments are kept where they lie, the first copy's kept too, the ending is
/// counted once ([`ENDED_CODE`]), and each later picture is declined, for the CPU to copy it.
#[test]
fn a_second_copy_whose_wait_fails_ends_the_session_s_gpu_copies() {
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let before = ended_count();
    for _ in 0..2 {
        platform.script().push("waitUntilCompleted", lost_wait());
    }
    assert!(rig.copy().is_err());
    assert_eq!(ended_count(), before);
    let failed = rig.copy();
    assert!(
        matches!(&failed, Err(why) if why.contains("its wait: ")),
        "{failed:?}"
    );
    assert!(
        matches!(rig.held(), (Some(_), Some(_))),
        "the second copy's scratch and arguments where they lie"
    );
    assert!(rig.copier.out_of_use.keeps(), "the first's kept");
    let declines = rig.copier.declines().expect("the session's copies ended");
    assert!(
        declines.starts_with("the GPU's copies ended: ") && declines.contains("its wait: "),
        "{declines}"
    );
    assert_eq!(ended_count(), before + 1, "the ending counted");
    for _ in 0..3 {
        rig.copier.park("its wait: lost later");
    }
    assert_eq!(ended_count(), before + 1, "counted once");
    assert_eq!(rig.copier.declines().as_deref(), Some(declines.as_str()));
}

/// A copy whose wait returned before it finished, as the rt platform's wait returns, counted,
/// where rt refuses it (on rt's completion thread, or in a scheduled handler: here the stand-in
/// device's, scripted), may run on the GPU still: it is taken as one whose wait failed, never as
/// one that ended in an error and is done. Its scratch and arguments are kept out of use, and a
/// second such copy ends the session's GPU copies, its buffers kept where they lie.
#[test]
fn a_copy_whose_wait_returns_unfinished_is_kept_out_of_use_and_a_second_ends_the_copies() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    for _ in 0..2 {
        platform
            .script()
            .push("waitUntilCompleted", Step::value(false));
    }
    let first = rig.copy();
    assert!(
        matches!(&first, Err(why) if why.contains("unfinished")),
        "{first:?}"
    );
    assert_eq!(
        rig.held(),
        (None, None),
        "its scratch and arguments out of use"
    );
    assert!(rig.copier.out_of_use.keeps());
    assert_eq!(rig.copier.declines(), None);
    let second = rig.copy();
    assert!(
        matches!(&second, Err(why) if why.contains("unfinished")),
        "{second:?}"
    );
    assert!(
        matches!(rig.held(), (Some(_), Some(_))),
        "the second's where they lie"
    );
    assert!(
        (rig.copier.declines()).is_some_and(|why| why.contains("unfinished")),
        "the session's GPU copies ended"
    );
}

/// A copy whose wait failed, or returned before it finished, which the GPU may run still, writing
/// the picture's planes, is kept on `Lingering` from the copier's thread until its command buffer
/// ends, so that a landing's or a decoder's hold for that thread's kept work holds its surface
/// until then (`video_host`'s `kept_since`); a copy that ends so is let go.
#[test]
fn a_copy_whose_wait_ends_unfinished_is_kept_until_its_command_buffer_ends() {
    use reims_vgpu_video::core::device_wait::{KeptMark, poll_until};
    use reims_vgpu_vulkan::core::testkit::{CompleteOn, Step};
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    let kept_since = |since| Lingering::made().is_some_and(|l| l.holds_since(since));
    let clock = reims_vgpu_video::core::runtime::StdRuntime;
    for wait in [lost_wait(), Step::value(false)] {
        platform.script().push("waitUntilCompleted", wait);
        let since = KeptMark::here();
        let copied = rig.copy();
        assert!(
            matches!(&copied, Err(why) if why.contains("wait")),
            "{copied:?}"
        );
        assert!(kept_since(since), "kept while its command buffer runs");
        let world = platform.world();
        let running = world.committed();
        assert_eq!(running.len(), 1, "the copy's command buffer, running");
        let done = CommandBufferStatus::COMPLETED;
        assert!(world.complete(running[0], done, None, CompleteOn::Caller));
        let deadline = clock.deadline_in(Duration::from_secs(10));
        let let_go = poll_until(&clock, deadline, || (!kept_since(since)).then_some(()));
        assert!(let_go.is_some(), "let go once its command buffer ended");
    }
}

/// A copy whose wait returned and which ended in an error is done on the GPU: its picture fails,
/// and the next picture's copy takes its scratch and arguments again, nothing kept out of use and
/// nothing made, however many end so.
#[test]
fn a_copy_that_ends_in_an_error_takes_its_scratch_and_arguments_again() {
    use crate::graphics::tests::completing;
    let platform = FakePlatform::new();
    let mut rig = Rig::new(&platform);
    let first = completing(&platform, |_| false, || rig.copy());
    assert_eq!(first, Ok(None));
    let held = rig.held();
    let made = platform.call_log().count(NEW_BUFFER);
    completing(
        &platform,
        |_| true,
        || {
            for n in 0..3 {
                let failed = rig.copy();
                assert!(
                    matches!(&failed, Err(why) if why.contains("the copy failed")),
                    "copy {n}: {failed:?}"
                );
                assert_eq!(rig.held(), held, "copy {n}: its scratch and arguments kept");
                assert!(!rig.copier.out_of_use.keeps(), "copy {n}");
                assert_eq!(rig.copier.declines(), None, "copy {n}");
            }
        },
    );
    assert_eq!(completing(&platform, |_| false, || rig.copy()), Ok(None));
    assert_eq!(rig.held(), held);
    assert_eq!(platform.call_log().count(NEW_BUFFER), made, "nothing made");
    assert_eq!(platform.call_log().count("commit"), 5, "each submitted");
}

/// `length` bytes, each a pattern of its index that no two nearby bytes share.
fn pattern(length: usize) -> Vec<u8> {
    (0..length)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(29)) as u8)
        .collect()
}

/// On the host's GPU, the kernel copies each plane's crop rows from a picture's scratch into its
/// output's planes byte for byte, at the planes' own first bytes and pitches, CoreVideo's among
/// them (each plane 32 bytes off a multiple of 256, rows of 1,920 bytes), and a surface's an arm64
/// guest lent (rows on 512 bytes, planes on pages, both in one buffer), and writes nothing else
/// of the output's buffer: NV12 and P010, planes on words off 256 bytes, and NV12 rows that end
/// inside a word, 2 bytes past it (1366, 854 and 426 wide), whose last word keeps the output's
/// other 2 bytes as they were, each byte of the output before the copy its own.
#[test]
fn on_rt_the_kernel_copies_a_pictures_crop_from_its_scratch_and_nothing_else() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = fill_pipeline::<RtPlatform>(&device);
        let pipeline = pipeline.get().expect("the kernel's pipeline");
        let queue = device.new_command_queue().expect("a queue");
        let shared = |length: u64| {
            (device.new_buffer_of_length(OnFault::Return, length, 0))
                .expect("no raise")
                .expect("a buffer")
        };
        let arguments = shared(2 * ARGUMENTS_APART);
        // (size, bit depth, the luma plane's first byte, the output's pitch, the chroma plane's
        // first byte).
        let cases = [
            ((1920, 1080), 8, 32, 1920, 32 + 1920 * 1088),
            ((1280, 720), 10, 32, 2560, 32 + 2560 * 736),
            ((64, 48), 8, 4, 68, 4 + 68 * 48 + 8),
            ((640, 360), 8, 0, 640, 640 * 368),
            ((1366, 768), 8, 32, 1376, 32 + 1376 * 768),
            ((854, 480), 8, 4, 856, 4 + 856 * 480 + 8),
            ((426, 240), 8, 32, 432, 32 + 432 * 240),
            ((1366, 768), 10, 32, 2736, 32 + 2736 * 768),
            // A surface an arm64 guest lent, rows on 512 bytes and planes on pages.
            ((1366, 768), 8, 4096, 1536, 4096 + 1536 * 768),
            ((1366, 766), 10, 4096, 4096, 4096 + 4096 * 766),
        ];
        for ((width, height), depth, luma_at, pitch, chroma_at) in cases {
            let what = format!("{width}x{height} at {depth} bits into {luma_at}, {chroma_at}");
            let scratch = ScratchLayout::of(width, height, depth).expect("a scratch");
            let row_bytes = u64::from(width) * scratch.sample;
            let chroma_bytes = u64::from(width).div_ceil(2) * 2 * scratch.sample;
            let rows = u64::from(height);
            let length = chroma_at + pitch * rows.div_ceil(2) + 256;
            let outputs = [
                plane(length, luma_at, pitch, row_bytes, rows),
                plane(length, chroma_at, pitch, chroma_bytes, rows.div_ceil(2)),
            ];
            let size = (u64::from(width), rows);
            let fills = plane_copies(scratch, size, outputs).expect(&what);
            let bytes = pattern(scratch.length as usize);
            let before: Vec<u8> = pattern(length as usize + 7)[7..]
                .iter()
                .map(|b| !b)
                .collect();
            let source = shared(scratch.length);
            let output = shared(length);
            // SAFETY: the buffers' host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    before.as_ptr(),
                    output.contents().as_ptr::<u8>(),
                    before.len(),
                );
            }
            let cb = (queue.command_buffer(OnFault::Return))
                .expect("no raise")
                .expect("a command buffer");
            let planes = Planes::<RtPlatform> {
                pipeline: &pipeline,
                arguments: &arguments,
                destinations: [&output, &output],
                read: Read::Buffers([&source, &source]),
            };
            assert_eq!(
                encode_planes::<RtPlatform>(&cb, &planes, &Pass::Planes(fills)),
                None,
                "{what}"
            );
            cb.commit(OnFault::Return).expect("the commit");
            cb.wait_until_completed(OnFault::Return).expect("the wait");
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
            // SAFETY: the output's host bytes, which the GPU wrote and the wait saw done.
            let written = unsafe {
                std::slice::from_raw_parts(output.contents().as_ptr::<u8>(), length as usize)
            };
            let mut want = before;
            for fill in &fills {
                let p = &fill.plane;
                for row in 0..u64::from(p.rows) {
                    let from = (fill.bound + row * u64::from(p.source_pitch)) as usize;
                    let to = (fill.at + row * u64::from(p.pitch_words) * 4) as usize;
                    let n = p.row_bytes as usize;
                    want[to..to + n].copy_from_slice(&bytes[from..from + n]);
                }
            }
            if let Some(at) = (0..want.len()).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} is {:#04x}, not {:#04x}",
                    written[at], want[at]
                );
            }
        }
    });
}

/// A picture's copy by `copier` into a dma-buf device cache laid out as CoreVideo lays a surface
/// out (each plane 32 bytes into its memory's multiple of 256, rows of the width's bytes rounded
/// up to 16, as no driver writes them in place, and the luma's rows rounded up to 16, the coded
/// rows below the crop among them), filled with [`UNTOUCHED`] first, on the rt device `device`,
/// the driver's writes of the video's memory through `writes`. Where the copier wrote `frame`,
/// the cache, read back by a blit, is the CPU's copy of the same picture byte for byte
/// (`ReadBack::copy_coded_into`, the landing's third way): each plane's crop rows and the coded
/// rows below them that it holds, and every other byte of the cache as its fill left it; `what`
/// names the picture where it is not. Answers the copier's answer.
fn copy_as_the_cpu(
    device: &<reims_vgpu_vulkan::RtPlatform as Platform>::Device,
    copier: &mut ScratchCopier<reims_vgpu_vulkan::RtPlatform>,
    writes: &GuestWrites,
    frame: &Frame,
    what: &str,
) -> Result<DeviceWrite, BackendError> {
    use reims_vgpu_vulkan::RtPlatform;

    use super::super::tests::{UNTOUCHED, plane_rows, usize_of};

    const PAGE: u64 = 4096;
    let queue = device.new_command_queue().expect("a queue");
    let blit_and_wait = |cmd: BlitCmd<'_, RtPlatform>, what: &str| {
        let cb = (queue.command_buffer(OnFault::Return))
            .expect("no raise")
            .expect("a command buffer");
        let blit = (cb.blit_encoder(OnFault::Return))
            .expect("no raise")
            .expect("a blit encoder");
        blit.encode(OnFault::Return, cmd).expect(what).go_on();
        blit.encode(OnFault::Return, BlitCmd::EndEncoding)
            .expect("its end")
            .go_on();
        cb.commit(OnFault::Return).expect("the commit");
        cb.wait_until_completed(OnFault::Return).expect("the wait");
        assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
    };
    let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
    let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
    let (luma_bytes, chroma_bytes) = (width * sample, width.div_ceil(2) * 2 * sample);
    let chroma_rows = height.div_ceil(2);
    let pitch = (width.next_multiple_of(2) * sample).next_multiple_of(16);
    let luma_at = 32;
    // The rows the planes hold, the coded rows below the crop among them.
    let held = height.next_multiple_of(16);
    let chroma_at = luma_at + pitch * held;
    let len = (chroma_at + pitch * (held / 2)).next_multiple_of(PAGE);
    let cache = (device.new_exportable_buffer_of_length(
        OnFault::Return,
        len,
        STORAGE_PRIVATE,
        Some(luma_at),
        SurfaceHandle::DmaBuf,
        false,
    ))
    .expect("no raise")
    .expect("a dma-buf cache");
    blit_and_wait(
        BlitCmd::FillBuffer {
            buffer: &cache,
            range: NsRange {
                location: 0,
                length: len,
            },
            value: UNTOUCHED,
        },
        "the cache's fill",
    );
    let output = |offset: u64, row_bytes: u64, w: u64, (rows, held): (u64, u64)| OutputPlane {
        buffer: cache.clone_ref(),
        offset,
        bytes_per_row: pitch,
        row_bytes,
        width: w,
        height: rows,
        rows_held: held,
        cached: true,
        host: None,
        pages: None,
        cache: None,
        image: None,
        surface: None,
    };
    let luma = output(luma_at, luma_bytes, width, (height, held));
    let chroma = output(
        chroma_at,
        chroma_bytes,
        width.div_ceil(2),
        (chroma_rows, held / 2),
    );
    let copied = copier.copy(frame, writes, &luma, &chroma);
    if !matches!(copied, Ok(DeviceWrite::Written)) {
        return copied;
    }
    let back = (device.new_buffer_of_length(OnFault::Return, len, 0))
        .expect("no raise")
        .expect("a buffer to read the cache back into");
    blit_and_wait(
        BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&cache),
            source_offset: 0,
            destination_buffer: Some(&back),
            destination_offset: 0,
            size: len,
        },
        "the copy back",
    );
    let mut cpu = vec![UNTOUCHED; usize_of(len)];
    let (y, uv) = cpu.split_at_mut(usize_of(chroma_at));
    (frame.read_back().expect("the read back"))
        .copy_coded_into(
            plane_rows(&mut y[usize_of(luma_at)..], pitch, held, luma_bytes),
            plane_rows(uv, pitch, held / 2, chroma_bytes),
        )
        .expect("the CPU's copy");
    // SAFETY: the read-back buffer's `len` bytes, which the blit finished writing before its
    // command buffer completed, and which nothing writes meanwhile.
    let gpu = unsafe { std::slice::from_raw_parts(back.contents().as_ptr::<u8>(), usize_of(len)) };
    if let Some(first) = (0..gpu.len()).find(|&i| gpu[i] != cpu[i]) {
        panic!(
            "{what}, {width}x{height} at {sample}-byte samples, rows of {pitch}, luma at \
             {luma_at}, chroma at {chroma_at}: byte {first} is {:#x} by the GPU's copy and {:#x} \
             by the CPU's",
            gpu[first], cpu[first]
        );
    }
    copied
}

/// The rt device, a VA display on its GPU and the driver's writes of the video's memory through
/// it, for the VA-API host's tests of the copier, in `run`.
fn on_va_api(
    run: impl FnOnce(
        &<reims_vgpu_vulkan::RtPlatform as Platform>::Device,
        &reims_vgpu_video::vaapi::Display,
        &GuestWrites,
        Arc<dyn Runtime>,
    ),
) {
    use reims_vgpu_video::vaapi::Display;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        crate::graphics::video_choice::tested_gpu::check_rt(
            &device,
            crate::graphics::video_choice::tested_gpu::Arm::VaApi,
        );
        let gpu = device.host_gpu();
        let node = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci);
        let node = node.expect("a render node");
        let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
        let display = Display::open(&node, Arc::clone(&runtime)).expect("a VA display");
        let writes = GuestWrites::new(&display);
        run(&device, &display, &writes, runtime);
    });
}

/// A picture the driver decoded into a surface of its own, copied by the session's copier
/// ([`ScratchCopier`]: written by the driver's video processing into its scratch, then by the
/// kernel into the output's planes) into a dma-buf device cache laid out as CoreVideo lays a
/// surface out, is the CPU's copy of the same picture byte for byte ([`copy_as_the_cpu`]). The
/// first [`PICTURES`] pictures of each H.264 and HEVC stream in `RVG_VA_STREAMS`'s directories, 8
/// and 10 bits; a picture the copier declines is counted and named, none for the scratch's rows
/// ([`no_scratch_declined_for_its_rows`]), and a stream the decoder refuses is left at its
/// refusal. Each copied picture is counted under [`COPIED_CODE`], and the
/// copier's time for it, from the driver's write to the copy's end, is printed by size and
/// sample.
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_picture_copied_by_the_gpu_from_its_scratch_is_the_cpus_copy() {
    use reims_vgpu_vulkan::RtPlatform;

    use super::super::tests::{PICTURES, each_picture, va_streams};

    let counted = || {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == COPIED_CODE)
            .map_or(0, |(_, n)| n)
    };
    let streams = va_streams();
    on_va_api(|device, display, writes, runtime| {
        let mut copier = ScratchCopier::<RtPlatform>::new(fill_pipeline(device), runtime);
        let before = counted();
        let (mut pictures, mut declined) = (0usize, Vec::new());
        // By (width, height, sample bytes): pictures, and their least, total and most times.
        let mut times = std::collections::BTreeMap::<(u64, u64, u64), (u32, [Duration; 3])>::new();
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
            let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
            let total = copier.total;
            let what = format!("{} picture {id}", stream.display());
            match copy_as_the_cpu(device, &mut copier, writes, frame, &what).expect("the copy") {
                DeviceWrite::Written => {
                    let took = copier.total - total;
                    let (n, [least, sum, most]) = (times.entry((width, height, sample)))
                        .or_insert((0, [Duration::MAX, Duration::ZERO, Duration::ZERO]));
                    *n += 1;
                    (*least, *sum, *most) = ((*least).min(took), *sum + took, (*most).max(took));
                }
                DeviceWrite::Declined(why) => {
                    declined.push(format!("{what}: {why}"));
                    return false;
                }
            }
            pictures += 1;
            true
        };
        let refused = each_picture(display, &streams, PICTURES, false, &mut each);
        eprintln!(
            "{pictures} pictures of {} streams copied by the GPU as by the CPU; declined: \
             {declined:?}; refused: {refused:?}",
            streams.len()
        );
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        for ((width, height, sample), (n, [least, sum, most])) in &times {
            eprintln!(
                "copy times: {width}x{height} at {sample}-byte samples: {n} pictures, {:.3} ms \
                 least, {:.3} ms each, {:.3} ms at most",
                ms(*least),
                ms(*sum / *n),
                ms(*most)
            );
        }
        assert!(pictures > 0, "no picture copied: {declined:?}");
        assert_eq!(counted(), before + pictures as u64);
        no_scratch_declined_for_its_rows(&declined);
    });
}

/// No picture of `declined` was declined for the scratch's rows: their padding is read by no
/// one (`GuestTarget::with_padding_unobserved`) and their pitch holds a row the driver writes
/// out to whole alignments, so a driver that writes those alone (iHD's) takes a picture of any
/// even width, a 1366-wide one's among them.
fn no_scratch_declined_for_its_rows(declined: &[String]) {
    let rows: Vec<_> = (declined.iter())
        .filter(|why| why.contains("into its scratch: rows of"))
        .collect();
    assert!(
        rows.is_empty(),
        "the scratch declined for its rows: {rows:?}"
    );
}

/// A picture copied by the session's copier into a surface an arm64 guest lent
/// ([`ScratchCopier`]'s `copy_into_lent`: written by the driver's video processing into its
/// scratch, then by the kernel into the surface's planes), laid out as the guest's VideoToolbox
/// lays one where its decoder asks rows on 512 bytes and planes on pages (`paravirt`'s `Dpba`),
/// through a Shared buffer standing for the one over the surface's pages, is the CPU's copy of
/// the same picture into it byte for byte (`ReadBack::copy_into`, the crop alone, as
/// `VaGuestDecoder`'s third way writes it), every other byte of the surface as its fill left it.
/// The first [`PICTURES`] pictures of each H.264 and HEVC stream in `RVG_VA_STREAMS`'s
/// directories, 8 and 10 bits; a picture the copier declines is named (a 12-bit one), none for
/// the scratch's rows ([`no_scratch_declined_for_its_rows`]), and a stream the decoder refuses is
/// left at its refusal. Each copied picture is counted under `vt::GPU_COPIED`.
#[test]
#[ignore = "needs a VA-API GPU and the conformance suite's streams: run on the VA-API host"]
fn a_picture_copied_by_the_gpu_into_a_lent_surface_is_the_cpus_copy() {
    use reims_vgpu_vulkan::RtPlatform;

    use super::super::tests::{
        PICTURES, UNTOUCHED, each_picture, plane_rows, usize_of, va_streams,
    };

    let counted = || {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == GPU_COPIED)
            .map_or(0, |(_, n)| n)
    };
    let streams = va_streams();
    on_va_api(|device, display, writes, runtime| {
        let mut copier = ScratchCopier::<RtPlatform>::new(fill_pipeline(device), runtime);
        let before = counted();
        let (mut pictures, mut declined) = (0u64, Vec::new());
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let what = format!("{} picture {id}", stream.display());
            let sample: u64 = if frame.bit_depth() > 8 { 2 } else { 1 };
            let (width, height) = (u64::from(frame.width()), u64::from(frame.height()));
            let (chroma_width, chroma_rows) = (width.div_ceil(2), height.div_ceil(2));
            let pitch = (width * sample).next_multiple_of(512);
            let luma_at = 4096;
            let chroma_at = luma_at + (pitch * height).next_multiple_of(4096);
            let length = (chroma_at + pitch * chroma_rows).next_multiple_of(4096);
            let plane = |offset: u64, width: u64, height: u64| PlaneLayout {
                offset: usize_of(offset),
                bytes_per_row: usize_of(pitch),
                width: u32::try_from(width).expect("a width"),
                height: u32::try_from(height).expect("a height"),
            };
            let layout = SurfaceLayout {
                pixel_format: FourCc::new(if sample == 2 { *b"x420" } else { *b"420v" }),
                width: frame.width(),
                height: frame.height(),
                planes: vec![
                    plane(luma_at, width, height),
                    plane(chroma_at, chroma_width, chroma_rows),
                ],
                bytes_per_row: 0,
            };
            let buffer = (device.new_buffer_of_length(OnFault::Return, length, 0))
                .expect("no raise")
                .expect("a buffer standing for the surface's");
            // SAFETY: the buffer's host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::write_bytes(
                    buffer.contents().as_ptr::<u8>(),
                    UNTOUCHED,
                    usize_of(length),
                );
            }
            let surface = || -> Result<&<RtPlatform as Platform>::Buffer, String> { Ok(&buffer) };
            let copied = copier.copy_into_lent(frame, writes, (&layout, length), &surface);
            match copied.expect(&what) {
                DeviceWrite::Written => {}
                DeviceWrite::Declined(why) => {
                    declined.push(format!("{what}: {why}"));
                    return false;
                }
            }
            let mut cpu = vec![UNTOUCHED; usize_of(length)];
            let (y, uv) = cpu.split_at_mut(usize_of(chroma_at));
            (frame.read_back().expect("the read back"))
                .copy_into(
                    plane_rows(&mut y[usize_of(luma_at)..], pitch, height, width * sample),
                    plane_rows(uv, pitch, chroma_rows, chroma_width * 2 * sample),
                )
                .expect("the CPU's copy");
            // SAFETY: the buffer's host bytes, which the copy finished writing before it was
            // answered, and which nothing writes meanwhile.
            let gpu = unsafe {
                std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), usize_of(length))
            };
            if let Some(first) = (0..gpu.len()).find(|&i| gpu[i] != cpu[i]) {
                panic!(
                    "{what}, {width}x{height} at {sample}-byte samples, rows of {pitch}, luma at \
                     {luma_at}, chroma at {chroma_at}: byte {first} is {:#x} by the GPU's copy \
                     and {:#x} by the CPU's",
                    gpu[first], cpu[first]
                );
            }
            pictures += 1;
            true
        };
        let refused = each_picture(display, &streams, PICTURES, false, &mut each);
        eprintln!(
            "{pictures} pictures of {} streams copied by the GPU into a lent surface as by the \
             CPU; declined: {declined:?}; refused: {refused:?}",
            streams.len()
        );
        assert!(pictures > 0, "no picture copied: {declined:?}");
        assert_eq!(counted(), before + pictures);
        no_scratch_declined_for_its_rows(&declined);
    });
}

/// On the VA-API host, a picture whose copy's wait fails (here the test's, once the copy is done:
/// `ScratchCopier::fail_next_wait`) fails, with no copy of the CPU's, its scratch and arguments
/// kept out of use, and the next picture's copy makes new ones and is the CPU's copy; at a
/// second, the session's GPU copies end, counted once ([`ENDED_CODE`]), and each later picture
/// is declined, for the CPU to copy it, its make no more tried: the CPU's copy of such a
/// picture is the GPU's copy of it byte for byte, a new session's copier writing it
/// ([`copy_as_the_cpu`]). The first stream in `RVG_VA_STREAMS`'s directories whose first
/// pictures the copier takes.
#[test]
#[ignore = "needs a VA-API GPU and a stream: run on the VA-API host"]
fn a_picture_whose_copy_s_wait_fails_fails_and_a_second_ends_the_session_s_gpu_copies() {
    use reims_vgpu_vulkan::RtPlatform;

    use super::super::tests::{each_picture, va_streams};

    let streams = va_streams();
    on_va_api(|device, display, writes, runtime| {
        let pipeline = fill_pipeline(device);
        let mut copier =
            ScratchCopier::<RtPlatform>::new(Arc::clone(&pipeline), Arc::clone(&runtime));
        let before = ended_count();
        let mut step = 0;
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let what = format!("{} picture {id}, step {step}", stream.display());
            if matches!(step, 0 | 2) {
                copier.fail_next_wait();
            }
            let copied = copy_as_the_cpu(device, &mut copier, writes, frame, &what);
            match step {
                0 | 2 => {
                    let failed = copied.expect_err(&what).to_string();
                    assert!(
                        failed.contains("a wait the test failed"),
                        "{what}: {failed}"
                    );
                }
                1 => assert!(
                    matches!(copied, Ok(DeviceWrite::Written)),
                    "{what}: {copied:?}"
                ),
                _ => {
                    let why = match copied {
                        Ok(DeviceWrite::Declined(why)) => why,
                        other => panic!("{what}: {other:?}"),
                    };
                    assert!(why.starts_with("the GPU's copies ended: "), "{what}: {why}");
                    let mut fresh = ScratchCopier::<RtPlatform>::new(
                        Arc::clone(&pipeline),
                        Arc::clone(&runtime),
                    );
                    let copied = copy_as_the_cpu(device, &mut fresh, writes, frame, &what);
                    assert!(
                        matches!(copied, Ok(DeviceWrite::Written)),
                        "{what}: {copied:?}"
                    );
                }
            }
            match step {
                0 => {
                    assert!(
                        copier.scratch.is_none() && copier.arguments.is_none(),
                        "{what}"
                    );
                    assert!(copier.out_of_use.keeps() && copier.declines().is_none());
                    assert_eq!(ended_count(), before, "{what}");
                }
                2 => {
                    assert!(
                        copier.scratch.is_some() && copier.arguments.is_some(),
                        "{what}"
                    );
                    assert!(copier.declines().is_some(), "{what}");
                    assert_eq!(ended_count(), before + 1, "{what}");
                }
                _ => {}
            }
            step += 1;
            true
        };
        let refused = each_picture(display, &streams[..1], 5, false, &mut each);
        assert_eq!(step, 5, "pictures: refused {refused:?}");
        assert_eq!(ended_count(), before + 1, "counted once");
    });
}

/// On the VA-API host, a picture whose copy's wait returned and which ended in an error (here
/// the test's, once the copy is done: `ScratchCopier::fail_next_copy`) fails, with no copy of
/// the CPU's; the GPU is done with it, so the next picture's copy takes its scratch and arguments
/// again, nothing kept out of use, and is the CPU's copy ([`copy_as_the_cpu`]). The first stream
/// in `RVG_VA_STREAMS`'s directories.
#[test]
#[ignore = "needs a VA-API GPU and a stream: run on the VA-API host"]
fn a_picture_whose_copy_ends_in_an_error_fails_and_its_scratch_is_taken_again() {
    use reims_vgpu_vulkan::RtPlatform;

    use super::super::tests::{each_picture, va_streams};

    let streams = va_streams();
    on_va_api(|device, display, writes, runtime| {
        let mut copier = ScratchCopier::<RtPlatform>::new(fill_pipeline(device), runtime);
        let held = |copier: &ScratchCopier<RtPlatform>| {
            (
                copier.scratch.as_ref().map(|s| s.buffer.id()),
                copier.arguments.as_ref().map(|a| a.id()),
            )
        };
        let mut step = 0;
        let mut first = None;
        let mut each = |stream: &std::path::Path, id: u64, frame: &Frame| -> bool {
            let what = format!("{} picture {id}, step {step}", stream.display());
            if step == 1 {
                copier.fail_next_copy();
            }
            let copied = copy_as_the_cpu(device, &mut copier, writes, frame, &what);
            if step == 1 {
                let failed = copied.expect_err(&what).to_string();
                assert!(
                    failed.contains("a copy the test failed"),
                    "{what}: {failed}"
                );
            } else {
                assert!(
                    matches!(copied, Ok(DeviceWrite::Written)),
                    "{what}: {copied:?}"
                );
            }
            let now = held(&copier);
            assert!(matches!(now, (Some(_), Some(_))), "{what}");
            assert_eq!(
                *first.get_or_insert(now),
                now,
                "{what}: its scratch and arguments"
            );
            assert!(
                !copier.out_of_use.keeps() && copier.declines().is_none(),
                "{what}"
            );
            step += 1;
            true
        };
        let refused = each_picture(display, &streams[..1], 3, false, &mut each);
        assert_eq!(step, 3, "pictures: refused {refused:?}");
    });
}
