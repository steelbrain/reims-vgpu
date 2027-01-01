use reims_vgpu_video::vaapi::TargetFormat;
use reims_vgpu_vulkan::core::platform::command::CommandQueue as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::testkit::FakePlatform;

use super::super::super::video_pass::ARGUMENTS_APART;
use super::*;

/// A frame's shape: NV12 or P010, coded at `coded`.
fn shape(format: TargetFormat, coded: (u32, u32)) -> TargetShape {
    TargetShape { format, coded }
}

/// The layout iHD gives its own input surfaces of `shape` (the VA crate's encoder docs,
/// "Imported inputs"), in Intel's Y tiles: the pitch the coded row's bytes rounded up to 128, the
/// chroma plane at the pitch times the coded height rounded up to 32 rows, its rows, half as many,
/// rounded up to 32 too.
fn y_tiled(shape: TargetShape) -> InputLayout {
    let pitch = (u64::from(shape.coded.0) * shape.format.bytes_per_sample()).next_multiple_of(128);
    let rows = u64::from(shape.coded.1).next_multiple_of(32);
    InputLayout {
        tiling: TargetTiling::IntelY,
        pitch,
        chroma_at: pitch * rows,
        length: pitch * rows + pitch * (rows / 2).next_multiple_of(32),
    }
}

/// `layout`, in Intel's Y tiles, in Tile4 instead, as the driver lays out its own there: the tiles
/// are as large.
fn tile4(layout: InputLayout) -> InputLayout {
    InputLayout {
        tiling: TargetTiling::IntelTile4,
        ..layout
    }
}

/// A plane of `height` rows of `row_bytes`, `bytes_per_row` apart from `offset`, in a buffer of
/// `length` bytes.
fn source(length: u64, offset: u64, bytes_per_row: u64, row_bytes: u64, height: u64) -> Source {
    Source {
        length,
        offset,
        bytes_per_row,
        row_bytes,
        height,
        rows_held: height,
    }
}

/// The bytes the VA crate's upload writes into a plane of the input from `bytes` (its
/// `copy_planes`): `coded_rows` rows of `coded_bytes`, each the source's row `fill.first` and on,
/// the last row repeated past the frame's rows, each row's bytes past `row_bytes` its last `unit`
/// bytes repeated.
fn uploaded(bytes: &[u8], fill: &PlaneFill, coded_bytes: usize) -> Vec<u8> {
    let p = &fill.plane;
    let (row_bytes, unit) = (p.row_bytes as usize, p.unit as usize);
    let mut plane = Vec::new();
    for row in 0..p.coded_rows {
        let from = fill.bound as usize
            + p.first as usize
            + row.min(p.rows - 1) as usize * p.source_pitch as usize;
        let source = &bytes[from..from + row_bytes];
        plane.extend_from_slice(source);
        let last = &source[row_bytes - unit..];
        plane.extend((0..coded_bytes - row_bytes).map(|m| last[m % unit]));
    }
    plane
}

/// A 330x202 frame into an input coded 336x208: each plane bound from its first byte rounded
/// down to 256, the rows and units the upload reads, the coded rows' words, and the chroma
/// plane's at the layout's chroma byte, linear at rows of 512 right after the luma plane's coded
/// rows, or in iHD's Y tiles or Tile4 at rows of 384, 224 rows on.
#[test]
fn a_frames_planes_fill_the_input_as_the_upload_does() {
    let luma_at = 800;
    let chroma_at = luma_at + 512 * 202;
    let length = chroma_at + 512 * 101;
    let sources = [
        source(length, luma_at, 512, 330, 202),
        source(length, chroma_at, 512, 330, 101),
    ];
    let nv12 = shape(TargetFormat::Nv12, (336, 208));
    let expected = |bound, first, rows, unit, coded_rows, at, (pitch_words, tiling)| PlaneFill {
        bound,
        at,
        plane: FillPlane {
            first,
            source_pitch: 512,
            row_bytes: 330,
            rows,
            unit,
            coded_words: 84,
            coded_rows,
            pitch_words,
            tiling,
            sample: 1,
        },
    };
    let linear = (128, TILING_LINEAR);
    assert_eq!(
        plane_fills(sources, (330, 202), nv12, InputLayout::linear(nv12)),
        Ok([
            expected(768, 32, 202, 1, 208, 0, linear),
            expected(chroma_at - 32, 32, 101, 2, 104, 512 * 208, linear),
        ])
    );
    for (layout, tiling) in [
        (y_tiled(nv12), TILING_INTEL_Y),
        (tile4(y_tiled(nv12)), TILING_INTEL_TILE4),
    ] {
        let tiled = (96, tiling);
        assert_eq!(
            plane_fills(sources, (330, 202), nv12, layout),
            Ok([
                expected(768, 32, 202, 1, 208, 0, tiled),
                expected(chroma_at - 32, 32, 101, 2, 104, 384 * 224, tiled),
            ])
        );
    }
    // P010's samples are two bytes: rows of 660 of 672 coded, 768 apart in the input.
    let sources = [
        source(1 << 20, 0, 1024, 660, 202),
        source(1 << 20, 1024 * 202, 1024, 660, 101),
    ];
    let p010 = shape(TargetFormat::P010, (336, 208));
    let fills = plane_fills(sources, (330, 202), p010, InputLayout::linear(p010));
    let fills = fills.expect("the fills");
    assert_eq!(
        fills.map(|f| (
            f.plane.row_bytes,
            f.plane.unit,
            f.plane.coded_words,
            f.plane.pitch_words,
            f.plane.sample
        )),
        [(660, 2, 168, 192, 2), (660, 4, 168, 192, 2)]
    );
    assert_eq!(fills.map(|f| f.at), [0, 768 * 208]);
}

/// A frame is declined, with why, where the input does not hold it or its coded rows are not
/// whole words, and where a plane holds fewer rows, or narrower ones, than the frame, or its last
/// row's last word lies past its buffer; a plane whose last word ends at its buffer's end is
/// taken. An input's layout is declined where its pitch is narrower than a coded row or, in Y
/// tiles, not a whole number of tiles, where its chroma plane's binding is not on 256, and where
/// a plane's rows, of whole rows of tiles in Y tiles, do not fit before the chroma plane or the
/// input's end.
#[test]
fn a_frame_the_input_or_its_planes_cannot_hold_is_declined() {
    let nv12 = shape(TargetFormat::Nv12, (336, 208));
    let fits = |luma: Source, chroma: Source, size: (u32, u32), shape: TargetShape| {
        plane_fills([luma, chroma], size, shape, InputLayout::linear(shape))
    };
    // Luma: 202 rows of 330 from byte 0, 512 apart; its last word ends at byte 202 * 512 - 180.
    let luma_end = 201 * 512 + 332;
    let luma = source(luma_end, 0, 512, 330, 202);
    let chroma = source(1 << 20, 0, 512, 330, 101);
    assert!(fits(luma, chroma, (330, 202), nv12).is_ok());
    let declined = |r: Result<[PlaneFill; 2], String>, what: &str| match r {
        Ok(fills) => panic!("{what}: taken: {fills:?}"),
        Err(why) => why,
    };
    let why = declined(fits(luma, chroma, (340, 202), nv12), "a frame wider");
    assert!(why.starts_with("a frame of 340x202"), "{why}");
    let why = declined(
        fits(
            luma,
            chroma,
            (330, 202),
            shape(TargetFormat::Nv12, (330, 208)),
        ),
        "coded rows of 330 bytes",
    );
    assert!(why.contains("not whole words"), "{why}");
    let short = source(1 << 20, 0, 512, 330, 201);
    let why = declined(fits(short, chroma, (330, 202), nv12), "a luma plane short");
    assert!(why.starts_with("a luma plane of 201 rows"), "{why}");
    let narrow = source(1 << 20, 0, 512, 328, 101);
    let why = declined(
        fits(luma, narrow, (330, 202), nv12),
        "a chroma plane narrow",
    );
    assert!(
        why.starts_with("a chroma plane of 101 rows of 328 bytes"),
        "{why}"
    );
    let close = source(luma_end - 1, 0, 512, 330, 202);
    let why = declined(fits(close, chroma, (330, 202), nv12), "a last word past");
    assert!(why.contains(&format!("ends at byte {luma_end}")), "{why}");
    let laid = |layout: InputLayout| plane_fills([luma, chroma], (330, 202), nv12, layout);
    assert!(laid(y_tiled(nv12)).is_ok());
    for (layout, what) in [
        (
            InputLayout {
                pitch: 320,
                ..InputLayout::linear(nv12)
            },
            "a pitch narrower than a coded row",
        ),
        (
            InputLayout {
                pitch: 512,
                chroma_at: 512 * 224,
                length: 512 * (224 + 128),
                ..y_tiled(nv12)
            },
            "a pitch of 4 Y tiles",
        ),
        (
            InputLayout {
                pitch: 448,
                chroma_at: 448 * 224,
                length: 448 * (224 + 128),
                ..y_tiled(nv12)
            },
            "a pitch not of whole Y tiles",
        ),
        (
            InputLayout {
                chroma_at: 512 * 208 + 128,
                length: 512 * 400,
                ..InputLayout::linear(nv12)
            },
            "a chroma plane off 256",
        ),
    ] {
        let is_ok = laid(layout).is_ok();
        assert_eq!(is_ok, what == "a pitch of 4 Y tiles", "{what}: {layout:?}");
    }
    for (layout, why_starts) in [
        (
            InputLayout {
                chroma_at: 384 * 208,
                ..y_tiled(nv12)
            },
            "a luma plane of 86016 bytes in 79872",
        ),
        (
            InputLayout {
                length: 384 * (224 + 104),
                ..y_tiled(nv12)
            },
            "a chroma plane of 49152 bytes in 39936",
        ),
        (
            InputLayout {
                length: 512 * (208 + 103),
                ..InputLayout::linear(nv12)
            },
            "a chroma plane of 53248 bytes in 52736",
        ),
    ] {
        let why = declined(laid(layout), why_starts);
        assert!(why.starts_with(why_starts), "{why}");
    }
}

/// A plane's arguments are `shaders.metal`'s `VideoFillPlane`, ten 32-bit words in its order,
/// and its dispatch a threadgroup of 64 threads a 64 words of a row, a row of threadgroups each
/// coded row.
#[test]
fn a_planes_arguments_are_the_kernels_and_its_grid_covers_its_words() {
    let plane = FillPlane {
        first: 1,
        source_pitch: 2,
        row_bytes: 3,
        rows: 4,
        unit: 5,
        coded_words: 130,
        coded_rows: 7,
        pitch_words: 8,
        tiling: 9,
        sample: 10,
    };
    let bytes = plane.as_bytes();
    let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    assert_eq!(words, [1, 2, 3, 4, 5, 130, 7, 8, 9, 10]);
    assert_eq!(plane.threadgroups(), MtlSize::new(3, 7, 1));
}

/// The device's GPU copies make a copier each decode session (`gpu_copy`), and a filler each
/// encode session.
#[test]
fn the_devices_fills_make_a_copier_and_a_filler_each_session() {
    let platform = FakePlatform::new();
    let runtime: Arc<dyn Runtime> = Arc::new(reims_vgpu_video::core::runtime::StdRuntime);
    let fills = DeviceFills::<FakePlatform>::new(&platform.device(), &runtime);
    assert!(fills.copier().is_ok());
    assert!(fills.copier().is_ok());
    assert!(fills.filler().is_ok());
    assert!(fills.filler().is_ok());
}

/// A command of the fill's pass that the platform refuses, recording nothing (on the rt platform,
/// metal2vulkan-runtime's refusal, counted under its kind), says why: the frame is declined with
/// its command buffer never committed, for the frame to be uploaded instead (module doc,
/// "Refusals"), and the next frame's pass is encoded as any.
#[test]
fn a_command_of_the_pass_the_platform_refuses_declines_the_frame() {
    use reims_vgpu_vulkan::core::testkit::Step;
    const DISPATCH: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
    let platform = FakePlatform::new();
    let device = platform.device();
    let pipeline = Pipeline::<FakePlatform>::of(&device, FILL_KERNEL);
    let pipeline = pipeline
        .get()
        .expect("the fake makes the kernel's pipeline");
    let buffer = |length| {
        device
            .new_buffer_of_length(length, 0)
            .expect("the fake makes buffers")
    };
    let (arguments, input, source_buffer) = (
        buffer(2 * ARGUMENTS_APART),
        buffer(1 << 16),
        buffer(1 << 16),
    );
    let nv12 = shape(TargetFormat::Nv12, (64, 32));
    let sources = [
        source(1 << 16, 0, 64, 64, 32),
        source(1 << 16, 64 * 32, 64, 64, 16),
    ];
    let fills = plane_fills(sources, (64, 32), nv12, InputLayout::linear(nv12)).expect("the fills");
    let planes = Planes::<FakePlatform> {
        pipeline: &pipeline,
        arguments: &arguments,
        destinations: [&input, &input],
        read: Read::Buffers([&source_buffer, &source_buffer]),
    };
    let queue = device.new_command_queue().expect("the fake makes queues");
    let cb = || queue.command_buffer().expect("a command buffer");
    platform.script().push(DISPATCH, Step::Nil);
    let refused = encode_planes::<FakePlatform>(&cb(), &planes, &Pass::Planes(fills));
    assert_eq!(
        refused.as_deref(),
        Some("a plane's dispatch: refused by the platform")
    );
    assert_eq!(
        platform.call_log().count(DISPATCH),
        1,
        "the refused dispatch alone"
    );
    assert_eq!(platform.call_log().count("commit"), 0, "nothing submitted");

    assert_eq!(
        encode_planes::<FakePlatform>(&cb(), &planes, &Pass::Planes(fills)),
        None
    );
    assert_eq!(
        platform.call_log().count(DISPATCH),
        3,
        "the next frame's two dispatches"
    );
}

/// `length` bytes, each a pattern of its index that no two nearby bytes share.
fn pattern(length: usize) -> Vec<u8> {
    (0..length)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(29)) as u8)
        .collect()
}

/// On the host's GPU, the kernel writes each plane of a frame into an input as the VA crate's
/// upload writes it, byte for byte, each byte where the input's layout puts it: every coded row's
/// bytes, the frame's rows and the margin past them, and nothing else of the input. NV12 and P010,
/// frames with a margin of columns and rows and with none, from planes at offsets and pitches on
/// 256 bytes and off them, odd among them, into linear inputs and inputs in iHD's Y tiles and
/// Tile4.
#[test]
fn on_rt_the_kernel_writes_a_frame_as_the_upload_writes_it() {
    use reims_vgpu_vulkan::RtPlatform;

    const UNTOUCHED: u8 = 0xa5;
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = Pipeline::<RtPlatform>::of(&device, FILL_KERNEL);
        let pipeline = pipeline.get().expect("the kernel's pipeline");
        let queue = device.new_command_queue().expect("a queue");
        let shared = |length: u64| device.new_buffer_of_length(length, 0).expect("a buffer");
        let arguments = shared(2 * ARGUMENTS_APART);
        let cases = [
            (TargetFormat::Nv12, (330, 202), (336, 208), 32, 512),
            (TargetFormat::Nv12, (320, 192), (320, 192), 0, 320),
            (TargetFormat::Nv12, (330, 202), (336, 208), 35, 333),
            (TargetFormat::Nv12, (64, 48), (64, 64), 258, 700),
            (TargetFormat::P010, (330, 202), (336, 208), 32, 768),
            (TargetFormat::P010, (330, 202), (352, 224), 2, 662),
            (TargetFormat::Nv12, (640, 360), (640, 360), 0, 640),
            (TargetFormat::Nv12, (1280, 720), (1280, 720), 0, 1280),
        ];
        let laid_out = |shape| {
            let tiled = y_tiled(shape);
            [InputLayout::linear(shape), tiled, tile4(tiled)]
        };
        let cases = cases.into_iter().flat_map(|case| {
            let (format, _, coded, _, _) = case;
            laid_out(shape(format, coded)).map(|layout| (case, layout))
        });
        for ((format, (width, height), coded, first, pitch), layout) in cases {
            let what = format!(
                "{format:?} {width}x{height} in {coded:?} from {first} at {pitch}, into {layout:?}"
            );
            let shape = shape(format, coded);
            let sample = format.bytes_per_sample();
            let row_bytes = u64::from(width) * sample;
            let chroma_first = first + pitch * u64::from(height) + 3;
            let length = (chroma_first + pitch * u64::from(height / 2) + 64).next_multiple_of(4);
            let bytes = pattern(length as usize);
            let source_buffer = shared(length);
            // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source_buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
            let sources = [
                source(length, first, pitch, row_bytes, u64::from(height)),
                source(
                    length,
                    chroma_first,
                    pitch,
                    row_bytes,
                    u64::from(height / 2),
                ),
            ];
            let fills = plane_fills(sources, (width, height), shape, layout).expect(&what);
            let input_length = layout.length;
            let input = shared(input_length);
            // SAFETY: the input's host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::write_bytes(
                    input.contents().as_ptr::<u8>(),
                    UNTOUCHED,
                    input_length as usize,
                );
            }
            let cb = queue.command_buffer().expect("a command buffer");
            let planes = Planes::<RtPlatform> {
                pipeline: &pipeline,
                arguments: &arguments,
                destinations: [&input, &input],
                read: Read::Buffers([&source_buffer, &source_buffer]),
            };
            assert_eq!(
                encode_planes::<RtPlatform>(&cb, &planes, &Pass::Planes(fills)),
                None,
                "{what}"
            );
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
            // SAFETY: the input's host bytes, which the GPU wrote and the wait saw done.
            let written = unsafe {
                std::slice::from_raw_parts(input.contents().as_ptr::<u8>(), input_length as usize)
            };
            let coded_bytes = (u64::from(coded.0) * sample) as usize;
            let mut want = vec![UNTOUCHED; input_length as usize];
            let mut plane_of = vec![""; input_length as usize];
            for (fill, which) in fills.iter().zip(["luma", "chroma"]) {
                let expected = uploaded(&bytes, fill, coded_bytes);
                for (row, bytes) in expected.chunks_exact(coded_bytes).enumerate() {
                    for (x, &byte) in bytes.iter().enumerate() {
                        let at = layout.tiling.byte_at(layout.pitch, x as u64, row as u64);
                        let at = (fill.at + at) as usize;
                        assert_eq!(plane_of[at], "", "{what}: {which} {x}, {row} at {at} twice");
                        (want[at], plane_of[at]) = (byte, which);
                    }
                }
            }
            if let Some(at) = (0..want.len()).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} (of the {}) is {:#04x}, not {:#04x}",
                    if plane_of[at].is_empty() {
                        "unwritten"
                    } else {
                        plane_of[at]
                    },
                    written[at],
                    want[at]
                );
            }
        }
    });
}

/// On the host's GPU, a plane with no margin (`unit` 0, a decode's copy into its output's planes:
/// `gpu_copy`) has each row's bytes copied from the source byte for byte, and keeps every other
/// byte of its buffer, those that share a row's last word with it among them: rows of 0, 1, 2 and
/// 3 bytes past a whole word, at CoreVideo's 1366-wide NV12 pitch and others, from sources on a
/// word and off one, into buffers whose bytes are a pattern of their own.
#[test]
fn on_rt_a_row_with_no_margin_keeps_the_bytes_past_it_in_its_last_word() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = Pipeline::<RtPlatform>::of(&device, FILL_KERNEL);
        let pipeline = pipeline.get().expect("the kernel's pipeline");
        let queue = device.new_command_queue().expect("a queue");
        let shared = |length: u64| device.new_buffer_of_length(length, 0).expect("a buffer");
        let arguments = shared(2 * ARGUMENTS_APART);
        // (the luma's and the chroma's row bytes, the output's pitch, the luma's rows, the source
        // planes' first byte).
        let cases: [(u32, u32, u32, u32, u32); 7] = [
            (1366, 1366, 1376, 12, 0),
            (854, 854, 864, 9, 0),
            (853, 854, 864, 9, 0),
            (855, 856, 864, 9, 0),
            (2732, 2732, 2752, 8, 0),
            (5, 6, 8, 3, 3),
            (1, 2, 4, 2, 1),
        ];
        for (luma_bytes, chroma_bytes, pitch, rows, first) in cases {
            let what = format!("rows of {luma_bytes} and {chroma_bytes} at {pitch}, from {first}");
            let source_pitch = pitch + 4;
            let chroma_rows = rows.div_ceil(2);
            let plane = |row_bytes: u32, rows: u32| FillPlane {
                first,
                source_pitch,
                row_bytes,
                rows,
                unit: 0,
                coded_words: row_bytes.div_ceil(4),
                coded_rows: rows,
                pitch_words: pitch / 4,
                tiling: TILING_LINEAR,
                sample: 1,
            };
            let source_chroma = u64::from(source_pitch * rows).next_multiple_of(BINDING_ALIGNMENT);
            let source_length = source_chroma + u64::from(source_pitch * chroma_rows) + 64;
            let (luma_at, chroma_at) = (32, 32 + u64::from(pitch * rows) + 8);
            let length = chroma_at + u64::from(pitch * chroma_rows) + 64;
            let fills = [
                PlaneFill {
                    bound: 0,
                    at: luma_at,
                    plane: plane(luma_bytes, rows),
                },
                PlaneFill {
                    bound: source_chroma,
                    at: chroma_at,
                    plane: plane(chroma_bytes, chroma_rows),
                },
            ];
            let bytes = pattern(source_length as usize);
            let before: Vec<u8> = (pattern(length as usize + 7).into_iter().skip(7))
                .map(|b| !b)
                .collect();
            let source = shared(source_length);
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
            let cb = queue.command_buffer().expect("a command buffer");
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
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
            // SAFETY: the output's host bytes, which the GPU wrote and the wait saw done.
            let written = unsafe {
                std::slice::from_raw_parts(output.contents().as_ptr::<u8>(), length as usize)
            };
            let mut want = before.clone();
            for fill in &fills {
                let p = &fill.plane;
                for row in 0..u64::from(p.rows) {
                    let from = (fill.bound + u64::from(p.first) + row * u64::from(p.source_pitch))
                        as usize;
                    let to = (fill.at + row * u64::from(p.pitch_words) * 4) as usize;
                    let n = p.row_bytes as usize;
                    want[to..to + n].copy_from_slice(&bytes[from..from + n]);
                }
            }
            if let Some(at) = (0..want.len()).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} is {:#04x}, not {:#04x} (it held {:#04x})",
                    written[at], want[at], before[at]
                );
            }
        }
    });
}

/// The layout of an input of packed pixels in iHD's Y tiles as `y_tiled` lays out a two-plane one:
/// the coded row's 4 bytes a pixel rounded up to 128, the coded rows rounded up to 32, and no chroma
/// plane.
fn packed_tiled(coded: (u32, u32)) -> InputLayout {
    let pitch = (u64::from(coded.0) * 4).next_multiple_of(128);
    let rows = u64::from(coded.1).next_multiple_of(32);
    InputLayout {
        tiling: TargetTiling::IntelY,
        pitch,
        chroma_at: pitch * rows,
        length: pitch * rows,
    }
}

/// A 330x202 4:2:2 frame into a Y210 input coded 336x208: each plane bound from its first byte
/// rounded down to 256, as many chroma rows as luma rows, the frame's and the input's pixels a
/// row, and the input's pitch in words.
#[test]
fn a_422_frames_repack_reads_both_planes_into_the_y210_input() {
    let y210 = shape(TargetFormat::Y210, (336, 208));
    let sources = [
        source(1 << 20, 64, 704, 660, 202),
        source(1 << 20, 64 + 704 * 202 + 64, 704, 660, 202),
    ];
    let chroma_at = 64 + 704 * 202 + 64;
    for (layout, tiling, pitch_words) in [
        // The linear input's rows on the target's 256-byte alignment: 1344 bytes to 1536.
        (InputLayout::linear(y210), TILING_LINEAR, 1536 / 4),
        (packed_tiled((336, 208)), TILING_INTEL_Y, 1408 / 4),
        (
            tile4(packed_tiled((336, 208))),
            TILING_INTEL_TILE4,
            1408 / 4,
        ),
    ] {
        let repack = repack_fill(sources, (330, 202), y210, layout).expect("the repack");
        assert_eq!(
            repack,
            Repack {
                bounds: [0, chroma_at - chroma_at % 256],
                args: RepackFrame {
                    luma_first: 64,
                    luma_pitch: 704,
                    chroma_first: (chroma_at % 256) as u32,
                    chroma_pitch: 704,
                    width: 330,
                    rows: 202,
                    coded_width: 336,
                    coded_rows: 208,
                    pitch_words,
                    tiling,
                    format: PACKED_Y210,
                },
            },
            "{layout:?}"
        );
        assert_eq!(repack.args.threadgroups(), MtlSize::new(6, 208, 1));
        let bytes = repack.args.as_bytes();
        assert_eq!(&bytes[16..20], &330u32.to_le_bytes());
        assert_eq!(&bytes[36..40], &tiling.to_le_bytes());
    }
}

/// A 4:4:4 frame's repack takes a chroma plane of rows twice the luma's, and declines one of rows
/// as long, a 4:2:2 frame's; an image of its planes, which no kernel reads, it declines too.
#[test]
fn a_444_frames_repack_takes_chroma_rows_twice_as_long() {
    for (format, packed, sample) in [
        (TargetFormat::Xyuv, PACKED_XYUV, 1),
        (TargetFormat::Y410, PACKED_Y410, 2),
    ] {
        let input = shape(format, (336, 208));
        let row = 330 * sample;
        let repacked = |chroma_row| {
            let plane = |offset, row| source(1 << 20, offset, 1408, row, 202);
            let sources = [plane(0, row), plane(1 << 19, chroma_row)];
            repack_fill(sources, (330, 202), input, InputLayout::linear(input))
        };
        let repack = repacked(2 * row).expect("the repack");
        let args = repack.args;
        assert_eq!(
            (args.format, args.width, args.coded_width),
            (packed, 330, 336)
        );
        assert!(repacked(row).is_err(), "{format:?}: 4:2:2's chroma");
        let p = FakePlatform::new();
        let image = p.texture_descriptor(&Default::default());
        let image = p.device().new_texture(&image).expect("an image");
        let held = images_hold::<FakePlatform>([&image, &image], &Pass::Repack(repack));
        assert!(held.is_err(), "{format:?}: from images");
    }
}

/// A 4:2:2 frame the input or its planes cannot hold, or that the kernel cannot read by its
/// 16-bit samples, is declined: an odd width, an input of a 4:2:0 format, smaller than the frame
/// or narrower than its pitch says, planes short of the frame's rows or bytes, or on an odd byte.
#[test]
fn a_422_frame_the_repack_cannot_take_is_declined() {
    let y210 = shape(TargetFormat::Y210, (336, 208));
    let linear = InputLayout::linear(y210);
    let plane = |offset, pitch, row_bytes, rows| source(1 << 20, offset, pitch, row_bytes, rows);
    let good = [plane(0, 704, 660, 202), plane(1 << 18, 704, 660, 202)];
    assert!(repack_fill(good, (330, 202), y210, linear).is_ok());
    let declined =
        |sources, size, shape, layout| repack_fill(sources, size, shape, layout).is_err();
    assert!(declined(good, (329, 202), y210, linear), "an odd width");
    let p010 = shape(TargetFormat::P010, (336, 208));
    assert!(
        declined(good, (330, 202), p010, InputLayout::linear(p010)),
        "a 4:2:0 input"
    );
    assert!(
        declined(good, (338, 202), y210, linear),
        "wider than the input"
    );
    let short = InputLayout {
        length: linear.length - 1,
        ..linear
    };
    assert!(
        declined(good, (330, 202), y210, short),
        "an input short of its rows"
    );
    let narrow = InputLayout {
        pitch: 1340,
        ..linear
    };
    assert!(
        declined(good, (330, 202), y210, narrow),
        "a pitch short of the coded row"
    );
    let half_rows = [good[0], plane(1 << 18, 704, 660, 101)];
    assert!(
        declined(half_rows, (330, 202), y210, linear),
        "a 4:2:0 chroma plane"
    );
    let odd = [plane(1, 704, 660, 202), good[1]];
    assert!(
        declined(odd, (330, 202), y210, linear),
        "a plane on an odd byte"
    );
    let odd_pitch = [good[0], plane(1 << 18, 703, 660, 202)];
    assert!(
        declined(odd_pitch, (330, 202), y210, linear),
        "an odd pitch"
    );
    let past = [
        good[0],
        source((1 << 18) + 704 * 201 + 659, 1 << 18, 704, 660, 202),
    ];
    assert!(
        declined(past, (330, 202), y210, linear),
        "a last row past its buffer"
    );
}

/// On the host's GPU, the repack writes a 4:2:2 frame into a Y210 input and a 4:4:4 one into an XYUV
/// or Y410 input, each word where the input's layout puts it: each pixel's luma sample with its own
/// Cb and Cr, or in Y210 its pair's Cb or Cr, the margin past the frame's pixels its last pixel, or
/// in Y210 its last pixel's luma and its last pair, each pixel its own Cb or Cr, and past its rows
/// the last row; and nothing else of the input. Frames with a margin and with none, from planes on
/// 256 bytes and off them, into linear inputs and inputs in iHD's Y tiles and Tile4.
#[test]
fn on_rt_the_repack_writes_a_frame_into_an_input_of_packed_pixels() {
    use reims_vgpu_vulkan::RtPlatform;

    const UNTOUCHED: u8 = 0xa5;
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = Pipeline::<RtPlatform>::of(&device, REPACK_KERNEL);
        let pipeline = pipeline.get().expect("the repack's pipeline");
        let queue = device.new_command_queue().expect("a queue");
        let shared = |length: u64| device.new_buffer_of_length(length, 0).expect("a buffer");
        let arguments = shared(2 * ARGUMENTS_APART);
        // (the frame's size, the input's coded size, the luma plane's first byte, the bytes each
        // plane's rows are apart past their own).
        let sizes = [
            ((330, 202), (336, 208), 64, 44),
            ((320, 192), (320, 192), 0, 0),
            ((330, 202), (352, 224), 2, 2),
            ((64, 48), (64, 64), 258, 64),
        ];
        let laid_out = |coded| {
            [
                InputLayout::linear(shape(TargetFormat::Y210, coded)),
                packed_tiled(coded),
                tile4(packed_tiled(coded)),
            ]
        };
        let formats = [TargetFormat::Y210, TargetFormat::Xyuv, TargetFormat::Y410];
        let cases = (formats.into_iter())
            .flat_map(|format| sizes.map(|size| (format, size)))
            .flat_map(|(format, size)| laid_out(size.1).map(|layout| (format, size, layout)));
        for (format, ((width, height), coded, first, apart), layout) in cases {
            let what = format!(
                "{format:?} {width}x{height} in {coded:?} from {first}, {apart} apart, into \
                 {layout:?}"
            );
            let packed = shape(format, coded);
            let row_bytes = u64::from(width) * format.bytes_per_sample();
            let chroma_bytes = match format {
                TargetFormat::Y210 => row_bytes,
                _ => 2 * row_bytes,
            };
            let (pitch, chroma_pitch) = (row_bytes + apart, chroma_bytes + apart);
            let chroma_first = first + pitch * u64::from(height) + 6;
            let length = (chroma_first + chroma_pitch * u64::from(height) + 64).next_multiple_of(4);
            let bytes = pattern(length as usize);
            let source_buffer = shared(length);
            // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source_buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
            let plane = |first, pitch, row| source(length, first, pitch, row, u64::from(height));
            let sources = [
                plane(first, pitch, row_bytes),
                plane(chroma_first, chroma_pitch, chroma_bytes),
            ];
            let repack = repack_fill(sources, (width, height), packed, layout).expect(&what);
            let input = shared(layout.length);
            // SAFETY: the input's host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::write_bytes(
                    input.contents().as_ptr::<u8>(),
                    UNTOUCHED,
                    layout.length as usize,
                );
            }
            let cb = queue.command_buffer().expect("a command buffer");
            let planes = Planes::<RtPlatform> {
                pipeline: &pipeline,
                arguments: &arguments,
                destinations: [&input, &input],
                read: Read::Buffers([&source_buffer, &source_buffer]),
            };
            assert_eq!(
                encode_planes::<RtPlatform>(&cb, &planes, &Pass::Repack(repack)),
                None,
                "{what}"
            );
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
            // SAFETY: the input's host bytes, which the GPU wrote and the wait saw done.
            let written = unsafe {
                std::slice::from_raw_parts(input.contents().as_ptr::<u8>(), layout.length as usize)
            };
            let half = |at: u64| {
                u32::from(u16::from_le_bytes([
                    bytes[at as usize],
                    bytes[at as usize + 1],
                ]))
            };
            let mut want = vec![UNTOUCHED; layout.length as usize];
            for row in 0..u64::from(coded.1) {
                let y = row.min(u64::from(height) - 1);
                for x in 0..u64::from(coded.0) {
                    let (w, column) = (u64::from(width), x.min(u64::from(width) - 1));
                    let (luma, chroma) = (first + y * pitch, chroma_first + y * chroma_pitch);
                    let word = match format {
                        TargetFormat::Y210 => {
                            let c = if x < w { x } else { w - 2 + x % 2 };
                            half(luma + column * 2) | half(chroma + c * 2) << 16
                        }
                        // Cr, Cb, luma.
                        TargetFormat::Xyuv => u32::from_le_bytes([
                            bytes[(chroma + column * 2 + 1) as usize],
                            bytes[(chroma + column * 2) as usize],
                            bytes[(luma + column) as usize],
                            0,
                        ]),
                        // Cb, luma, Cr, the top 10 bits of each.
                        _ => {
                            let pair = chroma + column * 4;
                            half(pair) >> 6
                                | half(luma + column * 2) >> 6 << 10
                                | half(pair + 2) >> 6 << 20
                        }
                    };
                    for (i, byte) in word.to_le_bytes().into_iter().enumerate() {
                        let at = layout.tiling.byte_at(layout.pitch, x * 4 + i as u64, row);
                        want[at as usize] = byte;
                    }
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

/// The repack's pass is one dispatch, its luma and chroma sources bound from their offsets with
/// the input and its arguments; a refusal of it by the platform declines the frame, nothing
/// committed, as a plane's does.
#[test]
fn the_repacks_pass_binds_both_planes_and_a_refusal_declines_the_frame() {
    use reims_vgpu_vulkan::core::testkit::Step;
    const DISPATCH: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
    let platform = FakePlatform::new();
    let device = platform.device();
    let pipeline = Pipeline::<FakePlatform>::of(&device, REPACK_KERNEL);
    let pipeline = pipeline
        .get()
        .expect("the fake makes the repack's pipeline");
    let buffer = |length| {
        device
            .new_buffer_of_length(length, 0)
            .expect("the fake makes buffers")
    };
    let (arguments, input, source_buffer) = (
        buffer(2 * ARGUMENTS_APART),
        buffer(1 << 16),
        buffer(1 << 16),
    );
    let y210 = shape(TargetFormat::Y210, (64, 32));
    let sources = [
        source(1 << 16, 0, 128, 128, 32),
        source(1 << 16, 4096, 128, 128, 32),
    ];
    let repack =
        repack_fill(sources, (64, 32), y210, InputLayout::linear(y210)).expect("the repack");
    assert_eq!(repack.bounds, [0, 4096]);
    let planes = Planes::<FakePlatform> {
        pipeline: &pipeline,
        arguments: &arguments,
        destinations: [&input, &input],
        read: Read::Buffers([&source_buffer, &source_buffer]),
    };
    let queue = device.new_command_queue().expect("the fake makes queues");
    let cb = || queue.command_buffer().expect("a command buffer");
    platform.script().push(DISPATCH, Step::Nil);
    assert_eq!(
        encode_planes::<FakePlatform>(&cb(), &planes, &Pass::Repack(repack)).as_deref(),
        Some("its dispatch: refused by the platform")
    );
    assert_eq!(platform.call_log().count("commit"), 0, "nothing submitted");
    assert_eq!(
        encode_planes::<FakePlatform>(&cb(), &planes, &Pass::Repack(repack)),
        None
    );
    assert_eq!(
        platform.call_log().count(DISPATCH),
        2,
        "one dispatch a frame"
    );
}

/// On the host's GPU, the texture kernels write a frame from its planes' images, read through
/// their unsigned views, as the buffer kernels write it from the same rows in a buffer, byte for
/// byte, every byte of the input: NV12's `R8Unorm` and `RG8Unorm` planes and P010's `R16Unorm`
/// and `RG16Unorm`, images as wide as the frame and wider, frames with a margin of columns and
/// rows and with none, into linear inputs and inputs in iHD's Y tiles; and a 4:2:2 frame's
/// `R16Unorm` and `RG16Unorm` planes repacked into a Y210 input.
#[test]
fn on_rt_the_texture_kernels_write_a_frame_as_the_buffer_kernels_write_it() {
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::types::MtlOrigin;
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;

    const UNTOUCHED: u8 = 0xa5;
    let platform = crate::rt_test_end::platform();
    crate::entry::run(|| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = |kernel| {
            (Pipeline::<RtPlatform>::of(&device, kernel).get()).expect("the kernel's pipeline")
        };
        let [fill, fill_texture, repack, repack_texture] = [
            FILL_KERNEL,
            FILL_TEXTURE_KERNEL,
            REPACK_KERNEL,
            REPACK_TEXTURE_KERNEL,
        ]
        .map(pipeline);
        let queue = device.new_command_queue().expect("a queue");
        let shared = |length: u64| device.new_buffer_of_length(length, 0).expect("a buffer");
        let arguments = shared(2 * ARGUMENTS_APART);
        let run = |what: &str, encode: &dyn Fn(&<RtPlatform as Platform>::CommandBuffer)| {
            let cb = queue.command_buffer().expect("a command buffer");
            encode(&cb);
            cb.commit().expect("the commit");
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{what}");
        };
        // An input of `length` bytes, each UNTOUCHED.
        let input = |length: u64| {
            let input = shared(length);
            // SAFETY: the input's host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::write_bytes(input.contents().as_ptr::<u8>(), UNTOUCHED, length as usize)
            };
            input
        };
        let bytes_of = |buffer: &<RtPlatform as Platform>::Buffer| {
            // SAFETY: the buffer's host bytes, which the GPU wrote and the wait saw done.
            unsafe {
                std::slice::from_raw_parts(
                    buffer.contents().as_ptr::<u8>(),
                    buffer.length() as usize,
                )
            }
            .to_vec()
        };
        // An image of `format`, `texels` by `rows`, with `texel` bytes a texel, holding the rows
        // of `source` from byte `from`, one after another: copied in on the GPU.
        let image = |source: &<RtPlatform as Platform>::Buffer,
                     from: u64,
                     (format, texel): (u64, u64),
                     (texels, rows): (u64, u64)| {
            let made = platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: texels,
                height: rows,
                usage: 0x1 | 0x10,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            });
            let image = device.new_texture(&made).expect("an image");
            run("the image's copy", &|cb| {
                let blit = cb.blit_encoder().unwrap();
                let copy = BlitCmd::CopyBufferToTexture {
                    source_buffer: Some(source),
                    source_offset: from,
                    source_bytes_per_row: texels * texel,
                    source_bytes_per_image: texels * texel * rows,
                    source_size: MtlSize::new(texels, rows, 1),
                    destination_texture: Some(&image),
                    destination_slice: 0,
                    destination_level: 0,
                    destination_origin: MtlOrigin::default(),
                    options: None,
                };
                assert!(blit.encode(copy).recorded());
                assert!(blit.encode(BlitCmd::EndEncoding).recorded());
            });
            image
        };
        // (the input's format, the frame's size, the images' width in samples, the input's
        // coded size).
        let cases = [
            (TargetFormat::Nv12, (330, 202), 330_u32, (336, 208)),
            (TargetFormat::Nv12, (320, 192), 352, (320, 192)),
            (TargetFormat::Nv12, (64, 48), 64, (64, 64)),
            (TargetFormat::P010, (330, 202), 330, (336, 208)),
            (TargetFormat::P010, (330, 202), 344, (352, 224)),
            (TargetFormat::Y210, (330, 202), 330, (336, 208)),
            (TargetFormat::Y210, (320, 192), 336, (320, 192)),
        ];
        let laid_out = |format, coded| {
            let laid = InputLayout::linear(shape(format, coded));
            let tiled = match format {
                TargetFormat::Y210 => packed_tiled(coded),
                _ => y_tiled(shape(format, coded)),
            };
            [laid, tiled, tile4(tiled)]
        };
        let cases = (cases.into_iter())
            .flat_map(|case| laid_out(case.0, case.3).map(|layout| (case, layout)));
        for ((format, (width, height), wide, coded), layout) in cases {
            let what =
                format!("{format:?} {width}x{height} from images {wide} wide into {layout:?}");
            let shape = shape(format, coded);
            let sample = format.bytes_per_sample();
            let y210 = format == TargetFormat::Y210;
            let (luma_format, chroma_format) = if sample == 1 { (10, 30) } else { (20, 60) };
            let chroma_rows = if y210 { height } else { height / 2 };
            let row = u64::from(wide) * sample;
            let chroma_first = row * u64::from(height);
            let length = (chroma_first + row * u64::from(chroma_rows)).next_multiple_of(4);
            let bytes = pattern(length as usize);
            let source_buffer = shared(length);
            // SAFETY: the buffer's `length` host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source_buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
            let images = [
                image(
                    &source_buffer,
                    0,
                    (luma_format, sample),
                    (u64::from(wide), u64::from(height)),
                ),
                image(
                    &source_buffer,
                    chroma_first,
                    (chroma_format, 2 * sample),
                    (u64::from(wide / 2), u64::from(chroma_rows)),
                ),
            ];
            let sources = [
                source(length, 0, row, row, u64::from(height)),
                source(length, chroma_first, row, row, u64::from(chroma_rows)),
            ];
            let from_images =
                (images.each_ref()).map(|i| Source::image::<RtPlatform>(i).expect(&what));
            // Each image's rows one after another, in whole words.
            let laid = |rows: u32| Source {
                length: (row * u64::from(rows)).next_multiple_of(4),
                ..source(0, 0, row, row, u64::from(rows))
            };
            assert_eq!(from_images, [laid(height), laid(chroma_rows)], "{what}");
            let views = images
                .each_ref()
                .map(|i| unsigned_view::<RtPlatform>(i).expect(&what));
            let views = [&views[0], &views[1]];
            let (by_buffers, by_images) = (input(layout.length), input(layout.length));
            if y210 {
                let laid = repack_fill(sources, (width, height), shape, layout).expect(&what);
                let from = repack_fill(from_images, (width, height), shape, layout).expect(&what);
                let (laid, from) = (Pass::Repack(laid), Pass::Repack(from));
                images_hold::<RtPlatform>(images.each_ref(), &from).expect(&what);
                let planes = Planes::<RtPlatform> {
                    pipeline: &repack,
                    arguments: &arguments,
                    destinations: [&by_buffers, &by_buffers],
                    read: Read::Buffers([&source_buffer, &source_buffer]),
                };
                run(&what, &|cb| {
                    assert_eq!(encode_planes::<RtPlatform>(cb, &planes, &laid), None)
                });
                let planes = Planes::<RtPlatform> {
                    pipeline: &repack_texture,
                    arguments: &arguments,
                    destinations: [&by_images, &by_images],
                    read: Read::Images(views),
                };
                run(&what, &|cb| {
                    assert_eq!(encode_planes::<RtPlatform>(cb, &planes, &from), None)
                });
            } else {
                let fills = plane_fills(sources, (width, height), shape, layout).expect(&what);
                let from = plane_fills(from_images, (width, height), shape, layout).expect(&what);
                let (fills, from) = (Pass::Planes(fills), Pass::Planes(from));
                images_hold::<RtPlatform>(images.each_ref(), &from).expect(&what);
                let planes = Planes::<RtPlatform> {
                    pipeline: &fill,
                    arguments: &arguments,
                    destinations: [&by_buffers, &by_buffers],
                    read: Read::Buffers([&source_buffer, &source_buffer]),
                };
                run(&what, &|cb| {
                    assert_eq!(encode_planes::<RtPlatform>(cb, &planes, &fills), None)
                });
                let planes = Planes::<RtPlatform> {
                    pipeline: &fill_texture,
                    arguments: &arguments,
                    destinations: [&by_images, &by_images],
                    read: Read::Images(views),
                };
                run(&what, &|cb| {
                    assert_eq!(encode_planes::<RtPlatform>(cb, &planes, &from), None)
                });
            }
            let (want, written) = (bytes_of(&by_buffers), bytes_of(&by_images));
            assert!(
                want.iter().any(|&b| b != UNTOUCHED),
                "{what}: the buffer kernel wrote"
            );
            if let Some(at) = (0..want.len()).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} is {:#04x}, not {:#04x}",
                    written[at], want[at]
                );
            }
        }
    });
}

/// A frame's pass from plane images takes the images whose texels are the bytes the margin
/// repeats, a sample for luma and a pair for chroma, and declines any other: an 8-bit pair of
/// planes for a 10-bit input, or a luma image of pairs.
#[test]
fn a_frame_whose_images_hold_other_texels_than_its_input_is_declined() {
    let p = FakePlatform::new();
    let made = |format| {
        let d = p.texture_descriptor(&reims_vgpu_vulkan::core::platform::values::TextureDesc {
            pixel_format: format,
            width: 64,
            height: 48,
            ..Default::default()
        });
        p.device().new_texture(&d).unwrap()
    };
    let (r8, rg8, r16, rg16) = (made(10), made(30), made(20), made(60));
    let nv12 = shape(TargetFormat::Nv12, (64, 48));
    let p010 = shape(TargetFormat::P010, (64, 48));
    let fills = |shape: TargetShape, images: [&<FakePlatform as Platform>::Texture; 2]| {
        let sources = images.map(|i| Source::image::<FakePlatform>(i).unwrap());
        let fills = plane_fills(sources, (64, 48), shape, InputLayout::linear(shape));
        fills.map(|fills| images_hold::<FakePlatform>(images, &Pass::Planes(fills)))
    };
    assert_eq!(fills(nv12, [&r8, &rg8]), Ok(Ok(())));
    assert_eq!(fills(p010, [&r16, &rg16]), Ok(Ok(())));
    assert!(
        matches!(fills(p010, [&r8, &rg8]), Err(_) | Ok(Err(_))),
        "8-bit planes for P010"
    );
    assert!(
        matches!(fills(nv12, [&rg8, &rg8]), Err(_) | Ok(Err(_))),
        "a luma image of pairs"
    );
    assert!(
        matches!(fills(nv12, [&r16, &rg16]), Err(_) | Ok(Err(_))),
        "16-bit planes for NV12"
    );
}
