use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::testkit::FakePlatform;

use super::*;

/// A surface's plane at `offset`, `rows` rows of `row_bytes` (a row a frame as wide as the
/// surface fills), `bytes_per_row` apart.
fn target(offset: usize, bytes_per_row: usize, row_bytes: usize, rows: u32) -> TargetPlane {
    TargetPlane {
        offset,
        bytes_per_row,
        rows,
        row_bytes,
    }
}

/// A picture's three planes of `rows` rows at `pitch`, one after another from the source's
/// first byte, and nothing past them.
fn planar(pitch: u64, rows: u64) -> Planar {
    Planar {
        planes: [0, pitch * rows, 2 * pitch * rows],
        pitch,
        step: 1,
        length: 3 * pitch * rows,
    }
}

/// A 513 by 301 picture's planes gather into a '444v' surface's: the luma's rows from the
/// source's first plane, a word a thread; the chroma's from its Cb and Cr planes, two bytes a
/// pixel; each from the plane's first word at its pitch's words.
#[test]
fn a_pictures_planes_gather_into_the_surfaces_at_their_words() {
    let planes = [
        target(0x400, 576, 513, 301),
        target(0x2_c000, 1088, 1026, 301),
    ];
    let gathered = gathers(planar(768, 301), (513, 301), &planes, 0x8_0000).expect("gathers");
    assert_eq!(
        gathered,
        [
            GatherPlane {
                first: 0,
                second: 0,
                source_pitch: 768,
                step: 1,
                components: 1,
                row_bytes: 513,
                rows: 301,
                row_words: 129,
                out_first: 0x100,
                pitch_words: 144,
            },
            GatherPlane {
                first: 768 * 301,
                second: 2 * 768 * 301,
                source_pitch: 768,
                step: 1,
                components: 2,
                row_bytes: 1026,
                rows: 301,
                row_words: 257,
                out_first: 0xb000,
                pitch_words: 272,
            },
        ]
    );
}

/// An XYUV picture's pixels gather into a '444v' surface's planes: the luma from each pixel's
/// third byte, the chroma's Cb from its second and Cr from its first, four bytes from one pixel
/// to the next, as the CPU's split of an XYUV read back takes them (the VA crate's
/// `split_xyuv`).
#[test]
fn an_xyuv_pictures_pixels_gather_into_the_surfaces_planes() {
    let planes = [
        target(0x400, 576, 513, 301),
        target(0x2_c000, 1088, 1026, 301),
    ];
    let source = Planar::xyuv(2304, 2304 * 301);
    let [luma, chroma] = gathers(source, (513, 301), &planes, 0x8_0000).expect("gathers");
    assert_eq!(
        luma,
        GatherPlane {
            first: 2,
            second: 2,
            source_pitch: 2304,
            step: 4,
            components: 1,
            row_bytes: 513,
            rows: 301,
            row_words: 129,
            out_first: 0x100,
            pitch_words: 144,
        }
    );
    assert_eq!(
        chroma,
        GatherPlane {
            first: 1,
            second: 0,
            source_pitch: 2304,
            step: 4,
            components: 2,
            row_bytes: 1026,
            rows: 301,
            row_words: 257,
            out_first: 0xb000,
            pitch_words: 272,
        }
    );
}

/// An XYUV source is refused where its rows hold fewer than the crop's pixels, four bytes each,
/// or its last row's last pixel's word lies past it.
#[test]
fn an_xyuv_source_short_of_the_crops_pixels_is_refused() {
    let surface = 0x3000;
    let planes = [target(0, 64, 64, 48), target(0x1000, 128, 128, 48)];
    assert!(gathers(Planar::xyuv(256, 256 * 48), (64, 48), &planes, surface).is_ok());
    let narrow = gathers(Planar::xyuv(252, 252 * 48), (64, 48), &planes, surface);
    assert!(narrow.expect_err("a refusal").contains("past its source"));
    // The last row's last pixel's luma byte, 2 into it, in a word past the source.
    let short = gathers(
        Planar::xyuv(256, 256 * 47 + 254),
        (64, 48),
        &planes,
        surface,
    );
    assert!(short.expect_err("a refusal").contains("past its source"));
    let at_end = gathers(
        Planar::xyuv(256, 256 * 47 + 256),
        (64, 48),
        &planes,
        surface,
    );
    assert!(at_end.is_ok());
}

/// The rows and bytes gathered are the CPU's interleave's: as many rows as both the crop and the
/// plane hold, each as far as the plane's rows hold it, the chroma's in whole Cb/Cr pairs.
#[test]
fn a_gather_takes_the_rows_the_crop_and_the_planes_both_hold() {
    // A crop narrower and shorter than the planes.
    let planes = [target(0, 64, 64, 48), target(0x1000, 128, 128, 48)];
    let [luma, chroma] = gathers(planar(256, 40), (50, 40), &planes, 0x3000).expect("gathers");
    assert_eq!((luma.row_bytes, luma.rows, luma.row_words), (50, 40, 13));
    assert_eq!(
        (chroma.row_bytes, chroma.rows, chroma.row_words),
        (100, 40, 25)
    );
    // A crop wider and taller than the planes, whose chroma rows end inside a pair.
    let planes = [target(0, 64, 60, 30), target(0x1000, 128, 121, 30)];
    let [luma, chroma] = gathers(planar(256, 40), (64, 40), &planes, 0x3000).expect("gathers");
    assert_eq!((luma.row_bytes, luma.rows), (60, 30));
    assert_eq!(
        (chroma.row_bytes, chroma.rows, chroma.row_words),
        (120, 30, 30)
    );
}

/// A gather is refused, with why, where a plane lies off a word, past the surface or past the
/// source, where it would write nothing, and where a value passes 32 bits.
#[test]
fn a_gather_the_kernel_cannot_make_is_refused() {
    let surface = 0x3000;
    let good = [target(0, 64, 64, 48), target(0x1000, 128, 128, 48)];
    let source = planar(256, 48);
    assert!(gathers(source, (64, 48), &good, surface).is_ok());
    let refused = |planes: [TargetPlane; 2], source: Planar, size: (u32, u32), surface: u64| {
        gathers(source, size, &planes, surface).expect_err("a refusal")
    };
    let off_word = [target(2, 64, 64, 48), good[1]];
    assert!(refused(off_word, source, (64, 48), surface).contains("not on words"));
    let off_pitch = [good[0], target(0x1000, 130, 128, 48)];
    assert!(refused(off_pitch, source, (64, 48), surface).contains("not on words"));
    // The chroma's last row's last word ends 4 bytes past the surface.
    let short = 0x1000 + 128 * 47 + 124;
    assert!(refused(good, source, (64, 48), short).contains("past the surface"));
    // A source whose Cr plane's last row's last word ends a byte past it.
    let few = Planar {
        length: 2 * 256 * 48 + 47 * 256 + 63,
        ..source
    };
    assert!(refused(good, few, (64, 48), surface).contains("past its source"));
    let narrow = Planar {
        pitch: 32,
        ..source
    };
    assert!(refused(good, narrow, (64, 48), surface).contains("past its source"));
    let no_step = Planar { step: 0, ..source };
    assert!(refused(good, no_step, (64, 48), surface).contains("past its source"));
    assert!(refused(good, source, (64, 0), surface).contains("an empty luma plane"));
    assert!(refused(good, source, (0, 48), surface).contains("an empty luma plane"));
    let far = Planar {
        planes: [0, 1 << 32, 2 << 32],
        pitch: 256,
        step: 1,
        length: 3 << 32,
    };
    assert!(refused(good, far, (64, 48), surface).contains("a source's reach of"));
}

/// A plane's arguments are the kernel's, in its order, and its grid covers its words.
#[test]
fn a_planes_arguments_are_the_kernels_and_its_grid_covers_its_words() {
    let plane = GatherPlane {
        first: 1,
        second: 2,
        source_pitch: 3,
        step: 4,
        components: 5,
        row_bytes: 6,
        rows: 7,
        row_words: 130,
        out_first: 9,
        pitch_words: 10,
    };
    let bytes = plane.as_bytes();
    let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    assert_eq!(words, [1, 2, 3, 4, 5, 6, 7, 130, 9, 10]);
    assert_eq!(plane.threadgroups(), MtlSize::new(3, 7, 1));
}

/// A gatherer is made with no device work: its queue and arguments come at its first gather.
#[test]
fn a_gatherer_makes_nothing_before_its_first_gather() {
    let platform = FakePlatform::new();
    let pipeline = gather_pipeline::<FakePlatform>(&platform.device());
    let gatherer = Gatherer::new(pipeline);
    assert!(gatherer.queue.is_none() && gatherer.arguments.is_none());
}

/// A buffer of `length` bytes on `platform`'s device.
fn fake_buffer(platform: &FakePlatform, length: u64) -> <FakePlatform as Platform>::Buffer {
    (platform
        .device()
        .new_buffer_of_length(OnFault::Return, length, 0))
    .ok()
    .flatten()
    .expect("the fake makes buffers")
}

/// A command of the pass that the platform refuses, recording nothing (on the rt platform,
/// metal2vulkan-runtime's refusal, counted under its kind), gathers nothing: the gather says why,
/// its command buffer never committed, for the picture to go the CPU's way; the next picture's
/// pass is encoded as any.
#[test]
fn a_command_of_the_pass_the_platform_refuses_gathers_nothing() {
    use reims_vgpu_vulkan::core::testkit::{CompleteOn, Step};
    const DISPATCH: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
    let platform = FakePlatform::new();
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let (source, destination) = (
        fake_buffer(&platform, 0x10000),
        fake_buffer(&platform, 0x3000),
    );
    let good = [target(0, 64, 64, 48), target(0x1000, 128, 128, 48)];
    let planes = gathers(planar(256, 48), (64, 48), &good, 0x3000).expect("the planes");
    let pipeline = gather_pipeline::<FakePlatform>(&platform.device());
    let mut gatherer = Gatherer::new(Arc::new(pipeline));
    platform.script().push(DISPATCH, Step::Nil);
    assert_eq!(
        gatherer.gather(&source, &destination, &planes),
        Err(Ungathered::Declined(
            "a plane's dispatch: refused by the platform".to_owned()
        ))
    );
    assert_eq!(
        platform.call_log().count(DISPATCH),
        1,
        "the refused dispatch alone"
    );
    assert_eq!(platform.call_log().count("commit"), 0, "nothing submitted");

    assert_eq!(gatherer.gather(&source, &destination, &planes), Ok(()));
    assert_eq!(
        platform.call_log().count(DISPATCH),
        3,
        "the next picture's two"
    );
    assert_eq!(platform.call_log().count("commit"), 1);
}

/// A rig of the gatherer's tests of a pass that fails once submitted: the stand-in device, a
/// source, a destination, the planes of a picture between them, and a gatherer.
#[allow(clippy::type_complexity)] // the rig's parts
fn failing_rig() -> (
    FakePlatform,
    <FakePlatform as Platform>::Buffer,
    <FakePlatform as Platform>::Buffer,
    [GatherPlane; 2],
    Gatherer<FakePlatform>,
) {
    let platform = FakePlatform::new();
    let (source, destination) = (
        fake_buffer(&platform, 0x10000),
        fake_buffer(&platform, 0x3000),
    );
    let good = [target(0, 64, 64, 48), target(0x1000, 128, 128, 48)];
    let planes = gathers(planar(256, 48), (64, 48), &good, 0x3000).expect("the planes");
    let pipeline = gather_pipeline::<FakePlatform>(&platform.device());
    let gatherer = Gatherer::new(Arc::new(pipeline));
    (platform, source, destination, planes, gatherer)
}

/// The stand-in device's answer to a wait on a lost device.
fn lost_wait() -> reims_vgpu_vulkan::core::testkit::Step {
    reims_vgpu_vulkan::core::testkit::Step::Raise {
        name: "NSInternalInconsistencyException".to_owned(),
        reason: "the device is lost".to_owned(),
    }
}

const NEW_BUFFER: &str = "newBufferWithLength:options:";

/// A pass whose wait fails once it was submitted (on the rt platform, a lost device), which the
/// GPU may run still, reading its arguments, answers running, apart from a refusal before
/// anything was submitted, for its picture to fail with no copy of the CPU's; its arguments are
/// kept out of use while the gatherer lives, and the next pass writes new ones and is waited for
/// as any.
#[test]
fn a_pass_whose_wait_fails_keeps_its_arguments_out_of_use() {
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    let (platform, source, destination, planes, mut gatherer) = failing_rig();
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let made = platform.call_log().count(NEW_BUFFER);
    platform.script().push("waitUntilCompleted", lost_wait());
    let failed = gatherer.gather(&source, &destination, &planes);
    assert!(
        matches!(&failed, Err(Ungathered::Running(why)) if why.starts_with("its wait: ")),
        "{failed:?}"
    );
    assert_eq!(platform.call_log().count("commit"), 1, "the pass submitted");
    assert!(gatherer.arguments.is_none(), "its arguments out of use");
    assert_eq!(
        gatherer.out_of_use(),
        (true, None),
        "and kept while the gatherer lives"
    );

    assert_eq!(gatherer.gather(&source, &destination, &planes), Ok(()));
    assert_eq!(platform.call_log().count("commit"), 2);
    assert_eq!(
        platform.call_log().count(NEW_BUFFER) - made,
        2,
        "the first pass's arguments, then the next's"
    );
    assert_eq!(platform.call_log().count("waitUntilCompleted"), 2);
}

/// A second pass whose wait fails ends the gatherer (module doc): it answers ended, for its
/// caller's route to end, keeps the one arguments buffer it kept out of use and the second where
/// it lies, and submits no later pass, answering each declined, saying why, with no buffer made:
/// passes whose waits keep failing hold two arguments buffers, however many come.
#[test]
fn a_second_pass_whose_wait_fails_ends_the_gatherer() {
    use reims_vgpu_vulkan::core::testkit::CompleteOn;
    let (platform, source, destination, planes, mut gatherer) = failing_rig();
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let made = platform.call_log().count(NEW_BUFFER);
    platform.script().push("waitUntilCompleted", lost_wait());
    platform.script().push("waitUntilCompleted", lost_wait());
    let first = gatherer.gather(&source, &destination, &planes);
    assert!(matches!(&first, Err(Ungathered::Running(_))), "{first:?}");

    let second = gatherer.gather(&source, &destination, &planes);
    let Err(Ungathered::Ended(why)) = second else {
        panic!("the second: {second:?}");
    };
    assert!(why.starts_with("its wait: "), "{why}");
    assert!(
        gatherer.arguments.is_some(),
        "the second's arguments where they lie"
    );
    assert_eq!(gatherer.out_of_use(), (true, Some(why.as_str())));
    assert_eq!(platform.call_log().count("commit"), 2);

    for _ in 0..4 {
        assert_eq!(
            gatherer.gather(&source, &destination, &planes),
            Err(Ungathered::Declined(format!(
                "the GPU's passes ended: {why}"
            )))
        );
    }
    assert_eq!(platform.call_log().count("commit"), 2, "nothing submitted");
    assert_eq!(
        platform.call_log().count(NEW_BUFFER) - made,
        2,
        "two arguments buffers in all"
    );
    assert_eq!(gatherer.out_of_use(), (true, Some(why.as_str())));
}

/// A pass whose wait returns and which ended in an error (the GPU failed it and is done with
/// it) answers failed, for its picture to fail with no copy of the CPU's, and keeps nothing out
/// of use: the next pass writes the same arguments buffer. Passes that fail so in a row keep
/// nothing and end nothing, and the next pass that completes writes its picture.
#[test]
fn a_pass_that_ends_in_an_error_takes_its_arguments_again() {
    use crate::graphics::tests::completing;
    let (platform, source, destination, planes, mut gatherer) = failing_rig();
    let made = platform.call_log().count(NEW_BUFFER);
    completing(
        &platform,
        |_| true,
        || {
            for n in 0..3 {
                let failed = gatherer.gather(&source, &destination, &planes);
                assert!(
                    matches!(&failed, Err(Ungathered::Failed(why))
                    if why.starts_with("the GPU's pass failed")),
                    "pass {n}: {failed:?}"
                );
                assert!(gatherer.arguments.is_some(), "pass {n}: its arguments kept");
                assert_eq!(gatherer.out_of_use(), (false, None), "pass {n}");
            }
        },
    );
    assert_eq!(platform.call_log().count("commit"), 3, "each submitted");
    assert_eq!(platform.call_log().count("waitUntilCompleted"), 3);
    assert_eq!(
        completing(
            &platform,
            |_| false,
            || gatherer.gather(&source, &destination, &planes)
        ),
        Ok(())
    );
    assert_eq!(platform.call_log().count("commit"), 4);
    assert_eq!(
        platform.call_log().count(NEW_BUFFER) - made,
        1,
        "one arguments buffer, written for each pass"
    );
}

/// The lines a test's run logs at warn and above (the library's logger, which writes each kind's
/// first at its level and the rest at debug), from here until [`logged_lines`]'s hook is cleared.
fn logged_lines() -> std::sync::Arc<reims_vgpu_vulkan::core::sync::Mutex<Vec<String>>> {
    let lines = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(reims_vgpu_vulkan::core::logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    lines
}

/// A pass whose wait returned and which ended in an error, as each of a lost device's does on the
/// rt platform (`super::video_host::OutOfUse`), is counted each time ([`FAILED_CODE`]) and logged
/// once a kind, and keeps nothing out of use: the error path, never the park path, so nothing
/// grows a picture.
#[test]
fn a_pass_that_ends_in_an_error_is_counted_and_logged_once_a_kind() {
    use crate::graphics::tests::completing;
    let counted = || {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == FAILED_CODE)
            .map_or(0, |(_, n)| n)
    };
    let (platform, source, destination, planes, mut gatherer) = failing_rig();
    let lines = logged_lines();
    let (before, made) = (counted(), platform.call_log().count(NEW_BUFFER));
    completing(
        &platform,
        |_| true,
        || {
            for n in 0..4 {
                let failed = gatherer.gather(&source, &destination, &planes);
                assert!(
                    matches!(&failed, Err(Ungathered::Failed(_))),
                    "pass {n}: {failed:?}"
                );
            }
        },
    );
    reims_vgpu_vulkan::core::logging::clear_hook();
    assert_eq!(counted() - before, 4, "each pass counted");
    let logged: Vec<String> = (lines.lock().iter())
        .filter(|line| line.contains("ended in an error"))
        .cloned()
        .collect();
    assert_eq!(logged.len(), 1, "its first logged: {logged:?}");
    assert_eq!(gatherer.out_of_use(), (false, None), "nothing out of use");
    assert_eq!(
        platform.call_log().count(NEW_BUFFER) - made,
        1,
        "one arguments buffer for every pass"
    );
}

/// A pass whose wait returned before it finished, as the rt platform's wait returns, counted,
/// where rt refuses it (on rt's completion thread, or in a scheduled handler: here the stand-in
/// device's, scripted), may run on the GPU still: it is taken as one whose wait failed, never as
/// one that ended in an error and is done, its arguments kept out of use while the gatherer lives
/// ([`Ungathered::Running`]), and a second such pass ends the gatherer ([`Ungathered::Ended`]),
/// its arguments kept where they lie.
#[test]
fn a_pass_whose_wait_returns_unfinished_is_kept_out_of_use_and_a_second_ends_the_gatherer() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let (platform, source, destination, planes, mut gatherer) = failing_rig();
    for _ in 0..2 {
        platform
            .script()
            .push("waitUntilCompleted", Step::value(false));
    }
    let first = gatherer.gather(&source, &destination, &planes);
    assert!(
        matches!(&first, Err(Ungathered::Running(why)) if why.contains("unfinished")),
        "{first:?}"
    );
    assert!(gatherer.arguments.is_none(), "its arguments out of use");
    assert_eq!(gatherer.out_of_use(), (true, None));
    let second = gatherer.gather(&source, &destination, &planes);
    assert!(
        matches!(&second, Err(Ungathered::Ended(why)) if why.contains("unfinished")),
        "{second:?}"
    );
    assert!(gatherer.arguments.is_some(), "the second's where they lie");
    assert!(
        gatherer
            .out_of_use()
            .1
            .is_some_and(|why| why.contains("unfinished")),
        "the gatherer ended"
    );
    assert_eq!(platform.call_log().count("commit"), 2, "both submitted");
}

/// A new scratch's zero fill whose fill or end the platform refuses, recording nothing, commits
/// nothing and answers refused ([`Unzeroed::Refused`]), so that its caller keeps no unzeroed
/// scratch and asks again at the next picture; the next fill is made as any.
#[test]
fn a_zero_fill_the_platform_refuses_answers_refused_and_commits_nothing() {
    use reims_vgpu_vulkan::core::testkit::{CompleteOn, Step};
    let platform = FakePlatform::new();
    platform.world().set_auto_complete(Some(CompleteOn::Caller));
    let queue = platform.device().new_command_queue().expect("a queue");
    let scratch = fake_buffer(&platform, 4096);
    for (selector, what) in [
        ("fillBuffer:range:value:", "the fill"),
        ("endEncoding", "its end"),
    ] {
        platform.script().push(selector, Step::Nil);
        assert_eq!(
            zero_fill::<FakePlatform>(&queue, &scratch, 4096),
            Err(Unzeroed::Refused(format!(
                "the zeros: {what}: refused by the platform"
            )))
        );
    }
    assert_eq!(platform.call_log().count("commit"), 0, "nothing submitted");

    assert_eq!(zero_fill::<FakePlatform>(&queue, &scratch, 4096), Ok(()));
    assert_eq!(platform.call_log().count("commit"), 1);
}

/// `length` bytes, each a pattern of its index and `seed` that no two nearby bytes share.
fn pattern(length: usize, seed: usize) -> Vec<u8> {
    (0..length)
        .map(|i| ((i + seed).wrapping_mul(131) ^ ((i + seed) >> 8).wrapping_mul(29)) as u8)
        .collect()
}

/// A case of the kernel's test on the GPU: the crop's width and height, the surface's width and
/// height, the luma's first byte, and the luma's and the chroma's pitch.
type Case = ((u32, u32), (u32, u32), usize, usize, usize);

/// On the host's GPU, the kernel writes a 4:4:4 picture's three planes into a surface's two as
/// the CPU's interleave writes them, byte for byte: each luma row, each chroma row's Cb then Cr
/// for each pixel, at the planes' offsets and pitches, and nothing else of the surface, the bytes
/// that share a row's last word with it among them. Rows of 1 to 3 bytes past a word and none,
/// odd widths among them, CoreVideo's 1366-wide pitch, a crop narrower and shorter than the
/// planes and one wider than them.
#[test]
fn on_vulkan_the_kernel_gathers_a_4_4_4_picture_as_the_cpu_interleaves_it() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = gather_pipeline::<RtPlatform>(&device);
        let mut gatherer = Gatherer::new(pipeline);
        let device = gatherer.device().clone_ref();
        let shared = |length: u64| {
            (device.new_buffer_of_length(OnFault::Return, length, 0))
                .expect("no raise")
                .expect("a buffer")
        };
        // A new buffer's zeros, which the gatherer fills and waits for.
        let zeroed = shared(4096);
        // SAFETY: the buffer's host bytes, which no GPU work reaches yet.
        unsafe { std::ptr::write_bytes(zeroed.contents().as_ptr::<u8>(), 0xff, 4096) };
        gatherer.zero(&zeroed, 4096).expect("the zeros");
        // SAFETY: the buffer's host bytes, which the GPU wrote and the wait saw done.
        let zeros = unsafe { std::slice::from_raw_parts(zeroed.contents().as_ptr::<u8>(), 4096) };
        assert!(zeros.iter().all(|&b| b == 0), "the zeros");
        let cases: [Case; 8] = [
            ((64, 48), (64, 48), 0x400, 64, 128),
            ((513, 37), (513, 37), 0x400, 576, 1088),
            ((1366, 9), (1366, 9), 0x20, 1376, 2752),
            ((1366, 7), (1366, 7), 0x1000, 1368, 2732),
            ((7, 5), (7, 5), 0x40, 8, 16),
            ((1, 3), (1, 3), 0, 4, 4),
            ((500, 30), (513, 37), 0x400, 576, 1088),
            ((70, 50), (66, 45), 0x80, 68, 132),
        ];
        for ((width, height), (columns, rows), luma_at, luma_pitch, chroma_pitch) in cases {
            let what = format!(
                "{width}x{height} into {columns}x{rows} from {luma_at} at {luma_pitch} and \
                 {chroma_pitch}"
            );
            let chroma_at = (luma_at + luma_pitch * rows as usize).next_multiple_of(0x1000);
            let length = chroma_at + chroma_pitch * rows as usize + 64;
            let planes = [
                target(luma_at, luma_pitch, columns as usize, rows),
                target(chroma_at, chroma_pitch, 2 * columns as usize, rows),
            ];
            let pitch = u64::from(width).next_multiple_of(256);
            let source = planar(pitch, u64::from(height));
            let gathered = gathers(source, (width, height), &planes, length as u64).expect(&what);
            let bytes = pattern(source.length as usize, 0);
            let before = pattern(length, 7)
                .into_iter()
                .map(|b| !b)
                .collect::<Vec<_>>();
            let source_buffer = shared(source.length);
            let surface = shared(length as u64);
            // SAFETY: the buffers' host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source_buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    before.as_ptr(),
                    surface.contents().as_ptr::<u8>(),
                    before.len(),
                );
            }
            gatherer
                .gather(&source_buffer, &surface, &gathered)
                .expect(&what);
            // SAFETY: the surface's host bytes, which the GPU wrote and the wait saw done.
            let written =
                unsafe { std::slice::from_raw_parts(surface.contents().as_ptr::<u8>(), length) };
            // The CPU's interleave: as many rows as both hold, each as far as both hold it.
            let mut want = before.clone();
            let (pitch, plane_rows) = (pitch as usize, height.min(rows) as usize);
            let [y, cb, cr] = source.planes.map(|at| at as usize);
            let luma_bytes = (width as usize).min(columns as usize);
            for row in 0..plane_rows {
                let to = luma_at + row * luma_pitch;
                want[to..to + luma_bytes].copy_from_slice(&bytes[y + row * pitch..][..luma_bytes]);
                for x in 0..luma_bytes {
                    let to = chroma_at + row * chroma_pitch + 2 * x;
                    want[to] = bytes[cb + row * pitch + x];
                    want[to + 1] = bytes[cr + row * pitch + x];
                }
            }
            if let Some(at) = (0..length).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} is {:#04x}, not {:#04x} (it was {:#04x})",
                    written[at], want[at], before[at]
                );
            }
        }
    });
}

/// On the host's GPU, the kernel writes an XYUV picture's pixels into a surface's two planes as
/// the CPU's split of its read back writes them (the VA crate's `split_xyuv`), byte for byte: each
/// luma row from the pixels' third bytes, each chroma row's Cb then Cr from their second and
/// first, at the planes' offsets and pitches, and nothing else of the surface. Rows of 1 to 3
/// bytes past a word and none, a crop narrower than the planes and one wider.
#[test]
fn on_vulkan_the_kernel_gathers_an_xyuv_picture_as_the_cpu_splits_it() {
    use reims_vgpu_vulkan::RtPlatform;

    let platform = crate::rt_test_end::platform();
    crate::entry::run(|_| {
        let device = platform.system_default_device().expect("an rt device");
        let pipeline = gather_pipeline::<RtPlatform>(&device);
        let mut gatherer = Gatherer::new(pipeline);
        let device = gatherer.device().clone_ref();
        let shared = |length: u64| {
            (device.new_buffer_of_length(OnFault::Return, length, 0))
                .expect("no raise")
                .expect("a buffer")
        };
        let cases: [Case; 5] = [
            ((64, 48), (64, 48), 0x400, 64, 128),
            ((513, 37), (513, 37), 0x400, 576, 1088),
            ((1366, 9), (1366, 9), 0x20, 1376, 2752),
            ((7, 5), (7, 5), 0x40, 8, 16),
            ((500, 30), (513, 37), 0x400, 576, 1088),
        ];
        for ((width, height), (columns, rows), luma_at, luma_pitch, chroma_pitch) in cases {
            let what = format!(
                "XYUV {width}x{height} into {columns}x{rows} from {luma_at} at {luma_pitch} and \
                 {chroma_pitch}"
            );
            let chroma_at = (luma_at + luma_pitch * rows as usize).next_multiple_of(0x1000);
            let length = chroma_at + chroma_pitch * rows as usize + 64;
            let planes = [
                target(luma_at, luma_pitch, columns as usize, rows),
                target(chroma_at, chroma_pitch, 2 * columns as usize, rows),
            ];
            let pitch = (u64::from(width) * 4).next_multiple_of(256);
            let source = Planar::xyuv(pitch, pitch * u64::from(height));
            let gathered = gathers(source, (width, height), &planes, length as u64).expect(&what);
            let bytes = pattern(source.length as usize, 3);
            let before = pattern(length, 11)
                .into_iter()
                .map(|b| !b)
                .collect::<Vec<_>>();
            let source_buffer = shared(source.length);
            let surface = shared(length as u64);
            // SAFETY: the buffers' host bytes, which no GPU work reaches yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    source_buffer.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    before.as_ptr(),
                    surface.contents().as_ptr::<u8>(),
                    before.len(),
                );
            }
            gatherer
                .gather(&source_buffer, &surface, &gathered)
                .expect(&what);
            // SAFETY: the surface's host bytes, which the GPU wrote and the wait saw done.
            let written =
                unsafe { std::slice::from_raw_parts(surface.contents().as_ptr::<u8>(), length) };
            // The CPU's split: as many rows as both hold, each as far as both hold it.
            let mut want = before.clone();
            let (pitch, plane_rows) = (pitch as usize, height.min(rows) as usize);
            let pixels = (width as usize).min(columns as usize);
            for row in 0..plane_rows {
                for x in 0..pixels {
                    let pixel = &bytes[row * pitch + 4 * x..][..4];
                    want[luma_at + row * luma_pitch + x] = pixel[2];
                    let to = chroma_at + row * chroma_pitch + 2 * x;
                    want[to] = pixel[1];
                    want[to + 1] = pixel[0];
                }
            }
            if let Some(at) = (0..length).find(|&at| written[at] != want[at]) {
                panic!(
                    "{what}: byte {at} is {:#04x}, not {:#04x} (it was {:#04x})",
                    written[at], want[at], before[at]
                );
            }
        }
    });
}
