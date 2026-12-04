//! The judge on pictures drawn here, each fault class made by hand: frames dropped, repeated and
//! out of order, pictures of zeros, torn, stale and with their chroma swapped, a recording's
//! frames, the picture scaled into a screen and held, and pictures shown in 8-bit RGB and taken
//! back, as a player shows them and a screen recording takes them.

use super::*;

const W: u32 = 320;
const H: u32 = 180;

/// Judges `frames` in `mode`, the picture in `region`, of a stream of `length` frames.
fn judged(
    mode: Mode,
    region: Option<Region>,
    length: Option<u64>,
    frames: &[Frame],
) -> (Vec<Call>, Verdict) {
    let mut judge = Judge::new(mode, region, length);
    for frame in frames {
        judge.frame(frame);
    }
    let verdict = judge.verdict();
    (judge.calls().to_vec(), verdict)
}

/// Pictures `range` at the test's size.
fn pictures(range: impl IntoIterator<Item = u64>) -> Vec<Frame> {
    range.into_iter().map(|n| picture(n, W, H)).collect()
}

/// `frame` with each sample moved by up to `luma` and `chroma` code values, as a lossy codec
/// leaves a flat area, the same way every run.
fn noisy(frame: &Frame, luma: i32, chroma: i32) -> Frame {
    let shift = |bytes: &[u8], by: i32, seed: u64| -> Vec<u8> {
        (bytes.iter().enumerate())
            .map(|(i, &b)| {
                let d = (mix(seed, i as u64) % (2 * by as u64 + 1)) as i32 - by;
                (i32::from(b) + d).clamp(0, 255) as u8
            })
            .collect()
    };
    Frame {
        width: frame.width,
        height: frame.height,
        y: shift(&frame.y, luma, 1),
        u: shift(&frame.u, chroma, 2),
        v: shift(&frame.v, chroma, 3),
    }
}

/// `frame`'s luma rows from `top` (its chroma's from `top / 2`) on, those of `from`.
fn rows_from(frame: &Frame, from: &Frame, top: u32, bottom: u32) -> Frame {
    let mut out = frame.clone();
    let w = frame.width as usize;
    for y in top as usize..bottom as usize {
        out.y[y * w..(y + 1) * w].copy_from_slice(&from.y[y * w..(y + 1) * w]);
    }
    for y in top as usize / 2..bottom as usize / 2 {
        let c = w / 2;
        out.u[y * c..(y + 1) * c].copy_from_slice(&from.u[y * c..(y + 1) * c]);
        out.v[y * c..(y + 1) * c].copy_from_slice(&from.v[y * c..(y + 1) * c]);
    }
    out
}

/// A screen of `width` by `height` of the colour `desktop`, with `picture` scaled into
/// `region` of it by its nearest samples, as a recording of its playback shows it.
fn on_screen(picture: Option<&Frame>, width: u32, height: u32, region: Region) -> Frame {
    let mut screen = Frame::filled(width, height, (200, 120, 140));
    let Some(picture) = picture else {
        return screen;
    };
    let source = |x: u32, y: u32| {
        let px =
            (u64::from(x - region.x) * u64::from(picture.width) / u64::from(region.width)) as u32;
        let py =
            (u64::from(y - region.y) * u64::from(picture.height) / u64::from(region.height)) as u32;
        (px, py)
    };
    for y in region.y..region.y + region.height {
        for x in region.x..region.x + region.width {
            let (px, py) = source(x, y);
            screen.y[(y * width + x) as usize] = picture.luma(px, py);
        }
    }
    for cy in region.y.div_ceil(2)..(region.y + region.height) / 2 {
        for cx in region.x.div_ceil(2)..(region.x + region.width) / 2 {
            let (px, py) = source(2 * cx, 2 * cy);
            let (u, v) = picture.chroma(px, py);
            let at = (cy * (width / 2) + cx) as usize;
            screen.u[at] = u;
            screen.v[at] = v;
        }
    }
    screen
}

/// A matrix's Kr and Kb: BT.709's and BT.601's.
const BT709: (f64, f64) = (0.2126, 0.0722);
const BT601: (f64, f64) = (0.299, 0.114);

/// The 8-bit RGB, unrounded and unclipped, of limited-range luma, Cb and Cr by the matrix
/// `(kr, kb)`.
fn to_rgb((y, cb, cr): (u8, u8, u8), (kr, kb): (f64, f64)) -> [f64; 3] {
    let y = (f64::from(y) - 16.0) * 255.0 / 219.0;
    let u = (f64::from(cb) - 128.0) * 255.0 / 224.0;
    let v = (f64::from(cr) - 128.0) * 255.0 / 224.0;
    let r = y + 2.0 * (1.0 - kr) * v;
    let b = y + 2.0 * (1.0 - kb) * u;
    let g = (y - kr * r - kb * b) / (1.0 - kr - kb);
    [r, g, b]
}

/// `rgb` as 8-bit samples: rounded, and clipped to 0 to 255 as a display's are.
fn rgb8(rgb: [f64; 3]) -> [u8; 3] {
    rgb.map(|c| c.round().clamp(0.0, 255.0) as u8)
}

/// 8-bit RGB back to limited-range luma, Cb and Cr by the matrix `(kr, kb)`, rounded.
fn from_rgb([r, g, b]: [u8; 3], (kr, kb): (f64, f64)) -> (u8, u8, u8) {
    let (r, g, b) = (f64::from(r), f64::from(g), f64::from(b));
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let u = (b - y) / (2.0 * (1.0 - kb));
    let v = (r - y) / (2.0 * (1.0 - kr));
    let q = |x: f64| x.round().clamp(0.0, 255.0) as u8;
    (
        q(16.0 + y * 219.0 / 255.0),
        q(128.0 + u * 224.0 / 255.0),
        q(128.0 + v * 224.0 / 255.0),
    )
}

/// `frame` shown in 8-bit RGB by the matrix `shown` and taken back by `captured`, as a player
/// shows a picture and a screen recording takes it: each pixel's luma with its 2x2 block's
/// chroma, and each block's chroma its top left pixel's.
fn through_rgb(frame: &Frame, shown: (f64, f64), captured: (f64, f64)) -> Frame {
    let mut out = frame.clone();
    for y in 0..frame.height {
        for x in 0..frame.width {
            let (cb, cr) = frame.chroma(x, y);
            let (ly, lu, lv) = from_rgb(rgb8(to_rgb((frame.luma(x, y), cb, cr), shown)), captured);
            out.y[(y * frame.width + x) as usize] = ly;
            if x % 2 == 0 && y % 2 == 0 {
                let at = ((y / 2) * (frame.width / 2) + x / 2) as usize;
                out.u[at] = lu;
                out.v[at] = lv;
            }
        }
    }
    out
}

#[test]
fn each_picture_reads_back_as_its_number_with_nothing_wrong() {
    for n in [0, 1, 2, 7, 8, 777, 8191, 16383] {
        let read = read(&picture(n, W, H), &Region::whole(&picture(n, W, H)));
        assert_eq!(
            read,
            Read {
                number: Some(n),
                faults: Vec::new()
            },
            "picture {n}"
        );
    }
    for (width, height) in [(1920, 1080), (642, 362), (64, 36)] {
        let frame = picture(1234, width, height);
        let read = read(&frame, &Region::whole(&frame));
        assert_eq!(read.number, Some(1234), "{width}x{height}");
        assert_eq!(read.faults, Vec::new(), "{width}x{height}");
    }
}

/// The frame number wraps at [`PERIOD`]: picture `n` is picture `n % PERIOD`'s.
#[test]
fn the_picture_of_a_number_past_the_period_is_its_remainder_s() {
    assert_eq!(picture(PERIOD + 5, W, H), picture(5, W, H));
}

/// At most four of the 32 flat cells change each frame, a cell's levels drawn again every eight
/// frames: a picture is mostly its reference's, and a stale cell shows.
#[test]
fn a_few_flat_cells_change_each_frame() {
    let mut all = 0;
    for n in 0..64u64 {
        let changed = (0..32)
            .filter(|&cell| content_cell(n, cell) != content_cell(n + 1, cell))
            .count();
        assert!(changed <= 4, "frame {n}: {changed} cells changed");
        all += changed;
    }
    assert!(all >= 200, "{all} changes in 64 frames");
}

#[test]
fn a_decode_of_every_frame_in_order_passes() {
    let (calls, verdict) = judged(Mode::File, None, Some(40), &pictures(0..40));
    assert!(verdict.pass, "{}", verdict.line);
    assert!(calls.iter().all(|c| c.faults.is_empty()));
    assert!(
        verdict.line.contains(": OK 40, faulty 0;"),
        "{}",
        verdict.line
    );
    assert!(
        verdict.line.ends_with("; numbers 0..39; PASS"),
        "{}",
        verdict.line
    );
}

/// A lossy decode's noise on its flat areas, up to 10 code values of luma and 8 of chroma, is no
/// fault.
#[test]
fn a_lossy_decode_s_noise_is_no_fault() {
    let frames: Vec<Frame> = pictures(0..24).iter().map(|f| noisy(f, 10, 8)).collect();
    let (_, verdict) = judged(Mode::File, None, Some(24), &frames);
    assert!(verdict.pass, "{}", verdict.line);
}

/// Numbers no frame showed are dropped, counted by their runs: two in the middle, and a decode
/// that ends short of its stream's length.
#[test]
fn dropped_frames_are_counted_by_their_runs() {
    let shown = (0..38u64).filter(|n| ![5, 6, 20].contains(n));
    let (calls, verdict) = judged(Mode::File, None, Some(40), &pictures(shown));
    assert!(
        calls.iter().all(|c| c.faults.is_empty()),
        "each picture right"
    );
    assert_eq!(verdict.count("DROPPED"), 3, "{}", verdict.line);
    assert!(
        verdict
            .line
            .contains("; 5 numbers dropped (5..6, 20, 38..39);"),
        "{}",
        verdict.line
    );
    assert!(!verdict.pass);
    let (_, verdict) = judged(Mode::File, None, None, &pictures(3..10));
    assert!(
        verdict.line.contains("3 numbers dropped (0..2)"),
        "{}",
        verdict.line
    );
}

#[test]
fn a_frame_shown_again_is_a_repeat() {
    let mut frames = pictures(0..10);
    frames.insert(5, picture(4, W, H));
    frames.insert(9, picture(2, W, H));
    let (calls, verdict) = judged(Mode::File, None, Some(10), &frames);
    assert_eq!(calls[5].faults, [Fault::Repeated]);
    assert_eq!(calls[9].faults, [Fault::OutOfOrder, Fault::Repeated]);
    assert_eq!(verdict.count("REPEAT"), 2, "{}", verdict.line);
    assert_eq!(verdict.count("DROPPED"), 0, "{}", verdict.line);
    assert!(!verdict.pass);
}

/// Two frames swapped: the later number first, then the earlier, out of order; none dropped.
#[test]
fn frames_out_of_order_are_called() {
    let mut frames = pictures(0..20);
    frames.swap(10, 11);
    let (calls, verdict) = judged(Mode::File, None, Some(20), &frames);
    assert_eq!(calls[11].faults, [Fault::OutOfOrder]);
    assert_eq!(verdict.count("OUT-OF-ORDER"), 1, "{}", verdict.line);
    assert_eq!(verdict.count("DROPPED"), 0, "{}", verdict.line);
    assert!(!verdict.pass);
}

/// A picture of zeros, as a surface no picture landed in decodes to, is green.
#[test]
fn a_picture_of_zeros_is_green() {
    let mut frames = pictures(0..6);
    frames[3] = Frame::filled(W, H, (0, 0, 0));
    let (calls, verdict) = judged(Mode::File, None, Some(6), &frames);
    assert_eq!(calls[3].faults, [Fault::Green]);
    assert_eq!(verdict.count("GREEN"), 1, "{}", verdict.line);
    assert_eq!(
        verdict.count("DROPPED"),
        1,
        "frame 3's number: {}",
        verdict.line
    );
}

/// A picture whose bottom rows are zeros is part green, and torn: its bottom band does not read.
#[test]
fn a_picture_partly_of_zeros_is_part_green_and_torn() {
    let mut frames = pictures(0..6);
    let zeros = Frame::filled(W, H, (0, 0, 0));
    frames[2] = rows_from(&frames[2], &zeros, H - 24, H);
    let (calls, verdict) = judged(Mode::File, None, Some(6), &frames);
    assert_eq!(calls[2].number, Some(2));
    assert!(
        matches!(calls[2].faults.as_slice(),
            [Fault::PartGreen(share), Fault::Torn([Some(2), Some(2), None])] if *share > 100),
        "{:?}",
        calls[2].faults
    );
    assert_eq!(verdict.count("PART-GREEN"), 1, "{}", verdict.line);
    assert_eq!(verdict.count("TORN"), 1, "{}", verdict.line);
}

/// A picture whose top half is one frame's and bottom half the frame before's is torn.
#[test]
fn a_picture_of_two_frames_is_torn() {
    let mut frames = pictures(0..30);
    frames[21] = rows_from(&frames[21], &frames[20], H / 2, H);
    let (calls, verdict) = judged(Mode::File, None, Some(30), &frames);
    let Fault::Torn(bands) = &calls[21].faults[0] else {
        panic!("{:?}", calls[21].faults);
    };
    assert_eq!((bands[0], bands[2]), (Some(21), Some(20)));
    assert_eq!(verdict.count("TORN"), 1, "{}", verdict.line);
}

/// A picture whose flat cells are an earlier frame's, as one built on a stale reference shows,
/// is wrong.
#[test]
fn stale_cells_are_wrong() {
    let mut frames = pictures(0..40);
    let (top, bottom) = (edge(2, ROWS, H), edge(3, ROWS, H));
    frames[30] = rows_from(&frames[30], &picture(14, W, H), top, bottom);
    let (calls, verdict) = judged(Mode::File, None, Some(40), &frames);
    assert_eq!(calls[30].number, Some(30));
    assert!(
        matches!(calls[30].faults.as_slice(), [Fault::Wrong { luma, .. }] if *luma > 0),
        "{:?}",
        calls[30].faults
    );
    assert_eq!(verdict.count("WRONG"), 1, "{}", verdict.line);
}

/// A picture whose Cb and Cr are swapped is wrong in its chroma alone.
#[test]
fn swapped_chroma_is_wrong() {
    let mut frames = pictures(0..12);
    let swapped = &mut frames[7];
    std::mem::swap(&mut swapped.u, &mut swapped.v);
    let (calls, verdict) = judged(Mode::File, None, Some(12), &frames);
    assert!(
        matches!(calls[7].faults.as_slice(), [Fault::Wrong { luma: 0, chroma, stripes: 0 }]
            if *chroma > 0),
        "{:?}",
        calls[7].faults
    );
    assert_eq!(verdict.count("WRONG"), 1, "{}", verdict.line);
}

/// [`CELL_COLOURS`] is every combination of the levels whose colour lies [`RGB_MARGIN`] or more
/// inside 8-bit RGB under both BT.709 and BT.601, in the levels' order, and no other.
#[test]
fn cell_colours_are_the_combinations_inside_rgb() {
    let mut inside = Vec::new();
    for y in LUMA_LEVELS {
        for cb in CHROMA_LEVELS {
            for cr in CHROMA_LEVELS {
                let fits = [BT709, BT601].iter().all(|&matrix| {
                    (to_rgb((y, cb, cr), matrix).iter())
                        .all(|&c| (RGB_MARGIN..=255.0 - RGB_MARGIN).contains(&c))
                });
                if fits {
                    inside.push((y, cb, cr));
                }
            }
        }
    }
    assert_eq!(inside, CELL_COLOURS.to_vec());
    let lumas: std::collections::BTreeSet<u8> = CELL_COLOURS.iter().map(|c| c.0).collect();
    assert_eq!(
        lumas.len(),
        LUMA_LEVELS.len(),
        "every luma level has a colour"
    );
}

/// Each cell colour comes back from 8-bit RGB within the judge's slack: shown and taken back by
/// one matrix, or by BT.709 and BT.601 one each way.
#[test]
fn each_cell_colour_comes_back_from_8_bit_rgb_within_slack() {
    for colour in CELL_COLOURS {
        for shown in [BT709, BT601] {
            for captured in [BT709, BT601] {
                let (y, cb, cr) = from_rgb(rgb8(to_rgb(colour, shown)), captured);
                assert!(
                    f64::from(y.abs_diff(colour.0)) <= LUMA_SLACK
                        && f64::from(cb.abs_diff(colour.1)) <= CHROMA_SLACK
                        && f64::from(cr.abs_diff(colour.2)) <= CHROMA_SLACK,
                    "{colour:?} shown by {shown:?}, taken back by {captured:?}: {:?}",
                    (y, cb, cr)
                );
            }
        }
    }
}

/// A stream shown in 8-bit RGB and taken back, by one matrix or by the two one each way, passes:
/// every picture reads as its number with nothing wrong.
#[test]
fn pictures_shown_in_rgb_and_taken_back_pass() {
    for (shown, captured) in [
        (BT709, BT709),
        (BT601, BT601),
        (BT601, BT709),
        (BT709, BT601),
    ] {
        let frames: Vec<Frame> = (pictures(0..48).iter())
            .map(|frame| through_rgb(frame, shown, captured))
            .collect();
        let (_, verdict) = judged(Mode::File, None, Some(48), &frames);
        assert!(
            verdict.pass,
            "shown by {shown:?}, taken back by {captured:?}: {}",
            verdict.line
        );
    }
}

/// A picture whose flat cells are an earlier frame's is still wrong once shown in RGB and taken
/// back: the colours' round trip leaves a stale cell showing.
#[test]
fn stale_cells_are_wrong_after_rgb() {
    let mut frames = pictures(0..40);
    let (top, bottom) = (edge(2, ROWS, H), edge(3, ROWS, H));
    frames[30] = rows_from(&frames[30], &picture(14, W, H), top, bottom);
    let frames: Vec<Frame> = (frames.iter())
        .map(|frame| through_rgb(frame, BT709, BT709))
        .collect();
    let (calls, verdict) = judged(Mode::File, None, Some(40), &frames);
    assert_eq!(calls[30].number, Some(30));
    assert!(
        matches!(calls[30].faults.as_slice(), [Fault::Wrong { .. }]),
        "{:?}",
        calls[30].faults
    );
    assert_eq!(verdict.count("WRONG"), 1, "{}", verdict.line);
}

/// A frame of no picture, all mid grey, does not read.
#[test]
fn a_frame_of_no_picture_is_unreadable() {
    let mut frames = pictures(0..5);
    frames.push(Frame::filled(W, H, (128, 128, 128)));
    let (calls, verdict) = judged(Mode::File, None, Some(5), &frames);
    assert_eq!(calls[5].faults, [Fault::Unreadable]);
    assert_eq!(verdict.count("UNREADABLE"), 1, "{}", verdict.line);
}

/// A recording of the playback: the picture scaled by 1.37 into a screen at an odd place, each
/// picture held two or three frames, the screen alone before and after. With the region given,
/// it passes: frames held, and those outside the stream, are no faults.
#[test]
fn a_recording_of_the_playback_passes_with_its_frames_held() {
    let region = Region {
        x: 101,
        y: 57,
        width: 438,
        height: 246,
    };
    let (sw, sh) = (640, 360);
    let mut frames = vec![on_screen(None, sw, sh, region); 3];
    for n in 0..20 {
        let shown = on_screen(Some(&picture(n, W, H)), sw, sh, region);
        for _ in 0..(2 + n % 2) {
            frames.push(shown.clone());
        }
    }
    frames.push(on_screen(None, sw, sh, region));
    let (_, verdict) = judged(Mode::Recording, Some(region), Some(20), &frames);
    assert!(verdict.pass, "{}", verdict.line);
    assert!(
        verdict
            .line
            .contains("; 30 frames held, 4 outside the stream, 0 loops;"),
        "{}",
        verdict.line
    );
    // The same as a file: each held frame a repeat.
    let (_, verdict) = judged(Mode::File, Some(region), Some(20), &frames);
    assert_eq!(verdict.count("REPEAT"), 30, "{}", verdict.line);
}

/// A recording's faults are a decode's: a picture shown late, out of order, one shown again
/// after others, out of order and repeated, and one of zeros; a picture shown again by the
/// frame after it is held.
#[test]
fn a_recording_s_faults_are_called() {
    let region = Region {
        x: 40,
        y: 30,
        width: 256,
        height: 144,
    };
    let order = [0, 0, 1, 1, 3, 3, 2, 4, 4, 1, 5, 5];
    let mut frames: Vec<Frame> = (order.iter())
        .map(|&n| on_screen(Some(&picture(n, W, H)), 400, 240, region))
        .collect();
    frames.insert(
        8,
        on_screen(Some(&Frame::filled(W, H, (0, 0, 0))), 400, 240, region),
    );
    // No length: the stream's six frames would take a step back from its last three to its
    // first three as a loop.
    let (_, verdict) = judged(Mode::Recording, Some(region), None, &frames);
    assert_eq!(verdict.count("OUT-OF-ORDER"), 2, "{}", verdict.line);
    assert_eq!(verdict.count("REPEAT"), 1, "{}", verdict.line);
    assert_eq!(verdict.count("GREEN"), 1, "{}", verdict.line);
    assert_eq!(verdict.count("DROPPED"), 0, "{}", verdict.line);
    assert!(!verdict.pass);
}

/// A recording that plays the stream again from its first frame after its last has looped,
/// which is no fault; one that wraps past [`PERIOD`] goes on.
#[test]
fn a_recording_that_loops_or_wraps_goes_on() {
    let region = Region::whole(&picture(0, W, H));
    let frames: Vec<Frame> = pictures((0..10).chain(0..10));
    let (_, verdict) = judged(Mode::Recording, Some(region), Some(10), &frames);
    assert!(verdict.pass, "{}", verdict.line);
    assert!(verdict.line.contains(", 1 loops;"), "{}", verdict.line);
    let frames = pictures(PERIOD - 3..PERIOD + 3);
    let (calls, verdict) = judged(Mode::Recording, Some(region), None, &frames);
    assert!(verdict.pass, "{}", verdict.line);
    let numbers: Vec<u64> = calls.iter().filter_map(|c| c.number).collect();
    assert_eq!(numbers, (PERIOD - 3..PERIOD + 3).collect::<Vec<_>>());
}

/// A frame's bytes go out and come back as `yuv420p` raw video holds them.
#[test]
fn a_frame_s_bytes_come_back_as_the_frame() {
    let frame = picture(9, W, H);
    assert_eq!(Frame::from_bytes(W, H, &frame.bytes()), Some(frame));
    assert_eq!(Frame::from_bytes(W, H, &[0; 10]), None);
}
