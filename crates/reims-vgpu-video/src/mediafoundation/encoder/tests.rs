//! The driver's encoder itself, on the first DXGI adapter: run on a Windows host, holding its GPU.

use std::ffi::c_void;
use std::ptr::null_mut;

use super::*;
use crate::codec::encode::{ColourDescription, FrameRate};
use crate::codec::fuzz_support::Accounting;
use crate::codec::h264::OutputOrder;
use crate::codec::h264::sps::Sps;
use crate::com::{Guid, Hresult, check, guid, system_function};
use crate::core::runtime::StdRuntime;
use crate::vaapi::{Display, Frame, H264Decoder, PlaneRows};

mod display;
mod pace;

/// The encoder's setting at its fastest.
const FASTEST: u32 = Speed::Fastest.setting();

/// The first DXGI adapter.
fn adapter() -> Com {
    const IID_IDXGI_FACTORY1: Guid = guid(
        0x770a_ae78,
        0xf26f,
        0x4dba,
        [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    );
    /// `IDXGIFactory1::EnumAdapters1`.
    const ENUM_ADAPTERS1: usize = 12;
    type Create = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> Hresult;
    type Enum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult;
    // SAFETY: the function its name exports, and a method at its index, each of its signature in
    // the SDK's headers.
    unsafe {
        let create = system_function("dxgi.dll", c"CreateDXGIFactory1").unwrap();
        let create = std::mem::transmute::<std::ptr::NonNull<c_void>, Create>(create);
        let mut out = null_mut();
        let result = create(&IID_IDXGI_FACTORY1, &mut out);
        let factory = Com::made("CreateDXGIFactory1", result, out).unwrap();
        let mut out = null_mut();
        let result = factory.method::<Enum>(ENUM_ADAPTERS1)(factory.raw(), 0, &mut out);
        Com::made("EnumAdapters1", result, out).unwrap()
    }
}

/// The LUID of the first DXGI adapter, as Vulkan answers a device's.
fn first_adapter() -> [u8; 8] {
    // `IDXGIAdapter::GetDesc`, whose `DXGI_ADAPTER_DESC` is 304 bytes with its `AdapterLuid` at
    // 296.
    const GET_DESC: usize = 8;
    #[repr(C, align(8))]
    struct Desc([u8; 304]);
    type GetDesc = unsafe extern "system" fn(*mut c_void, *mut Desc) -> Hresult;
    let mut desc = Desc([0; 304]);
    let adapter = adapter();
    // SAFETY: a method at its index and of its signature in the SDK's headers.
    let result = unsafe { adapter.method::<GetDesc>(GET_DESC)(adapter.raw(), &mut desc) };
    check("GetDesc", result).unwrap();
    desc.0[296..].try_into().unwrap()
}

fn runtime() -> Arc<dyn Runtime> {
    StdRuntime::shared()
}

/// Settings of `size` whose key frames are the ones asked alone, as the guest's are.
fn settings(profile: Profile, [width, height]: [u32; 2]) -> EncoderSettings {
    let mut settings = EncoderSettings::new(profile, width, height);
    settings.key_frame_interval = None;
    settings
}

/// The driver's encoder is one a guest is told of, in every profile the guest's driver asks and up
/// to 1080p at least, and codes the smallest and the largest picture it said it takes in each; an
/// adapter there is not has none.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder: run on the Windows host"]
fn the_driver_s_encoder_does_what_a_guest_asks() {
    let runtime = runtime();
    let started = runtime.now();
    let found = support(first_adapter(), &runtime).expect("an encoder");
    eprintln!(
        "mediafoundation: {found:?}, tried in {:.0} ms",
        runtime.elapsed_since(started).as_secs_f64() * 1e3
    );
    assert_eq!(found.profiles.len(), 3);
    assert!(found.max_size[0] >= 1920 && found.max_size[1] >= 1088);
    assert!(support([0xee; 8], &runtime).is_err());
    let mut out = Vec::new();
    for profile in found.profiles {
        for size in [found.min_size, found.max_size] {
            let settings = settings(profile, size);
            let mut encoder = Encoder::new(
                first_adapter(),
                &settings,
                Layers::One,
                Speed::Fastest,
                &runtime,
            )
            .unwrap_or_else(|why| panic!("{profile:?} {size:?}: {why}"));
            let source = TrialPicture::new(size[0], size[1]);
            for i in 0..2 {
                out.clear();
                let picture = encoder
                    .encode(source.planes(), 30, false, &mut out)
                    .unwrap_or_else(|why| panic!("{profile:?} {size:?} picture {i}: {why}"));
                assert_eq!((picture.idr, picture.qp), (i == 0, 30));
            }
            let sps = encoder.stream.sps().expect("an SPS");
            assert_eq!(sps.profile_idc, profile.profile_idc(), "{size:?}");
            assert_eq!(sps.crop_rect(), (0, 0, size[0], size[1]), "{profile:?}");
        }
    }
}

/// What the parts of the trial take: printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_start() {
    let runtime = runtime();
    let settings = settings(Profile::H264High, TRIED_SIZE);
    for _ in 0..3 {
        let mut last = runtime.now();
        let mut parts = Vec::new();
        let mut at = |what: &str| {
            let took = runtime.elapsed_since(last).as_secs_f64() * 1e3;
            parts.push(format!("{what} {took:.1}"));
            last = runtime.now();
        };
        let api = Api::get().unwrap();
        at("the libraries");
        let encoders = api.h264_encoders(first_adapter()).unwrap();
        at("the list");
        let mut encoder = Encoder::of(api, &encoders[0], &settings, &runtime).unwrap();
        at("the encoder");
        let taken = WIDEST.map(|size| encoder.takes(Profile::H264High, size));
        at("five sizes asked");
        encoder.configure(&settings, Layers::One, FASTEST).unwrap();
        at("its settings");
        let mut source = TrialPicture::new(TRIED_SIZE[0], TRIED_SIZE[1]);
        let mut out = Vec::new();
        for picture in ["the first", "the second", "the third"] {
            source.draw(picture.len());
            at("a picture drawn");
            encoder
                .encode(source.planes(), 30, false, &mut out)
                .unwrap();
            at(picture);
        }
        drop(encoder);
        at("its end");
        let parts = parts.join(", ");
        eprintln!("mediafoundation: the start, in ms: {parts}; sizes taken {taken:?}");
    }
}

/// A stream's pictures decode to its sources, at sizes that crop as well, each with the QP asked;
/// its SPS says the size, and the colours of the settings.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder and vaon12: run on the Windows host"]
fn what_it_codes_decodes_to_its_source() {
    let runtime = runtime();
    let adapter = first_adapter();
    let display = Display::open_adapter(Some(adapter), Arc::clone(&runtime)).expect("a VA display");
    for profile in [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
    ] {
        for size in [[640, 480], [854, 480], [1366, 768], [1920, 1080]] {
            let mut settings = settings(profile, size);
            settings.colour = Some(ColourDescription {
                primaries: 1,
                transfer: 1,
                matrix: 6,
            });
            let mut encoder =
                Encoder::new(adapter, &settings, Layers::One, Speed::Fastest, &runtime)
                    .expect("an encoder");
            let mut decoder = H264Decoder::new_annex_b(&display);
            let mut source = TrialPicture::new(size[0], size[1]);
            let mut decoded = 0;
            let mut check = |frames: Vec<Frame>| {
                for frame in frames {
                    let mut want = TrialPicture::new(size[0], size[1]);
                    want.draw(decoded);
                    let error = mean_error(&frame, &want);
                    assert!(
                        error < 6.0,
                        "{profile:?} {size:?} picture {decoded}: a mean error of {error:.2}"
                    );
                    decoded += 1;
                }
            };
            for i in 0..12 {
                source.draw(i);
                let mut out = Vec::new();
                let qp = [22, 28, 25][i % 3];
                let picture = encoder
                    .encode(source.planes(), qp, i == 7, &mut out)
                    .expect("a picture");
                assert_eq!((picture.idr, picture.qp), (i % 7 == 0, i32::from(qp)));
                if i == 0 {
                    let first = crate::codec::h264::nal::AnnexB::new(&out).next().unwrap();
                    let sps = Sps::parse(first).expect("an SPS first");
                    assert_eq!(sps.crop_rect(), (0, 0, size[0], size[1]));
                    assert_eq!(sps.vui.unwrap().colour_description, Some((1, 1, 6)));
                }
                check(decoder.decode(&out, i as u64).expect("a decode"));
            }
            check(decoder.flush().expect("the flush"));
            assert_eq!(decoded, 12, "{profile:?} {size:?}");
        }
    }
}

/// A level too low for the stream's size or rate is the encoder's to pick: it codes, and its SPS
/// says one that holds the stream. One that holds it is taken.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder: run on the Windows host"]
fn a_level_asked_too_low_is_one_that_holds_the_stream() {
    for (size, fps, asked, least, most) in [
        ([1920, 1080], 30, 41, 41, 41),
        ([1920, 1080], 60, 40, 42, 62),
        ([1920, 1080], 30, 31, 40, 62),
        ([1280, 720], 30, 21, 31, 62),
    ] {
        let mut settings = settings(Profile::H264High, size);
        settings.frame_rate = FrameRate::new(fps, 1);
        settings.level = Some(asked);
        let mut encoder = Encoder::new(
            first_adapter(),
            &settings,
            Layers::One,
            Speed::Fastest,
            &runtime(),
        )
        .unwrap_or_else(|why| panic!("{size:?} at {asked}: {why}"));
        let source = TrialPicture::new(size[0], size[1]);
        (encoder.encode(source.planes(), 30, false, &mut Vec::new()))
            .unwrap_or_else(|why| panic!("{size:?} at {asked}: {why}"));
        let level = encoder.stream.sps().expect("an SPS").level_idc;
        eprintln!("mediafoundation: {size:?} at {fps} frames a second, asked {asked}: {level}");
        assert!((least..=most).contains(&level), "{size:?} {asked}: {level}");
    }
}

/// Pictures coded ahead of their places in display order decode in that order, each to its source,
/// past a key frame too, in every profile a guest asks.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder and vaon12: run on the Windows host"]
fn pictures_coded_out_of_order_decode_at_their_places() {
    let runtime = runtime();
    let adapter = first_adapter();
    let display = Display::open_adapter(Some(adapter), Arc::clone(&runtime)).expect("a VA display");
    for profile in [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
    ] {
        for size in [[854, 480], [1280, 720], [1920, 1080]] {
            let mut settings = settings(profile, size);
            settings.coding_order = true;
            let mut encoder =
                Encoder::new(adapter, &settings, Layers::One, Speed::Balanced, &runtime)
                    .expect("an encoder");
            let mut decoder = H264Decoder::new_annex_b(&display);
            decoder.set_output_order(OutputOrder::Display);
            let mut source = TrialPicture::new(size[0], size[1]);
            let mut frames = Vec::new();
            for (i, place) in [0, 2, 1, 4, 3, 6, 5, 7, 9, 8, 11, 10]
                .into_iter()
                .enumerate()
            {
                source.draw(place);
                let mut out = Vec::new();
                let key = place == 7;
                let picture = encoder
                    .encode_at(place as u64, source.planes(), 26, key, &mut out)
                    .unwrap_or_else(|why| panic!("{profile:?} {size:?} place {place}: {why}"));
                assert_eq!(
                    picture.idr,
                    i == 0 || key,
                    "{profile:?} {size:?} place {place}"
                );
                frames.extend(decoder.decode(&out, i as u64).expect("a decode"));
            }
            frames.extend(decoder.flush().expect("the flush"));
            assert_eq!(frames.len(), 12, "{profile:?} {size:?}");
            for (place, frame) in frames.iter().enumerate() {
                source.draw(place);
                let error = mean_error(frame, &source);
                assert!(
                    error < 6.0,
                    "{profile:?} {size:?} place {place}: a mean error of {error:.2}"
                );
            }
        }
    }
}

/// With two layers every other picture from an IDR picture on is one no other predicts from, and
/// the others alone decode to their sources, as a receiver on a slow link gets them.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder and vaon12: run on the Windows host"]
fn two_layers_decode_without_every_other_picture() {
    let runtime = runtime();
    let adapter = first_adapter();
    let display = Display::open_adapter(Some(adapter), Arc::clone(&runtime)).expect("a VA display");
    for profile in [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
    ] {
        for size in [[640, 480], [1280, 720], [1920, 1080]] {
            let settings = settings(profile, size);
            let mut encoder =
                Encoder::new(adapter, &settings, Layers::Two, Speed::Fastest, &runtime)
                    .unwrap_or_else(|why| panic!("{profile:?} {size:?}: {why}"));
            let mut source = TrialPicture::new(size[0], size[1]);
            let mut units = Vec::new();
            for i in 0..14 {
                source.draw(i);
                let mut out = Vec::new();
                let picture = encoder
                    .encode(source.planes(), 26, i == 8, &mut out)
                    .unwrap_or_else(|why| panic!("{profile:?} {size:?} picture {i}: {why}"));
                let want = Picture {
                    idr: i % 8 == 0,
                    reference: i % 2 == 0,
                    qp: 26,
                };
                assert_eq!(picture, want, "{profile:?} {size:?} picture {i}");
                units.push(out);
            }
            for step in [1, 2] {
                let mut decoder = H264Decoder::new_annex_b(&display);
                let mut frames = Vec::new();
                for (i, unit) in units.iter().enumerate().step_by(step) {
                    frames.extend(decoder.decode(unit, i as u64).expect("a decode"));
                }
                frames.extend(decoder.flush().expect("the flush"));
                assert_eq!(
                    frames.len(),
                    units.len().div_ceil(step),
                    "{profile:?} {size:?}"
                );
                for (n, frame) in frames.iter().enumerate() {
                    source.draw(n * step);
                    let error = mean_error(frame, &source);
                    assert!(
                        error < 6.0,
                        "{profile:?} {size:?} picture {} of every {step}: a mean error of \
                         {error:.2}",
                        n * step
                    );
                }
            }
        }
    }
}

/// An encoder of two layers goes on from another's first picture: the first's stream and then the
/// second's decode to their sources, with every other picture and without. It does not go on from
/// a stream past its first picture.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder and vaon12: run on the Windows host"]
fn two_layers_go_on_from_one_s_first_picture() {
    let runtime = runtime();
    let adapter = first_adapter();
    let display = Display::open_adapter(Some(adapter), Arc::clone(&runtime)).expect("a VA display");
    for size in [[640, 480], [854, 480], [1280, 720], [1920, 1080]] {
        let settings = settings(Profile::H264High, size);
        let make = |layers| {
            Encoder::new(adapter, &settings, layers, Speed::Fastest, &runtime).expect("an encoder")
        };
        let mut one = make(Layers::One);
        let mut source = TrialPicture::new(size[0], size[1]);
        source.draw(0);
        let mut units = vec![Vec::new()];
        one.encode(source.planes(), 24, false, &mut units[0])
            .expect("a picture");
        let mut two = make(Layers::Two);
        two.go_on_from(&one, &units[0])
            .unwrap_or_else(|why| panic!("{size:?}: {why}"));
        for i in 1..12 {
            source.draw(i);
            assert_eq!(two.next_is_reference(), i % 2 == 0, "{size:?} picture {i}");
            let mut out = Vec::new();
            let picture = two
                .encode(source.planes(), 27, false, &mut out)
                .expect("a picture");
            assert_eq!(picture.reference, i % 2 == 0, "{size:?} picture {i}");
            units.push(out);
        }
        for step in [1, 2] {
            let mut decoder = H264Decoder::new_annex_b(&display);
            let mut frames = Vec::new();
            for (i, unit) in units.iter().enumerate().step_by(step) {
                frames.extend(decoder.decode(unit, i as u64).expect("a decode"));
            }
            frames.extend(decoder.flush().expect("the flush"));
            assert_eq!(frames.len(), units.len().div_ceil(step), "{size:?}");
            for (n, frame) in frames.iter().enumerate() {
                source.draw(n * step);
                let error = mean_error(frame, &source);
                assert!(error < 6.0, "{size:?} picture {}: {error:.2}", n * step);
            }
        }
        let mut out = Vec::new();
        one.encode(source.planes(), 24, false, &mut out)
            .expect("a picture");
        assert!(make(Layers::Two).go_on_from(&one, &out).is_err());
    }
}

/// The pictures past the first that took over 50 ms, each with where its time went.
#[derive(Default)]
struct Slow(Vec<String>);

impl Slow {
    fn add(&mut self, i: usize, encoder: &Encoder) {
        let last = &encoder.times.last;
        if i > 0 && last.total() > Duration::from_millis(50) {
            let (question, pause) = (last.question, last.pause);
            self.0.push(format!(
                "{i}: {last}, {} polls, one of {question:.1?}, a pause of {pause:.1?}",
                last.polls
            ));
        }
    }

    fn print(&self, name: &str) {
        eprintln!(
            "mediafoundation: slow pictures of {name}: {} [{}]",
            self.0.len(),
            self.0.join("; ")
        );
    }
}

/// The QP each picture of two layers comes out at, and how near its source it is, where the QP
/// asked changes from picture to picture, where it stays and where it steps, with each layer's QP
/// set for it and with no layer selected: printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_qps_of_two_layers() {
    let runtime = runtime();
    let adapter = first_adapter();
    let display = Display::open_adapter(Some(adapter), Arc::clone(&runtime)).expect("a VA display");
    let size = [1280, 720];
    let settings = settings(Profile::H264High, size);
    for (selects, asked) in [true, false].into_iter().flat_map(|selects| {
        [
            [20, 32, 44, 26, 38, 23, 47, 30, 30, 30, 21, 40],
            [28; 12],
            [24, 24, 24, 24, 36, 36, 36, 36, 24, 24, 24, 24],
        ]
        .map(|asked| (selects, asked))
    }) {
        let mut encoder = Encoder::new(adapter, &settings, Layers::Two, Speed::Fastest, &runtime)
            .expect("an encoder");
        let accepted = encoder.selects;
        encoder.selects &= selects;
        let mut decoder = H264Decoder::new_annex_b(&display);
        let mut source = TrialPicture::new(size[0], size[1]);
        let (mut said, mut frames) = (Vec::new(), Vec::new());
        let mut slow = Slow::default();
        for (i, qp) in asked.into_iter().enumerate() {
            source.draw(i);
            let mut out = Vec::new();
            let picture = encoder
                .encode(source.planes(), qp, false, &mut out)
                .expect("a picture");
            slow.add(i, &encoder);
            let layer = u8::from(!picture.reference);
            said.push(format!("{layer}/{qp}:{} {}", picture.qp, out.len()));
            frames.extend(decoder.decode(&out, i as u64).expect("a decode"));
        }
        frames.extend(decoder.flush().expect("the flush"));
        for (i, frame) in frames.iter().enumerate() {
            source.draw(i);
            said[i].push_str(&format!(" ({:.2})", mean_error(frame, &source)));
        }
        let said = said.join(", ");
        eprintln!(
            "mediafoundation: two layers' QPs, a layer selected {selects} (taken {accepted}), \
             layer/asked:came bytes (error): {said}"
        );
        slow.print("these");
    }
}

/// What the pictures of one layer and of two take, in bytes and in time, whether the first picture
/// is the same in both, and what a key frame asked at a picture no other predicts from does:
/// printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_two_layers_beside_one() {
    let runtime = runtime();
    for size in [[1280, 720], [1920, 1080]] {
        let settings = settings(Profile::H264High, size);
        let mut firsts = Vec::new();
        for (layers, moves) in [
            (Layers::One, 1),
            (Layers::Two, 1),
            (Layers::One, 0),
            (Layers::Two, 0),
        ] {
            let started = runtime.now();
            let mut encoder =
                Encoder::new(first_adapter(), &settings, layers, Speed::Fastest, &runtime)
                    .expect("an encoder");
            let mut source = TrialPicture::new(size[0], size[1]);
            let mut said = Vec::new();
            let mut slow = Slow::default();
            for i in 0..24 {
                source.draw(i * moves);
                let mut out = Vec::new();
                let at = runtime.now();
                let picture = encoder.encode(source.planes(), 28, i == 14, &mut out);
                let took = runtime.elapsed_since(at).as_secs_f64() * 1e3;
                let Picture { idr, reference, .. } = picture.expect("a picture");
                slow.add(i, &encoder);
                let mark = match (idr, reference) {
                    (true, _) => "I",
                    (false, true) => "P",
                    (false, false) => "p",
                };
                said.push(format!("{mark}{} {took:.1}", out.len()));
                if i == 0 {
                    let first = runtime.elapsed_since(started).as_secs_f64() * 1e3;
                    said.push(format!("(the first after {first:.1} ms)"));
                    firsts.push(out);
                }
            }
            let mut late = "one layer".to_owned();
            if layers == Layers::Two {
                let mut out = Vec::new();
                let asked = encoder.encode(source.planes(), 28, false, &mut out);
                let key = encoder.encode(source.planes(), 28, true, &mut out);
                late = format!("{asked:?}, then a key frame asked {key:?}");
            }
            eprintln!(
                "mediafoundation: layers {size:?} {layers:?} moving {moves}: {}; {late}",
                said.join(", ")
            );
            slow.print(&format!("{size:?} {layers:?} moving {moves}"));
        }
        eprintln!(
            "mediafoundation: layers {size:?}: the first picture is the same in one and two: {}, \
             {}; in one twice: {}; the sets {:x?} and {:x?}",
            firsts[0] == firsts[1],
            firsts[2] == firsts[3],
            firsts[0] == firsts[2],
            &firsts[0][..64],
            &firsts[1][..64]
        );
    }
}

/// The mean difference of `frame`'s luma from `want`'s.
fn mean_error(frame: &Frame, want: &TrialPicture) -> f64 {
    let (row, rows) = (want.width, want.height);
    assert_eq!(
        (frame.width() as usize, frame.height() as usize),
        (row, rows)
    );
    let mut got = vec![0u8; row * rows * 3 / 2];
    let (luma, chroma) = got.split_at_mut(row * rows);
    let plane = |bytes, rows| PlaneRows {
        bytes,
        bytes_per_row: row,
        rows,
        row_bytes: row,
    };
    let back = frame.read_back().expect("a read back");
    back.copy_into(plane(luma, rows), plane(chroma, rows / 2))
        .expect("its copy");
    let apart: u64 = (luma.iter().zip(&want.bytes))
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    apart as f64 / luma.len() as f64
}

/// No key frame comes that was not asked, past any interval an encoder has of its own; and the
/// host makes forty others after it, one at a time, so none let go of holds the driver's.
#[test]
#[ignore = "needs a GPU driver's H.264 encoder: run on the Windows host"]
fn no_key_frame_comes_unasked_and_encoders_come_and_go() {
    let runtime = runtime();
    let adapter = first_adapter();
    let settings = settings(Profile::H264High, [320, 240]);
    let mut source = TrialPicture::new(320, 240);
    let mut encoder = Encoder::new(adapter, &settings, Layers::One, Speed::Fastest, &runtime)
        .expect("an encoder");
    let mut out = Vec::new();
    for i in 0..1500 {
        source.draw(i % 64);
        out.clear();
        let picture = encoder
            .encode(source.planes(), 30, i == 1200, &mut out)
            .expect("a picture");
        assert_eq!(picture.idr, i % 1200 == 0, "picture {i}");
    }
    drop(encoder);
    for i in 0..40 {
        let mut encoder = Encoder::new(adapter, &settings, Layers::One, Speed::Fastest, &runtime)
            .unwrap_or_else(|why| panic!("encoder {i}: {why}"));
        out.clear();
        encoder
            .encode(source.planes(), 30, false, &mut out)
            .unwrap_or_else(|why| panic!("encoder {i}: {why}"));
    }
}

/// What a picture takes at sizes a guest codes, from its planes in memory to its access unit, and
/// of the process's CPU time: printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_sizes() {
    const PICTURES: usize = 60;
    let runtime = runtime();
    for [width, height] in [
        [1920, 1080],
        [1920, 1088],
        [1088, 1920],
        [1080, 1920],
        [1152, 1920],
        [1280, 720],
        [1296, 720],
        [1288, 720],
        [720, 1280],
        [768, 1280],
        [854, 480],
        [864, 480],
        [896, 480],
        [1366, 768],
        [2560, 1440],
        [1440, 2560],
    ] {
        let settings = settings(Profile::H264High, [width, height]);
        let sources: Vec<TrialPicture> = (0..8)
            .map(|i| {
                let mut source = TrialPicture::new(width, height);
                source.draw(i);
                source
            })
            .collect();
        let mut encoder = Encoder::new(
            first_adapter(),
            &settings,
            Layers::One,
            Speed::Fastest,
            &runtime,
        )
        .expect("an encoder");
        let mut out = Vec::new();
        let mut took = Vec::new();
        let mut used = Duration::ZERO;
        for i in 0..PICTURES + 20 {
            if i == 20 {
                took.clear();
                used = Accounting::Process.cpu_time();
            }
            out.clear();
            let start = runtime.now();
            let qp = 24 + (i % 8) as u8;
            encoder
                .encode(sources[i % 8].planes(), qp, false, &mut out)
                .unwrap_or_else(|why| panic!("{width}x{height} picture {i}: {why}"));
            took.push(runtime.elapsed_since(start).as_secs_f64() * 1e3);
        }
        let used = (Accounting::Process.cpu_time() - used).as_secs_f64() * 1e3;
        let mean = took.iter().sum::<f64>() / PICTURES as f64;
        took.sort_by(f64::total_cmp);
        eprintln!(
            "mediafoundation: {width}x{height}: {mean:.2} ms a picture, the quickest {:.2}, the \
             median {:.2}, the longest {:.2}; {:.2} ms each of the CPU's time",
            took[0],
            took[PICTURES / 2],
            took[PICTURES - 1],
            used / PICTURES as f64
        );
    }
}

/// Where a picture's time goes, by stage, at each of the encoder's speeds, with samples made for
/// each picture and with ones kept, and after an idle as a guest leaves; and the bytes and the
/// quality at each speed: printed, for the arm's docs.
#[test]
#[ignore = "a measurement on the Windows host's GPU"]
fn measure_the_stages() {
    const PICTURES: usize = 60;
    let runtime = runtime();
    let ms = |from| runtime.elapsed_since(from).as_secs_f64() * 1e3;
    let api = Api::get().unwrap();
    let make = |size, speed| {
        // Listed anew, as an activation object answers the encoder it made before, shut down.
        let encoders = api.h264_encoders(first_adapter()).unwrap();
        let settings = settings(Profile::H264High, size);
        let mut encoder = Encoder::of(api, &encoders[0], &settings, &runtime).unwrap();
        encoder.configure(&settings, Layers::One, speed).unwrap();
        encoder
    };
    // `timeBeginPeriod` and `timeEndPeriod`, whose timers QEMU's process runs at 1 ms.
    let period = |name| {
        let found = system_function("winmm.dll", name).unwrap();
        // SAFETY: both functions take a period in milliseconds and answer an error code.
        unsafe {
            std::mem::transmute::<std::ptr::NonNull<c_void>, unsafe extern "system" fn(u32) -> u32>(
                found,
            )
        }
    };
    // The size, the speed, whether samples are kept, the idle in ms before each picture, whether
    // each picture has the same QP, and whether the process's timers run at 1 ms.
    for (size, speed, kept, idle, one_qp, quick) in [
        ([1920, 1080], FASTEST, false, 0, false, true),
        ([1920, 1080], FASTEST, true, 0, false, true),
        ([1920, 1080], FASTEST, true, 0, false, false),
        ([1920, 1080], FASTEST, true, 4, false, true),
        ([1920, 1080], FASTEST, true, 0, true, true),
        ([1920, 1080], 50, true, 0, false, true),
        ([1920, 1080], 100, true, 0, false, true),
        ([1920, 1080], FASTEST, false, 0, false, true),
        ([1920, 1080], FASTEST, true, 0, false, true),
        ([1280, 720], FASTEST, true, 0, false, true),
        ([1280, 720], 50, true, 0, false, true),
        ([1080, 1920], FASTEST, true, 0, false, true),
        ([1080, 1920], 50, true, 0, false, true),
        ([1088, 1920], FASTEST, true, 0, false, true),
    ] {
        if quick {
            // SAFETY: as above; undone below.
            unsafe { period(c"timeBeginPeriod")(1) };
        }
        let sources: Vec<TrialPicture> = (0..8)
            .map(|i| {
                let mut source = TrialPicture::new(size[0], size[1]);
                source.draw(i);
                source
            })
            .collect();
        let mut encoder = make(size, speed);
        // The copy in, the wait for its asking, the call that gives it, the wait for its access
        // unit, and that read out.
        let mut stages = [0.0f64; 5];
        let mut each = Vec::new();
        let mut out = Vec::new();
        for i in 0..PICTURES + 20 {
            if i == 20 {
                stages = [0.0; 5];
                each.clear();
            }
            if idle > 0 {
                runtime.sleep_until(runtime.now().saturating_add(Duration::from_millis(idle)));
            }
            out.clear();
            let at = runtime.now();
            let sample = encoder.sample(sources[i % 8].planes()).unwrap();
            stages[0] += ms(at);
            let at = runtime.now();
            assert!(encoder.wait(|encoder| encoder.asked > 0).unwrap());
            stages[1] += ms(at);
            let at = runtime.now();
            let qp = if one_qp { 28 } else { 24 + (i % 8) as u8 };
            encoder.give(&sample.sample, qp, false).unwrap();
            stages[2] += ms(at);
            let at = runtime.now();
            assert!(encoder.wait(|encoder| encoder.ready > 0).unwrap());
            stages[3] += ms(at);
            each.push(ms(at));
            let at = runtime.now();
            encoder.take(0, &mut out).unwrap();
            stages[4] += ms(at);
            if kept {
                encoder.keep(sample);
            }
        }
        if quick {
            // SAFETY: as above.
            unsafe { period(c"timeEndPeriod")(1) };
        }
        let [copy, asked, given, coded, read] = stages.map(|all| all / PICTURES as f64);
        each.sort_by(f64::total_cmp);
        let spread = [0, 15, 30, 45, 59]
            .map(|i| format!("{:.1}", each[i]))
            .join(" ");
        let made = encoder.times.samples;
        eprintln!(
            "mediafoundation: stages {size:?} speed {speed} samples kept {kept} ({made} \
             made) idle {idle} ms, one QP {one_qp}, quick timers {quick}: {:.2} ms: the copy in {copy:.2}, \
             its asking {asked:.2}, given {given:.2}, coded {coded:.2} ({spread}), read out \
             {read:.2}",
            copy + asked + given + coded + read
        );
    }
    let display =
        Display::open_adapter(Some(first_adapter()), Arc::clone(&runtime)).expect("a VA display");
    for speed in [FASTEST, 50, 100] {
        for qp in [24, 32, 40] {
            let size = [1280, 720];
            let mut encoder = make(size, speed);
            let mut decoder = H264Decoder::new_annex_b(&display);
            let mut source = TrialPicture::new(size[0], size[1]);
            let (mut bytes, mut streams) = (0, Vec::new());
            for i in 0..30 {
                source.draw(i);
                let mut out = Vec::new();
                encoder
                    .encode(source.planes(), qp, false, &mut out)
                    .unwrap();
                bytes += out.len();
                streams.push(out);
            }
            drop(encoder);
            let mut frames = Vec::new();
            for (i, out) in streams.iter().enumerate() {
                frames.extend(decoder.decode(out, i as u64).unwrap());
            }
            frames.extend(decoder.flush().unwrap());
            let mut error = 0.0;
            for (i, frame) in frames.iter().enumerate() {
                source.draw(i);
                error += mean_error(frame, &source);
            }
            eprintln!(
                "mediafoundation: speed {speed} qp {qp}: {} bytes a picture, a mean error of \
                 {:.3} over {} pictures",
                bytes / 30,
                error / frames.len() as f64,
                frames.len()
            );
        }
    }
}
