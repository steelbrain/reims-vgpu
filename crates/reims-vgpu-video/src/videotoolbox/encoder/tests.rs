use std::time::Duration;

use super::*;
use crate::codec::encode::{ColourDescription, EncoderSettings, Entropy};
use crate::codec::h264::avcc;
use crate::codec::h264::nal::LengthPrefixed;
use crate::codec::h264::sps::Sps;
use crate::codec::hevc::hvcc;
use crate::core::runtime::StdRuntime;
use crate::paravirt::encoder::TICKS_PER_SECOND;
use crate::videotoolbox::{Decoder, Destination};

/// A guest's configuration of `profile` at `width` by `height` with nothing set: the paravirtual
/// session's defaults, on its clock.
fn config(profile: Profile, width: u32, height: u32) -> EncoderConfig {
    let mut settings = EncoderSettings::new(profile, width, height);
    settings.timescale = TICKS_PER_SECOND;
    EncoderConfig {
        settings,
        quality: None,
    }
}

/// A session with nothing set is made at its profile's `AutoLevel`, reordering and holding back
/// no frame, at the session's default rate (5 Mbit/s on average), 30 frames a second, a key frame
/// every 60 frames and no limit in time.
#[test]
fn a_session_with_nothing_set_is_made_at_auto_level_and_the_default_rate() {
    let properties = properties_of(&config(Profile::H264High, 1280, 720));
    assert_eq!(
        properties,
        vec![
            (Key::ProfileLevel, Value::Text("H264_High_AutoLevel".into())),
            (Key::AllowFrameReordering, Value::Flag(false)),
            (Key::MaxFrameDelayCount, Value::Integer(0)),
            (Key::AverageBitRate, Value::Integer(5_000_000)),
            (Key::ExpectedFrameRate, Value::Real(30.0)),
            (Key::MaxKeyFrameInterval, Value::Integer(60)),
            (Key::MaxKeyFrameIntervalDuration, Value::Real(0.0)),
        ]
    );
}

/// A `Quality` with no `DataRateLimits`, which the session makes a constant QP of, is given back
/// as that `Quality` alone.
#[test]
fn a_quality_alone_is_given_as_quality() {
    let mut config = config(Profile::HevcMain, 1280, 720);
    config.settings.rate_control = RateControl::ConstantQp {
        intra: 30,
        predicted: 30,
        bidirectional: 30,
    };
    config.quality = Some(0.7);
    assert_eq!(
        rate_properties(&config),
        vec![(Key::Quality, Value::Real(f64::from(0.7f32)))]
    );
}

/// `DataRateLimits` the guest held the stream to are given back as one pair: the peak's bytes
/// over the window, and the window in seconds, after the average; a `Quality` beside them goes
/// too.
#[test]
fn data_rate_limits_are_given_back_as_the_peak_over_its_window() {
    let mut config = config(Profile::H264Main, 1280, 720);
    config.settings.rate_control = RateControl::VariableBitRate {
        average_bits_per_second: 2_000_000,
        peak_bits_per_second: 4_000_000,
    };
    config.settings.buffer_milliseconds = 1500;
    config.settings.set_hard_limit(true);
    config.quality = Some(0.5);
    assert_eq!(
        rate_properties(&config),
        vec![
            (Key::AverageBitRate, Value::Integer(2_000_000)),
            (
                Key::DataRateLimits,
                Value::Limit {
                    bytes: 750_000.0,
                    seconds: 1.5
                }
            ),
            (Key::Quality, Value::Real(0.5)),
        ]
    );
}

/// A level, an entropy coder and colour are named as the guest's own properties name them:
/// `H264_Main_4_1`, `CAVLC`, and each colour code point the guest set, none for an unspecified
/// one.
#[test]
fn a_level_an_entropy_coder_and_colour_are_named_as_the_guest_names_them() {
    let mut config = config(Profile::H264Main, 1920, 1080);
    config.settings.level = Some(41);
    config.settings.entropy = Some(Entropy::Cavlc);
    config.settings.colour = Some(ColourDescription {
        primaries: 9,
        transfer: 2,
        matrix: 9,
    });
    let properties = properties_of(&config);
    let named = |key| {
        (properties.iter())
            .find(|(k, _)| *k == key)
            .map(|(_, value)| value.clone())
    };
    assert_eq!(
        named(Key::ProfileLevel),
        Some(Value::Text("H264_Main_4_1".into()))
    );
    assert_eq!(
        named(Key::H264EntropyMode),
        Some(Value::Text("CAVLC".into()))
    );
    assert_eq!(
        named(Key::ColorPrimaries),
        Some(Value::Text("ITU_R_2020".into()))
    );
    assert_eq!(named(Key::TransferFunction), None);
    assert_eq!(
        named(Key::YCbCrMatrix),
        Some(Value::Text("ITU_R_2020".into()))
    );
}

/// A pixel aspect ratio the guest set is given as its two spacings, and none where it set none.
#[test]
fn a_pixel_aspect_ratio_is_given_as_its_spacings() {
    let mut config = config(Profile::H264Main, 1920, 1080);
    let given = |config: &EncoderConfig| {
        (properties_of(config).into_iter())
            .find(|(key, _)| *key == Key::PixelAspectRatio)
            .map(|(_, value)| value)
    };
    assert_eq!(given(&config), None);
    config.settings.sample_aspect_ratio = Some((4, 3));
    assert_eq!(given(&config), Some(Value::Spacings(4, 3)));
}

/// HEVC's sessions are given no entropy coder, which only H.264 has, and the level the guest's
/// `ProfileLevel` names.
#[test]
fn hevc_is_given_no_entropy_coder_and_its_level() {
    let mut config = config(Profile::HevcMain10, 1920, 1080);
    config.settings.entropy = Some(Entropy::Cabac);
    config.settings.level = Some(120);
    let properties = properties_of(&config);
    assert!(
        !properties.iter().any(|(k, _)| *k == Key::H264EntropyMode),
        "{properties:?}"
    );
    assert_eq!(
        properties[0],
        (Key::ProfileLevel, Value::Text("HEVC_Main10_4_0".into()))
    );
}

/// A key-frame interval in time is given in seconds, and none in frames as 0, VideoToolbox's
/// "no limit".
#[test]
fn a_key_frame_interval_in_time_is_given_in_seconds() {
    let mut config = config(Profile::H264High, 1280, 720);
    config.settings.key_frame_interval = None;
    config.settings.key_frame_interval_duration = Some(180_000);
    let timing = timing_properties(&config);
    assert!(timing.contains(&(Key::MaxKeyFrameInterval, Value::Integer(0))));
    assert!(timing.contains(&(Key::MaxKeyFrameIntervalDuration, Value::Real(2.0))));
}

/// A source frame of a test, as the guest would lend it: each plane's rows packed.
struct Frame {
    format: InputFormat,
    width: usize,
    height: usize,
    /// Luma's rows, then chroma's.
    planes: [Vec<u8>; 2],
    /// Where the bright square's top left is.
    square: (usize, usize),
}

/// The side of the bright square each test frame carries.
const SQUARE: usize = 64;

/// The samples of a row of the chroma plane of a picture of `format` at `width` by `height`, and
/// its rows.
fn chroma_size(format: InputFormat, width: usize, height: usize) -> (usize, usize) {
    let of = |luma: usize| u32::try_from(luma).expect("a side");
    let size = (
        format.chroma_samples(of(width)),
        format.chroma_rows(of(height)),
    );
    (size.0 as usize, size.1 as usize)
}

impl Frame {
    /// The bytes of a row of each plane, and its rows.
    fn rows(&self) -> [(usize, usize); 2] {
        let (samples, rows) = chroma_size(self.format, self.width, self.height);
        [(self.width, self.height), (samples, rows)]
            .map(|(samples, rows)| (samples * self.format.bytes_per_sample(), rows))
    }

    /// Frame `n` of a stream of `format` at `width` by `height`: a smooth gradient in luma and in
    /// each chroma, and a bright square that moves 12 samples right and 6 down a frame.
    fn new(format: InputFormat, width: usize, height: usize, n: usize) -> Self {
        let ten = format.bytes_per_sample() == 2;
        let square = (
            (40 + 12 * n) % (width - SQUARE),
            (40 + 6 * n) % (height - SQUARE),
        );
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
        let mut chroma = Vec::new();
        let (samples, rows) = chroma_size(format, width, height);
        let pairs = samples / 2;
        for y in 0..rows {
            for x in 0..pairs {
                let (u, v) = (
                    0.5 + 0.2 * (x as f64 / pairs as f64 - 0.5),
                    0.5 + 0.2 * (y as f64 / rows as f64 - 0.5),
                );
                push(&mut chroma, u);
                push(&mut chroma, v);
            }
        }
        Self {
            format,
            width,
            height,
            planes: [luma, chroma],
            square,
        }
    }

    /// Writes it into `buffer`'s surface by the CPU, as the arm's CPU fallback writes a guest's.
    fn write(&self, buffer: &PixelBuffer) {
        let surface = buffer.surface().expect("an IOSurface");
        let planes = surface.planes().expect("its planes");
        let _lock = surface.lock_write().expect("a write lock");
        let base = surface.base_address().expect("a base address").as_ptr();
        for ((plane, data), (row, rows)) in planes.iter().zip(&self.planes).zip(self.rows()) {
            assert!(plane.width * plane.bytes_per_element >= row && plane.height >= rows);
            for y in 0..rows {
                // SAFETY: the row lies inside the locked surface's plane (checked above).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data[y * row..].as_ptr(),
                        base.add(plane.offset + y * plane.bytes_per_row),
                        row,
                    );
                }
            }
        }
    }
}

/// The samples of each plane of `picture`, a decoded picture of `like`'s format and size, on an
/// 8-bit scale: 10-bit samples' top eight bits and their fraction.
fn picture_samples(picture: &PixelBuffer, like: &Frame) -> [Vec<f64>; 2] {
    let surface = picture.surface().expect("an IOSurface");
    let planes = surface.planes().expect("its planes");
    let _lock = surface.lock_read().expect("a read lock");
    let base = surface.base_address().expect("a base address").as_ptr();
    let mut out = [Vec::new(), Vec::new()];
    for ((plane, (row, rows)), samples) in planes.iter().zip(like.rows()).zip(&mut out) {
        for y in 0..rows {
            // SAFETY: the row lies inside the locked surface's plane: the picture is the frame's
            // format and size.
            let bytes = unsafe {
                std::slice::from_raw_parts(base.add(plane.offset + y * plane.bytes_per_row), row)
            };
            samples.extend(eight_bit(bytes, like.format));
        }
    }
    out
}

/// `bytes`, samples of `format`, on an 8-bit scale.
fn eight_bit(bytes: &[u8], format: InputFormat) -> Vec<f64> {
    match format.bytes_per_sample() {
        2 => (bytes.as_chunks::<2>().0.iter())
            .map(|&pair| f64::from(u16::from_le_bytes(pair) >> 6) / 4.0)
            .collect(),
        _ => bytes.iter().map(|&b| f64::from(b)).collect(),
    }
}

/// How a decoded plane differs from its source: the mean signed and absolute differences, the
/// share of samples more than 8 off, and the PSNR, on an 8-bit scale.
#[derive(Debug)]
struct Difference {
    mean: f64,
    mean_abs: f64,
    far: f64,
    psnr: f64,
}

fn difference(decoded: &[f64], source: &[f64]) -> Difference {
    let n = decoded.len().min(source.len()).max(1) as f64;
    let (mut sum, mut abs, mut far, mut square) = (0.0, 0.0, 0.0, 0.0);
    for (d, s) in decoded.iter().zip(source) {
        let e = d - s;
        sum += e;
        abs += e.abs();
        square += e * e;
        if e.abs() > 8.0 {
            far += 1.0;
        }
    }
    let mse = (square / n).max(1e-9);
    Difference {
        mean: sum / n,
        mean_abs: abs / n,
        far: far / n,
        psnr: 10.0 * (255.0 * 255.0 / mse).log10(),
    }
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

/// The parameter sets of `record`, a stream of `profile`'s configuration record, and the bytes
/// before its samples' NAL units.
fn record_sets(profile: Profile, record: &[u8]) -> (Vec<Vec<u8>>, u8) {
    match profile.codec() {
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
            (
                r.nal_units.iter().map(|u| u.to_vec()).collect(),
                r.length_size,
            )
        }
    }
}

/// Whether `unit` is a parameter set of `codec`.
fn is_parameter_set(codec: EncodeCodec, unit: &[u8]) -> bool {
    let first = unit.first().copied().unwrap_or(0);
    match codec {
        EncodeCodec::H264 => matches!(first & 0x1f, 7 | 8),
        EncodeCodec::Hevc => matches!((first >> 1) & 0x3f, 32..=34),
    }
}

/// `frames` encoded by a new session of `config`, each a pool buffer the CPU wrote, and every
/// output, in order.
fn encode_all(config: &EncoderConfig, frames: &[Frame]) -> Vec<Output> {
    encode_from(config, frames, || ())
}

/// As [`encode_all`], with `made` called once the session is made, before its first frame.
fn encode_from(config: &EncoderConfig, frames: &[Frame], made: impl FnOnce()) -> Vec<Output> {
    let mut encoder = Encoder::new(config, StdRuntime::shared()).expect("a hardware session");
    made();
    let mut outputs = Vec::new();
    let frame_ticks = i64::from(TICKS_PER_SECOND / 30);
    for (n, frame) in frames.iter().enumerate() {
        let buffer = encoder.frame_buffer().expect("a pool buffer");
        assert_eq!(buffer.pixel_format(), source_format(frame.format));
        frame.write(&buffer);
        let n = i64::try_from(n).expect("a frame number");
        let encoded = (encoder.encode(&buffer, n * frame_ticks, frame_ticks, false, n as u64))
            .expect("an encode");
        assert_eq!(encoded.late, 0, "frame {n}: a frame was held back");
        outputs.extend(encoded.outputs);
    }
    outputs.extend(encoder.flush().expect("a flush"));
    outputs
}

/// The output callback puts each output in its place with its own status, whoever hears of it, and
/// takes no hold of the encoder's state that lasts.
#[test]
fn the_callback_gives_each_output_its_own_status() {
    let shared = Arc::<Shared>::default();
    let refcon = Arc::into_raw(Arc::clone(&shared));
    for (tag, status) in [(1, 0), (2, -12912), (3, 0)] {
        // SAFETY: a hold of `shared`, let go of below, and no sample.
        unsafe {
            output(
                refcon.cast_mut().cast(),
                ptr::without_provenance_mut(tag),
                status,
                0,
                ptr::null(),
            );
        }
    }
    // SAFETY: the hold made above, let go of once.
    unsafe { Arc::decrement_strong_count(refcon) };
    let came: Vec<_> = (shared.outputs.lock().iter())
        .map(|raw| (raw.tag, raw.status))
        .collect();
    assert_eq!(came, [(1, 0), (2, -12912), (3, 0)]);
    assert_eq!(Arc::strong_count(&shared), 1);
}

/// On the hardware encoder at 3840x2160: with nothing set, no more than [`UNDER_WAY`] frames are
/// out as an encode returns, and every frame comes out in order; with `MaxFrameDelayCount` 0,
/// none is out as an encode returns, set before the first frame or between two; and an encoder
/// that ends with frames out ends once each is out, and lets go of what its callback writes.
#[test]
#[ignore = "needs VideoToolbox's hardware encoder: run on a Mac host"]
fn frames_are_under_way_as_the_guest_lets_them_be_and_an_end_waits_for_them() {
    let runtime = StdRuntime::shared();
    for profile in [Profile::H264High, Profile::HevcMain] {
        let free = config(profile, 3840, 2160);
        let mut at_once = free.clone();
        at_once.settings.max_frame_delay = Some(0);
        let source = Frame::new(profile.input_format(), 3840, 2160, 0);
        let give = |encoder: &mut Encoder, n: u64| {
            let buffer = encoder.frame_buffer().expect("a pool buffer");
            source.write(&buffer);
            let encoded = (encoder.encode(&buffer, n as i64 * 1500, 1500, false, n)).expect("one");
            assert_eq!(encoded.late, 0, "{profile:?} frame {n}");
            encoded.outputs
        };
        let tags = |outputs: &[Output]| -> Vec<u64> {
            (outputs.iter())
                .map(|output| {
                    let sample = output.result.as_ref().expect("an encode");
                    assert!(sample.is_some(), "{profile:?} frame {}", output.tag);
                    output.tag
                })
                .collect()
        };

        let mut encoder = Encoder::new(&free, Arc::clone(&runtime)).expect("a session");
        let (mut came, mut most) = (Vec::new(), 0);
        for n in 0..12 {
            came.extend(give(&mut encoder, n));
            most = most.max(encoder.pending);
        }
        assert!(most <= UNDER_WAY, "{profile:?}: {most} out at once");
        eprintln!("{profile:?}: at most {most} frames out as an encode returned");
        encoder.retune(&at_once).expect("a delay of 0");
        came.extend(give(&mut encoder, 12));
        assert_eq!(encoder.pending, 0, "{profile:?}: past the set, none is out");
        assert_eq!(tags(&came), (0..13).collect::<Vec<_>>(), "{profile:?}");

        let mut encoder = Encoder::new(&at_once, Arc::clone(&runtime)).expect("a session");
        for n in 0..3 {
            assert_eq!(tags(&give(&mut encoder, n)), [n], "{profile:?}: its own");
        }

        let mut encoder = Encoder::new(&free, Arc::clone(&runtime)).expect("a session");
        for n in 0..3 {
            give(&mut encoder, n);
        }
        let out = encoder.pending;
        let shared = Arc::downgrade(&encoder.shared);
        drop(encoder);
        assert!(shared.upgrade().is_none(), "{profile:?}: with {out} out");
        eprintln!("{profile:?}: ended with {out} frames out");
    }
}

/// The profiles the round trip runs, where the host's hardware encodes them.
const ROUND_TRIP: [Profile; 7] = [
    Profile::H264Main,
    Profile::H264High,
    Profile::HevcMain,
    Profile::HevcMain10,
    Profile::HevcMain42210,
    Profile::HevcMain444,
    Profile::HevcMain44410,
];

/// Judges `outputs`, a session of `profile`'s of the encoded `frames`, on values, decoding them on
/// the hardware decoder: one sample a frame, in order, at its frame's times; the first a sync
/// sample with the configuration record; no sample with a parameter set in it; each decoded
/// picture within a set distance of its frame in every plane (no bias, few samples far off, and a
/// PSNR floor), with the moving square where its frame put it. Gives the samples' sizes and the
/// worst PSNR.
fn judge(profile: Profile, frames: &[Frame], outputs: &[Output]) -> (Vec<usize>, f64) {
    assert_eq!(
        outputs.len(),
        frames.len(),
        "{profile:?}: one output a frame"
    );
    let samples: Vec<Sample> = (outputs.iter().enumerate())
        .map(|(n, output)| {
            assert_eq!(output.tag, n as u64, "{profile:?}: outputs in order");
            match &output.result {
                Ok(Some(sample)) => sample.clone(),
                other => panic!("{profile:?} frame {n}: {other:?}"),
            }
        })
        .collect();
    let frame_ticks = i64::from(TICKS_PER_SECOND / 30);
    for (n, sample) in samples.iter().enumerate() {
        let n = i64::try_from(n).expect("a frame number");
        assert_eq!(sample.pts, n * frame_ticks, "{profile:?}: its frame's time");
        assert!(
            sample.dts.is_none_or(|dts| dts == sample.pts),
            "{profile:?}: no reordering"
        );
    }
    assert!(samples[0].sync, "{profile:?}: the first sample is sync");
    let record = samples[0]
        .configuration
        .clone()
        .expect("the first sample's record");
    assert!(
        samples[1..].iter().all(|s| s.configuration.is_none()),
        "{profile:?}: one record"
    );
    let (sets, length_size) = record_sets(profile, &record);
    let set_refs: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
    let destination = Destination {
        pixel_format: source_format(frames[0].format),
        width: 0,
        height: 0,
        bytes_per_row_alignment: 64,
        plane_alignment: 256,
    };
    let mut decoder = Decoder::new(codec_of(profile), &set_refs, &destination, true)
        .expect("a hardware decoder of the stream");
    let mut worst_psnr = f64::INFINITY;
    for (n, (sample, frame)) in samples.iter().zip(frames).enumerate() {
        let units: Vec<&[u8]> = (LengthPrefixed::new(&sample.data, length_size))
            .map(|unit| unit.expect("a length-prefixed unit"))
            .collect();
        assert!(
            !units.iter().any(|u| is_parameter_set(profile.codec(), u)),
            "{profile:?} frame {n}: a parameter set in a sample"
        );
        let picture = (decoder.decode(&units))
            .expect("a decode")
            .expect("a picture a frame");
        let decoded = picture_samples(&picture, frame);
        for (plane, (d, s)) in decoded.iter().zip(&frame.planes).enumerate() {
            let source = eight_bit(s, frame.format);
            let diff = difference(d, &source);
            worst_psnr = worst_psnr.min(diff.psnr);
            assert!(
                diff.mean.abs() <= 0.5
                    && diff.mean_abs <= 1.5
                    && diff.far <= 0.01
                    && diff.psnr >= 38.0,
                "{profile:?} frame {n} plane {plane}: {diff:?}"
            );
        }
        let want = (
            frame.square.0 as f64 + (SQUARE as f64 - 1.0) / 2.0,
            frame.square.1 as f64 + (SQUARE as f64 - 1.0) / 2.0,
        );
        let got = bright_centre(&decoded[0], frame.width);
        assert!(
            (got.0 - want.0).abs() <= 1.0 && (got.1 - want.1).abs() <= 1.0,
            "{profile:?} frame {n}: the square at {got:?}, not {want:?}"
        );
    }
    (samples.iter().map(|s| s.data.len()).collect(), worst_psnr)
}

/// Each profile the host's hardware encodes of [`ROUND_TRIP`], 30 frames at 1280x720, encoded on
/// the hardware encoder and decoded back on the hardware decoder ([`judge`]): by one session, then
/// by two at once, as two programs of a guest encode, each of frames of its own, whose squares are
/// elsewhere, so that a frame of the other's is seen.
///
/// The samples' bytes and sizes are not held to, as VideoToolbox promises no two sessions the same
/// samples. An M3 Max with nothing else encoding gives them again but for one byte of the first
/// (job 85262); beside another session the same frames come out at other sizes, in H.264 and in
/// HEVC, with every picture as right as alone (job 113075).
#[test]
#[ignore = "needs VideoToolbox's hardware encoder and decoder: run on a Mac host"]
fn a_round_trip_decodes_back_to_the_frames_encoded() {
    let runtime = StdRuntime::shared();
    let offered: Vec<Profile> = encoder_offers(&runtime).iter().map(|o| o.profile).collect();
    let (width, height) = (1280, 720);
    let mut ran = 0;
    for profile in ROUND_TRIP.into_iter().filter(|p| offered.contains(p)) {
        ran += 1;
        let config = config(profile, u32::try_from(width).unwrap_or(0), 720);
        let format = profile.input_format();
        let stream = |from: usize| -> Vec<Frame> {
            (from..from + 30)
                .map(|n| Frame::new(format, width, height, n))
                .collect()
        };
        let (frames, others) = (stream(0), stream(40));
        let (sizes, psnr) = judge(profile, &frames, &encode_all(&config, &frames));
        eprintln!("{profile:?}: 30 frames, worst PSNR {psnr:.1} dB, sizes {sizes:?}");
        // Both sessions are made before either encodes.
        let made = std::sync::Barrier::new(2);
        let at_once = std::thread::scope(|scope| {
            let session = |frames| {
                let (config, made) = (&config, &made);
                scope.spawn(move || {
                    encode_from(config, frames, || {
                        made.wait();
                    })
                })
            };
            [session(&frames), session(&others)].map(|t| t.join().expect("a session's thread"))
        });
        for (frames, outputs) in [&frames, &others].into_iter().zip(&at_once) {
            let (sizes, psnr) = judge(profile, frames, outputs);
            eprintln!("{profile:?}: beside another, worst PSNR {psnr:.1} dB, sizes {sizes:?}");
        }
    }
    assert!(
        ran >= 2,
        "the host encodes H.264 and HEVC in hardware: {offered:?}"
    );
}

/// A hardware session takes a pixel aspect ratio, and H.264's SPS says no other. An M3 Max's SPS
/// has no VUI and so says none (macOS 27.0, potluck job 114224); the samples' format description
/// carries the ratio on every host, as `paravirt::encoder`'s tests hold.
#[test]
#[ignore = "needs VideoToolbox's hardware encoder: run on a Mac host"]
fn a_hardware_session_takes_a_pixel_aspect_ratio() {
    for profile in [Profile::H264High, Profile::HevcMain] {
        let mut config = config(profile, 1280, 720);
        config.settings.sample_aspect_ratio = Some((4, 3));
        let frame = Frame::new(profile.input_format(), 1280, 720, 0);
        let outputs = encode_all(&config, &[frame]);
        let record = (outputs.iter())
            .find_map(|o| o.result.as_ref().ok()?.as_ref()?.configuration.clone())
            .expect("a configuration record");
        let (sets, _) = record_sets(profile, &record);
        if profile.codec() == EncodeCodec::H264 {
            let vui = Sps::parse(&sets[0]).expect("an SPS").vui;
            let ratio = vui.and_then(|vui| vui.sample_aspect_ratio);
            eprintln!("{profile:?}: the SPS says {ratio:?}");
            assert!(ratio.is_none_or(|ratio| ratio == (4, 3)), "{ratio:?}");
        }
    }
}

/// A session is made at the level the guest named where that holds its stream, and at `AutoLevel`
/// where it is too low for the size, which VideoToolbox would refuse the session for.
#[test]
fn a_level_too_low_for_the_stream_is_left_to_the_encoder() {
    for (profile, level, width, height, named) in [
        (Profile::HevcMain444, 150, 3840, 2160, "HEVC_Main444_5_0"),
        (
            Profile::HevcMain444,
            93,
            1920,
            1080,
            "HEVC_Main444_AutoLevel",
        ),
        (Profile::H264High, 31, 1920, 1080, "H264_High_AutoLevel"),
    ] {
        let mut config = config(profile, width, height);
        config.settings.level = Some(level);
        let wanted = (Key::ProfileLevel, Value::Text(named.into()));
        assert_eq!(properties_of(&config)[0], wanted);
    }
}

/// A hardware session of every profile the host's encoders list is made at each level a guest may
/// name, those its size is too large for too: the guest was told its `ProfileLevel` is taken, so a
/// session refused for it would end there.
#[test]
#[ignore = "needs VideoToolbox's hardware encoder: run on a Mac host"]
fn a_hardware_session_is_made_at_each_level_a_guest_may_name() {
    let runtime = StdRuntime::shared();
    let (mut made, mut refused) = (0, Vec::new());
    for codec in [Codec::H264, Codec::Hevc] {
        let listed = hardware_profile_levels(codec).expect("a hardware encoder");
        for profile in listed.iter().filter_map(|name| auto_level_profile(name)) {
            for level in 0..=u8::MAX {
                let name = profile_level_name(profile, Some(level));
                if name.ends_with("_AutoLevel") {
                    continue;
                }
                for (width, height) in [(640, 360), (1920, 1080), (3840, 2160)] {
                    let mut config = config(profile, width, height);
                    config.settings.level = Some(level);
                    match Encoder::new(&config, Arc::clone(&runtime)) {
                        Ok(_) => made += 1,
                        Err(error) => refused.push(format!("{name} {width}x{height}: {error}")),
                    }
                }
            }
        }
    }
    eprintln!("{made} sessions made; refused: {refused:#?}");
    assert!(made > 0 && refused.is_empty(), "{} refused", refused.len());
}

/// What the host's hardware encoders answer, printed for the arm's docs (E3 and E4 of the Mac
/// host's encode): the `ProfileLevel` values each codec's lists, the offers, which sizes a
/// session is made at, how long each frame's output takes with no frame held back, whether a
/// session that may reorder holds frames back, and whether a hardware session takes a pixel
/// buffer with no IOSurface, and how long it takes one.
#[test]
#[ignore = "needs VideoToolbox's hardware encoder: run on a Mac host"]
fn the_hosts_encoders_are_measured() {
    let runtime = StdRuntime::shared();
    for codec in [Codec::H264, Codec::Hevc] {
        eprintln!(
            "MEASURE {codec:?} ProfileLevel: {:?}",
            hardware_profile_levels(codec)
        );
    }
    let start = runtime.now();
    let offers = encoder_offers(&runtime);
    eprintln!(
        "MEASURE offers in {:?}: {offers:?}",
        runtime.elapsed_since(start)
    );
    let sizes = [
        (16384, 16384),
        (16384, 1088),
        (1088, 16384),
        (8192, 8192),
        (8192, 4352),
        (8192, 4320),
        (7680, 4320),
        (4096, 4096),
        (4096, 2304),
        (4096, 2160),
        (3840, 2160),
    ];
    for profile in [Profile::H264High, Profile::HevcMain, Profile::HevcMain10] {
        let made: Vec<String> = (sizes.iter())
            .map(|&(w, h)| {
                let at = runtime.now();
                let mut encoder = match Encoder::new(&config(profile, w, h), Arc::clone(&runtime)) {
                    Ok(encoder) => encoder,
                    Err(e) => return format!("{w}x{h} {e} {:?}", runtime.elapsed_since(at)),
                };
                let made = runtime.elapsed_since(at);
                // One frame of the pool's buffer as it comes, its output waited for by the flush.
                encoder.output_wait = Duration::ZERO;
                let at = runtime.now();
                let frame = (encoder.frame_buffer())
                    .and_then(|buffer| encoder.encode(&buffer, 0, 3000, false, 0))
                    .and_then(|encoded| {
                        let mut outputs = encoded.outputs;
                        outputs.extend(encoder.flush()?);
                        Ok(outputs)
                    });
                let frame = match frame {
                    Ok(outputs) => match outputs.first().map(|o| &o.result) {
                        Some(Ok(Some(sample))) => format!("a frame of {} bytes", sample.data.len()),
                        Some(Ok(None)) => "a frame dropped".to_owned(),
                        Some(Err(e)) => format!("the frame: {e}"),
                        None => "no output".to_owned(),
                    },
                    Err(e) => e.to_string(),
                };
                format!(
                    "{w}x{h} made in {made:?}, {frame} in {:?}",
                    runtime.elapsed_since(at)
                )
            })
            .collect();
        eprintln!("MEASURE sizes {profile:?}: {made:?}");
    }
    for profile in [Profile::H264High, Profile::HevcMain] {
        let format = profile.input_format();
        let frames: Vec<Frame> = (0..30).map(|n| Frame::new(format, 1920, 1080, n)).collect();
        // One frame at a time, as the arm encodes for a guest that set MaxFrameDelayCount 0:
        // each encode() waits for its frame's output, up to OUTPUT_WAIT.
        let mut one = config(profile, 1920, 1080);
        one.settings.max_frame_delay = Some(0);
        let mut encoder = Encoder::new(&one, Arc::clone(&runtime)).expect("a session");
        let delays: Vec<String> = [0, 1, 2, 3, -1]
            .into_iter()
            .map(|count| {
                let mut session =
                    (Encoder::new(&config(profile, 1920, 1080), Arc::clone(&runtime)))
                        .expect("a session");
                let set = session.set_all(&[(Key::MaxFrameDelayCount, Value::Integer(count))]);
                format!("{count}: {set:?}")
            })
            .collect();
        eprintln!(
            "MEASURE 1080p {profile:?} lists MaxFrameDelayCount: {}; set to each: {delays:?}",
            encoder.takes(Key::MaxFrameDelayCount)
        );
        let mut times = Vec::new();
        let mut shape = Vec::new();
        let mut waited = Vec::new();
        for (n, frame) in frames.iter().take(12).enumerate() {
            let buffer = encoder.frame_buffer().expect("a pool buffer");
            frame.write(&buffer);
            let at = runtime.now();
            let encoded = (encoder.encode(&buffer, n as i64 * 3000, 3000, false, n as u64))
                .expect("an encode");
            times.push(runtime.elapsed_since(at).as_micros());
            shape.push((encoded.outputs.len(), encoded.late));
            waited.extend(encoded.outputs.iter().filter_map(|o| match &o.result {
                Ok(Some(s)) => Some((o.tag, s.data.len(), s.sync)),
                _ => None,
            }));
        }
        let mut sorted = times.clone();
        sorted.sort_unstable();
        eprintln!(
            "MEASURE 1080p {profile:?} waiting: encode() µs p50 {} p90 {} max {}; \
             (outputs, late) a call: {shape:?}; (tag, bytes, sync): {waited:?}",
            sorted[sorted.len() / 2],
            sorted[sorted.len() * 9 / 10],
            sorted[sorted.len() - 1]
        );
        // The other way: no wait, then the frames up to this one completed.
        let mut encoder =
            Encoder::new(&config(profile, 1920, 1080), Arc::clone(&runtime)).expect("a session");
        encoder.output_wait = Duration::ZERO;
        let mut times = Vec::new();
        let mut shape = Vec::new();
        let mut completed = Vec::new();
        for (n, frame) in frames.iter().enumerate() {
            let buffer = encoder.frame_buffer().expect("a pool buffer");
            frame.write(&buffer);
            let at = runtime.now();
            let pts = n as i64 * 3000;
            let encoded = (encoder.encode(&buffer, pts, 3000, false, n as u64)).expect("an encode");
            let rest = encoder.complete_until(pts).expect("a completion");
            times.push(runtime.elapsed_since(at).as_micros());
            shape.push((encoded.outputs.len(), rest.len()));
            completed.extend(
                encoded
                    .outputs
                    .iter()
                    .chain(&rest)
                    .filter_map(|o| match &o.result {
                        Ok(Some(s)) => Some((o.tag, s.data.len(), s.sync)),
                        _ => None,
                    }),
            );
        }
        let mut sorted = times.clone();
        sorted.sort_unstable();
        eprintln!(
            "MEASURE 1080p {profile:?} completing: encode()+complete µs p50 {} p90 {} max {}; \
             (at encode, at complete) a frame: {shape:?}; (tag, bytes, sync): {completed:?}",
            sorted[sorted.len() / 2],
            sorted[sorted.len() * 9 / 10],
            sorted[sorted.len() - 1]
        );
        // Neither: no wait, every output as it comes, the rest at the flush; the same frames'
        // sizes, for the completing way's against them.
        let mut encoder =
            Encoder::new(&config(profile, 1920, 1080), Arc::clone(&runtime)).expect("a session");
        encoder.output_wait = Duration::ZERO;
        let mut free = Vec::new();
        let mut shape = Vec::new();
        for (n, frame) in frames.iter().enumerate() {
            let buffer = encoder.frame_buffer().expect("a pool buffer");
            frame.write(&buffer);
            let encoded = (encoder.encode(&buffer, n as i64 * 3000, 3000, false, n as u64))
                .expect("an encode");
            shape.push(encoded.outputs.len());
            free.extend(encoded.outputs);
        }
        free.extend(encoder.flush().expect("a flush"));
        let free: Vec<(u64, usize, bool)> = (free.iter())
            .filter_map(|o| match &o.result {
                Ok(Some(s)) => Some((o.tag, s.data.len(), s.sync)),
                _ => None,
            })
            .collect();
        eprintln!(
            "MEASURE 1080p {profile:?} free: outputs a call {shape:?}; (tag, bytes, sync): \
             {free:?}; the same sizes as completing: {}",
            free.iter().map(|f| f.1).eq(completed.iter().map(|c| c.1))
        );
        // H.264's alone: an HEVC session that may reorder, flushed after eight frames, waited
        // minutes in VTCompressionSessionCompleteFrames and failed -17691 (potluck job
        // 85234), and the arm never lets a session reorder.
        if profile.codec() == EncodeCodec::H264 {
            let mut reordering = Encoder::new(&config(profile, 1920, 1080), Arc::clone(&runtime))
                .expect("a session");
            reordering.output_wait = Duration::ZERO;
            let set = reordering.set_all(&[(Key::AllowFrameReordering, Value::Flag(true))]);
            let mut shape = Vec::new();
            for (n, frame) in frames.iter().take(8).enumerate() {
                let buffer = reordering.frame_buffer().expect("a pool buffer");
                frame.write(&buffer);
                let encoded = (reordering.encode(&buffer, n as i64 * 3000, 3000, false, n as u64))
                    .expect("an encode");
                let times: Vec<(u64, Option<i64>, Option<i64>)> = (encoded.outputs.iter())
                    .map(|o| {
                        let sample = o.result.as_ref().ok().and_then(Option::as_ref);
                        (o.tag, sample.map(|s| s.pts), sample.and_then(|s| s.dts))
                    })
                    .collect();
                shape.push(times);
            }
            let flushed =
                (reordering.flush()).map(|o| o.iter().map(|o| o.tag).collect::<Vec<u64>>());
            eprintln!(
                "MEASURE 1080p {profile:?} reordering allowed ({set:?}): (tag, pts, dts) a call: \
                 {shape:?}; flushed {flushed:?}"
            );
        }
    }
    // A pixel buffer over memory of the process's, with no IOSurface, as one over the guest's
    // pages would be, against the pool's IOSurfaces, at 4K: each encode()'s wall time and the
    // process's CPU time across it (getrusage: VideoToolbox's threads in the process included),
    // the two alternated frame by frame, the pool buffer written before its encode's clock starts.
    let profile = Profile::H264High;
    let (width, height) = (3840usize, 2160usize);
    let frame = Frame::new(InputFormat::Nv12, width, height, 0);
    let mut pool_encoder =
        Encoder::new(&config(profile, 3840, 2160), Arc::clone(&runtime)).expect("a session");
    let mut planar_encoder =
        Encoder::new(&config(profile, 3840, 2160), Arc::clone(&runtime)).expect("a session");
    let mut luma = frame.planes[0].clone();
    let mut chroma = frame.planes[1].clone();
    let mut bases = [
        luma.as_mut_ptr().cast::<c_void>(),
        chroma.as_mut_ptr().cast(),
    ];
    let mut widths = [width, width / 2];
    let mut heights = [height, height / 2];
    let mut rows = [width, width];
    let mut buffer: ffi::CVPixelBufferRef = ptr::null();
    // SAFETY: the planes' memory lives until the buffer goes, below; no release callback.
    let status = unsafe {
        ffi::CVPixelBufferCreateWithPlanarBytes(
            ptr::null(),
            width,
            height,
            source_format(InputFormat::Nv12).0,
            ptr::null_mut(),
            0,
            2,
            bases.as_mut_ptr(),
            widths.as_mut_ptr(),
            heights.as_mut_ptr(),
            rows.as_mut_ptr(),
            ptr::null(),
            ptr::null_mut(),
            ptr::null(),
            &raw mut buffer,
        )
    };
    let planar = Cf::created(buffer).map(PixelBuffer);
    eprintln!(
        "MEASURE planar bytes: made {status}, an IOSurface {:?}",
        planar.as_ref().map(|b| b.surface().is_some())
    );
    let cpu_us = || {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is written by the call.
        let usage = unsafe {
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
            usage.assume_init()
        };
        let us = |t: libc::timeval| t.tv_sec * 1_000_000 + i64::from(t.tv_usec);
        us(usage.ru_utime) + us(usage.ru_stime)
    };
    if let Some(planar) = planar {
        let (mut pool_wall, mut pool_cpu, mut planar_wall, mut planar_cpu) =
            (Vec::new(), 0i64, Vec::new(), 0i64);
        let mut results = Vec::new();
        for n in 0..30u64 {
            let pts = n as i64 * 3000;
            let pooled = pool_encoder.frame_buffer().expect("a pool buffer");
            frame.write(&pooled);
            let (cpu, at) = (cpu_us(), runtime.now());
            let encoded = pool_encoder.encode(&pooled, pts, 3000, false, n);
            pool_wall.push(runtime.elapsed_since(at).as_micros());
            pool_cpu += cpu_us() - cpu;
            let pool_sizes: Vec<usize> = (encoded.iter().flat_map(|e| &e.outputs))
                .filter_map(|o| o.result.as_ref().ok().and_then(Option::as_ref))
                .map(|s| s.data.len())
                .collect();
            let (cpu, at) = (cpu_us(), runtime.now());
            let encoded = planar_encoder.encode(&planar, pts, 3000, false, n);
            planar_wall.push(runtime.elapsed_since(at).as_micros());
            planar_cpu += cpu_us() - cpu;
            let planar_sizes: Vec<usize> = (encoded.iter().flat_map(|e| &e.outputs))
                .filter_map(|o| o.result.as_ref().ok().and_then(Option::as_ref))
                .map(|s| s.data.len())
                .collect();
            results.push((pool_sizes, planar_sizes));
        }
        pool_wall.sort_unstable();
        planar_wall.sort_unstable();
        eprintln!(
            "MEASURE 4K encode() pool buffer: wall µs p50 {} p90 {}, CPU µs a frame {}; \
             planar bytes: wall µs p50 {} p90 {}, CPU µs a frame {}; (pool, planar) sizes a \
             frame: {results:?}",
            pool_wall[15],
            pool_wall[27],
            pool_cpu / 30,
            planar_wall[15],
            planar_wall[27],
            planar_cpu / 30
        );
        drop(planar);
    }
    // The sessions let go of the buffer as they go, before the planes' memory does.
    drop(pool_encoder);
    drop(planar_encoder);
    drop((luma, chroma));
    assert!(!offers.is_empty(), "the host encodes in hardware");
}
