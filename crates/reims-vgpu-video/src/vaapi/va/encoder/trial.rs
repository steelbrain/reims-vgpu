//! A trial of the driver's HEVC encoder ([`hevc_trial`]): what a guest asks of it, asked of it
//! with pictures of ours, and what it coded decoded back by the driver and compared with them.
//!
//! What a driver lists does not say whether it codes as asked. A driver whose encoder is under a
//! layer of its own, as Mesa's `vaon12` is over each maker's Direct3D 12 driver, may list a tool
//! no card of ours ran, so the encoder is tried on the card itself, before a guest is told of it.
//!
//! Main alone is tried, as it alone is offered (`reims-vgpu`'s `graphics::vaapi::tried_hevc`):
//! - **In display order** ([`Order::Display`]), at 1920x1080 and at 1366x766, whose rows and
//!   columns are no whole blocks: a key frame, P pictures, a picture coded twice more in its own
//!   place, a key frame asked for, and a P picture after each. The first try of the picture coded
//!   again is of another image, so a P picture that still predicts from a dropped try decodes far
//!   from its own. The two tries of the same image are at two QPs, and the one at the higher must
//!   be the smaller: the driver codes at the QP each picture gives.
//! - **In coding order** ([`Order::Coding`]), at 1366x766: each reference sent before the picture
//!   shown ahead of it, as a guest's encoder sends them where its app allows it.
//!
//! Each picture must decode back, at its place, as the image it was made of, and half of those of
//! 1920x1080 or more must be coded in the time a frame of 1280x720 at 30 a second leaves them
//! ([`quick`]). No image is a guest's, and nothing is kept.
//!
//! What a trial proves is the driver's answer to what the encoder sends it, whatever build of the
//! library sends it, so its verdict is kept by the trial's own number, [`HEVC_TRIAL`], beside the
//! driver's and Mesa's versions.

use std::sync::Arc;
use std::time::Duration;

use super::super::display::Display;
use super::super::hevc::HevcDecoder;
use super::super::{Frame, PlaneRows};
use super::{EncoderSupport, VideoEncoder, encoder_support};
use crate::codec::encode::{
    ColourDescription, EncodedSample, EncoderSettings, InputFormat, InputFrame, Plane, Profile,
    RateControl,
};

/// The trial's number, which a verdict is kept by: another number has every driver tried again.
/// **Raise it** with a change of what the encoder sends a driver for a trial's pictures, or of what
/// a trial asks or holds them to. `the_trials_number_goes_with_what_it_sends` digests the frames,
/// the parameter buffers' values and the packed headers, and fails until both are changed. It does
/// not see the calls round them (`super::accelerator`: the config's attributes, the surfaces, the
/// buffers' order), the upload (`super::surfaces`), the check of whose QP a P picture is coded at
/// (`super::picture_qp`), or how the pictures are judged, so a change there raises it by hand.
pub const HEVC_TRIAL: u32 = 1;

/// The profile tried.
const PROFILE: Profile = Profile::HevcMain;

/// The most a picture of 1920x1080 may take, at the middle of the trial's: at that rate a picture
/// of 1280x720 takes a frame of 30 a second, the least the H.264 encoder of Media Foundation is
/// offered at too (`crate::mediafoundation`).
const SLOWEST: Duration = Duration::from_millis(75);

/// The QP of each picture but the one coded again, and of its last try.
const QP: u8 = 26;
const QP_AGAIN: u8 = 32;

/// The least a decoded plane is like its image, in dB, at [`QP`] and at [`QP_AGAIN`]: well under
/// what an encoder keeps of these images there, and over what one of them is like another
/// (`the_images_are_told_apart`).
const LIKE: f64 = 30.0;
const LIKE_AGAIN: f64 = 24.0;

/// A frame's duration, in ticks of the settings' 90 kHz.
const DURATION: i64 = 3000;

/// The order a trial's frames are sent in (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Display,
    Coding,
}

/// The streams of a trial: each one's size and order.
const STREAMS: [((u32, u32), Order); 3] = [
    ((1920, 1080), Order::Display),
    ((1366, 766), Order::Display),
    ((1366, 766), Order::Coding),
];

/// The driver's encoder of HEVC Main at a constant QP, where it lists one: what [`hevc_trial`]
/// tries, and what encoders are made of once that has passed.
pub fn hevc_to_try(display: &Display) -> Option<EncoderSupport> {
    (encoder_support(display).into_iter())
        .filter(|s| s.profile == PROFILE)
        .find(|s| s.capabilities.rate_control.unwrap_or(0) & super::enc::VA_RC_CQP != 0)
}

/// Tries the driver's HEVC encoder (module docs): the time of a picture of 1920x1080 at the middle
/// of those coded. `Err` is the first thing it did not do, or did not list.
pub fn hevc_trial(display: &Display) -> Result<Duration, String> {
    let support =
        hevc_to_try(display).ok_or("the driver lists no HEVC Main encoder at a constant QP")?;
    let mut large = Vec::new();
    for ((width, height), order) in STREAMS {
        let took = tried(display, &support, (width, height), order)
            .map_err(|why| format!("{:?} at {width}x{height}: {why}", support.profile))?;
        if width == 1920 {
            large = took;
        }
    }
    quick(large)
}

/// The middle one of `took`, the times of the trial's pictures of 1920x1080, where it is
/// [`SLOWEST`] at the most. The middle, as the first picture waits for the encoder's making, and a
/// GPU whose display is off may start some of its work late.
fn quick(mut took: Vec<Duration>) -> Result<Duration, String> {
    took.sort_unstable();
    let middle = *took.get(took.len() / 2).ok_or("it timed no picture")?;
    if middle <= SLOWEST {
        Ok(middle)
    } else {
        let ms = |time: Duration| time.as_secs_f64() * 1e3;
        Err(format!(
            "{:.1} ms for a picture of 1920x1080, where {:.0} are the most",
            ms(middle),
            ms(SLOWEST)
        ))
    }
}

/// One stream of `support`'s profile, coded and decoded back (module docs): the time each picture
/// took to code.
fn tried(
    display: &Display,
    support: &EncoderSupport,
    size: (u32, u32),
    order: Order,
) -> Result<Vec<Duration>, String> {
    let settings = settings_of(support.capabilities.quality_range, size, order);
    let format = settings.input_format();
    let encoder = VideoEncoder::new(display, settings).map_err(|e| format!("no encoder: {e}"))?;
    let mut stream = Stream {
        coder: OnDriver {
            encoder,
            display,
            took: Vec::new(),
        },
        size,
        format,
        samples: Vec::new(),
        images: Vec::new(),
    };
    stream.run(order)?;
    Ok(stream.coder.took)
}

/// The settings of a stream of `size` in `order`, on a driver that lists quality levels up to
/// `quality_range`, where it lists some.
fn settings_of(
    quality_range: Option<u32>,
    (width, height): (u32, u32),
    order: Order,
) -> EncoderSettings {
    let mut settings = EncoderSettings::new(PROFILE, width, height);
    settings.rate_control = constant(QP);
    settings.key_frame_interval = None;
    settings.allow_frame_reordering = false;
    settings.max_frame_delay = Some(0);
    settings.coding_order = order == Order::Coding;
    settings.colour = Some(ColourDescription {
        primaries: 1,
        transfer: 1,
        matrix: 1,
    });
    // A guest's quality is a level where the driver lists some.
    settings.quality_level = quality_range.map(|range| range.div_ceil(2));
    settings
}

/// A constant QP of `qp` for every picture.
fn constant(qp: u8) -> RateControl {
    RateControl::ConstantQp {
        intra: qp,
        predicted: qp,
        bidirectional: qp,
    }
}

/// What codes a trial's frames and decodes them back: the driver's ([`OnDriver`]), or a test's.
trait Coder {
    /// Codes `frame` at a constant `qp`, `again` in place of the last one: its one sample.
    fn code(
        &mut self,
        frame: &InputFrame<'_>,
        qp: u8,
        again: bool,
    ) -> Result<EncodedSample, String>;
    /// The pictures `samples` decode to.
    fn decode(&self, samples: &[EncodedSample]) -> Result<Vec<Decoded>, String>;
}

/// A picture decoded back.
struct Decoded {
    /// Its sample's frame's place.
    place: u64,
    /// The order count the stream gives it.
    order_count: i32,
    size: (u32, u32),
    /// Its luma and chroma, laid out as [`image_planes`]'.
    planes: [Vec<u8>; 2],
}

/// The driver's encoder, and its decoder.
struct OnDriver<'a> {
    encoder: VideoEncoder,
    display: &'a Display,
    /// The time each picture took to code, its upload with it.
    took: Vec<Duration>,
}

impl Coder for OnDriver<'_> {
    fn code(
        &mut self,
        frame: &InputFrame<'_>,
        qp: u8,
        again: bool,
    ) -> Result<EncodedSample, String> {
        (self.encoder.set_rate_control(constant(qp))).map_err(|e| e.to_string())?;
        let clock = self.display.runtime();
        let from = clock.now();
        let coded = if again {
            self.encoder.encode_in_place(frame)
        } else {
            self.encoder.encode(frame)
        }
        .map_err(|e| e.to_string())?;
        self.took.push(clock.elapsed_since(from));
        match <[_; 1]>::try_from(coded) {
            Ok([Ok(sample)]) => Ok(sample),
            Ok([Err(failed)]) => {
                Err((failed.error).map_or("lost".to_owned(), |error| error.to_string()))
            }
            Err(coded) => Err(format!("{} samples came out", coded.len())),
        }
    }

    fn decode(&self, samples: &[EncodedSample]) -> Result<Vec<Decoded>, String> {
        let format = self.encoder.settings().input_format();
        let record: Arc<[u8]> = self.encoder.configuration();
        let mut decoder = HevcDecoder::new(self.display, &record)
            .map_err(|e| format!("its parameter sets do not decode: {e}"))?;
        let mut frames = Vec::new();
        for sample in samples {
            let decoded = decoder.decode(&sample.data, sample.id);
            frames
                .extend(decoded.map_err(|e| format!("place {} does not decode: {e}", sample.id))?);
        }
        frames.extend((decoder.flush()).map_err(|e| format!("the decode's end: {e}"))?);
        (frames.iter())
            .map(|frame| {
                let size = (frame.width(), frame.height());
                let planes = planes_of(frame, size, format);
                Ok(Decoded {
                    place: frame.id(),
                    order_count: frame.poc(),
                    size,
                    planes: planes
                        .map_err(|e| format!("place {} is not read back: {e}", frame.id()))?,
                })
            })
            .collect()
    }
}

/// A trial's stream as it is coded.
struct Stream<C> {
    coder: C,
    size: (u32, u32),
    format: InputFormat,
    /// Each frame's sample, in the order they were coded.
    samples: Vec<EncodedSample>,
    /// What each sample was made of: its image, and the least its planes are like it.
    images: Vec<(u64, f64)>,
}

impl<C: Coder> Stream<C> {
    /// Codes the frames of a stream in `order`, and holds what they decode to to their images
    /// (module docs).
    fn run(&mut self, order: Order) -> Result<(), String> {
        match order {
            Order::Display => {
                self.code(0, 0, QP, false)?;
                self.code(1, 1, QP, false)?;
                // The dropped tries: another image, then this one at the lower QP.
                self.code(2, 9, QP, false)?;
                let first = self.code_again(2, 2, QP)?;
                let again = self.code_again(2, 2, QP_AGAIN)?;
                if again >= first {
                    return Err(format!(
                        "a picture took {first} bytes at QP {QP} and {again} at QP {QP_AGAIN}"
                    ));
                }
                self.code(3, 3, QP, false)?;
                self.code(4, 4, QP, true)?;
                self.code(5, 5, QP, false)?;
                self.keys(&[0, 4])?;
            }
            Order::Coding => {
                for place in [0, 2, 1, 4, 3, 5] {
                    self.code(place, place, QP, false)?;
                }
                self.keys(&[0])?;
            }
        }
        self.decodes_back(order)
    }

    /// Codes image `image` as the frame at `place`, a key frame where `key`; its bytes.
    fn code(&mut self, place: u64, image: u64, qp: u8, key: bool) -> Result<usize, String> {
        self.coded(place, image, qp, key, false)
    }

    /// Codes image `image` in place of the last frame, at `place`; its bytes.
    fn code_again(&mut self, place: u64, image: u64, qp: u8) -> Result<usize, String> {
        // The try it replaces is dropped.
        self.samples.pop();
        self.images.pop();
        self.coded(place, image, qp, false, true)
    }

    fn coded(
        &mut self,
        place: u64,
        image: u64,
        qp: u8,
        key: bool,
        again: bool,
    ) -> Result<usize, String> {
        let (width, _) = self.size;
        let bytes_per_row = to(width) * self.format.bytes_per_sample();
        let [luma, chroma] = image_planes(image, self.size, self.format);
        let plane = |data| Plane {
            data,
            bytes_per_row,
        };
        let frame = InputFrame {
            planes: [plane(&luma), plane(&chroma)],
            pts: DURATION * i64::try_from(place).unwrap_or(0),
            duration: DURATION,
            force_key_frame: key,
            id: place,
        };
        let sample = (self.coder.code(&frame, qp, again))
            .map_err(|why| format!("the frame at place {place}, QP {qp}: {why}"))?;
        let bytes = sample.data.len();
        let like = if qp == QP { LIKE } else { LIKE_AGAIN };
        self.samples.push(sample);
        self.images.push((image, like));
        Ok(bytes)
    }

    /// Whether the key frames are those at `places` alone.
    fn keys(&self, places: &[u64]) -> Result<(), String> {
        let keys: Vec<u64> = (self.samples.iter().filter(|s| s.is_sync))
            .map(|s| s.id)
            .collect();
        if keys == places {
            Ok(())
        } else {
            Err(format!("key frames at {keys:?} where {places:?} were due"))
        }
    }

    /// Decodes the stream, and holds each picture to its image (module docs).
    fn decodes_back(&self, order: Order) -> Result<(), String> {
        let decoded = self.coder.decode(&self.samples)?;
        if decoded.len() != self.samples.len() {
            return Err(format!(
                "{} pictures decode of {} coded",
                decoded.len(),
                self.samples.len()
            ));
        }
        for (sample, &(image, like)) in self.samples.iter().zip(&self.images) {
            let place = sample.id;
            let picture = (decoded.iter())
                .find(|picture| picture.place == place)
                .ok_or_else(|| format!("no picture decodes at place {place}"))?;
            let count = picture.order_count;
            if order == Order::Coding && u64::try_from(count) != Ok(place) {
                return Err(format!(
                    "the picture at place {place} says order count {count}"
                ));
            }
            if picture.size != self.size {
                return Err(format!(
                    "the picture at place {place} is {:?}",
                    picture.size
                ));
            }
            let want = image_planes(image, self.size, self.format);
            let planes = picture.planes.iter().zip(&want);
            for (name, (got, want)) in ["luma", "chroma"].into_iter().zip(planes) {
                let db = likeness(got, want, self.format);
                if db < like {
                    return Err(format!(
                        "the {name} at place {place} decodes {db:.1} dB from its image, where \
                         {like:.0} were due"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The decoded `frame`'s luma and chroma, cropped, laid out as [`image_planes`]'.
fn planes_of(
    frame: &Frame,
    (width, height): (u32, u32),
    format: InputFormat,
) -> Result<[Vec<u8>; 2], String> {
    let row = to(width) * format.bytes_per_sample();
    let (rows, chroma_rows) = (to(height), to(format.chroma_rows(height)));
    let (mut luma, mut chroma) = (vec![0; row * rows], vec![0; row * chroma_rows]);
    let read = frame.read_back().map_err(|e| e.to_string())?;
    let plane = |bytes, rows| PlaneRows {
        bytes,
        bytes_per_row: row,
        rows,
        row_bytes: row,
    };
    read.copy_into(plane(&mut luma, rows), plane(&mut chroma, chroma_rows))
        .map_err(|e| e.to_string())?;
    Ok([luma, chroma])
}

/// The luma and chroma of image `n`: a fine pattern over a slope, both moved from one image to the
/// next, so that a picture has detail for a QP to take and is unlike every other.
fn image_planes(n: u64, (width, height): (u32, u32), format: InputFormat) -> [Vec<u8>; 2] {
    let n = u32::try_from(n % 64).unwrap_or(0);
    let deep = format.bytes_per_sample() == 2;
    let plane = |rows: u32, value: &dyn Fn(u32, u32) -> u32| {
        let mut bytes = Vec::with_capacity(to(width) * to(rows) * format.bytes_per_sample());
        for y in 0..rows {
            for x in 0..width {
                let v = u8::try_from(value(x, y)).unwrap_or(u8::MAX);
                if deep {
                    // The low byte's two bits of a 10-bit sample, which are its top two.
                    bytes.push(v & 0xc0);
                }
                bytes.push(v);
            }
        }
        bytes
    };
    let luma = plane(height, &|x, y| {
        let fine = ((x + 5 * n) ^ (y + 3 * n)) % 32 * 3;
        32 + fine + ((x + y) / 8 + 29 * n) % 100
    });
    // A pair's Cb, then its Cr.
    let chroma = plane(format.chroma_rows(height), &|x, y| {
        let slope = (x / 2 + y) / 4 + 23 * n;
        if x % 2 == 0 {
            64 + slope % 128
        } else {
            191 - slope % 128
        }
    });
    [luma, chroma]
}

/// How like `want` the plane `got` is, in dB: its peak signal to noise ratio on 8 bits.
fn likeness(got: &[u8], want: &[u8], format: InputFormat) -> f64 {
    let sample = format.bytes_per_sample();
    let tops = |plane: &[u8]| -> Vec<u8> {
        (plane.chunks_exact(sample).filter_map(<[u8]>::last))
            .copied()
            .collect()
    };
    let (got, want) = (tops(got), tops(want));
    let sum: u64 = (got.iter().zip(&want))
        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
        .sum();
    let (Ok(sum), Ok(count)) = (u32::try_from(sum / 16), u32::try_from(want.len())) else {
        return 0.0;
    };
    let mean = f64::from(sum) * 16.0 / f64::from(count.max(1));
    10.0 * (255.0 * 255.0 / mean.max(1e-3)).log10()
}

/// `v` as a size in memory.
fn to(v: u32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use super::super::{params, picture_qp};
    use super::*;
    use crate::codec::encode::encoder::tests::limits;
    use crate::codec::encode::encoder::{
        Accelerator, Encoder, Headers, PackedUnit, PictureParams, StreamParams,
    };
    use crate::codec::encode::{FrameType, Unsupported};

    /// Any two of the images a trial codes, the dropped try's (9) among them, are less like each
    /// other than either bound, in the luma, so a picture decoded from the wrong reference, or
    /// shown at the wrong place, is refused; and an image is like itself past both.
    #[test]
    fn the_images_are_told_apart() {
        let size = (1366, 766);
        for format in [InputFormat::Nv12, InputFormat::P010] {
            let images: Vec<_> = [0, 1, 2, 3, 4, 5, 9]
                .map(|n| (n, image_planes(n, size, format)))
                .into();
            for (n, image) in &images {
                for (m, other) in &images {
                    let db = likeness(&image[0], &other[0], format);
                    if n == m {
                        assert!(db > 60.0, "{format:?}: image {n} is {db:.1} dB from itself");
                    } else {
                        assert!(db < 18.0, "{format:?}: image {n} is {db:.1} dB from {m}");
                    }
                }
            }
        }
    }

    /// What a stand-in's encoder does wrong.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Flaw {
        /// Nothing.
        None,
        /// It codes each picture at the QP of the first.
        OneQp,
        /// It predicts from a try that was dropped.
        KeepsTheDropped,
        /// It takes no key frame asked for.
        NoKeyFrames,
        /// It decodes one picture short.
        LosesAPicture,
        /// It numbers the pictures as they come, not as they show.
        CountsAsCoded,
        /// It shows the coded rows, not the picture's.
        ShowsTheMargin,
        /// It fails at a picture coded again.
        FailsInPlace,
    }

    /// A stand-in's coded picture: the image, and what it was predicted from, by the encoder.
    struct CodedImage {
        planes: [Vec<u8>; 2],
        from: Option<[Vec<u8>; 2]>,
    }

    /// An encoder and its decoder in the test, with `flaw`. A sample is its number among `coded`;
    /// a decoder that holds another reference than the encoder predicted from shows the picture off
    /// by how the two differ, as a real one does.
    struct StandIn {
        flaw: Flaw,
        size: (u32, u32),
        coded: Vec<CodedImage>,
        /// The last reference before the last picture, and the last picture's.
        before: Option<[Vec<u8>; 2]>,
        last: Option<[Vec<u8>; 2]>,
        /// The place of the furthest frame yet.
        furthest: i64,
    }

    impl StandIn {
        fn new(flaw: Flaw, size: (u32, u32)) -> Self {
            Self {
                flaw,
                size,
                coded: Vec::new(),
                before: None,
                last: None,
                furthest: -1,
            }
        }
    }

    impl Coder for StandIn {
        fn code(
            &mut self,
            frame: &InputFrame<'_>,
            qp: u8,
            again: bool,
        ) -> Result<EncodedSample, String> {
            if again && self.flaw == Flaw::FailsInPlace {
                return Err("no picture to code again".into());
            }
            let key =
                self.coded.is_empty() || frame.force_key_frame && self.flaw != Flaw::NoKeyFrames;
            let planes = frame.planes.map(|p| p.data.to_vec());
            if !again || self.flaw == Flaw::KeepsTheDropped {
                self.before = self.last.take();
            }
            let place = frame.pts / DURATION;
            let from = if key { None } else { self.before.clone() };
            // A picture shown ahead of the last is no reference.
            self.last = if place > self.furthest || again {
                self.furthest = place;
                Some(planes.clone())
            } else {
                self.before.clone()
            };
            let number = u32::try_from(self.coded.len()).unwrap();
            self.coded.push(CodedImage { planes, from });
            let bytes = if self.flaw == Flaw::OneQp {
                40
            } else {
                80 - usize::from(qp)
            };
            let mut data = number.to_le_bytes().to_vec();
            data.resize(bytes, 0);
            Ok(EncodedSample {
                id: frame.id,
                data,
                pts: frame.pts,
                dts: frame.pts,
                duration: frame.duration,
                frame_type: FrameType::P,
                is_sync: key,
                depends_on_others: !key,
                is_depended_on: true,
                configuration: None,
            })
        }

        fn decode(&self, samples: &[EncodedSample]) -> Result<Vec<Decoded>, String> {
            let mut reference: Option<[Vec<u8>; 2]> = None;
            let (mut out, mut furthest) = (Vec::new(), 0);
            for (n, sample) in samples.iter().enumerate() {
                let number = u32::from_le_bytes(sample.data[..4].try_into().unwrap());
                let coded = &self.coded[number as usize];
                let mut planes = coded.planes.clone();
                if let Some(from) = &coded.from {
                    let held = reference.as_ref().ok_or("no reference")?;
                    for ((plane, held), from) in planes.iter_mut().zip(held).zip(from) {
                        for ((byte, held), from) in plane.iter_mut().zip(held).zip(from) {
                            *byte = byte.wrapping_add(held.wrapping_sub(*from));
                        }
                    }
                }
                if sample.id >= furthest {
                    furthest = sample.id;
                    reference = Some(planes.clone());
                }
                let count = if self.flaw == Flaw::CountsAsCoded {
                    n as u64
                } else {
                    sample.id
                };
                let (width, height) = self.size;
                let margin = if self.flaw == Flaw::ShowsTheMargin {
                    2
                } else {
                    0
                };
                out.push(Decoded {
                    place: sample.id,
                    order_count: i32::try_from(count).unwrap(),
                    size: (width, height + margin),
                    planes,
                });
            }
            if self.flaw == Flaw::LosesAPicture {
                out.pop();
            }
            Ok(out)
        }
    }

    /// An encoder that does what a guest asks passes in both orders and at both depths, and each
    /// that does not is refused for what it does wrong, in the order that shows it.
    #[test]
    fn each_flaw_of_an_encoder_is_found() {
        let size = (330, 202);
        let run = |flaw, order, format| {
            Stream {
                coder: StandIn::new(flaw, size),
                size,
                format,
                samples: Vec::new(),
                images: Vec::new(),
            }
            .run(order)
        };
        for format in [InputFormat::Nv12, InputFormat::P010] {
            for order in [Order::Display, Order::Coding] {
                assert_eq!(
                    run(Flaw::None, order, format),
                    Ok(()),
                    "{order:?} {format:?}"
                );
            }
            for (flaw, order, said) in [
                (Flaw::OneQp, Order::Display, "bytes at QP"),
                (Flaw::KeepsTheDropped, Order::Display, "dB from its image"),
                (Flaw::NoKeyFrames, Order::Display, "key frames at [0]"),
                (
                    Flaw::LosesAPicture,
                    Order::Display,
                    "5 pictures decode of 6",
                ),
                (Flaw::CountsAsCoded, Order::Coding, "order count"),
                (Flaw::ShowsTheMargin, Order::Display, "is (330, 204)"),
                (
                    Flaw::FailsInPlace,
                    Order::Display,
                    "no picture to code again",
                ),
            ] {
                let why = run(flaw, order, format).unwrap_err();
                assert!(why.contains(said), "{flaw:?} {format:?}: {why}");
            }
        }
    }

    /// A driver that only digests what it is sent, by FNV-1a, its surfaces and coded buffer named
    /// by the encoder's own numbers.
    struct Recorder(u64);

    impl Recorder {
        fn bytes(&mut self, bytes: impl IntoIterator<Item = u8>) {
            for byte in bytes {
                self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }

        fn value(&mut self, value: &impl Debug) {
            self.bytes(format!("{value:?}\n").into_bytes());
        }

        fn packed(&mut self, unit: &PackedUnit) {
            self.value(&(unit.kind, unit.bits));
            self.bytes(unit.data.iter().copied());
        }
    }

    impl Accelerator for Recorder {
        type Input = ();
        type Error = Unsupported;

        fn configure(&mut self, stream: &StreamParams<'_>) -> Result<(), Unsupported> {
            self.value(&(
                (stream.coded_width, stream.coded_height),
                (stream.b_frames, stream.max_references),
                (stream.intra_period, stream.picture_qp),
                stream.settings.input_format(),
            ));
            Ok(())
        }

        fn upload(&mut self, frame: &InputFrame<'_>) -> Result<(), Unsupported> {
            // One byte of each 61: every row's, at another column.
            for plane in frame.planes {
                self.value(&(plane.data.len(), plane.bytes_per_row));
                self.bytes(plane.data.iter().step_by(61).copied());
            }
            Ok(())
        }

        fn encode(&mut self, (): &(), p: &PictureParams<'_>) -> Result<Vec<u8>, Unsupported> {
            let (Headers::Hevc { sps, pps }, Some(slice)) = (p.headers, p.hevc_slice) else {
                return Err(Unsupported("no HEVC picture".into()));
            };
            let surface = |number: u64| u32::try_from(number).ok();
            let stream = StreamParams {
                settings: p.settings,
                coded_width: 0,
                coded_height: 0,
                b_frames: 0,
                max_references: 0,
                intra_period: 0,
                picture_qp: false,
            };
            if p.frame_type == FrameType::Idr || p.rate_control_changed {
                self.value(&p.settings.quality_level.map(params::quality_level));
                self.value(&params::rate_control(p.settings, p.rate_control_changed));
                self.value(&params::hrd(p.settings));
                self.value(&params::frame_rate(p.settings));
            }
            self.value(&params::hevc_sequence(&stream, p.settings, sps));
            let pic = params::hevc_picture(p, pps, slice, 1000, 2000, &surface);
            let header = params::hevc_slice(p, sps, slice, &surface);
            // Both ways: the driver's own answer picks one.
            let last_intra = picture_qp::PictureQp::LastIntra;
            self.value(&picture_qp::ahead(last_intra, &pic, &header));
            self.value(&(pic, header));
            let mut out = Vec::new();
            for unit in p.parameter_sets.iter().chain([p.slice_header]) {
                self.packed(unit);
                out.extend_from_slice(&unit.data[..unit.bits.div_ceil(8)]);
            }
            // Fewer bytes at a higher QP.
            let qp = i32::from(pps.init_qp) + slice.slice_qp_delta;
            out.resize(out.len() + 1000 - 10 * to(qp.unsigned_abs()), 0x55);
            Ok(out)
        }

        fn keep(&mut self, p: &PictureParams<'_>) {
            self.value(&(p.reference, p.retained));
        }
    }

    impl Coder for Encoder<Recorder> {
        fn code(
            &mut self,
            frame: &InputFrame<'_>,
            qp: u8,
            again: bool,
        ) -> Result<EncodedSample, String> {
            self.set_rate_control(constant(qp)).unwrap();
            let coded = if again {
                self.encode_in_place(frame)
            } else {
                self.encode(frame)
            };
            Ok(coded.unwrap().pop().unwrap().unwrap())
        }

        fn decode(&self, samples: &[EncodedSample]) -> Result<Vec<Decoded>, String> {
            Err(format!("{} pictures sent", samples.len()))
        }
    }

    /// A verdict is kept by [`HEVC_TRIAL`], so the number changes with what a trial sends a driver
    /// and with the bounds it holds it to. Where this fails, raise the number and give the new
    /// digest beside it: a digest changed under the old number would leave each PC its verdict of
    /// other requests.
    #[test]
    fn the_trials_number_goes_with_what_it_sends() {
        let mut digest = Recorder(0xcbf2_9ce4_8422_2325);
        digest.value(&(LIKE, LIKE_AGAIN, SLOWEST, QP, QP_AGAIN));
        for (size, order) in STREAMS {
            digest.value(&order);
            let settings = settings_of(Some(7), size, order);
            let format = settings.input_format();
            let recorder = Recorder(digest.0);
            let mut stream = Stream {
                coder: Encoder::new(recorder, settings, &limits()).unwrap(),
                size,
                format,
                samples: Vec::new(),
                images: Vec::new(),
            };
            // All of it is sent, and nothing decodes it.
            assert_eq!(stream.run(order), Err("6 pictures sent".to_owned()));
            digest.0 = stream.coder.accelerator().0;
        }
        assert_eq!(
            (HEVC_TRIAL, format!("{:016x}", digest.0).as_str()),
            (1, "05ab9581f45aa6ff"),
            "the trial's number and the digest of what it sends"
        );
    }

    /// The middle picture's time is held to the slowest an encoder may be, whatever a few took.
    #[test]
    fn an_encoder_too_slow_is_refused_by_its_middle_picture() {
        let ms = |times: &[u64]| times.iter().map(|&t| Duration::from_millis(t)).collect();
        assert_eq!(
            quick(ms(&[400, 9, 8, 510, 7])),
            Ok(Duration::from_millis(9))
        );
        assert_eq!(quick(ms(&[75, 75, 75])), Ok(SLOWEST));
        let why = quick(ms(&[7, 76, 90])).unwrap_err();
        assert!(why.starts_with("76.0 ms"), "{why}");
        assert!(quick(Vec::new()).is_err());
    }

    /// On a driver that lists HEVC Main at a constant QP, its encoder does what the trial asks.
    /// Passes with a note where it lists none.
    #[cfg(unix)]
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn an_encoder_that_a_guest_uses_passes_the_trial() {
        let node = crate::vaapi::tested_node::render_node();
        let runtime = Arc::new(super::super::super::gated::GatedRuntime);
        let display = Display::open(&node, runtime).expect("a VA display");
        if hevc_to_try(&display).is_none() {
            eprintln!("{node}: not run: the driver lists no HEVC Main encoder at a constant QP");
            return;
        }
        let start = display.runtime().now();
        let passed = hevc_trial(&display);
        let took = display.runtime().elapsed_since(start).as_millis();
        eprintln!("{node}: {passed:?} in {took} ms");
        assert!(passed.is_ok(), "{passed:?}");
    }
}
