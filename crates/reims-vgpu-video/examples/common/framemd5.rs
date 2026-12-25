//! What h264-framemd5 and hevc-framemd5 do, over the decoder each names
//! ([`Decode`]): decode a stream and print each frame's MD5 over its planes,
//! packed, in the order the decoder emits them, as `frame <index> id
//! <sample> poc <poc> <md5>`, and the time spent to stderr.
//!
//! ```sh
//! <example> /dev/dri/renderD128 stream.mp4 [options]
//! ```
//!
//! On Windows the first argument is a DXGI adapter's LUID in hex, or
//! `default` for the adapter the driver picks.
//!
//! - An `.mp4` is read as VideoToolbox is handed a stream: the codec's
//!   record (`avcC` or `hvcC`) and length-prefixed samples. Anything else is
//!   an Annex B stream, split into access units.
//! - `--decode-order` emits in decode order instead of display order.
//! - `--length-size N` rewrites an MP4's samples and record to `N`-byte
//!   NAL lengths first.
//! - `--stride-pad N` reads back into planes with `N` spare bytes a row.
//! - `--hold N` keeps the last `N` frames alive, as a caller that is slow
//!   to drop them would.
//! - `--skip N` starts at the `N`th access unit (decode order), as a seek
//!   would. The RASL pictures an HEVC stream then skips give no frame, and
//!   are counted on stderr.
//! - `--targets`, on Linux, decodes each picture of a format the driver's
//!   check of decodes into targets passes into memory of the example's, as
//!   the VA-API arm decodes into a guest's output, hashes it from there and
//!   overwrites it at once, while the stream still predicts from it. The
//!   memory written last is the next picture's. A picture that went
//!   elsewhere ends the run, and stderr says how many lay in the memory
//!   ([`targets`]). It needs the crate's `testkit` feature.

use std::collections::VecDeque;
use std::process::ExitCode;
use std::time::Duration;

use reims_vgpu_video::codec::h264::OutputOrder;
use reims_vgpu_video::codec::h264::nal::LengthPrefixed;
use reims_vgpu_video::codec::hevc;
use reims_vgpu_video::core::backend::Chroma;
use reims_vgpu_video::core::runtime::{Runtime, StdRuntime};
use reims_vgpu_video::vaapi::{
    Display, Error, Frame, PlaneRows, ReadbackTimes, TargetCodec, TargetFor,
};
use reims_vgpu_video_conformance::md5::{Md5, self_test};
use reims_vgpu_video_conformance::mp4::Track;

#[cfg(windows)]
#[path = "adapter.rs"]
mod adapter;

#[cfg(all(unix, feature = "testkit"))]
#[path = "targets.rs"]
mod targets;

/// What `--targets` needs where there is none: no picture is handed a
/// target.
#[cfg(not(all(unix, feature = "testkit")))]
mod targets {
    use super::{Display, Frame, TargetCodec, TargetFor};

    pub struct Targets;

    impl Targets {
        pub fn new(_: &Display, _: TargetCodec) -> Result<Targets, String> {
            Err("--targets needs Linux and the crate's testkit feature".into())
        }

        pub fn target_for(&self, _: u64) -> Option<TargetFor> {
            None
        }

        pub fn take(&mut self, _: &Frame, _: [&mut [u8]; 2], _: usize) -> Result<bool, String> {
            Ok(false)
        }

        pub fn summary(&self) -> String {
            String::new()
        }
    }
}

use targets::Targets;

/// A codec's decoder, and how its streams are read.
pub trait Decode: Sized {
    /// The example's name, which its usage and errors begin with.
    const NAME: &'static str;
    /// Whose targets' check `--targets` asks.
    const CODEC: TargetCodec;
    /// The byte of the codec's record whose low two bits are the NAL
    /// lengths' size less one.
    const LENGTH_SIZE_BYTE: usize;

    fn track(file: &[u8]) -> Result<Track, String>;
    fn length_size(record: &[u8]) -> Result<u8, String>;
    fn access_units(stream: &[u8]) -> Vec<&[u8]>;

    fn new(display: &Display, record: &[u8]) -> Result<Self, Error>;
    fn new_annex_b(display: &Display) -> Self;
    fn set_output_order(&mut self, order: OutputOrder);
    fn decode_into(
        &mut self,
        sample: &[u8],
        id: u64,
        target: Option<TargetFor>,
    ) -> Result<Vec<Frame>, Error>;
    fn flush(&mut self) -> Result<Vec<Frame>, Error>;
    fn profile_name(&self) -> Option<&'static str>;
}

/// The example's `main`.
pub fn main<D: Decode>() -> ExitCode {
    match run::<D>() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}: {e}", D::NAME);
            ExitCode::FAILURE
        }
    }
}

struct Options {
    node: String,
    input: String,
    order: OutputOrder,
    length_size: Option<u8>,
    stride_pad: usize,
    hold: usize,
    skip: usize,
    targets: bool,
}

fn options(name: &str) -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut options = Options {
        node: String::new(),
        input: String::new(),
        order: OutputOrder::Display,
        length_size: None,
        stride_pad: 0,
        hold: 0,
        skip: 0,
        targets: false,
    };
    while let Some(arg) = args.next() {
        let mut number = |option: &str| -> Result<usize, String> {
            args.next()
                .and_then(|v| v.parse().ok())
                .ok_or(format!("{option} takes a number"))
        };
        match arg.as_str() {
            "--decode-order" => options.order = OutputOrder::Decode,
            "--length-size" => {
                let n = number("--length-size")?;
                if !(1..=4).contains(&n) {
                    return Err("--length-size is 1 to 4".into());
                }
                options.length_size = Some(n as u8);
            }
            "--stride-pad" => options.stride_pad = number("--stride-pad")?,
            "--hold" => options.hold = number("--hold")?,
            "--skip" => options.skip = number("--skip")?,
            "--targets" => options.targets = true,
            _ => positional.push(arg),
        }
    }
    let [node, input] = <[String; 2]>::try_from(positional)
        .map_err(|_| format!("usage: {name} <render node> <stream> [options]"))?;
    options.node = node;
    options.input = input;
    Ok(options)
}

/// Rewrites a sample's NAL lengths from `from` bytes to `to`.
fn relength(sample: &[u8], from: u8, to: u8) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(sample.len());
    for unit in LengthPrefixed::new(sample, from) {
        let unit = unit.map_err(|e| e.to_string())?;
        let len = (unit.len() as u64).to_be_bytes();
        let to = usize::from(to);
        if len[..8 - to].iter().any(|&b| b != 0) {
            return Err(format!(
                "a {}-byte NAL unit needs a longer length",
                unit.len()
            ));
        }
        out.extend_from_slice(&len[8 - to..]);
        out.extend_from_slice(unit);
    }
    Ok(out)
}

struct Reader {
    y: Vec<u8>,
    uv: Vec<u8>,
    pad: usize,
    index: usize,
    readback: Duration,
    /// The readback's stages, as the frames' pool counted them.
    stages: ReadbackTimes,
    bit_depth: u32,
    /// The memory the pictures are decoded into, with `--targets`.
    targets: Option<Targets>,
}

impl Reader {
    fn emit(&mut self, frame: &Frame) -> Result<(), String> {
        let sample = if frame.bit_depth() > 8 { 2 } else { 1 };
        self.bit_depth = frame.bit_depth();
        let (w, h) = (frame.width() as usize * sample, frame.height() as usize);
        // 4:4:4's chroma rows hold a Cb and a Cr a pixel, each as many rows as luma's; 4:2:2's
        // a pair for each two pixels, as many rows; 4:2:0's a pair for each two, half as many.
        let pairs = (frame.width() as usize).div_ceil(2) * 2 * sample;
        let (uv_w, uv_h) = match frame.chroma() {
            Chroma::Yuv444 => (2 * w, h),
            Chroma::Yuv422 => (pairs, h),
            Chroma::Yuv420 => (w, h / 2),
        };
        let (stride, uv_stride) = (w + self.pad, uv_w + self.pad);
        self.y.resize(stride * h, 0);
        self.uv.resize(uv_stride * uv_h, 0);
        let start = StdRuntime.now();
        let in_target = match &mut self.targets {
            Some(targets) => targets.take(frame, [&mut self.y, &mut self.uv], self.pad)?,
            None => false,
        };
        if !in_target {
            let back = frame.read_back().map_err(|e| e.to_string())?;
            let y = PlaneRows {
                bytes: &mut self.y,
                bytes_per_row: stride,
                rows: h,
                row_bytes: w,
            };
            let uv = PlaneRows {
                bytes: &mut self.uv,
                bytes_per_row: uv_stride,
                rows: uv_h,
                row_bytes: uv_w,
            };
            if frame.is_packed() {
                back.copy_packed_into(y, uv)
            } else {
                back.copy_into(y, uv)
            }
            .map_err(|e| e.to_string())?;
            drop(back);
        }
        self.readback += StdRuntime.elapsed_since(start);
        self.stages = frame.readback_times();
        let mut md5 = Md5::new();
        for row in self.y.chunks(stride).take(h) {
            md5.update(&row[..w]);
        }
        for row in self.uv.chunks(uv_stride).take(uv_h) {
            md5.update(&row[..uv_w]);
        }
        println!(
            "frame {} id {} poc {} {}",
            self.index,
            frame.id(),
            frame.poc(),
            md5.hex()
        );
        self.index += 1;
        Ok(())
    }
}

fn run<D: Decode>() -> Result<(), String> {
    if !self_test() {
        return Err("MD5 fails its own test vectors".into());
    }
    let options = options(D::NAME)?;
    #[cfg(target_os = "linux")]
    let display = Display::open(&options.node, StdRuntime::shared()).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    let display = Display::open_adapter(adapter::luid(&options.node)?, StdRuntime::shared())
        .map_err(|e| e.to_string())?;
    let file = std::fs::read(&options.input).map_err(|e| format!("{}: {e}", options.input))?;
    let (mut decoder, samples) = if options.input.ends_with(".mp4") {
        let track = D::track(&file)?;
        let mut record = track.avcc;
        let from = D::length_size(&record)?;
        let mut samples = Vec::with_capacity(track.samples.len());
        for &(offset, size) in &track.samples {
            let sample = file
                .get(offset..offset + size)
                .ok_or("sample past the file's end")?;
            samples.push(match options.length_size {
                Some(to) => relength(sample, from, to)?,
                None => sample.to_vec(),
            });
        }
        if let Some(to) = options.length_size {
            let byte = &mut record[D::LENGTH_SIZE_BYTE];
            *byte = (*byte & !3) | (to - 1);
        }
        let decoder = D::new(&display, &record).map_err(|e| e.to_string())?;
        (decoder, samples)
    } else {
        let units = D::access_units(&file);
        (
            D::new_annex_b(&display),
            units.into_iter().map(<[u8]>::to_vec).collect(),
        )
    };
    decoder.set_output_order(options.order);
    let mut reader = Reader {
        y: Vec::new(),
        uv: Vec::new(),
        pad: options.stride_pad,
        index: 0,
        readback: Duration::ZERO,
        stages: ReadbackTimes::default(),
        bit_depth: 0,
        targets: match options.targets {
            true => Some(Targets::new(&display, D::CODEC)?),
            false => None,
        },
    };
    let mut held = VecDeque::new();
    let mut skipped = 0usize;
    let start = StdRuntime.now();
    for (id, sample) in samples.iter().enumerate().skip(options.skip) {
        let id = id as u64;
        let target = reader.targets.as_ref().and_then(|t| t.target_for(id));
        let frames = match decoder.decode_into(sample, id, target) {
            Ok(frames) => frames,
            Err(Error::HevcBitstream(hevc::Error::SkippedLeadingPicture)) => {
                skipped += 1;
                continue;
            }
            Err(e) => return Err(format!("sample {id}: {e}")),
        };
        for frame in frames {
            reader.emit(&frame)?;
            if options.hold > 0 {
                held.push_back(frame);
                if held.len() > options.hold {
                    held.pop_front();
                }
            }
        }
    }
    for frame in decoder.flush().map_err(|e| e.to_string())? {
        reader.emit(&frame)?;
    }
    if let Some(targets) = &reader.targets {
        eprintln!("{}", targets.summary());
    }
    let total = StdRuntime.elapsed_since(start);
    let stages = reader.stages;
    let per_frame = |d: Duration| d.as_secs_f64() * 1e3 / stages.frames.max(1) as f64;
    eprintln!(
        "readback a frame: wait {:.2} ms, transfer {:.2} ms, copy {:.2} ms ({} frames)",
        per_frame(stages.wait),
        per_frame(stages.transfer),
        per_frame(stages.copy),
        stages.frames
    );
    eprintln!(
        "{} samples, {} frames, {skipped} RASL skipped, profile {}, {} bits, {:.3} s ({:.1} fps), readback {:.3} s",
        samples.len() - options.skip.min(samples.len()),
        reader.index,
        decoder.profile_name().unwrap_or("none"),
        reader.bit_depth,
        total.as_secs_f64(),
        reader.index as f64 / total.as_secs_f64(),
        reader.readback.as_secs_f64()
    );
    Ok(())
}
