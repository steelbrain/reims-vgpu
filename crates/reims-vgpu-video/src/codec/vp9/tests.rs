//! VP9's superframes, uncompressed headers and decoding process, on frames
//! written here from the specification's syntax and an accelerator that
//! records what it is asked to decode, and on the streams libvpx made for
//! the hardware tests (`tests/`, with their reference frames' MD5s). The
//! compressed headers and tiles are placeholders: nothing here decodes
//! samples.

mod fuzz;

use std::sync::Arc;

use super::config::VpCodecConfiguration;
use super::header::{self, FrameHeader, State};
use super::quant::{self, SegmentParams};
use super::superframe;
use super::*;

/// Profile 0's stream: 640x360, 30 frames of ffmpeg's `testsrc2` coded by
/// libvpx-vp9 (two passes, altref frames on, so three superframes of a
/// hidden frame and a shown one), in IVF.
pub(crate) const PROFILE_0_IVF: &[u8] = include_bytes!("tests/vp9p0.ivf");
/// Profile 2's, at 10 bits, made the same way.
pub(crate) const PROFILE_2_IVF: &[u8] = include_bytes!("tests/vp9p2.ivf");
/// The MD5 of each frame of [`PROFILE_0_IVF`] as libvpx's `vpxdec` decodes
/// it, over its NV12 planes (luma, then interleaved Cb and Cr), one a line,
/// as the hardware tests read their frames back. ffmpeg's own VP9 decoder
/// gives the same frames.
pub(crate) const PROFILE_0_MD5: &str = include_str!("tests/vp9p0.md5");
/// Likewise for [`PROFILE_2_IVF`], over P010 planes: each sample in the
/// high bits of a 16-bit little-endian word.
pub(crate) const PROFILE_2_MD5: &str = include_str!("tests/vp9p2.md5");

/// A profile 0 stream whose inter frames change size: 30 frames of ffmpeg's
/// `testsrc2` at each size, coded by libvpx-vp9 in one pass with no altref
/// frames, its size changed between frames with `vpx_codec_enc_config_set`,
/// as libvpx's own resize test changes it, in IVF. Its key frame is its first;
/// each frame after a change predicts from frames of the size before, scaled
/// (8.5.2.3): [`RESIZE_SIZES`].
pub(crate) const RESIZE_IVF: &[u8] = include_bytes!("tests/vp9resize.ivf");
/// The MD5 of each frame of [`RESIZE_IVF`] as libvpx's `vpxdec` decodes it, at
/// its own size, over NV12 planes as [`PROFILE_0_MD5`] is. ffmpeg's own VP9
/// decoder gives the same frames.
pub(crate) const RESIZE_MD5: &str = include_str!("tests/vp9resize.md5");
/// [`RESIZE_IVF`]'s sizes: each from the frame it names to the next's.
pub(crate) const RESIZE_SIZES: [(usize, (u32, u32)); 5] = [
    (0, (352, 288)),
    (8, (176, 144)),
    (14, (264, 216)),
    (20, (352, 288)),
    (26, (320, 240)),
];

/// The size of [`RESIZE_IVF`]'s frame `frame`.
pub(crate) fn resize_size(frame: usize) -> (u32, u32) {
    let (_, size) = (RESIZE_SIZES.iter().rev())
        .find(|(first, _)| *first <= frame)
        .expect("the first frame's size");
    *size
}

/// A profile 0 stream of spatial layers, as a video call's: 20 frames of
/// ffmpeg's `testsrc2` at 640x360, coded by libvpx in one pass through its
/// public API (`VP9E_SET_SVC`), one key frame, each sample a superframe of
/// the picture at 160x90, 320x180 and 640x360, all three shown frames, each
/// predicted from the one before it in the sample too, in IVF. From the third
/// sample on the smallest names the largest's slot, four times its size, as a
/// reference no block of it uses.
pub(crate) const LAYERS_IVF: &[u8] = include_bytes!("tests/vp9svc.ivf");
/// The MD5 of each sample's frame of [`LAYERS_IVF`] as libvpx's decoder
/// answers it, the largest layer, over NV12 planes as [`PROFILE_0_MD5`] is.
/// ffmpeg's own VP9 decoder gives the same frames of that size.
pub(crate) const LAYERS_MD5: &str = include_str!("tests/vp9svc.md5");

/// A libvpx stream of one of VP9's formats past profile 0 and profile 2 at 10
/// bits: 352x288, 20 frames of ffmpeg's `testsrc2` coded by libvpx-vp9 (two
/// passes, altref frames on, so hidden frames in superframes), in IVF, with
/// each frame's MD5 as `vpxdec` decodes it over the guest's two planes of its
/// format: luma, then Cb and Cr interleaved at the chroma's resolution, a
/// sample past 8 bits a little-endian 16-bit word with its bits at the top
/// (ffmpeg's `p012`, `nv16`, `p210`, `p212`, `nv24`, `p410` and `p412`, whose
/// framemd5 of ffmpeg's own VP9 decoder gives the same).
pub(crate) struct FormatStream {
    pub(crate) name: &'static str,
    pub(crate) profile: u8,
    pub(crate) chroma: crate::core::backend::Chroma,
    pub(crate) depth: u8,
    pub(crate) ivf: &'static [u8],
    pub(crate) md5: &'static str,
}

/// The streams of profile 2 at 12 bits and of profiles 1 and 3.
pub(crate) const FORMAT_STREAMS: [FormatStream; 7] = {
    use crate::core::backend::Chroma::{Yuv420, Yuv422, Yuv444};
    macro_rules! stream {
        ($name:literal, $profile:literal, $chroma:expr, $depth:literal) => {
            FormatStream {
                name: $name,
                profile: $profile,
                chroma: $chroma,
                depth: $depth,
                ivf: include_bytes!(concat!("tests/", $name, ".ivf")),
                md5: include_str!(concat!("tests/", $name, ".md5")),
            }
        };
    }
    [
        stream!("vp9p2-12", 2, Yuv420, 12),
        stream!("vp9p1-422", 1, Yuv422, 8),
        stream!("vp9p1-444", 1, Yuv444, 8),
        stream!("vp9p3-422-10", 3, Yuv422, 10),
        stream!("vp9p3-422-12", 3, Yuv422, 12),
        stream!("vp9p3-444-10", 3, Yuv444, 10),
        stream!("vp9p3-444-12", 3, Yuv444, 12),
    ]
};

/// An IVF file's frames: each frame record's bytes after its 12-byte
/// header.
pub(crate) fn ivf_frames(file: &[u8]) -> Vec<&[u8]> {
    assert_eq!(&file[..4], b"DKIF", "an IVF file");
    let header = usize::from(u16::from_le_bytes([file[6], file[7]]));
    let mut frames = Vec::new();
    let mut at = header;
    while at + 12 <= file.len() {
        let size = u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        frames.push(&file[at + 12..at + 12 + size]);
        at += 12 + size;
    }
    frames
}

/// Writes syntax elements, most significant bit first.
#[derive(Default)]
pub(crate) struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    pub(crate) fn f(&mut self, n: u32, value: u32) -> &mut Self {
        for i in (0..n).rev() {
            self.bits.push((value >> i) & 1 == 1);
        }
        self
    }

    pub(crate) fn bit(&mut self, value: bool) -> &mut Self {
        self.bits.push(value);
        self
    }

    /// `su(n)`.
    pub(crate) fn su(&mut self, n: u32, value: i32) -> &mut Self {
        self.f(n, value.unsigned_abs()).bit(value < 0)
    }

    /// The bits, zero-padded to a byte.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.bits
            .chunks(8)
            .map(|byte| {
                byte.iter()
                    .enumerate()
                    .fold(0u8, |acc, (i, &bit)| acc | (u8::from(bit) << (7 - i)))
            })
            .collect()
    }
}

/// Each reference's and mode's loop filter delta a frame updates, `None`
/// for one it leaves.
pub(crate) type Deltas = ([Option<i32>; 4], [Option<i32>; 2]);

/// The tree probabilities a segmentation map update codes, `None` for one
/// left at 255, and the prediction probabilities where it is temporal.
pub(crate) type MapProbs = ([Option<u32>; 7], Option<[Option<u32>; 3]>);

/// A recorded frame: its picture, header, the slots' pictures and sizes,
/// and segment 0's derived values.
pub(crate) type Recorded = (
    u32,
    FrameHeader,
    [Option<(u32, u32, u32)>; 8],
    SegmentParams,
);

/// What a frame's uncompressed header says, for [`FrameSpec::write`].
#[derive(Clone)]
pub(crate) struct FrameSpec {
    pub(crate) profile: u32,
    pub(crate) show_existing: Option<u32>,
    pub(crate) key: bool,
    pub(crate) show: bool,
    pub(crate) error_resilient: bool,
    pub(crate) intra_only: bool,
    pub(crate) reset_frame_context: u32,
    /// Profile 2's `ten_or_twelve_bit`.
    pub(crate) twelve_bit: bool,
    pub(crate) color_space: u32,
    pub(crate) full_range: bool,
    /// Profiles 1 and 3: `subsampling_x`, `subsampling_y`.
    pub(crate) subsampling: (bool, bool),
    pub(crate) refresh: u32,
    pub(crate) refs: [u32; 3],
    pub(crate) sign_bias: [bool; 3],
    /// Where an inter frame takes its size from a reference: its position
    /// among `refs`; `None` codes the size.
    pub(crate) size_from_ref: Option<usize>,
    pub(crate) size: (u32, u32),
    pub(crate) render: Option<(u32, u32)>,
    pub(crate) high_precision_mv: bool,
    /// `None` is switchable; else the coded literal.
    pub(crate) filter: Option<u32>,
    pub(crate) refresh_context: bool,
    pub(crate) parallel: bool,
    pub(crate) context_idx: u32,
    pub(crate) filter_level: u32,
    pub(crate) sharpness: u32,
    /// `loop_filter_delta_enabled`, and the deltas updated: each
    /// reference's and mode's, `None` for one not updated.
    pub(crate) deltas: Option<Deltas>,
    pub(crate) base_q: u32,
    pub(crate) delta_q: [i32; 3],
    pub(crate) segmentation: Option<SegmentationSpec>,
    /// Tile column increments coded (each a 1), then a 0 where room is
    /// left; and `tile_rows_log2`.
    pub(crate) tile_cols_increments: u32,
    pub(crate) tile_rows: u32,
    /// `header_size_in_bytes`; the frame then has that many bytes of
    /// compressed header and `tile_bytes` of tiles.
    pub(crate) compressed: u32,
    pub(crate) tile_bytes: usize,
}

/// What `segmentation_params()` codes of an enabled segmentation.
#[derive(Clone, Default)]
pub(crate) struct SegmentationSpec {
    pub(crate) update_map: Option<MapProbs>,
    /// `segmentation_abs_or_delta_update`, and each segment's features:
    /// `None` not enabled.
    pub(crate) update_data: Option<(bool, [[Option<i32>; 4]; 8])>,
}

impl FrameSpec {
    /// A profile 0 key frame of `width` by `height`.
    pub(crate) fn key(width: u32, height: u32) -> Self {
        Self {
            profile: 0,
            show_existing: None,
            key: true,
            show: true,
            error_resilient: false,
            intra_only: false,
            reset_frame_context: 0,
            twelve_bit: false,
            color_space: 2,
            full_range: false,
            subsampling: (true, true),
            refresh: 0xff,
            refs: [0, 1, 2],
            sign_bias: [false; 3],
            size_from_ref: None,
            size: (width, height),
            render: None,
            high_precision_mv: false,
            filter: Some(1),
            refresh_context: true,
            parallel: false,
            context_idx: 0,
            filter_level: 10,
            sharpness: 0,
            deltas: Some(([None; 4], [None; 2])),
            base_q: 60,
            delta_q: [0; 3],
            segmentation: None,
            tile_cols_increments: 0,
            tile_rows: 0,
            compressed: 4,
            tile_bytes: 8,
        }
    }

    /// An inter frame of the same size, predicting from slots 0, 1 and 2,
    /// refreshing slot 0.
    pub(crate) fn inter(width: u32, height: u32) -> Self {
        Self {
            key: false,
            refresh: 1,
            size_from_ref: Some(0),
            ..Self::key(width, height)
        }
    }

    pub(crate) fn write(&self) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.f(2, 2)
            .bit(self.profile & 1 == 1)
            .bit(self.profile >> 1 == 1);
        if self.profile == 3 {
            w.bit(false);
        }
        if let Some(index) = self.show_existing {
            w.bit(true).f(3, index);
            return w.bytes();
        }
        w.bit(false)
            .bit(!self.key)
            .bit(self.show)
            .bit(self.error_resilient);
        let color = |w: &mut BitWriter| {
            if self.profile >= 2 {
                w.bit(self.twelve_bit);
            }
            w.f(3, self.color_space);
            if self.color_space != 7 {
                w.bit(self.full_range);
                if self.profile == 1 || self.profile == 3 {
                    w.bit(self.subsampling.0).bit(self.subsampling.1).bit(false);
                }
            } else if self.profile == 1 || self.profile == 3 {
                w.bit(false);
            }
        };
        let size = |w: &mut BitWriter, (width, height): (u32, u32)| {
            w.f(16, width - 1).f(16, height - 1);
        };
        // render_size() follows the frame's size in every branch.
        let render = |w: &mut BitWriter| match self.render {
            Some((width, height)) => {
                w.bit(true).f(16, width - 1).f(16, height - 1);
            }
            None => {
                w.bit(false);
            }
        };
        let sync = |w: &mut BitWriter| {
            w.f(8, 0x49).f(8, 0x83).f(8, 0x42);
        };
        if self.key {
            sync(&mut w);
            color(&mut w);
            size(&mut w, self.size);
            render(&mut w);
        } else {
            if !self.show {
                w.bit(self.intra_only);
            }
            if !self.error_resilient {
                w.f(2, self.reset_frame_context);
            }
            if self.intra_only {
                sync(&mut w);
                if self.profile > 0 {
                    color(&mut w);
                }
                w.f(8, self.refresh);
                size(&mut w, self.size);
                render(&mut w);
            } else {
                w.f(8, self.refresh);
                for (index, bias) in self.refs.iter().zip(self.sign_bias) {
                    w.f(3, *index).bit(bias);
                }
                match self.size_from_ref {
                    Some(found) => {
                        for i in 0..=found {
                            w.bit(i == found);
                        }
                    }
                    None => {
                        w.bit(false).bit(false).bit(false);
                        size(&mut w, self.size);
                    }
                }
                render(&mut w);
            }
        }
        if !self.key && !self.intra_only {
            w.bit(self.high_precision_mv);
            match self.filter {
                None => w.bit(true),
                Some(literal) => w.bit(false).f(2, literal),
            };
        }
        if !self.error_resilient {
            w.bit(self.refresh_context).bit(self.parallel);
        }
        w.f(2, self.context_idx);
        w.f(6, self.filter_level).f(3, self.sharpness);
        match &self.deltas {
            None => {
                w.bit(false);
            }
            Some((refs, modes)) => {
                w.bit(true);
                let update = refs.iter().chain(modes.iter()).any(Option::is_some);
                w.bit(update);
                if update {
                    for delta in refs.iter().chain(modes.iter()) {
                        match delta {
                            Some(value) => w.bit(true).su(6, *value),
                            None => w.bit(false),
                        };
                    }
                }
            }
        }
        w.f(8, self.base_q);
        for delta in self.delta_q {
            if delta == 0 {
                w.bit(false);
            } else {
                w.bit(true).su(4, delta);
            }
        }
        match &self.segmentation {
            None => {
                w.bit(false);
            }
            Some(seg) => {
                w.bit(true);
                match &seg.update_map {
                    None => {
                        w.bit(false);
                    }
                    Some((tree, pred)) => {
                        w.bit(true);
                        let prob = |w: &mut BitWriter, p: &Option<u32>| match p {
                            Some(p) => {
                                w.bit(true).f(8, *p);
                            }
                            None => {
                                w.bit(false);
                            }
                        };
                        for p in tree {
                            prob(&mut w, p);
                        }
                        match pred {
                            None => {
                                w.bit(false);
                            }
                            Some(pred) => {
                                w.bit(true);
                                for p in pred {
                                    prob(&mut w, p);
                                }
                            }
                        }
                    }
                }
                match &seg.update_data {
                    None => {
                        w.bit(false);
                    }
                    Some((absolute, features)) => {
                        w.bit(true).bit(*absolute);
                        for segment in features {
                            for (level, feature) in segment.iter().enumerate() {
                                match feature {
                                    None => {
                                        w.bit(false);
                                    }
                                    Some(value) => {
                                        w.bit(true);
                                        let bits = [8, 6, 2, 0][level];
                                        w.f(bits, value.unsigned_abs());
                                        if level < 2 {
                                            w.bit(*value < 0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // tile_info(): the increments asked for, then a 0 where the
        // frame's width leaves room for more.
        let (min, max) = tile_bounds(self.size.0);
        for _ in 0..self.tile_cols_increments {
            w.bit(true);
        }
        if min + self.tile_cols_increments < max {
            w.bit(false);
        }
        match self.tile_rows {
            0 => w.bit(false),
            1 => w.bit(true).bit(false),
            _ => w.bit(true).bit(true),
        };
        w.f(16, self.compressed);
        let mut bytes = w.bytes();
        bytes.extend(std::iter::repeat_n(0xa5, self.compressed as usize));
        bytes.extend(std::iter::repeat_n(0x5a, self.tile_bytes));
        bytes
    }
}

/// `calc_min_log2_tile_cols()` and `calc_max_log2_tile_cols()` for a
/// frame `width` wide.
fn tile_bounds(width: u32) -> (u32, u32) {
    let sb64 = width.div_ceil(8).div_ceil(8);
    let mut min = 0;
    while (64 << min) < sb64 {
        min += 1;
    }
    let mut max = 1;
    while (sb64 >> max) >= 4 {
        max += 1;
    }
    (min, max - 1)
}

/// A superframe of `frames`, with sizes of `size_bytes` bytes.
pub(crate) fn superframe(frames: &[Vec<u8>], size_bytes: usize) -> Vec<u8> {
    let marker = 0xc0 | (((size_bytes - 1) as u8) << 3) | (frames.len() - 1) as u8;
    let mut out: Vec<u8> = frames.concat();
    out.push(marker);
    for frame in frames {
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes()[..size_bytes]);
    }
    out.push(marker);
    out
}

/// An accelerator that records each frame it is asked to decode, and
/// fails where told to.
#[derive(Default)]
pub(crate) struct Recording {
    pub(crate) configured: Vec<Format>,
    pub(crate) next: u32,
    /// Each frame's picture, header, the slots' pictures, and segment 0's
    /// derived values.
    pub(crate) frames: Vec<Recorded>,
    pub(crate) fail_next: bool,
    /// Whether its decoder's late work is done, and the decoder not renewed since.
    late_work_done: bool,
}

impl Accelerator for Recording {
    type Picture = u32;
    type Error = Error;

    fn configure(&mut self, format: &Format) -> Result<(), Error> {
        self.configured.push(*format);
        Ok(())
    }

    fn renew(&mut self) -> bool {
        std::mem::take(&mut self.late_work_done)
    }

    fn new_picture(&mut self) -> Result<u32, Error> {
        self.next += 1;
        Ok(self.next)
    }

    fn decode_frame(&mut self, picture: &u32, params: &FrameParams<'_, u32>) -> Result<(), Error> {
        if std::mem::take(&mut self.fail_next) {
            return Err(Error::Unsupported("the test's failure"));
        }
        let header = params.header;
        let uncompressed = usize::from(header.uncompressed_header_size);
        assert!(uncompressed + usize::from(header.header_size_in_bytes) <= params.frame.len());
        let slots = params
            .references
            .each_ref()
            .map(|r| r.as_ref().map(|r| (*r.picture, r.width, r.height)));
        self.frames
            .push((*picture, header.clone(), slots, params.segments[0]));
        Ok(())
    }
}

fn parse(frame: &[u8], state: &State) -> Result<(FrameHeader, State), Error> {
    header::parse(frame, state, &[Some((640, 360)); 8])
}

#[test]
fn a_sample_without_an_index_is_one_frame() {
    let frame = FrameSpec::key(64, 64).write();
    assert_eq!(superframe::frames(&frame).unwrap(), vec![&frame[..]]);
}

#[test]
fn a_superframe_splits_into_its_frames_at_every_size_width() {
    let a = FrameSpec::key(64, 64).write();
    let b = FrameSpec::inter(64, 64).write();
    for size_bytes in 1..=4 {
        let sample = superframe(&[a.clone(), b.clone()], size_bytes);
        let frames = superframe::frames(&sample).unwrap();
        assert_eq!(frames, vec![&a[..], &b[..]], "{size_bytes}-byte sizes");
    }
}

#[test]
fn hostile_superframe_indexes_are_refused_or_read_as_one_frame() {
    let a = FrameSpec::key(64, 64).write();
    // Sizes past the bytes before the index.
    let mut past = superframe(std::slice::from_ref(&a), 2);
    let at = past.len() - 3;
    past[at] = 0xff;
    past[at + 1] = 0xff;
    assert_eq!(superframe::frames(&past), Err(Error::BadSuperframe));
    // A frame of no bytes.
    let mut empty = superframe(&[a.clone(), vec![1]], 1);
    let at = empty.len() - 2;
    empty[at] = 0;
    assert_eq!(superframe::frames(&empty), Err(Error::BadSuperframe));
    // Four-byte sizes that overflow when added.
    let mut huge = superframe(&[a.clone(), a.clone()], 4);
    let index = huge.len() - 9;
    huge[index..index + 8].fill(0xff);
    assert_eq!(superframe::frames(&huge), Err(Error::BadSuperframe));
    // A marker with no twin where the index would begin: one frame.
    let mut lone = a.clone();
    lone.push(0xc1);
    assert_eq!(superframe::frames(&lone).unwrap(), vec![&lone[..]]);
    // A marker longer than the sample: one frame.
    assert_eq!(superframe::frames(&[0xdf]).unwrap(), vec![&[0xdf][..]]);
    assert_eq!(superframe::frames(&[]), Err(Error::EmptySample));
}

#[test]
fn every_truncation_of_a_superframe_is_refused_or_split_within_it() {
    let sample = superframe(
        &[
            FrameSpec::key(64, 64).write(),
            FrameSpec::inter(64, 64).write(),
        ],
        2,
    );
    for len in 0..sample.len() {
        let cut = &sample[..len];
        if let Ok(frames) = superframe::frames(cut) {
            let total: usize = frames.iter().map(|f| f.len()).sum();
            assert!(total <= len);
        }
    }
}

#[test]
fn a_key_frame_header_reads_as_written() {
    let mut spec = FrameSpec::key(1920, 1080);
    spec.render = Some((1920, 1072));
    spec.tile_cols_increments = 2;
    spec.tile_rows = 1;
    spec.delta_q = [-3, 0, 5];
    let frame = spec.write();
    let (header, state) = parse(&frame, &State::default()).unwrap();
    assert!(header.key_frame && header.show_frame && header.is_intra());
    assert_eq!(header.profile, 0);
    assert_eq!((header.width, header.height), (1920, 1080));
    assert_eq!((header.render_width, header.render_height), (1920, 1072));
    assert_eq!(header.refresh_frame_flags, 0xff);
    assert_eq!(header.color.bit_depth, 8);
    assert_eq!(header.color.color_space, 2);
    assert!(header.color.subsampling_x && header.color.subsampling_y);
    // 1920 is 30 superblocks: tile columns of 1 to 4 (log2 0 to 2).
    assert_eq!(header.tile_cols_log2, 2);
    assert_eq!(header.tile_rows_log2, 1);
    assert_eq!(header.quantization.base_q_idx, 60);
    assert_eq!(header.quantization.delta_q_y_dc, -3);
    assert_eq!(header.quantization.delta_q_uv_ac, 5);
    assert!(!header.quantization.lossless());
    assert_eq!(header.loop_filter.level, 10);
    assert_eq!(header.loop_filter.ref_deltas, [1, 0, -1, -1]);
    assert_eq!(header.header_size_in_bytes, 4);
    assert_eq!(
        usize::from(header.uncompressed_header_size) + 4 + 8,
        frame.len()
    );
    assert_eq!(state.color, Some(header.color));
}

#[test]
fn profile_2_reads_ten_and_twelve_bits() {
    let mut spec = FrameSpec::key(64, 64);
    spec.profile = 2;
    let (header, _) = parse(&spec.write(), &State::default()).unwrap();
    assert_eq!((header.profile, header.color.bit_depth), (2, 10));
    spec.twelve_bit = true;
    let (header, _) = parse(&spec.write(), &State::default()).unwrap();
    assert_eq!(header.color.bit_depth, 12);
}

#[test]
fn an_inter_frame_takes_its_size_from_the_reference_it_names() {
    let (_, state) = parse(&FrameSpec::key(640, 360).write(), &State::default()).unwrap();
    let mut spec = FrameSpec::inter(0, 0);
    spec.refs = [3, 5, 7];
    spec.size_from_ref = Some(1);
    spec.filter = None;
    spec.high_precision_mv = true;
    let mut sizes = [None; 8];
    sizes[5] = Some((320, 180));
    let (header, _) = header::parse(&spec.write(), &state, &sizes).unwrap();
    assert_eq!((header.width, header.height), (320, 180));
    assert_eq!(header.ref_frame_idx, [3, 5, 7]);
    assert_eq!(header.interp_filter, header::SWITCHABLE);
    assert!(header.allow_high_precision_mv);
    // An empty slot gives no size.
    sizes[5] = None;
    assert_eq!(
        header::parse(&spec.write(), &state, &sizes),
        Err(Error::MissingReference)
    );
}

#[test]
fn the_interpolation_filter_is_numbered_as_libvpx_numbers_it() {
    let (_, state) = parse(&FrameSpec::key(64, 64).write(), &State::default()).unwrap();
    // The coded literal 0 is EIGHTTAP_SMOOTH (1), 1 EIGHTTAP (0).
    for (literal, filter) in [(0, 1), (1, 0), (2, 2), (3, 3)] {
        let mut spec = FrameSpec::inter(64, 64);
        spec.filter = Some(literal);
        let (header, _) = parse(&spec.write(), &state).unwrap();
        assert_eq!(header.interp_filter, filter, "literal {literal}");
    }
}

#[test]
fn loop_filter_deltas_last_until_an_intra_frame_resets_them() {
    let mut key = FrameSpec::key(64, 64);
    key.deltas = Some(([None, Some(5), None, Some(-7)], [Some(3), None]));
    let (header, state) = parse(&key.write(), &State::default()).unwrap();
    assert_eq!(header.loop_filter.ref_deltas, [1, 5, -1, -7]);
    assert_eq!(header.loop_filter.mode_deltas, [3, 0]);
    // An inter frame that updates none keeps them.
    let mut inter = FrameSpec::inter(64, 64);
    inter.deltas = Some(([None; 4], [None; 2]));
    let (header, state) = parse(&inter.write(), &state).unwrap();
    assert_eq!(header.loop_filter.ref_deltas, [1, 5, -1, -7]);
    // A key frame starts them afresh.
    let (header, _) = parse(&FrameSpec::key(64, 64).write(), &state).unwrap();
    assert_eq!(header.loop_filter.ref_deltas, [1, 0, -1, -1]);
    assert_eq!(header.loop_filter.mode_deltas, [0, 0]);
}

#[test]
fn segmentation_features_last_until_an_intra_or_error_resilient_frame() {
    let mut features = [[None; 4]; 8];
    features[2] = [Some(-20), Some(9), Some(3), Some(0)];
    let mut key = FrameSpec::key(64, 64);
    key.segmentation = Some(SegmentationSpec {
        update_map: Some(([Some(10), None, None, None, None, None, Some(200)], None)),
        update_data: Some((false, features)),
    });
    let (header, state) = parse(&key.write(), &State::default()).unwrap();
    let seg = &header.segmentation;
    assert!(seg.enabled && seg.update_map && !seg.temporal_update);
    assert_eq!(seg.tree_probs, [10, 255, 255, 255, 255, 255, 200]);
    assert_eq!(seg.pred_probs, [255; 3]);
    assert_eq!(seg.feature_enabled[2], [true; 4]);
    assert_eq!(seg.feature_data[2], [-20, 9, 3, 0]);
    // An inter frame with segmentation on but nothing updated keeps all.
    let mut inter = FrameSpec::inter(64, 64);
    inter.segmentation = Some(SegmentationSpec::default());
    let (header, state) = parse(&inter.write(), &state).unwrap();
    let seg = &header.segmentation;
    assert!(seg.enabled && !seg.update_map);
    assert_eq!(seg.feature_data[2], [-20, 9, 3, 0]);
    assert_eq!(seg.tree_probs[6], 200);
    // One with segmentation off keeps them for later frames.
    let (header, state) = parse(&FrameSpec::inter(64, 64).write(), &state).unwrap();
    assert!(!header.segmentation.enabled);
    assert_eq!(state.segmentation.feature_data[2], [-20, 9, 3, 0]);
    // An error-resilient frame clears the features.
    let mut resilient = FrameSpec::inter(64, 64);
    resilient.error_resilient = true;
    let (_, state) = parse(&resilient.write(), &state).unwrap();
    assert_eq!(state.segmentation.feature_data[2], [0; 4]);
    assert_eq!(state.segmentation.feature_enabled[2], [false; 4]);
}

#[test]
fn an_intra_only_frame_of_profile_0_is_4_2_0_at_8_bits_and_names_its_slots() {
    let (_, state) = parse(&FrameSpec::key(64, 64).write(), &State::default()).unwrap();
    let mut spec = FrameSpec::key(128, 64);
    spec.key = false;
    spec.show = false;
    spec.intra_only = true;
    spec.refresh = 0b0000_0110;
    spec.context_idx = 3;
    let (header, _) = parse(&spec.write(), &state).unwrap();
    assert!(header.intra_only && header.is_intra() && !header.key_frame);
    assert_eq!(header.refresh_frame_flags, 0b110);
    assert_eq!(header.color.bit_depth, 8);
    assert_eq!(header.color.color_space, header::CS_BT_601);
    // libvpx and ffmpeg hand an intra frame's context index as 0.
    assert_eq!(header.frame_context_idx, 0);
}

#[test]
fn malformed_headers_are_refused() {
    let state = State::default();
    let good = FrameSpec::key(64, 64);
    // frame_marker other than 2.
    let mut bad = good.write();
    bad[0] ^= 0x80;
    assert_eq!(parse(&bad, &state), Err(Error::OutOfRange("frame_marker")));
    // A sync code off by a bit.
    let mut bad = good.write();
    bad[2] ^= 1;
    assert!(matches!(parse(&bad, &state), Err(Error::OutOfRange(_))));
    // RGB in profile 0.
    let mut rgb = good.clone();
    rgb.color_space = 7;
    assert_eq!(
        parse(&rgb.write(), &state),
        Err(Error::Unsupported("RGB in profile 0 or 2"))
    );
    // A compressed header past the frame, and an empty one.
    let mut past = good.clone();
    past.tile_bytes = 0;
    let mut frame = past.write();
    frame.pop();
    assert_eq!(parse(&frame, &state), Err(Error::BadHeaderSize));
    let mut empty = good.clone();
    empty.compressed = 0;
    assert_eq!(parse(&empty.write(), &state), Err(Error::BadHeaderSize));
    // An inter frame before any key frame.
    assert_eq!(
        parse(&FrameSpec::inter(64, 64).write(), &state),
        Err(Error::MissingReference)
    );
}

#[test]
fn every_truncation_of_a_header_is_refused() {
    let mut spec = FrameSpec::key(1920, 1080);
    spec.segmentation = Some(SegmentationSpec {
        update_map: Some(([Some(1); 7], Some([Some(2); 3]))),
        update_data: Some((true, [[Some(3); 4]; 8])),
    });
    spec.deltas = Some(([Some(-1); 4], [Some(2); 2]));
    let frame = spec.write();
    let (header, _) = parse(&frame, &State::default()).unwrap();
    let header_end = usize::from(header.uncompressed_header_size) + spec.compressed as usize;
    for len in 0..header_end {
        let result = parse(&frame[..len], &State::default());
        assert!(
            matches!(result, Err(Error::Truncated | Error::BadHeaderSize)),
            "{len} bytes: {result:?}"
        );
    }
}

#[test]
fn quantizer_scales_and_filter_levels_follow_the_segment_features() {
    let mut spec = FrameSpec::key(64, 64);
    spec.base_q = 0;
    let (header, _) = parse(&spec.write(), &State::default()).unwrap();
    let segments = quant::segment_params(&header);
    // The tables' first entries, at 8 bits.
    assert_eq!(
        (segments[0].luma_dc, segments[0].luma_ac),
        (4, 4),
        "q index 0"
    );
    assert!(header.quantization.lossless());
    let mut features = [[None; 4]; 8];
    features[1] = [Some(255), Some(63), None, None];
    spec.base_q = 100;
    spec.filter_level = 40;
    spec.deltas = Some(([None; 4], [Some(2), None]));
    spec.segmentation = Some(SegmentationSpec {
        update_map: None,
        update_data: Some((true, features)),
    });
    let (header, _) = parse(&spec.write(), &State::default()).unwrap();
    let segments = quant::segment_params(&header);
    // Segment 1 sets the index to 255 and the level to 63, absolutely.
    assert_eq!(segments[1].luma_ac, 1828);
    assert_eq!(segments[1].luma_dc, 1336);
    // Segment 0 keeps the frame's: level 40, shifted deltas (40 >= 32):
    // intra 1 << 1, last 0 + mode 2 << 1, golden (-1 + 0) << 1.
    assert_eq!(segments[0].filter_level[0], [42, 42]);
    assert_eq!(segments[0].filter_level[1], [44, 40]);
    assert_eq!(segments[0].filter_level[2], [42, 38]);
    assert_eq!(segments[1].filter_level[0], [63, 63]);
}

#[test]
fn a_vpcc_record_reads_and_its_streams_are_checked() {
    let p0 = VpCodecConfiguration::parse(&[1, 0, 0, 0, 0, 0x15, 0x82, 1, 1, 1, 0, 0]).unwrap();
    assert_eq!((p0.profile, p0.level, p0.bit_depth), (0, 21, 8));
    assert_eq!(p0.chroma_subsampling, 1);
    assert!(!p0.full_range && p0.is_4_2_0());
    assert_eq!(check_supported(&p0), Ok(()));
    let p2 = VpCodecConfiguration::parse(&[1, 0, 0, 0, 2, 0, 0xa3, 9, 16, 9, 0, 0]).unwrap();
    assert_eq!((p2.profile, p2.bit_depth), (2, 10));
    assert!(p2.full_range);
    assert_eq!(check_supported(&p2), Ok(()));
    let p1 = VpCodecConfiguration::parse(&[1, 0, 0, 0, 1, 0, 0x86, 1, 1, 1, 0, 0]).unwrap();
    assert_eq!(p1.chroma_subsampling, 3);
    assert_eq!(check_supported(&p1), Ok(()));
    // Each profile at its depths and chroma formats, and the records VP9 does not code.
    let record = |profile, depth: u8, chroma: u8, matrix| VpCodecConfiguration {
        profile,
        level: 0,
        bit_depth: depth,
        chroma_subsampling: chroma,
        full_range: false,
        colour_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: matrix,
    };
    for (profile, depth, chroma) in [(1, 8, 2), (2, 12, 1), (3, 10, 2), (3, 12, 3)] {
        assert_eq!(check_supported(&record(profile, depth, chroma, 1)), Ok(()));
    }
    for (profile, depth, chroma, matrix) in [
        // 4:2:0 in profile 1 or 3, 4:2:2 or 4:4:4 in 0 or 2.
        (1, 8, 1, 1),
        (3, 10, 0, 1),
        (0, 8, 3, 1),
        (2, 10, 2, 1),
        // A depth the profile does not code.
        (0, 10, 1, 1),
        (1, 12, 3, 1),
        (3, 8, 3, 1),
        (4, 8, 1, 1),
        // RGB (Identity) in profile 1, and a reserved chroma subsampling.
        (1, 8, 3, 0),
        (3, 10, 4, 1),
    ] {
        assert!(
            matches!(
                check_supported(&record(profile, depth, chroma, matrix)),
                Err(Error::Unsupported(_))
            ),
            "profile {profile}, {depth} bits, chroma {chroma}, matrix {matrix}"
        );
    }
    // Profile 0's Identity matrix is not RGB, which profile 0 cannot code.
    assert_eq!(check_supported(&record(0, 8, 1, 0)), Ok(()));
    for short in 0..12 {
        assert_eq!(
            VpCodecConfiguration::parse(&[1; 12][..short]),
            Err(Error::BadVpcc)
        );
    }
    assert_eq!(
        VpCodecConfiguration::parse(&[0, 0, 0, 0, 0, 0, 0x82, 1, 1, 1, 0, 0]),
        Err(Error::BadVpcc)
    );
}

#[test]
fn a_superframe_decodes_its_hidden_frame_into_its_slot_and_shows_the_other() {
    let mut decoder = Decoder::new(Recording::default());
    let key = decoder.decode(&FrameSpec::key(64, 64).write(), 0).unwrap();
    assert_eq!(key.len(), 1);
    assert!(key[0].key_frame);
    let mut hidden = FrameSpec::inter(64, 64);
    hidden.show = false;
    hidden.refresh = 1 << 6;
    let shown = FrameSpec::inter(64, 64);
    let sample = superframe(&[hidden.write(), shown.write()], 2);
    let out = decoder.decode(&sample, 1).unwrap();
    assert_eq!(out.len(), 1, "the shown frame alone");
    assert_eq!(*out[0].picture, 3);
    assert_eq!(out[0].id, 1);
    // The shown frame saw the hidden one in slot 6.
    let (_, _, slots, _) = decoder.accelerator().frames[2];
    assert_eq!(slots[6], Some((2, 64, 64)));
    assert_eq!(slots[1], Some((1, 64, 64)));
    // A frame that shows slot 6 shows the hidden frame's picture.
    let mut show = FrameSpec::key(64, 64);
    show.show_existing = Some(6);
    let out = decoder.decode(&show.write(), 2).unwrap();
    assert_eq!(*out[0].picture, 2);
    assert_eq!(decoder.accelerator().frames.len(), 3, "nothing decoded");
}

/// A sample of spatial layers answers its largest alone. Its smallest names
/// the slot that holds the largest of the sample before, four times its size,
/// beside its own, and decodes; a frame none of whose references it scales
/// from does not. The accelerator is asked, from the first and smallest
/// frame on, for room for the size the session gives the stream.
#[test]
fn a_sample_of_spatial_layers_is_its_largest_picture() {
    let mut decoder = Decoder::new(Recording::default());
    decoder.make_room_for((1280, 720));
    let layer = |width, height, refs, slot| {
        let mut spec = FrameSpec::inter(width, height);
        spec.size_from_ref = None;
        spec.refs = refs;
        spec.refresh = 1u32 << slot;
        spec.write()
    };
    let larger = [
        layer(640, 360, [1, 0, 2], 1),
        layer(1280, 720, [2, 1, 2], 2),
    ];
    for id in 0..3 {
        let smallest = match id {
            0 => FrameSpec::key(320, 180).write(),
            _ => layer(320, 180, [0, 0, 2], 0),
        };
        // The key frame's sample: its larger layers predict from it alone.
        let larger = match id {
            0 => [
                layer(640, 360, [0, 0, 0], 1),
                layer(1280, 720, [1, 1, 1], 2),
            ],
            _ => larger.clone(),
        };
        let sample = superframe(&[&[smallest][..], &larger[..]].concat(), 2);
        let out = decoder.decode(&sample, id).unwrap();
        assert_eq!(out.len(), 1, "sample {id} answers one frame");
        assert_eq!(out[0].size, (1280, 720), "sample {id}");
        assert_eq!(*out[0].picture, 3 * (id as u32 + 1), "sample {id}");
    }
    let configured = &decoder.accelerator().configured;
    assert_eq!((configured[0].width, configured[0].height), (320, 180));
    assert!(configured.iter().all(|format| format.room == (1280, 720)));
    assert_eq!(decoder.accelerator().frames.len(), 9);
    // Every reference four times the frame's size.
    assert_eq!(
        decoder.decode(&layer(320, 180, [2, 2, 2], 0), 3).err(),
        Some(Error::BadReference)
    );
}

/// A decoder that refuses spatial layers refuses each sample of them and
/// decodes nothing of it. A frame that would predict from the refused ones
/// misses its references, and from a key frame on the stream decodes, a
/// superframe of a hidden frame and a shown one with it.
#[test]
fn a_decoder_that_refuses_layers_goes_on_at_a_key_frame() {
    let mut decoder = Decoder::new(Recording::default());
    decoder.refuse_layers();
    let refused = Some(Error::Unsupported("a sample of spatial layers here"));
    for (id, sample) in (0u64..).zip(&ivf_frames(LAYERS_IVF)[..3]) {
        assert_eq!(decoder.decode(sample, id).err(), refused, "sample {id}");
    }
    assert_eq!(decoder.accelerator().frames.len(), 0, "nothing decoded");
    let inter = FrameSpec::inter(320, 180).write();
    assert_eq!(
        decoder.decode(&inter, 3).err(),
        Some(Error::MissingReference)
    );
    let key = FrameSpec::key(320, 180).write();
    assert_eq!(decoder.decode(&key, 4).unwrap().len(), 1);
    let hidden = FrameSpec {
        show: false,
        ..FrameSpec::inter(320, 180)
    };
    let sample = superframe(&[hidden.write(), inter], 2);
    assert_eq!(decoder.decode(&sample, 5).unwrap().len(), 1);
    // The stream's own first sample again: the slots go with it.
    let layers = ivf_frames(LAYERS_IVF)[0];
    assert_eq!(decoder.decode(layers, 6).err(), refused);
    let inter = FrameSpec::inter(320, 180).write();
    assert_eq!(
        decoder.decode(&inter, 7).err(),
        Some(Error::MissingReference)
    );
}

/// Each sample of libvpx's stream of spatial layers is its largest picture,
/// each of its three frames shown and decoded.
#[test]
fn a_libvpx_stream_of_spatial_layers_answers_a_picture_a_sample() {
    let mut decoder = Decoder::new(Recording::default());
    decoder.make_room_for((640, 360));
    let samples = ivf_frames(LAYERS_IVF);
    assert_eq!(samples.len(), LAYERS_MD5.lines().count());
    for (id, sample) in (0u64..).zip(&samples) {
        let out = decoder.decode(sample, id).unwrap();
        assert_eq!(out.len(), 1, "sample {id}");
        assert_eq!(out[0].size, (640, 360), "sample {id}");
    }
    let frames = &decoder.accelerator().frames;
    assert_eq!(frames.len(), 3 * samples.len());
    assert!(frames.iter().all(|(_, header, _, _)| header.show_frame));
    // The smallest layer of the third sample names a slot it does not scale from.
    let (_, header, slots, _) = &frames[6];
    assert_eq!((header.width, header.height), (160, 90));
    let sizes = header.ref_frame_idx.map(|slot| slots[usize::from(slot)]);
    assert!(sizes.iter().any(|slot| slot.unwrap().1 == 640), "{sizes:?}");
}

#[test]
fn a_stream_that_starts_without_a_key_frame_misses_its_references() {
    let mut decoder = Decoder::new(Recording::default());
    assert!(matches!(
        decoder.decode(&FrameSpec::inter(64, 64).write(), 0),
        Err(Error::MissingReference)
    ));
    let mut show = FrameSpec::key(64, 64);
    show.show_existing = Some(0);
    assert!(matches!(
        decoder.decode(&show.write(), 1),
        Err(Error::MissingReference)
    ));
    // A key frame then decodes.
    assert_eq!(
        decoder
            .decode(&FrameSpec::key(64, 64).write(), 2)
            .unwrap()
            .len(),
        1
    );
}

/// [`a_stream_that_starts_without_a_key_frame_misses_its_references`]'s stream as a guest's
/// decoder session gets it, a frame a sample: two inter frames that predict from frames the
/// session never had, the key frame, and an inter frame from it.
pub(crate) fn session_started_past_its_key_frame() -> Vec<Vec<u8>> {
    let inter = FrameSpec::inter(64, 64).write();
    vec![
        inter.clone(),
        inter.clone(),
        FrameSpec::key(64, 64).write(),
        inter,
    ]
}

/// A decoder handed what a stream kept, written and read as a save and a load do, decodes what
/// comes after as the first does, at every sample: across key frames, shown or hidden in a
/// superframe, whose samples alone are kept from then on, and past loop filter deltas and
/// segmentation features that last from frame to frame.
#[test]
fn a_kept_stream_makes_the_decoders_state_again_at_every_sample() {
    use crate::codec::kept::{KeptCodec, KeptStream, KeptUnit};

    /// What each sample came to: its frames' headers, slots and segment 0's values, the pictures
    /// by their sizes alone, as each decoder numbers its own.
    fn each(d: &mut Decoder<Recording>, samples: &[Vec<u8>]) -> Vec<String> {
        let came = |sample: &Vec<u8>| {
            let before = d.accelerator().frames.len();
            assert_eq!(d.decode(sample, 0).unwrap().len(), 1);
            let frames = &d.accelerator().frames[before..];
            let of = |(_, header, slots, segment): &Recorded| {
                let sizes = slots.map(|slot| slot.map(|(_, width, height)| (width, height)));
                format!("{header:?} {sizes:?} {segment:?}")
            };
            frames.iter().map(of).collect()
        };
        samples.iter().map(came).collect()
    }

    let deltas = FrameSpec {
        deltas: Some(([Some(5), None, None, Some(-7)], [None, Some(3)])),
        ..FrameSpec::inter(64, 64)
    };
    let hidden = FrameSpec {
        show: false,
        ..FrameSpec::key(32, 32)
    };
    let samples = [
        FrameSpec::key(64, 64).write(),
        deltas.write(),
        FrameSpec::inter(64, 64).write(),
        FrameSpec::key(96, 64).write(),
        FrameSpec::inter(96, 64).write(),
        superframe(&[hidden.write(), FrameSpec::inter(32, 32).write()], 1),
        FrameSpec::inter(32, 32).write(),
    ];
    let whole = each(&mut Decoder::new(Recording::default()), &samples);
    let mut kept = KeptStream::new(KeptCodec::Vp9, 1 << 20);
    let mut pictures = Vec::new();
    for (at, sample) in samples.iter().enumerate() {
        kept.took(sample);
        let bytes = kept.write().expect("nothing was let go of for its size");
        let read = KeptStream::read(KeptCodec::Vp9, 1 << 20, &bytes).expect("what was written");
        assert_eq!(read.write(), Some(bytes));
        assert!(read.sets().is_empty(), "VP9 has no parameter sets");
        let mut again = Decoder::new(Recording::default());
        pictures.push(read.units().count());
        for unit in read.units() {
            let (KeptUnit::Sets(unit) | KeptUnit::Picture(unit)) = unit;
            again.decode(unit, 0).unwrap();
        }
        assert_eq!(
            each(&mut again, &samples[at + 1..]),
            whole[at + 1..],
            "{at}"
        );
    }
    assert_eq!(pictures, [1, 2, 3, 1, 2, 1, 2]);
}

/// A sample starts the stream over where its first frame is a key frame, in every profile, and
/// not where it shows a frame again or predicts from others.
#[test]
fn a_kept_stream_starts_over_at_a_key_frame_of_every_profile() {
    use crate::codec::kept::{KeptCodec, KeptStream};

    let kept = KeptStream::new(KeptCodec::Vp9, 1 << 20);
    for profile in 0..4 {
        let key = key_of(profile, (profile & 1 == 0, false), false);
        assert!(kept.starts_alone(&key.write()), "profile {profile}");
        for other in [
            FrameSpec {
                key: false,
                size_from_ref: Some(0),
                ..key.clone()
            },
            FrameSpec {
                show_existing: Some(1),
                ..key.clone()
            },
        ] {
            assert!(!kept.starts_alone(&other.write()), "profile {profile}");
        }
    }
    assert!(!kept.starts_alone(&[]));
}

/// A decoder of these tests', as an arm drives one: each decode a sample, its answer how many
/// frames it put out.
pub(crate) fn session_decoder() -> impl FnMut(&[u8]) -> Result<usize, Error> + Send {
    let mut decoder = Decoder::new(Recording::default());
    let mut id = 0;
    move |bytes| {
        id += 1;
        decoder.decode(bytes, id).map(|out| out.len())
    }
}

#[test]
fn references_out_of_scale_or_format_are_refused() {
    let mut decoder = Decoder::new(Recording::default());
    decoder
        .decode(&FrameSpec::key(640, 360).write(), 0)
        .unwrap();
    // A frame more than twice as small as its reference.
    let mut small = FrameSpec::inter(300, 160);
    small.size_from_ref = None;
    assert!(matches!(
        decoder.decode(&small.write(), 1),
        Err(Error::BadReference)
    ));
    // Half the size scales, from a key frame on, as the refused frame ended the stream.
    decoder
        .decode(&FrameSpec::key(640, 360).write(), 1)
        .unwrap();
    let mut half = FrameSpec::inter(320, 180);
    half.size_from_ref = None;
    half.refresh = 0;
    assert_eq!(decoder.decode(&half.write(), 2).unwrap().len(), 1);
    assert_eq!(
        decoder
            .accelerator()
            .configured
            .last()
            .map(|f| (f.width, f.height)),
        Some((320, 180)),
        "a frame of another size is configured for"
    );
    // A profile 2 key frame refills every slot at 10 bits; an 8-bit
    // intra-only frame of profile 0 then cannot be a reference for a
    // 10-bit frame.
    let mut p2 = FrameSpec::key(640, 360);
    p2.profile = 2;
    decoder.decode(&p2.write(), 3).unwrap();
    let mut intra = FrameSpec::key(640, 360);
    intra.key = false;
    intra.show = false;
    intra.intra_only = true;
    intra.refresh = 1;
    decoder.decode(&intra.write(), 4).unwrap();
    // The 8-bit intra frame set the colour configuration in force, so an
    // inter frame naming slot 1 (10-bit) is refused.
    let mut inter = FrameSpec::inter(640, 360);
    inter.refs = [1, 1, 1];
    assert!(matches!(
        decoder.decode(&inter.write(), 5),
        Err(Error::BadReference)
    ));
}

/// A key frame of `profile` at 64x64: `subsampling` in profiles 1 and 3,
/// 12 bits where `twelve_bit` in 2 and 3.
fn key_of(profile: u32, subsampling: (bool, bool), twelve_bit: bool) -> FrameSpec {
    let mut key = FrameSpec::key(64, 64);
    key.profile = profile;
    key.subsampling = subsampling;
    key.twelve_bit = twelve_bit;
    key
}

#[test]
fn unsupported_formats_and_sizes_are_refused_before_the_accelerator() {
    let mut decoder = Decoder::new(Recording::default());
    let four_four_zero = key_of(1, (false, true), false);
    assert_eq!(
        decoder.decode(&four_four_zero.write(), 0).err(),
        Some(Error::Unsupported("VP9 at 4:4:0"))
    );
    let mut rgb = key_of(3, (false, false), false);
    rgb.color_space = header::CS_RGB.into();
    assert_eq!(
        decoder.decode(&rgb.write(), 1).err(),
        Some(Error::Unsupported("VP9 in the RGB colour space"))
    );
    // libvpx refuses 4:2:0 in profiles 1 and 3.
    assert_eq!(
        decoder
            .decode(&key_of(1, (true, true), false).write(), 2)
            .err(),
        Some(Error::Unsupported(
            "VP9 of a chroma format its profile does not code"
        ))
    );
    assert!(matches!(
        decoder.decode(&FrameSpec::key(MAX_SIDE + 1, 64).write(), 3),
        Err(Error::TooLarge)
    ));
    assert!(decoder.accelerator().configured.is_empty());
}

#[test]
fn each_profile_configures_its_chroma_format_and_depth() {
    use crate::core::backend::Chroma::{Yuv420, Yuv422, Yuv444};
    for (spec, chroma, depth) in [
        (key_of(0, (true, true), false), Yuv420, 8),
        (key_of(1, (true, false), false), Yuv422, 8),
        (key_of(1, (false, false), false), Yuv444, 8),
        (key_of(2, (true, true), false), Yuv420, 10),
        (key_of(2, (true, true), true), Yuv420, 12),
        (key_of(3, (true, false), false), Yuv422, 10),
        (key_of(3, (true, false), true), Yuv422, 12),
        (key_of(3, (false, false), false), Yuv444, 10),
        (key_of(3, (false, false), true), Yuv444, 12),
    ] {
        let mut decoder = Decoder::new(Recording::default());
        let out = decoder.decode(&spec.write(), 0).unwrap();
        assert_eq!(out[0].bit_depth, depth);
        let configured = decoder.accelerator().configured[0];
        assert_eq!(
            (configured.profile, configured.chroma, configured.bit_depth),
            (u8::try_from(spec.profile).unwrap(), chroma, depth)
        );
    }
}

#[test]
fn an_inter_frame_whose_reference_has_another_chroma_format_is_refused() {
    let mut decoder = Decoder::new(Recording::default());
    // A 4:4:4 key frame fills every slot; an intra-only 4:2:2 frame of the
    // same profile then refills slot 0 alone, and puts 4:2:2 in force.
    let mut key = key_of(1, (false, false), false);
    key.size = (64, 64);
    decoder.decode(&key.write(), 0).unwrap();
    let mut intra = key_of(1, (true, false), false);
    intra.key = false;
    intra.show = false;
    intra.intra_only = true;
    intra.refresh = 1;
    decoder.decode(&intra.write(), 1).unwrap();
    // A 4:2:2 inter frame from slot 0 decodes; one naming slot 1 (4:4:4) is
    // refused, and the accelerator decodes nothing of it.
    let mut inter = FrameSpec::inter(64, 64);
    inter.profile = 1;
    inter.refs = [0, 0, 0];
    assert_eq!(decoder.decode(&inter.write(), 2).unwrap().len(), 1);
    inter.refs = [0, 1, 0];
    let decoded = decoder.accelerator().frames.len();
    assert_eq!(
        decoder.decode(&inter.write(), 3).err(),
        Some(Error::BadReference)
    );
    assert_eq!(decoder.accelerator().frames.len(), decoded);
}

/// An inter frame codes no depth and takes the stream's: one of profile 2 in a stream of 8 bits, or
/// of profile 0 in one of 10, is refused before the accelerator hears of a profile at a depth it
/// does not code, and the stream goes on at its next key frame.
#[test]
fn an_inter_frame_of_a_profile_of_another_depth_is_refused() {
    for (profile, other) in [(0, 2), (2, 0)] {
        let mut decoder = Decoder::new(Recording::default());
        let mut key = key_of(profile, (true, true), false);
        key.size = (64, 64);
        decoder.decode(&key.write(), 0).unwrap();
        let mut inter = FrameSpec::inter(64, 64);
        inter.profile = other;
        assert_eq!(
            decoder.decode(&inter.write(), 1).err(),
            Some(Error::Unsupported(
                "VP9 of a depth its profile does not code"
            ))
        );
        assert_eq!(decoder.accelerator().frames.len(), 1);
        inter.profile = profile;
        decoder.decode(&key.write(), 2).unwrap();
        assert_eq!(decoder.decode(&inter.write(), 3).unwrap().len(), 1);
    }
}

/// A decoder whose late work is done is made again at the next key frame, not before, and no slot
/// holds a frame of the old one's after it, though the key frame fails.
#[test]
fn a_decoder_whose_late_work_is_done_is_made_again_at_the_next_key_frame() {
    let mut decoder = Decoder::new(Recording::default());
    let (key, inter) = (FrameSpec::key(64, 64), FrameSpec::inter(64, 64));
    decoder.decode(&key.write(), 0).unwrap();
    decoder.accelerator_mut().late_work_done = true;
    decoder.decode(&inter.write(), 1).unwrap();
    assert_eq!(
        decoder.accelerator().configured.len(),
        1,
        "at an inter frame"
    );
    decoder.accelerator_mut().fail_next = true;
    assert!(decoder.decode(&key.write(), 2).is_err());
    assert_eq!(decoder.accelerator().configured.len(), 2, "at a key frame");
    assert!(matches!(
        decoder.decode(&inter.write(), 3),
        Err(Error::MissingReference)
    ));
    assert_eq!(decoder.decode(&key.write(), 4).unwrap().len(), 1);
    assert_eq!(decoder.decode(&inter.write(), 5).unwrap().len(), 1);
}

/// A frame that fails, whoever fails it, ends the stream there: no frame after it says that the
/// probabilities it carries on from, or the slot it predicts from, are not the ones it was coded
/// with, so each misses its reference until a key frame.
#[test]
fn a_frame_that_does_not_decode_ends_the_stream_until_a_key_frame() {
    let key = FrameSpec::key(64, 64).write();
    let inter = FrameSpec::inter(64, 64).write();
    let mut hidden = FrameSpec::key(64, 64);
    hidden.show_existing = Some(0);
    for refused in [false, true] {
        let mut decoder = Decoder::new(Recording::default());
        decoder.decode(&key, 0).unwrap();
        decoder.decode(&inter, 1).unwrap();
        // The hardware fails it, or its header doesn't read.
        decoder.accelerator_mut().fail_next = !refused;
        let sample = if refused { &inter[..1] } else { &inter[..] };
        assert!(decoder.decode(sample, 2).is_err());
        for sample in [&inter, &hidden.write()] {
            assert_eq!(
                decoder.decode(sample, 3).err(),
                Some(Error::MissingReference)
            );
        }
        assert_eq!(decoder.accelerator().frames.len(), 2, "none more decoded");
        assert_eq!(decoder.decode(&key, 4).unwrap().len(), 1);
        assert_eq!(decoder.decode(&inter, 5).unwrap().len(), 1);
    }
}

#[test]
fn libvpx_streams_decode_every_frame_in_order() {
    for (file, profile, depth) in [(PROFILE_0_IVF, 0, 8), (PROFILE_2_IVF, 2, 10)] {
        let mut decoder = Decoder::new(Recording::default());
        let mut shown = 0;
        let mut superframes = 0;
        for (id, sample) in (0u64..).zip(ivf_frames(file)) {
            if superframe::frames(sample).unwrap().len() > 1 {
                superframes += 1;
            }
            let out = decoder.decode(sample, id).unwrap();
            assert_eq!(out.len(), 1, "sample {id} shows one frame");
            assert_eq!(out[0].size, (640, 360));
            assert_eq!(out[0].bit_depth, depth);
            shown += 1;
        }
        assert_eq!(shown, 30);
        assert_eq!(superframes, 3);
        let configured = &decoder.accelerator().configured;
        assert_eq!(configured.len(), 1);
        assert_eq!(configured[0].profile, profile);
        assert_eq!(decoder.accelerator().frames.len(), 33);
        let md5 = if profile == 0 {
            PROFILE_0_MD5
        } else {
            PROFILE_2_MD5
        };
        assert_eq!(md5.lines().count(), 30, "a reference MD5 a frame");
    }
}

#[test]
fn libvpx_streams_of_every_format_decode_every_frame_in_order() {
    for stream in &FORMAT_STREAMS {
        let name = stream.name;
        let mut decoder = Decoder::new(Recording::default());
        let (mut shown, mut frames) = (0, 0);
        for (id, sample) in (0u64..).zip(ivf_frames(stream.ivf)) {
            frames += superframe::frames(sample).unwrap().len();
            let out = decoder.decode(sample, id).unwrap();
            assert_eq!(out.len(), 1, "{name}: sample {id} shows one frame");
            assert_eq!((out[0].size, out[0].bit_depth), ((352, 288), stream.depth));
            shown += 1;
        }
        assert_eq!(shown, 20, "{name}");
        assert!(frames > shown, "{name}: hidden frames in superframes");
        let configured = &decoder.accelerator().configured;
        assert_eq!(configured.len(), 1, "{name}");
        let format = configured[0];
        assert_eq!(
            (format.profile, format.chroma, format.bit_depth),
            (stream.profile, stream.chroma, stream.depth),
            "{name}"
        );
        assert_eq!(
            stream.md5.lines().count(),
            20,
            "{name}: a reference MD5 a frame"
        );
    }
}

/// Each frame of the stream whose inter frames change size comes out at its
/// own size, the accelerator configured again at each change, and the first
/// frame after each change, an inter frame, given its last frame, the frame
/// before it, at the size before.
#[test]
fn a_libvpx_stream_whose_inter_frames_change_size_decodes_every_frame_at_its_own_size() {
    let mut decoder = Decoder::new(Recording::default());
    for (id, sample) in (0u64..).zip(ivf_frames(RESIZE_IVF)) {
        let out = decoder.decode(sample, id).unwrap();
        assert_eq!(out.len(), 1, "sample {id} shows one frame");
        let frame = usize::try_from(id).unwrap();
        assert_eq!(out[0].size, resize_size(frame), "sample {id}");
        assert_eq!(out[0].key_frame, id == 0, "sample {id}");
    }
    assert_eq!(RESIZE_MD5.lines().count(), 30, "a reference MD5 a frame");
    let configured: Vec<_> = (decoder.accelerator().configured.iter())
        .map(|format| (format.width, format.height))
        .collect();
    let sizes: Vec<_> = RESIZE_SIZES.iter().map(|(_, size)| *size).collect();
    assert_eq!(configured, sizes);
    let frames = &decoder.accelerator().frames;
    for &(first, size) in &RESIZE_SIZES[1..] {
        let (_, header, slots, _) = &frames[first];
        assert!(!header.is_intra(), "frame {first}");
        assert_eq!((header.width, header.height), size, "frame {first}");
        let last = usize::from(header.ref_frame_idx[0]);
        let (_, width, height) = slots[last].expect("its last frame");
        assert_eq!((width, height), resize_size(first - 1), "frame {first}");
    }
}

#[test]
fn decoded_frames_keep_their_pictures_alive_beside_the_slots() {
    let mut decoder = Decoder::new(Recording::default());
    let out = decoder.decode(&FrameSpec::key(64, 64).write(), 0).unwrap();
    let picture = Arc::clone(&out[0].picture);
    // One count here, one in the output, eight slots.
    assert_eq!(Arc::strong_count(&picture), 10);
    decoder.reset();
    assert_eq!(Arc::strong_count(&picture), 2);
}
