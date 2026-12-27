//! A decoder session (`+dec`): the messages of one guest decoder, on a thread of the session's
//! own, over the host's video arm ([`Backend`]).
//!
//! The guest's decoder sends its session's messages to the host, which answers each on the
//! session's thread, in order: a reply (flag `REPLY_TO_GUEST`), or for a message it cannot read,
//! nothing, and the guest's wait for the reply times out. A reply that would come past the guest's
//! wait is not sent, and two kinds don't wait for the thread: a property's message is answered as
//! it comes, and an asynchronous frame's after 350 ms at the latest
//! ([`crate::paravirt::session::asks`]). The host's own requests (flag
//! `HOST_EXPECTS_REPLY`), `Dbuf` and `Demt`, wait for the guest's reply (flag `REPLY_TO_HOST`),
//! which goes straight to the request that waits for it ([`Session::deliver`]), not through the
//! session's queue.
//!
//! - **`dsta`** starts the session once: its format description (`,fds`) names the codec, the
//!   size and the configuration record (`avcC`, `hvcC`, `av1C`, `vpcC`). A record of 3-byte NAL
//!   unit lengths, a `vpcC` record that does not read, and
//!   a stream whose pictures the host decodes none of, are refused with
//!   `kVTVideoDecoderUnsupportedDataFormatErr`, an H.264 SPS that lets pictures be fields with
//!   `kVTVideoDecoderMalfunctionErr`, and the backend refuses what it does not decode, each with
//!   no `Dpba`. The host decodes 4:2:0 pictures at 8 bits, HEVC's at 10 too, HEVC's range
//!   extensions pictures (4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits) where the arm does, and
//!   AV1's Main profile at 8 and 10 bits, whose samples go to the backend whole, temporal units
//!   of OBUs, after the record's `configOBUs` (`av1`), in the profiles and tools the codec's
//!   `check_supported` takes, which every arm's decode of a picture checks: a stream of
//!   monochrome pictures (a HEIC image's alpha), of deeper samples, or of a chroma format, depth
//!   or coded size the arm declines ([`Backend::declines`], from its own query of the host's
//!   decoder; a HEIC image's 4:4:4 thumbnail where the arm decodes no 4:4:4, a stream smaller
//!   than the decoder's least size) is refused at its start, not at each frame, with a warning
//!   that names why, and the stream's
//!   profile, chroma format, bit depths and size ([`Undecoded`]). A started session sends `Dpba`,
//!   the attributes the guest's output buffers are to have: the two-plane CoreVideo format of its
//!   chroma, depth and range that the guest's own software decoder lands the stream in
//!   ([`PixelFormat::of`]: `420v`, `x420`, `tv20`, `422v`, `x422`, `tv22`, `444v`, `x444`, `tv44`
//!   and their full-range twins), before its reply. A second `dsta` is answered
//!   `kVTVideoDecoderBadDataErr`, and the session goes on as the first left it.
//! - **`dfrm`** decodes one sample: the host asks the guest for an output buffer (`Dbuf`, waiting
//!   [`BUFFER_REPLY_WAIT`]), which lends the buffer's surface, and whose reply past the wait has
//!   its buffer named unused (`Dfub`) and its surface let go of; the backend decodes the sample's
//!   access unit into it and returns once the picture is there; the host emits the frame (`Demt`,
//!   waiting [`EMIT_REPLY_WAIT`]) and lets go of the surface (`rels`). A frame that does not decode
//!   is emitted with the backend's status and no buffer, and its buffer named unused (`Dfub`); one
//!   that predicts from a reference picture the decoder does not hold
//!   ([`Decoded::ReferenceMissing`]) with `kVTVideoDecoderReferenceMissingErr`, flagged dropped
//!   (`kVTDecodeInfo_FrameDropped`), and no buffer, its buffer named unused, as one the stream's
//!   random access skips is with noErr ([`Decoded::Skipped`]). Frames come out in decode order, one
//!   a `dfrm`. A VP9 sample goes to the backend whole, as the guest sent it: a frame, or a
//!   superframe of hidden frames and the one it shows, which the backend splits itself
//!   (`crate::codec::vp9::superframe`). The `dfrm` reply says noErr, with
//!   `kVTDecodeInfo_Asynchronous` for a frame sent with the asynchronous flag, whose reply goes as
//!   soon as its buffer is in hand, or once it has waited 350 ms for one. With no decoder (before
//!   `dsta`, after one refused, after `dinv`, and after a reopen refused, for a sample with no
//!   description: below) it answers [`NO_DECODER`] and sends nothing else, but for a frame whose
//!   reply went ahead: that one is emitted with the status.
//! - A sample buffer whose format description carries another configuration record reopens the
//!   decoder from that sample. A reopen the backend refuses fails that frame (its `Demt` carries
//!   the refusal), and the next sample that carries a description, the session's first one
//!   included, tries the open again. Until one opens, a sample with none answers
//!   [`NO_DECODER`].
//! - **Tiles** (a `VTTileDecompressionSession`'s, such as CMPhoto's for a HEIC image's grid):
//!   `dsts` starts a tile session on its format description (`,fds`) where the backend decodes
//!   tiles into regions ([`BackendDecoder::tile_limits`]), sending `TDsr` first: the attributes
//!   the guest's output buffers are to have (`,cba`) and the tiles it decodes (`,tdr`); else it
//!   answers `kVTUnimplementedErr`, and the guest's VideoToolbox decodes the image in software.
//!   It answers the same for a stream whose pictures the host decodes none of (as `dsta` refuses
//!   it), so a session's tiles land only in the format `TDsr` names, laid out as the guest lent
//!   each buffer.
//!   `dtil` decodes one tile's sample (`,sbf`, in fragments as `dfrm`'s) into the one surface it
//!   lends, with whichever fragment, each fragment's lends held until its last fragment's job:
//!   the `,tcd` columns and rows of the tile's picture from `,tco` land at `,opb` in it
//!   ([`TileRegion`]): (0, 0) of a buffer of the tile's own for a PNG or TIFF, the tile's place
//!   in a strip or the whole picture for a JPEG or another HEIC (measured on macOS 26.6.2). A
//!   tile given no place fails paramErr. The host emits the tile (`TDem`: its `,til`, status,
//!   info flags and the buffer's `,uui`, waiting [`EMIT_REPLY_WAIT`]) before the reply, which
//!   says noErr, and lets go of the surface. Tiles decode in order, one a `dtil`, so `dtfi` has
//!   none left to finish.
//! - **The rest**: `dsup` lists `UsingHardwareAcceleratedVideoDecoder` (true, read-only),
//!   `RealTime` and `MaximizePowerEfficiency` (taken); `dcop` and `dset` answer them;
//!   `Paravirtualized` is the guest's own, and a `dset` of it gets no reply; `dcan` answers
//!   whether the decoder goes on with another format description: one of the same codec, NAL
//!   unit length and size, which a reopen takes, so that it answers no to a stream the host
//!   would refuse at `dsta` and the guest's VideoToolbox makes a new session for it; `dinv`
//!   drops the decoder;
//!   `dfin` (FinishDelayedFrames) answers noErr, as every frame sent before it is out by then:
//!   the session reads its messages in order, and a `dfrm` emits its frame or its failure
//!   before the next message is read; `dmul` and `dsav` answer `kVTUnimplementedErr`.
//!
//! A message for a surface the session does not hold, and a surface lent with a message that
//! takes none, is let go of at once (`rels`): the guest's kext holds each surface it lent until
//! the host lets go of it.
//!
//! **A save of the VM.** Where the VM can be suspended, a session keeps what its next pictures may
//! predict from as its decoder is handed it, the samples since the stream's last key picture
//! ([`KeptStream`], at most [`KEPT_MOST`]; past that the save is refused until the next one), and a
//! save writes it with the configuration, the properties, the fragments and messages still to be
//! carried out and what they lent ([`Saved`]). A `dfrm` whose buffer had not come is put back
//! whole, and asks for another once the session goes on; the buffer the guest lends for the first
//! is named unused, as any past its wait. The guest's waits stand still with the VM, and a frame
//! answered before the save is not answered again. The session made again opens its decoder on its thread,
//! sending the guest no attributes, as it was sent them. At its first frame it hands the decoder the
//! samples kept, unless the frame is a key picture itself, each into the buffer the guest lent for
//! that frame, whose own picture lands there last ([`Worker::catch_up`]). A tile is a picture of
//! its own, so a tile session's configuration alone is written. A decoder that does not open again
//! answers the frames as one after a reopen refused does.
//!
//! **Its counts.** A session counts what each of its frames and tiles came to ([`Counts`]), from
//! its own state and the backend's answers, with no pixel read and no query of the hardware, and
//! logs them in one line at `info` as it ends, where it was sent a frame or a tile: totals,
//! statuses and causes alone. One a load made again counts from there. Each frame is one of:
//! - **landed**, emitted with the buffer its picture landed in, by what wrote it there
//!   ([`LandedBy`]: the hardware, the device's GPU's copy or gather, or the CPU's copy);
//! - **dropped**, emitted with no picture decoded (`kVTDecodeInfo_FrameDropped`), with noErr, or
//!   with `kVTVideoDecoderReferenceMissingErr` for a picture whose reference the decoder lacks,
//!   which the line counts by status;
//! - **failed**, emitted with a status and no buffer, by its cause: no buffer lent in time (the
//!   `Dbuf` unanswered within [`BUFFER_REPLY_WAIT`]), the guest's buffer refused (its status, or
//!   a reply with no buffer), a sample that does not read, no decoder opened (a reopen the
//!   backend refused), or the decoder's failure, each with its statuses;
//! - **answered with no decoder** ([`NO_DECODER`]), with no `Demt`; where the reply went ahead of
//!   it, the frame failed, with no decoder opened.
//!
//! It also counts its emits the guest did not answer within [`EMIT_REPLY_WAIT`], its messages
//! it could not read, a `dsta` it refused with its status, its tiles landed (by [`LandedBy`]) and
//! failed (by status), and the time each backend decode took. Only landed frames and tiles hand
//! the guest a buffer, so on this route the guest is never handed a buffer no picture landed in,
//! and the line says so.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Duration;

use crate::codec::h264::nal::LengthPrefixed;
use crate::codec::h264::sps::Sps as H264Sps;
use crate::codec::h264::{self, avcc};
use crate::codec::hevc::nal::nal_type;
use crate::codec::hevc::sps::Sps as HevcSps;
use crate::codec::hevc::{self, hvcc};
use crate::codec::kept::{KEPT_MOST, KeptCodec, KeptStream, KeptUnit};
use crate::codec::vp9::{self, config::VpCodecConfiguration};
use crate::core::backend::{Chroma, PixelFormat};
use crate::core::fourcc::FourCc;
use crate::core::runtime::Runtime;
use crate::core::sync::Mutex;
use crate::paravirt::WireError;
use crate::paravirt::counts::{Statuses, Timing};
use crate::paravirt::host::Codec;
use crate::paravirt::image_description::{
    AV1_CONFIGURATION, AVC_CONFIGURATION, HEVC_CONFIGURATION, ImageDescription, VP_CONFIGURATION,
};
use crate::paravirt::message::{
    GuestUuid, Message, MessageFlags, MessageHeader, MessageWriter, ValueType,
};
use crate::paravirt::names;
use crate::paravirt::plist::{self, Value};
use crate::paravirt::sample_buffer::{SampleBuffer, SerializedFormatDescription};
use crate::paravirt::saved::{Bytes, Reader};
use crate::paravirt::session::asks::{Arrivals, Patience, REPLY_WITHIN, Replied, Waits};
use crate::paravirt::session::{
    Begin, GuestReply, Handled, Job, Late, Lend, LentSurface, Link, NoReply, SavedRequests,
    Session, SessionKind, Shared, Work, read_surfaces, reply_to, write_surfaces,
};
use crate::paravirt::status::{self, OsStatus};
use crate::video_delay::{self, Point};

/// How long a `Dbuf` waits for the guest's buffer: as long as a `Demt` for its answer. A frame
/// whose buffer does not come in time is lost, and an arm64 guest under TCG was measured to take
/// more than 1.1 s over the buffer of a 3840x2160 10-bit frame. Only the session's own thread
/// stands in the wait, and the guest's close of the session, which its kext sends for a process
/// that died too, ends it at once.
pub const BUFFER_REPLY_WAIT: Duration = Duration::from_secs(10);
/// How long a `Demt` waits for the guest's answer.
pub const EMIT_REPLY_WAIT: Duration = Duration::from_secs(10);

/// What a `dfrm` with no decoder answers, as the guest's decoders see it from a host with none.
pub const NO_DECODER: OsStatus = 311;

/// The most bytes of one `dfrm`'s fragments the session keeps: ours, past any sample the guest's
/// 10 MiB message buffer holds.
pub const MAX_FRAME_MESSAGE_BYTES: usize = 64 << 20;

/// `kVTDecodeFrame_EnableAsynchronousDecompression`.
const DECODE_ASYNCHRONOUSLY: u32 = 1 << 0;
/// `kVTDecodeInfo_Asynchronous`.
const INFO_ASYNCHRONOUS: u32 = 1 << 0;
/// `kVTDecodeInfo_FrameDropped`.
const INFO_FRAME_DROPPED: u32 = 1 << 1;

/// The alignment a tile session asks of its tiles (`TileWidthPixelAlignment`,
/// `TileHeightPixelAlignment`): Apple's hardware decoder's, measured on an M3 Max on macOS 27.0.1,
/// which the guest's CMPhoto meets. A tile lands where its place in its output buffer is a
/// multiple of it, which keeps every region on 4:2:0's even rows and columns.
pub const TILE_PIXEL_ALIGNMENT: u32 = 8;
/// A tile's first byte in its output buffer is a multiple of this: Apple's hardware decoder's
/// `TileByteAlignment`, measured as [`TILE_PIXEL_ALIGNMENT`] was.
pub const TILE_BYTE_ALIGNMENT: u32 = 64;
/// The bytes of a 10-bit sample, which bound an output buffer's row by the widest tile.
const WIDEST_SAMPLE_BYTES: u32 = 2;

/// The least row alignment `Dpba` picks for a decoder's output buffers ([`output_row_alignment`]).
const LEAST_ROW_ALIGNMENT: u32 = 512;
/// The greatest row alignment `Dpba` picks: a page, at which every row, and so every height's
/// rows, are whole pages.
const PAGE_ROW_ALIGNMENT: u32 = 4096;
/// The row alignments `Dpba` picks from for a decoder's output buffers (CoreVideo's documented
/// `kCVPixelBufferBytesPerRowAlignmentKey`), least first ([`output_row_alignment`]).
const OUTPUT_ROW_ALIGNMENTS: [u32; 4] = [LEAST_ROW_ALIGNMENT, 1024, 2048, PAGE_ROW_ALIGNMENT];
/// The plane alignment `Dpba` asks (CoreVideo's documented `kCVPixelBufferPlaneAlignmentKey`): a
/// page, so that each plane starts one ([`output_row_alignment`]).
const OUTPUT_PLANE_ALIGNMENT: u32 = 4096;
/// The row alignment `TDsr` asks of a tile session's output buffers, whose size the guest picks
/// (no picture's size to pick by, as [`output_row_alignment`] does): the least of
/// [`OUTPUT_ROW_ALIGNMENTS`].
const TILE_ROW_ALIGNMENT: u32 = LEAST_ROW_ALIGNMENT;

/// The row alignment `Dpba` asks for a decoder's output buffers of `width` by `height` pictures
/// whose luma samples are `sample_bytes` bytes, with [`OUTPUT_PLANE_ALIGNMENT`]: the least of
/// [`OUTPUT_ROW_ALIGNMENTS`] at which the luma plane's rows, `width` times `sample_bytes` rounded
/// up to it, times `height` are whole pages; a function of the stream's size and depth alone.
/// So the buffer lies as the host's drivers write it in place, by their video processing
/// (`vaapi`'s zero copy), with no copy by the CPU: radeonsi imports rows of a multiple of 256
/// bytes and planes 256 bytes apart; iHD writes a luma plane at its dma-buf's first byte alone
/// and a chroma plane whole rows after it (`docs/video/bugs.md`, U26), which the chroma plane, on
/// the page after the luma's rows, is where those rows are whole pages. 512 does that for every
/// height that is a multiple of 8; 4096, for every height.
/// **Measured** in an arm64 macOS 26 guest (2026-12-03, job 84840, a `CVPixelBufferPool` of
/// these attributes, as the guest's VideoToolbox makes its output buffers from `Dpba`'s): at 512
/// and a page, the luma plane at the buffer's second page and the chroma plane right after the
/// luma's rows, rows of 2048, 4096 and 1536 bytes for `420v` at 1920x1080, 3840x2160 and
/// 1280x720, and of 4096, 7680 and 2560 for `x420`. The 64 and 256 asked before gave rows of the
/// picture's own bytes, rounded to 64, and a luma plane 512 bytes into the buffer's first page,
/// which iHD writes no picture into, nor radeonsi a 1920-wide 8-bit one.
///
/// What it costs: rows of the alignment it picks over the 64-byte rows asked before, the buffer's
/// bytes nearly in proportion. From 540 rows up, no size tried passes 2 times (1366x766 at 10
/// bits is the most, 1.49 times; 3840x2160 at 8 bits, 1.07). Small pictures whose height has few
/// factors of 2, or whose rows are under 256 bytes, cost the most: the worst is 240x135 at 8 bits,
/// whose odd height takes rows of 4096 for its 256, 16 times, 810 KiB a buffer for 50 KiB; then
/// 160x90 (10.7 times), 64x64 (8), 400x258 (4.6), 128x72 and 480x270 (4), 320x180 (3.2) and
/// 176x144 (2.7), each under 1 MiB a buffer.
pub(crate) fn output_row_alignment(width: u32, height: u32, sample_bytes: u32) -> u32 {
    let row = u64::from(width) * u64::from(sample_bytes);
    let page = u64::from(OUTPUT_PLANE_ALIGNMENT);
    OUTPUT_ROW_ALIGNMENTS
        .into_iter()
        .find(|&alignment| {
            (row.next_multiple_of(u64::from(alignment)) * u64::from(height)).is_multiple_of(page)
        })
        .unwrap_or(PAGE_ROW_ALIGNMENT)
}

/// The row and plane alignments the guest's output buffers are asked in, `Dpba`'s and `TDsr`'s
/// `BytesPerRowAlignment` and `PlaneAlignment` (CoreVideo's documented
/// `kCVPixelBufferBytesPerRowAlignmentKey` and `kCVPixelBufferPlaneAlignmentKey`): each arm's
/// own ([`Backend::output_alignment`], [`Backend::tile_alignment`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputAlignment {
    /// `BytesPerRowAlignment`.
    pub row: u32,
    /// `PlaneAlignment`.
    pub plane: u32,
}

impl OutputAlignment {
    /// The rows and planes of 64 and 256 bytes, which put a picture's rows at its own bytes
    /// rounded to 64 and its luma plane 512 bytes into the buffer's first page (**measured**,
    /// job 84840, the module doc of [`output_row_alignment`]): for an arm that writes the lent
    /// pages by a copy of its own at any pitch.
    pub const PICTURES_OWN: OutputAlignment = OutputAlignment {
        row: 64,
        plane: 256,
    };

    /// A decoder's output buffers of `width` by `height` pictures whose luma samples are
    /// `sample_bytes` bytes, laid as the host's drivers write them in place
    /// ([`output_row_alignment`], [`OUTPUT_PLANE_ALIGNMENT`]).
    pub fn in_place_of_drivers(width: u32, height: u32, sample_bytes: u32) -> OutputAlignment {
        OutputAlignment {
            row: output_row_alignment(width, height, sample_bytes),
            plane: OUTPUT_PLANE_ALIGNMENT,
        }
    }

    /// A tile session's output buffers, laid as the host's drivers write them in place
    /// ([`TILE_ROW_ALIGNMENT`], [`OUTPUT_PLANE_ALIGNMENT`]).
    pub const TILES_IN_PLACE_OF_DRIVERS: OutputAlignment = OutputAlignment {
        row: TILE_ROW_ALIGNMENT,
        plane: OUTPUT_PLANE_ALIGNMENT,
    };
}

/// The property the guest's VideoToolbox keeps for itself.
const PARAVIRTUALIZED: &str = "Paravirtualized";
/// `kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder`.
const USING_HARDWARE: &str = "UsingHardwareAcceleratedVideoDecoder";
/// `kVTDecompressionPropertyKey_RealTime`.
const REAL_TIME: &str = "RealTime";
/// `kVTDecompressionPropertyKey_MaximizePowerEfficiency`.
const MAXIMIZE_POWER_EFFICIENCY: &str = "MaximizePowerEfficiency";

/// The four-byte start code an Annex-B NAL unit follows.
const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// A record's [`Record::length_size`] for a codec whose samples go to the backend whole, as the
/// guest sent them: AV1's, temporal units of OBUs, and VP9's, which has no NAL units.
const WHOLE_SAMPLES: u8 = 0;

/// A decoder's configuration, from a `dsta`'s format description or a sample's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderConfig {
    /// The codec.
    pub codec: Codec,
    /// The width the description gives.
    pub width: u32,
    /// The height the description gives.
    pub height: u32,
    /// The configuration record (`avcC`, `hvcC`, `vpcC`).
    pub record: Vec<u8>,
}

/// What a backend's decode of one access unit came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoded {
    /// The picture is in the output surface, written there as it says.
    Landed(LandedBy),
    /// The stream's random access skips the picture, and the output got nothing.
    Skipped,
    /// The picture predicts from a reference picture the decoder does not hold (a session that
    /// starts at a picture that is no random access point, as a guest's second session of a
    /// stream may), and the output got nothing: the frame is emitted with
    /// `kVTVideoDecoderReferenceMissingErr`, flagged dropped, with no buffer, and the session
    /// goes on.
    ReferenceMissing,
}

/// What wrote a landed picture into the output surface, as the arm's decoder knows it at its
/// answer: the session counts its pictures by it (the module doc, "Its counts").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandedBy {
    /// The hardware decoder's own write: the driver's video processing into the surface's
    /// import (VA-API), or CUDA's copies into its registered pages (NVDEC).
    Hardware,
    /// The device's GPU: a copy or a gather into the surface, from a scratch the hardware wrote
    /// or from the hardware decoder's own picture (a Mac host's VideoToolbox IOSurface).
    Gpu,
    /// The CPU's copy of the picture, read back from the hardware.
    Cpu,
}

impl LandedBy {
    /// Each, in the order the end line says them.
    const ALL: [LandedBy; 3] = [LandedBy::Hardware, LandedBy::Gpu, LandedBy::Cpu];

    /// Its place in [`Self::ALL`].
    fn index(self) -> usize {
        match self {
            LandedBy::Hardware => 0,
            LandedBy::Gpu => 1,
            LandedBy::Cpu => 2,
        }
    }

    /// What the end line says of it.
    fn says(self) -> &'static str {
        match self {
            LandedBy::Hardware => "by the hardware",
            LandedBy::Gpu => "by the device's GPU",
            LandedBy::Cpu => "copied by the CPU",
        }
    }
}

/// The part of a tile's picture a `dtil` lands, and where in its output buffer, in luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRegion {
    /// The picture's first column and row that land (`,tco`).
    pub source_x: u32,
    /// See `source_x`.
    pub source_y: u32,
    /// The columns that land (`,tcd`).
    pub width: u32,
    /// The rows that land (`,tcd`).
    pub height: u32,
    /// The output buffer's column they land at (`,opb`).
    pub x: u32,
    /// The output buffer's row they land at (`,opb`).
    pub y: u32,
}

/// The tiles a backend decoder decodes into regions: the largest and smallest picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileLimits {
    /// The widest.
    pub max_width: u32,
    /// The tallest.
    pub max_height: u32,
    /// The narrowest.
    pub min_width: u32,
    /// The shortest.
    pub min_height: u32,
}

/// The host's video arm, as the decoder sessions take it.
pub trait Backend: Send + Sync {
    /// A decoder of `config`, on the session's thread at its `dsta`, or the status the guest sees
    /// for a configuration it does not decode.
    fn open(&self, config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus>;

    /// Why the arm decodes none of the pictures of a stream of `stream`, one the codec takes, so
    /// that its session is refused at its start as one the codec refuses is, not at each picture
    /// or tile; `None` where it decodes them. The default takes 4:2:0 streams of Main and Main 10
    /// alone.
    fn declines(&self, stream: &Stream) -> Option<String> {
        if stream.chroma_format_idc != 1 {
            Some("the arm decodes 4:2:0 pictures alone".to_owned())
        } else {
            (stream.range_extensions)
                .then(|| "the arm decodes no range extensions pictures".to_owned())
        }
    }

    /// The alignments `Dpba` asks the guest's output buffers of `width` by `height` pictures,
    /// whose luma samples are `sample_bytes` bytes, in. The default lays them as the host's
    /// drivers write them in place ([`OutputAlignment::in_place_of_drivers`]).
    fn output_alignment(&self, width: u32, height: u32, sample_bytes: u32) -> OutputAlignment {
        OutputAlignment::in_place_of_drivers(width, height, sample_bytes)
    }

    /// The alignments `TDsr` asks a tile session's output buffers in. The default lays them as
    /// the host's drivers write them in place ([`OutputAlignment::TILES_IN_PLACE_OF_DRIVERS`]).
    fn tile_alignment(&self) -> OutputAlignment {
        OutputAlignment::TILES_IN_PLACE_OF_DRIVERS
    }
}

/// What a stream's SPS, or VP9's `vpcC`, says it is: what a refusal of it names
/// ([`Backend::declines`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    /// The stream's codec.
    pub codec: Codec,
    /// HEVC's `general_profile_idc`, H.264's `profile_idc`, VP9's `profile` (its `vpcC`'s).
    pub profile: u8,
    /// `chroma_format_idc`; for VP9, its `vpcC`'s chroma subsampling so numbered.
    pub chroma_format_idc: u8,
    /// `BitDepthY`.
    pub luma_bits: u8,
    /// `BitDepthC`.
    pub chroma_bits: u8,
    /// The coded picture's width, in luma samples.
    pub width: u32,
    /// The coded picture's height, in luma samples.
    pub height: u32,
    /// Whether HEVC's stream decodes as the range extensions' (`codec::hevc::is_range_extensions`),
    /// on their profiles; false for H.264's.
    pub range_extensions: bool,
}

/// One open decoder, called on its session's thread, one call at a time.
pub trait BackendDecoder: Send {
    /// Decodes `access_unit`, NAL units in Annex-B form, or a VP9 sample whole, after
    /// `parameter_sets` (the record's, Annex-B, at the first decode of a configuration, and again
    /// at each next one until a decode does not fail; else, and for VP9, empty), into `output`,
    /// and returns once the picture is there, or the status the guest sees for a sample that does
    /// not decode.
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
    ) -> Result<Decoded, OsStatus>;

    /// The tiles it decodes into regions of an output ([`BackendDecoder::decode_tile`]); `None`,
    /// the default, where it decodes none, and a tile session is refused.
    fn tile_limits(&self) -> Option<TileLimits> {
        None
    }

    /// Decodes `access_unit` as [`BackendDecoder::decode`] does, and lands `region` of its
    /// picture in `output`, the rest of `output` left as it was; `kVTUnimplementedErr`, the
    /// default, where it decodes no tiles.
    fn decode_tile(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
        region: TileRegion,
    ) -> Result<Decoded, OsStatus> {
        let _ = (parameter_sets, access_unit, output, region);
        Err(status::UNIMPLEMENTED)
    }
}

/// Starts a decoder session of `codec` for `uuid`, its thread on `runtime`, decoding on
/// `backend`, which keeps what a save writes where `keeps` (the module doc). Its guest has
/// `patience` for a picture.
pub(crate) fn start(
    uuid: GuestUuid,
    codec: Codec,
    patience: Patience,
    backend: Arc<dyn Backend>,
    runtime: Arc<dyn Runtime>,
    link: Option<Arc<dyn Link>>,
    keeps: bool,
) -> std::io::Result<Session> {
    let thread_runtime = Arc::clone(&runtime);
    let begin = Begin {
        savable: keeps,
        standing: false,
    };
    let kind = SessionKind::Decoder;
    let desk = Arc::new(Desk::new(patience));
    let arrivals = Arc::<Desk>::clone(&desk);
    Session::start(
        uuid,
        kind,
        begin,
        &runtime,
        arrivals,
        link,
        move |shared, jobs| {
            let worker = Worker::new(shared, desk, thread_runtime, backend, codec, keeps);
            worker.run(&jobs, VecDeque::new());
        },
    )
}

/// Makes the decoder session `saved` again for `uuid`, as [`start`] starts one, its thread
/// standing still until it is told to go on ([`Session::go_on`]).
pub(crate) fn restore(
    uuid: GuestUuid,
    saved: Saved,
    patience: Patience,
    backend: Arc<dyn Backend>,
    runtime: Arc<dyn Runtime>,
    link: Option<Arc<dyn Link>>,
) -> std::io::Result<Session> {
    let thread_runtime = Arc::clone(&runtime);
    let begin = Begin {
        savable: true,
        standing: true,
    };
    let kind = SessionKind::Decoder;
    let desk = Arc::new(Desk::new(patience));
    let arrivals = Arc::<Desk>::clone(&desk);
    Session::start(
        uuid,
        kind,
        begin,
        &runtime,
        arrivals,
        link,
        move |shared, jobs| {
            let mut worker = Worker::new(shared, desk, thread_runtime, backend, saved.codec, true);
            let held = worker.take(saved);
            worker.run(&jobs, held);
        },
    )
}

/// What a save writes of a session (the module doc, "A save of the VM").
pub(crate) struct Saved {
    codec: Codec,
    requests: SavedRequests,
    started: bool,
    unmade: bool,
    properties: Vec<(String, Value)>,
    /// The decoder's configuration, and what it was handed that its next pictures may need,
    /// where one was open.
    decoder: Option<(DecoderConfig, KeptStream)>,
    /// The tile session's configuration, where there was one.
    tiles: Option<DecoderConfig>,
    fragments: Vec<u8>,
    discarding: bool,
    fragment_surfaces: Vec<Arc<dyn LentSurface>>,
    held: VecDeque<Job>,
}

impl Saved {
    /// What [`Worker::saved`] wrote as `bytes`, each surface made again by `lend`; `None` where
    /// they are no such bytes.
    pub(crate) fn read(bytes: &mut Reader<'_>, lend: Lend<'_>) -> Option<Self> {
        let codec = Codec::from_fourcc(FourCc(bytes.u32()?))?;
        let config = |bytes: &mut Reader<'_>| {
            Some(DecoderConfig {
                codec,
                width: bytes.u32()?,
                height: bytes.u32()?,
                record: bytes.bytes()?.to_vec(),
            })
        };
        Some(Self {
            codec,
            requests: SavedRequests::read(bytes)?,
            started: bytes.bool()?,
            unmade: bytes.bool()?,
            properties: match plist::decode(bytes.bytes()?).ok()? {
                Value::Dictionary(entries) => entries,
                _ => return None,
            },
            decoder: bytes.option(|bytes| {
                let config = config(bytes)?;
                let kept = KeptStream::read(kept_codec(codec), KEPT_MOST, bytes.bytes()?)?;
                Some((config, kept))
            })?,
            tiles: bytes.option(config)?,
            fragments: bytes.bytes()?.to_vec(),
            discarding: bytes.bool()?,
            fragment_surfaces: read_surfaces(bytes, lend)?,
            held: Job::read_held(bytes, lend)?,
        })
    }

    pub(crate) fn codec(&self) -> Codec {
        self.codec
    }
}

/// `codec` as its stream is kept.
fn kept_codec(codec: Codec) -> KeptCodec {
    match codec {
        Codec::H264 => KeptCodec::H264,
        Codec::Hevc => KeptCodec::Hevc,
        Codec::Av1 => KeptCodec::Av1,
        Codec::Vp9 => KeptCodec::Vp9,
    }
}

/// A frame's `dfrm` reply, sent once.
struct FrameReply {
    request: MessageHeader,
    sent: bool,
    /// Its `,inf`.
    info: u32,
}

/// A tile session's decoder, and what it reads its samples with.
struct TileSession {
    decoder: Box<dyn BackendDecoder>,
    config: DecoderConfig,
    /// The bytes before each NAL unit of the tiles' samples.
    length_size: u8,
    /// The configuration's parameter sets in Annex-B form, for its first decode that does not
    /// fail; empty after it.
    parameter_sets: Vec<u8>,
}

/// An output buffer the guest lent for a frame.
struct GuestBuffer {
    uuid: GuestUuid,
    surface: Arc<dyn LentSurface>,
}

/// The session's thread and what only it touches.
struct Worker {
    shared: Arc<Shared>,
    /// What it answers without its thread, and the properties set.
    desk: Arc<Desk>,
    runtime: Arc<dyn Runtime>,
    backend: Arc<dyn Backend>,
    codec: Codec,
    decoder: Option<Box<dyn BackendDecoder>>,
    config: Option<DecoderConfig>,
    /// The bytes before each NAL unit of the configuration's samples.
    length_size: u8,
    /// The configuration's parameter sets in Annex-B form, for its first decode that does not
    /// fail; empty after it.
    parameter_sets: Vec<u8>,
    /// Whether a `dsta` was answered.
    started: bool,
    /// A `dfrm`'s fragments so far.
    fragments: Vec<u8>,
    /// Whether the fragments of a `dfrm` past [`MAX_FRAME_MESSAGE_BYTES`] are being dropped.
    discarding: bool,
    /// The tile session a `dsts` started.
    tiles: Option<TileSession>,
    /// What its frames and tiles came to, logged at its end.
    counts: Counts,
    /// Whether the decoder is gone because a sample's description did not reopen it: a later
    /// sample that carries a description opens it again (module doc).
    unmade: bool,
    /// The surfaces a `dtil`'s fragments so far lent, the tile's until its last fragment.
    fragment_surfaces: Vec<Arc<dyn LentSurface>>,
    /// Whether the session keeps what a save writes of its stream.
    keeps: bool,
    /// What the open decoder was handed that its next pictures may need, where `keeps`.
    kept: Option<KeptStream>,
    /// The decoder was handed none of `kept` yet, which a save in another process wrote.
    behind: bool,
}

/// What a frame's carrying out came to ([`Worker::decode_sample`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carried {
    /// It was emitted, whatever it came to.
    Out,
    /// The session stands still ahead of its decode: it is to be carried out from its start.
    Not,
}

/// Why a frame failed, which the session counts (the module doc, "Its counts").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    /// The guest lent no buffer within [`BUFFER_REPLY_WAIT`], or the `Dbuf` was not sent.
    BufferUnanswered,
    /// The guest refused the buffer with a status, or replied with no buffer.
    BufferRefused,
    /// The sample's data did not read: none, or NAL units past their lengths.
    Sample,
    /// No decoder was opened for it: the backend refused a reopen.
    Unopened,
    /// The decoder failed it.
    Decoder,
}

impl Failure {
    const ALL: [Failure; 5] = [
        Failure::BufferUnanswered,
        Failure::BufferRefused,
        Failure::Sample,
        Failure::Unopened,
        Failure::Decoder,
    ];

    fn index(self) -> usize {
        match self {
            Failure::BufferUnanswered => 0,
            Failure::BufferRefused => 1,
            Failure::Sample => 2,
            Failure::Unopened => 3,
            Failure::Decoder => 4,
        }
    }

    fn says(self) -> &'static str {
        match self {
            Failure::BufferUnanswered => "with no buffer lent in time",
            Failure::BufferRefused => "with the guest's buffer refused",
            Failure::Sample => "whose sample did not read",
            Failure::Unopened => "with no decoder opened",
            Failure::Decoder => "failed by the decoder",
        }
    }
}

/// Why a frame has no buffer ([`Worker::create_pixel_buffer`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoBuffer {
    /// It fails with the status, for the cause.
    Failed(Failure, OsStatus),
    /// The session stands still, and asks for one again once it goes on.
    Standing,
}

/// What a frame's `Demt` hands the guest, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// The picture, in the buffer `uuid`, written there as `by` says.
    Landed(LandedBy, GuestUuid),
    /// No picture decoded: the status (noErr for a picture the stream's random access skips,
    /// `kVTVideoDecoderReferenceMissingErr` for one whose reference the decoder lacks), flagged
    /// dropped, with no buffer.
    Dropped(OsStatus),
    /// The status, for the cause, with no buffer.
    Failed(Failure, OsStatus),
}

/// What a session's frames and tiles came to (the module doc, "Its counts").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Counts {
    /// `dfrm`s carried out: frames landed, dropped, failed and answered with no decoder.
    frames: u64,
    /// Frames landed, by [`LandedBy`] (its index in [`LandedBy::ALL`]).
    landed: [u64; 3],
    /// Frames dropped with no picture decoded.
    dropped: u64,
    /// Of them, those emitted with a status, by status (a reference the decoder lacks).
    dropped_with: Statuses,
    /// Frames failed, by [`Failure`] (its index in [`Failure::ALL`]).
    failed: [Statuses; 5],
    /// Frames answered [`NO_DECODER`], with no `Demt`.
    no_decoder: u64,
    /// `Demt`s and `TDem`s the guest did not answer within [`EMIT_REPLY_WAIT`].
    unanswered: u64,
    /// Messages it could not read ([`crate::paravirt::MESSAGE_UNREAD`]).
    unread: u64,
    /// The status its `dsta` was refused with, where it was.
    start_refused: Option<OsStatus>,
    /// Tiles landed, by [`LandedBy`].
    tiles_landed: [u64; 3],
    /// Tiles failed, by status.
    tiles_failed: Statuses,
    /// The backend's decodes of frames and tiles.
    decodes: Timing,
}

impl Counts {
    /// Counts a frame's `outcome`.
    fn note(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Landed(by, _) => {
                if let Some(n) = self.landed.get_mut(by.index()) {
                    *n += 1;
                }
            }
            Outcome::Dropped(status) => {
                self.dropped += 1;
                if status != status::NO_ERROR {
                    self.dropped_with.note(status);
                }
            }
            Outcome::Failed(failure, status) => {
                if let Some(statuses) = self.failed.get_mut(failure.index()) {
                    statuses.note(status);
                }
            }
        }
    }

    /// Counts a tile's status, landed `by` where it landed.
    fn note_tile(&mut self, landed: Result<LandedBy, OsStatus>) {
        match landed {
            Ok(by) => {
                if let Some(n) = self.tiles_landed.get_mut(by.index()) {
                    *n += 1;
                }
            }
            Err(status) => self.tiles_failed.note(status),
        }
    }

    /// The session's end line, of a session of `codec`, where it was sent a frame or a tile.
    fn line(&self, codec: Codec) -> Option<String> {
        let tiles = self.tiles_landed.iter().sum::<u64>() + self.tiles_failed.total();
        if self.frames == 0 && tiles == 0 {
            return None;
        }
        let ways = |landed: &[u64; 3]| {
            let total: u64 = landed.iter().sum();
            let each = (LandedBy::ALL.iter().zip(landed))
                .filter(|(_, n)| **n > 0)
                .map(|(by, n)| format!("{n} {}", by.says()))
                .collect::<Vec<_>>();
            match each.is_empty() {
                true => format!("{total}"),
                false => format!("{total} ({})", each.join(", ")),
            }
        };
        let failed: u64 = self.failed.iter().map(Statuses::total).sum();
        let causes = (Failure::ALL.iter().zip(&self.failed))
            .filter(|(_, statuses)| statuses.total() > 0)
            .map(|(failure, statuses)| statuses.clause(failure.says()))
            .collect::<Vec<_>>();
        let failed = match causes.is_empty() {
            true => format!("{failed} failed"),
            false => format!("{failed} failed ({})", causes.join(", ")),
        };
        let dropped = match self.dropped_with.total() {
            0 => format!("{} dropped with no picture decoded", self.dropped),
            n => format!(
                "{} dropped with no picture decoded ({n} with a status: {})",
                self.dropped,
                self.dropped_with.says()
            ),
        };
        let start = match self.start_refused {
            Some(status) => format!("; its start refused ({status})"),
            None => String::new(),
        };
        let tiles = match tiles {
            0 => String::new(),
            _ => format!(
                "; tiles: landed {}, {}",
                ways(&self.tiles_landed),
                self.tiles_failed.clause("failed")
            ),
        };
        let unread = match self.unread {
            0 => String::new(),
            n => format!("; {n} messages it could not read"),
        };
        Some(format!(
            "hardware video: a VideoToolbox decoder session of {} ended after {} frames: landed \
             {}; {dropped}; {failed}; {} answered with no decoder; {} emits the guest did not \
             answer{start}{tiles}{unread}{}; no buffer without its picture handed the guest",
            codec.name(),
            self.frames,
            ways(&self.landed),
            self.no_decoder,
            self.unanswered,
            self.decodes.says("decoder"),
        ))
    }
}

impl Worker {
    fn new(
        shared: Arc<Shared>,
        desk: Arc<Desk>,
        runtime: Arc<dyn Runtime>,
        backend: Arc<dyn Backend>,
        codec: Codec,
        keeps: bool,
    ) -> Self {
        Self {
            shared,
            desk,
            runtime,
            backend,
            codec,
            decoder: None,
            config: None,
            length_size: 4,
            parameter_sets: Vec::new(),
            started: false,
            fragments: Vec::new(),
            discarding: false,
            tiles: None,
            counts: Counts::default(),
            unmade: false,
            fragment_surfaces: Vec::new(),
            keeps,
            kept: None,
            behind: false,
        }
    }

    fn run(mut self, jobs: &Receiver<Job>, held: VecDeque<Job>) {
        let shared = Arc::clone(&self.shared);
        let work = Work {
            handle: |worker: &mut Self, bytes, surfaces| {
                let handled = worker.handle(bytes, surfaces);
                (worker.shared).set_savable(worker.is_savable());
                handled
            },
            // A decoder's backend answers each picture in its call, and has nothing ready later.
            ready: |_| (),
            save: Self::saved,
        };
        self.counts.unread = shared.serve(&mut self, jobs, held, &work);
        self.shared
            .let_go(&std::mem::take(&mut self.fragment_surfaces));
        if let Some(line) = self.counts.line(self.codec) {
            log::info!("{line}");
            #[cfg(test)]
            self.shared.said_at_end(line);
        }
    }

    /// Whether a save can write the session: where it keeps its stream, whole
    /// ([`KeptStream::is_whole`]).
    fn is_savable(&self) -> bool {
        self.keeps && (self.kept.as_ref()).is_none_or(KeptStream::is_whole)
    }

    /// What a save writes of the session, whose messages still to be carried out are `held`
    /// ([`Saved::read`]); `None` where it can't ([`Self::is_savable`]).
    fn saved(&self, held: &VecDeque<Job>) -> Option<Vec<u8>> {
        if !self.is_savable() {
            return None;
        }
        // One is kept as a decoder opens, and goes with it.
        let kept = match (&self.decoder, &self.config, &self.kept) {
            (Some(_), Some(config), Some(kept)) => Some((config, kept.write()?)),
            _ => None,
        };
        let config = |bytes: &mut Bytes, config: &DecoderConfig| {
            bytes.u32(config.width);
            bytes.u32(config.height);
            bytes.bytes(&config.record);
        };
        let mut bytes = Bytes::default();
        bytes.u32(self.codec.fourcc().0);
        self.shared.write_requests(&mut bytes);
        bytes.bool(self.started);
        bytes.bool(self.unmade);
        let properties = Value::Dictionary(self.desk.properties.lock().clone());
        bytes.bytes(&plist::encode(&properties));
        bytes.option(kept, |bytes, (of, kept)| {
            config(bytes, of);
            bytes.bytes(&kept);
        });
        bytes.option(self.tiles.as_ref(), |bytes, tiles| {
            config(bytes, &tiles.config)
        });
        bytes.bytes(&self.fragments);
        bytes.bool(self.discarding);
        write_surfaces(&self.fragment_surfaces, &mut bytes);
        Job::write_held(held, &mut bytes);
        Some(bytes.finish())
    }

    /// Goes on as the session `saved` was: the messages it is still to carry out. A decoder that
    /// does not open again leaves the session as a reopen the backend refused does (the module
    /// doc).
    fn take(&mut self, saved: Saved) -> VecDeque<Job> {
        (self.shared).take_requests(saved.requests, || Box::new(free_late_buffer));
        self.started = saved.started;
        self.unmade = saved.unmade;
        *self.desk.properties.lock() = saved.properties;
        self.fragments = saved.fragments;
        self.discarding = saved.discarding;
        self.fragment_surfaces = saved.fragment_surfaces;
        let not_again = |what: &str, status: OsStatus| {
            log::warn!(
                "hardware video: {what} of a suspended VM's guest does not open again ({status}): \
                 its pictures fail"
            );
        };
        if let Some((config, kept)) = saved.decoder {
            match self.make(&config) {
                Ok(_) => {
                    self.kept = Some(kept);
                    self.behind = true;
                }
                Err(status) => {
                    not_again("a VideoToolbox decoder", status);
                    self.unmade = true;
                }
            }
        }
        if let Some(Err(status)) = saved.tiles.map(|config| self.make_tiles(&config)) {
            not_again("a VideoToolbox tile decoder", status);
        }
        // A frame whose first fragments came before the save is asynchronous as they say.
        if let Ok(first) = Message::parse(&self.fragments) {
            self.desk.waits(&first);
        }
        self.shared.asked_before(&saved.held, &*self.desk);
        saved.held
    }

    fn handle(&mut self, bytes: &[u8], surfaces: &mut Vec<Arc<dyn LentSurface>>) -> Handled {
        let message = Message::parse(bytes)?;
        let kind = message.header().message_type;
        match &kind.to_be_bytes() {
            b"dfrm" => {
                let handled = self.decode_frame(bytes, message.header());
                if handled.is_err()
                    && self.shared.is_answered(&message.header())
                    && let Ok(Some(frame)) = message.s64(names::FRAME)
                {
                    let failed = Outcome::Failed(Failure::Sample, status::VIDEO_DECODER_BAD_DATA);
                    self.emit(frame, failed, INFO_ASYNCHRONOUS);
                }
                handled
            }
            b"dsta" => self.start_session(&message),
            b"dcan" => self.can_accept(&message),
            b"dinv" => {
                self.close_decoder();
                self.unmade = false;
                self.shared.reply_status(&message, status::NO_ERROR)
            }
            b"dsts" => self.start_tiles(&message),
            b"dtil" => self.decode_tile(bytes, message.header(), surfaces),
            b"dtfi" => self.shared.reply_status(&message, status::NO_ERROR),
            // Every frame sent before it is out (the module doc).
            b"dfin" => self.shared.reply_status(&message, status::NO_ERROR),
            b"dsav" => self.shared.reply_status(&message, status::UNIMPLEMENTED),
            _ => (self.desk.answered(&self.shared, &message)).unwrap_or_else(|| {
                log::warn!("hardware video: an unknown decoder message {kind}");
                self.shared.reply_status(&message, status::UNIMPLEMENTED)
            }),
        }
    }

    /// `dsta`: starts the session once (the module doc).
    fn start_session(&mut self, message: &Message<'_>) -> Handled {
        let description = message
            .image_description(names::FORMAT_DESCRIPTION)?
            .ok_or(WireError::Malformed("no format description"))?;
        message.s32(names::GUEST_POOL)?;
        let description = ImageDescription::parse(description)?;
        if self.started {
            log::warn!("hardware video: a second dsta, refused");
            return self
                .shared
                .reply_status(message, status::VIDEO_DECODER_BAD_DATA);
        }
        self.started = true;
        let config = config_from_description(&description).filter(|c| c.codec == self.codec);
        let status = match config {
            Some(config) => match self.open(&config) {
                Ok(()) => NO_ERROR,
                Err(status) => status,
            },
            None => status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT,
        };
        if status != NO_ERROR {
            self.counts.start_refused = Some(status);
        }
        self.shared.reply_status(message, status)
    }

    /// Opens a decoder of `config`, sending `Dpba`, or the status it is refused with:
    /// `kVTVideoDecoderUnsupportedDataFormatErr` for a stream whose pictures the host decodes
    /// none of.
    fn open(&mut self, config: &DecoderConfig) -> Result<(), OsStatus> {
        let format = self.make(config)?;
        self.send_buffer_attributes(config, format);
        Ok(())
    }

    /// Lets go of the decoder, and of what was kept of its stream.
    fn close_decoder(&mut self) {
        self.decoder = None;
        self.kept = None;
        self.behind = false;
    }

    /// [`Self::open`], which sends the guest nothing: the format its pictures land in.
    fn make(&mut self, config: &DecoderConfig) -> Result<PixelFormat, OsStatus> {
        let record = read_record(config)?;
        if let Some(undecoded) = undecoded(&*self.backend, &record) {
            log::warn!(
                kind:% = undecoded.kind();
                "hardware video: a decoder session of a stream the host does not decode, \
                 refused: {undecoded}"
            );
            return Err(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT);
        }
        let format = record
            .format
            .ok_or(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT)?;
        let decoder = self.backend.open(config)?;
        self.close_decoder();
        self.decoder = Some(decoder);
        self.kept = (self.keeps).then(|| KeptStream::new(kept_codec(self.codec), KEPT_MOST));
        self.unmade = false;
        self.config = Some(config.clone());
        self.length_size = record.length_size;
        self.parameter_sets = record.parameter_sets;
        Ok(format)
    }

    /// `Dpba`: the attributes the guest's output buffers are to have: the format the picture
    /// lands in, the description's size, IOSurface backing, which the host needs to reach them,
    /// the row and plane alignments the backend asks ([`Backend::output_alignment`]), and the
    /// cache mode a hardware decoder's buffers have.
    fn send_buffer_attributes(&self, config: &DecoderConfig, format: PixelFormat) {
        let alignment = self.backend.output_alignment(
            config.width,
            config.height,
            if format.bit_depth() > 8 { 2 } else { 1 },
        );
        let attributes = Value::dictionary([
            (
                "PixelFormatType",
                Value::Array(vec![Value::Integer(i64::from(format.fourcc().0))]),
            ),
            ("Width", Value::Integer(i64::from(config.width))),
            ("Height", Value::Integer(i64::from(config.height))),
            ("IOSurfaceProperties", Value::Dictionary(Vec::new())),
            (
                "BytesPerRowAlignment",
                Value::Integer(i64::from(alignment.row)),
            ),
            ("PlaneAlignment", Value::Integer(i64::from(alignment.plane))),
            (
                "PreferRealTimeCacheModeIfEveryoneDoes",
                Value::Boolean(true),
            ),
        ]);
        let mut message = MessageWriter::new(
            names::SET_PIXEL_BUFFER_ATTRIBUTES,
            MessageFlags::NONE,
            Some(self.shared.uuid),
            0,
        );
        message.property_list(names::PIXEL_BUFFER_ATTRIBUTES, Some(&attributes));
        self.shared.post(&message.finish());
    }

    /// `dfrm`: a fragment flagged with more to come is kept; the last one completes the message,
    /// whose reply goes to the last fragment's header. A message past
    /// [`MAX_FRAME_MESSAGE_BYTES`] is dropped, its fragments up to the last too, with no reply.
    fn decode_frame(&mut self, bytes: &[u8], last: MessageHeader) -> Handled {
        let Some(mut whole) = self.gather(bytes, last)? else {
            return Ok(());
        };
        let message = Message::parse(&whole)?;
        let frame = message.s64(names::FRAME)?.unwrap_or(0);
        let serialization = message
            .sample_buffer(names::SAMPLE_BUFFER)?
            .ok_or(WireError::Malformed("no sample buffer"))?;
        let sample = SampleBuffer::parse(&serialization)?;
        if let Some(timing) = sample.timings.first() {
            let at = timing.presentation;
            (self.shared).trace(
                "vtdfrm",
                &[
                    frame.cast_unsigned(),
                    at.value.cast_unsigned(),
                    u64::from(at.timescale.cast_unsigned()),
                ],
            );
        }
        let flags = message.u32(names::DECODE_FLAGS)?.unwrap_or(0);
        let info = if flags & DECODE_ASYNCHRONOUSLY != 0 {
            INFO_ASYNCHRONOUS
        } else {
            0
        };
        let mut reply = FrameReply {
            request: last,
            sent: false,
            info,
        };
        // After a reopen that failed, a sample that carries a description opens the decoder
        // again (the module doc).
        let reopens = self.unmade
            && sample
                .format_description
                .as_ref()
                .is_some_and(|format| config_from_format(format).is_some());
        self.counts.frames += 1;
        if self.decoder.is_none() && !reopens {
            reply.info = 0;
            if self.send_frame_reply(&mut reply, NO_DECODER) == Replied::Before {
                // Taken as one that would come: it comes, with what the reply would have said.
                let failed = Outcome::Failed(Failure::Unopened, NO_DECODER);
                self.emit(frame, failed, INFO_ASYNCHRONOUS);
            } else {
                self.counts.no_decoder += 1;
            }
            return Ok(());
        }
        if self.decode_sample(frame, &sample, &mut reply) == Carried::Not {
            // Its fragments wait for this one again, and it is counted as it is carried out.
            self.counts.frames -= 1;
            whole.truncate(whole.len().saturating_sub(bytes.len()));
            self.fragments = whole;
            self.shared.carry_out_again();
            return Ok(());
        }
        self.send_frame_reply(&mut reply, status::NO_ERROR);
        Ok(())
    }

    /// A `dfrm`'s or `dtil`'s fragment: kept where flagged with more to come (`None`), else the
    /// whole message, this fragment last. A message past [`MAX_FRAME_MESSAGE_BYTES`] is dropped,
    /// its fragments up to the last too.
    fn gather(&mut self, bytes: &[u8], last: MessageHeader) -> Result<Option<Vec<u8>>, WireError> {
        let more = last.flags.contains(MessageFlags::MORE_FRAGMENTS);
        if !self.discarding
            && self.fragments.len().saturating_add(bytes.len()) > MAX_FRAME_MESSAGE_BYTES
        {
            self.fragments = Vec::new();
            self.discarding = true;
        }
        if self.discarding {
            self.discarding = more;
            return Err(WireError::Malformed(
                "a frame message past the host's bound",
            ));
        }
        if more {
            self.fragments.extend_from_slice(bytes);
            return Ok(None);
        }
        Ok(Some(if self.fragments.is_empty() {
            bytes.to_vec()
        } else {
            let mut whole = std::mem::take(&mut self.fragments);
            whole.extend_from_slice(bytes);
            whole
        }))
    }

    /// `dsts`: starts a tile session on the format description, or answers why not (the module
    /// doc).
    fn start_tiles(&mut self, message: &Message<'_>) -> Handled {
        let description = message
            .image_description(names::FORMAT_DESCRIPTION)?
            .ok_or(WireError::Malformed("no format description"))?;
        let description = ImageDescription::parse(description)?;
        let config = config_from_description(&description).filter(|c| c.codec == self.codec);
        let status = match config {
            Some(config) => match self.open_tiles(&config) {
                Ok(()) => NO_ERROR,
                Err(status) => status,
            },
            None => status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT,
        };
        if status != NO_ERROR {
            self.counts.start_refused = Some(status);
        }
        self.shared.reply_status(message, status)
    }

    /// Opens a tile session's decoder of `config`, sending `TDsr`, or the status it is refused
    /// with: `kVTUnimplementedErr` where the backend decodes no tiles, and for a stream whose
    /// pictures the host decodes none of, whose tiles the guest then decodes in software, as
    /// where the backend decodes none.
    fn open_tiles(&mut self, config: &DecoderConfig) -> Result<(), OsStatus> {
        let (format, limits) = self.make_tiles(config)?;
        self.send_tile_requirements(format, limits);
        Ok(())
    }

    /// [`Self::open_tiles`], which sends the guest nothing: the format its tiles land in, and the
    /// tiles its decoder decodes.
    fn make_tiles(
        &mut self,
        config: &DecoderConfig,
    ) -> Result<(PixelFormat, TileLimits), OsStatus> {
        self.tiles = None;
        let record = read_record(config)?;
        if let Some(undecoded) = undecoded(&*self.backend, &record) {
            log::warn!(
                kind:% = undecoded.kind();
                "hardware video: a tile session of a stream the host does not decode, \
                 refused: {undecoded}"
            );
            return Err(status::UNIMPLEMENTED);
        }
        let format = record.format.ok_or(status::UNIMPLEMENTED)?;
        let decoder = self.backend.open(config)?;
        let limits = decoder.tile_limits().ok_or(status::UNIMPLEMENTED)?;
        self.tiles = Some(TileSession {
            decoder,
            config: config.clone(),
            length_size: record.length_size,
            parameter_sets: record.parameter_sets,
        });
        Ok((format, limits))
    }

    /// `TDsr`: the attributes the guest's output buffers are to have (the format the tiles land
    /// in, IOSurface backing, and the row and plane alignments the backend asks,
    /// [`Backend::tile_alignment`]), and the tiles the session decodes: the backend's largest and
    /// smallest picture, [`TILE_PIXEL_ALIGNMENT`], [`TILE_BYTE_ALIGNMENT`], and rows of an output
    /// buffer up to the widest tile's, at the row alignment asked, so that a buffer as wide as
    /// the widest tile has rows within them.
    fn send_tile_requirements(&self, format: PixelFormat, limits: TileLimits) {
        let alignment = self.backend.tile_alignment();
        let attributes = Value::dictionary([
            (
                "PixelFormatType",
                Value::Array(vec![Value::Integer(i64::from(format.fourcc().0))]),
            ),
            ("IOSurfaceProperties", Value::Dictionary(Vec::new())),
            (
                "BytesPerRowAlignment",
                Value::Integer(i64::from(alignment.row)),
            ),
            ("PlaneAlignment", Value::Integer(i64::from(alignment.plane))),
        ]);
        let widest_row = limits
            .max_width
            .saturating_mul(WIDEST_SAMPLE_BYTES)
            .next_multiple_of(TILE_BYTE_ALIGNMENT.max(alignment.row));
        let requirements = Value::dictionary([
            (
                "MaximumCanvasRowBytes",
                Value::Integer(i64::from(widest_row)),
            ),
            (
                "MaximumTileHeight",
                Value::Integer(i64::from(limits.max_height)),
            ),
            (
                "MaximumTileWidth",
                Value::Integer(i64::from(limits.max_width)),
            ),
            (
                "MinimumDecodableHeight",
                Value::Integer(i64::from(limits.min_height)),
            ),
            (
                "MinimumDecodableWidth",
                Value::Integer(i64::from(limits.min_width)),
            ),
            (
                "MinimumTileHeight",
                Value::Integer(i64::from(limits.min_height)),
            ),
            (
                "MinimumTileWidth",
                Value::Integer(i64::from(limits.min_width)),
            ),
            (
                "TileByteAlignment",
                Value::Integer(i64::from(TILE_BYTE_ALIGNMENT)),
            ),
            (
                "TileHeightPixelAlignment",
                Value::Integer(i64::from(TILE_PIXEL_ALIGNMENT)),
            ),
            (
                "TileWidthPixelAlignment",
                Value::Integer(i64::from(TILE_PIXEL_ALIGNMENT)),
            ),
        ]);
        let mut message = MessageWriter::new(
            names::SET_TILE_DECODE_REQUIREMENTS,
            MessageFlags::NONE,
            Some(self.shared.uuid),
            0,
        );
        message.property_list(names::TILE_BUFFER_ATTRIBUTES, Some(&attributes));
        message.property_list(names::TILE_REQUIREMENTS, Some(&requirements));
        self.shared.post(&message.finish());
    }

    /// `dtil`: decodes one tile into the surface it lends, emits it, then replies (the module
    /// doc). Fragments are kept as `dfrm`'s, and what each lends is kept with them, the tile's:
    /// it joins `surfaces`, the last fragment's, which go back once the job is done.
    fn decode_tile(
        &mut self,
        bytes: &[u8],
        last: MessageHeader,
        surfaces: &mut Vec<Arc<dyn LentSurface>>,
    ) -> Handled {
        let whole = match self.gather(bytes, last) {
            Ok(Some(whole)) => whole,
            Ok(None) => {
                self.fragment_surfaces.append(surfaces);
                return Ok(());
            }
            Err(error) => {
                surfaces.append(&mut self.fragment_surfaces);
                return Err(error);
            }
        };
        // The tile's surfaces: its earlier fragments', first, then its last's.
        let mut lent = std::mem::take(&mut self.fragment_surfaces);
        lent.append(surfaces);
        *surfaces = lent;
        let message = Message::parse(&whole)?;
        let tile = message.s64(names::TILE)?.unwrap_or(0);
        let origin =
            (message.i32_pair(names::TILE_SOURCE_ORIGIN, ValueType::Point)?).unwrap_or((0, 0));
        let size = (message.i32_pair(names::TILE_SOURCE_SIZE, ValueType::Size)?)
            .ok_or(WireError::Malformed("no tile size"))?;
        let at = message.i32_pair(names::TILE_OUTPUT_POINT, ValueType::Point)?;
        let buffer = message.uuid(names::PIXEL_BUFFER_UUID)?;
        let serialization = message
            .sample_buffer(names::SAMPLE_BUFFER)?
            .ok_or(WireError::Malformed("no sample buffer"))?;
        let sample = SampleBuffer::parse(&serialization)?;
        let landed = match at.and_then(|at| tile_region(origin, size, at)) {
            Some(region) => self.land_tile(&sample, region, surfaces.first()),
            None => Err(status::PARAMETER),
        };
        self.counts.note_tile(landed);
        self.emit_tile(tile, landed.err().unwrap_or(NO_ERROR), buffer);
        self.shared.reply_frame(last, status::NO_ERROR);
        Ok(())
    }

    /// Decodes `sample`, a tile, and lands `region` of it in `output`: what wrote it there, or the
    /// status its `TDem` carries.
    fn land_tile(
        &mut self,
        sample: &SampleBuffer,
        region: TileRegion,
        output: Option<&Arc<dyn LentSurface>>,
    ) -> Result<LandedBy, OsStatus> {
        let Some(tiles) = self.tiles.as_mut() else {
            return Err(NO_DECODER);
        };
        let Some(output) = output else {
            return Err(status::PARAMETER);
        };
        let access_unit = (sample.data.as_deref())
            .ok_or(status::VIDEO_DECODER_BAD_DATA)
            .and_then(|data| annex_b(data, tiles.length_size));
        let parameter_sets = std::mem::take(&mut tiles.parameter_sets);
        let decoded = match access_unit {
            Ok(au) => {
                let began = self.runtime.now();
                let decoded = (tiles.decoder).decode_tile(&parameter_sets, &au, &**output, region);
                self.counts.decodes.note(self.runtime.elapsed_since(began));
                decoded
            }
            Err(status) => Err(status),
        };
        let status = match decoded {
            Ok(Decoded::Landed(by)) => return Ok(by),
            // A tile is a picture of its own: one its decode skips landed nothing.
            Ok(Decoded::Skipped) => return Err(status::VIDEO_DECODER_BAD_DATA),
            // One whose reference the decoder lacks landed nothing either, and its `TDem` says
            // why, as a frame's `Demt` does.
            Ok(Decoded::ReferenceMissing) => status::VIDEO_DECODER_REFERENCE_MISSING,
            Err(status) => status,
        };
        // The next tile gets the parameter sets this one did not land with.
        tiles.parameter_sets = parameter_sets;
        Err(status)
    }

    /// `TDem`: the tile's status, and its output buffer; the guest's answer is waited for and not
    /// read.
    fn emit_tile(&mut self, tile: i64, status: OsStatus, buffer: Option<GuestUuid>) {
        video_delay::at(Point::Answer).wait();
        let sent = self.request(names::EMIT_DECODED_TILE, EMIT_REPLY_WAIT, |message| {
            message.s64(names::TILE, tile);
            message.s32(names::ERROR, status);
            message.u32(names::INFO_FLAGS, 0);
            if let Some(uuid) = buffer {
                message.uuid(names::PIXEL_BUFFER_UUID, uuid);
            }
        });
        match sent {
            Ok(reply) => self.shared.let_go(&reply.surfaces),
            Err(NoReply::InTime) => self.counts.unanswered += 1,
            // The guest answers once it goes on, which nothing reads.
            Err(NoReply::Standing) => {}
        }
    }

    /// Decodes `sample`, frame `frame`, into a buffer the guest lends, and emits it; not where the
    /// session stands still as it waits for the buffer.
    fn decode_sample(
        &mut self,
        frame: i64,
        sample: &SampleBuffer,
        reply: &mut FrameReply,
    ) -> Carried {
        let reopened = sample
            .format_description
            .as_ref()
            .and_then(config_from_format)
            .filter(|config| self.decoder.is_none() || Some(config) != self.config.as_ref())
            .map(|config| self.open(&config));
        let access_unit = match reopened {
            Some(Err(status)) => {
                self.close_decoder();
                self.unmade = true;
                Err((Failure::Unopened, status))
            }
            _ => sample
                .data
                .as_deref()
                .ok_or(status::VIDEO_DECODER_BAD_DATA)
                .and_then(|data| annex_b(data, self.length_size))
                .map_err(|status| (Failure::Sample, status)),
        };
        let buffer = match self.create_pixel_buffer(frame) {
            Ok(buffer) => buffer,
            Err(NoBuffer::Standing) => return Carried::Not,
            Err(NoBuffer::Failed(failure, status)) => {
                self.emit(frame, Outcome::Failed(failure, status), reply.info);
                return Carried::Out;
            }
        };
        if reply.info & INFO_ASYNCHRONOUS != 0 {
            self.send_frame_reply(reply, status::NO_ERROR);
        }
        if let (true, Ok(au)) = (self.behind, &access_unit) {
            self.catch_up(au, &*buffer.surface);
        }
        let parameter_sets = std::mem::take(&mut self.parameter_sets);
        let decoded = match (access_unit, self.decoder.as_mut()) {
            (Err(failed), _) => Err(failed),
            (Ok(_), None) => Err((Failure::Unopened, status::VIDEO_DECODER_MALFUNCTION)),
            (Ok(au), Some(decoder)) => {
                let began = self.runtime.now();
                let decoded = decoder.decode(&parameter_sets, &au, &*buffer.surface);
                self.counts.decodes.note(self.runtime.elapsed_since(began));
                // Whatever its picture came to, the decoder was handed it.
                if let Some(kept) = &mut self.kept {
                    kept.took(&au);
                }
                decoded.map_err(|status| (Failure::Decoder, status))
            }
        };
        if matches!(decoded, Err(_) | Ok(Decoded::ReferenceMissing)) {
            // The next frame gets the parameter sets this one did not land with, as a tile does:
            // an arm that makes its decoder from them at the first decode makes it at the next.
            self.parameter_sets = parameter_sets;
        }
        match decoded {
            Ok(Decoded::Landed(by)) => {
                self.emit(frame, Outcome::Landed(by, buffer.uuid), reply.info);
            }
            Ok(Decoded::Skipped) => {
                let dropped = Outcome::Dropped(status::NO_ERROR);
                self.emit(frame, dropped, reply.info | INFO_FRAME_DROPPED);
                self.free_unused(buffer.uuid);
            }
            Ok(Decoded::ReferenceMissing) => {
                let dropped = Outcome::Dropped(status::VIDEO_DECODER_REFERENCE_MISSING);
                self.emit(frame, dropped, reply.info | INFO_FRAME_DROPPED);
                self.free_unused(buffer.uuid);
            }
            Err((failure, status)) => {
                self.emit(frame, Outcome::Failed(failure, status), reply.info);
                self.free_unused(buffer.uuid);
            }
        }
        self.shared.let_go(&[buffer.surface]);
        Carried::Out
    }

    /// Hands the decoder, which was handed nothing yet, what the session kept before a save
    /// ([`Self::kept`]), ahead of the access unit `au`: the parameter sets alone where `au` needs
    /// nothing else, and else every sample, each picture landing in `output`, the buffer of `au`'s
    /// own, which overwrites it. What does not decode did not in the session that kept it either,
    /// or is a failure `au`'s decode answers for. Ends early where the session closes.
    fn catch_up(&mut self, au: &[u8], output: &dyn LentSurface) {
        self.behind = false;
        let (Some(decoder), Some(kept)) = (self.decoder.as_mut(), &self.kept) else {
            return;
        };
        let began = self.runtime.now();
        let alone = kept.starts_alone(au);
        // Past the configuration's, which a set of the stream's own takes the place of.
        self.parameter_sets.extend(match alone {
            true => kept.sets_in_force(),
            false => kept.sets(),
        });
        let (mut pictures, mut failed) = (0u64, 0u64);
        for unit in kept.units().take_while(|_| !alone) {
            if self.shared.closed() {
                return;
            }
            match unit {
                KeptUnit::Sets(sets) => self.parameter_sets.extend_from_slice(sets),
                KeptUnit::Picture(unit) => {
                    pictures += 1;
                    match decoder.decode(&self.parameter_sets, unit, output) {
                        // As at a frame's own decode ([`Self::decode_sample`]).
                        Err(_) | Ok(Decoded::ReferenceMissing) => failed += 1,
                        Ok(Decoded::Landed(_) | Decoded::Skipped) => self.parameter_sets.clear(),
                    }
                }
            }
        }
        log::info!(
            "hardware video: a VideoToolbox decoder of {} goes on where a suspended VM's was: \
             {pictures} pictures decoded again in {:.1} ms, {failed} failed",
            self.codec.name(),
            self.runtime.elapsed_since(began).as_secs_f64() * 1e3
        );
    }

    /// Replies to the frame's message, once: what became of the reply.
    fn send_frame_reply(&self, reply: &mut FrameReply, status: OsStatus) -> Replied {
        if std::mem::replace(&mut reply.sent, true) {
            return Replied::Before;
        }
        let mut message = reply_to(&reply.request);
        message.s32(names::ERROR, status);
        message.u32(names::INFO_FLAGS, reply.info);
        self.shared.reply(message)
    }

    /// A host request of type `kind`, filled by `fill`, and the guest's reply, waited for `wait`,
    /// or why there is none.
    fn request(
        &self,
        kind: FourCc,
        wait: Duration,
        fill: impl FnOnce(&mut MessageWriter),
    ) -> Result<GuestReply, NoReply> {
        self.request_then(kind, wait, fill, None)
    }

    /// [`Self::request`], and `then` for its reply past the wait ([`Shared::request_then`]).
    fn request_then(
        &self,
        kind: FourCc,
        wait: Duration,
        fill: impl FnOnce(&mut MessageWriter),
        then: Option<Late>,
    ) -> Result<GuestReply, NoReply> {
        let (id, message) = self.shared.request_message(kind, fill);
        let last = message.finish();
        (self.shared).request_then(&*self.runtime, id, &[], &last, wait, then)
    }

    /// `Dbuf`: the buffer the guest lends for frame `frame`, or why there is none: the guest's
    /// status, or ours, with its cause.
    fn create_pixel_buffer(&mut self, frame: i64) -> Result<GuestBuffer, NoBuffer> {
        let reply = self
            .request_then(
                names::CREATE_PIXEL_BUFFER,
                BUFFER_REPLY_WAIT,
                |message| {
                    message.s64(names::FRAME, frame);
                },
                Some(Box::new(free_late_buffer)),
            )
            .map_err(|none| match none {
                NoReply::Standing => NoBuffer::Standing,
                NoReply::InTime => NoBuffer::Failed(Failure::BufferUnanswered, status::PARAMETER),
            })?;
        let mut surfaces = reply.surfaces.into_iter();
        let surface = surfaces.next();
        // A buffer has one surface; more go back.
        self.shared.let_go(&surfaces.collect::<Vec<_>>());
        let read = |error: WireError| error.status();
        let lent = Message::parse(&reply.bytes)
            .map_err(read)
            .and_then(|message| {
                let status = message.s32(names::ERROR).map_err(read)?.unwrap_or(0);
                if status != status::NO_ERROR {
                    return Err(status);
                }
                message
                    .uuid(names::PIXEL_BUFFER_UUID)
                    .map_err(read)?
                    .ok_or(status::PARAMETER)
            });
        match (lent, surface) {
            (Ok(uuid), Some(surface)) => Ok(GuestBuffer { uuid, surface }),
            (lent, surface) => {
                if let Some(surface) = surface {
                    self.shared.let_go(&[surface]);
                }
                // A buffer is made of its surface, and fails without one.
                let status = lent.err().unwrap_or(status::PARAMETER);
                Err(NoBuffer::Failed(Failure::BufferRefused, status))
            }
        }
    }

    /// `Demt`: the frame's status and info flags, and the buffer it was decoded into, where its
    /// picture landed (`outcome`), counted; the guest's answer is waited for and not read.
    fn emit(&mut self, frame: i64, outcome: Outcome, info: u32) {
        video_delay::at(Point::Answer).wait();
        self.counts.note(outcome);
        let (status, buffer, traced) = match outcome {
            Outcome::Landed(_, uuid) => (status::NO_ERROR, Some(uuid), 1),
            Outcome::Dropped(status) => (status, None, 2),
            Outcome::Failed(_, status) => (status, None, 3),
        };
        (self.shared).trace("vtdemt", &[frame.cast_unsigned(), traced]);
        let sent = self.request(names::EMIT_DECODED_FRAME, EMIT_REPLY_WAIT, |message| {
            message.s64(names::FRAME, frame);
            message.s32(names::ERROR, status);
            message.u32(names::INFO_FLAGS, info);
            if let Some(uuid) = buffer {
                message.uuid(names::PIXEL_BUFFER_UUID, uuid);
            }
        });
        match sent {
            Ok(reply) => self.shared.let_go(&reply.surfaces),
            Err(NoReply::InTime) => self.counts.unanswered += 1,
            // The guest answers once it goes on, which nothing reads.
            Err(NoReply::Standing) => {}
        }
    }

    /// `Dfub`: the buffer `uuid` was let go of unemitted.
    fn free_unused(&self, uuid: GuestUuid) {
        self.shared.post(&free_unused(self.shared.uuid, uuid));
    }

    /// `dcan`: whether the decoder goes on with another format description: the same codec,
    /// NAL unit length and size, and a record it would start a session on, by the refusals
    /// [`Self::open`] makes (a record that reads, in a format the pictures land in, of a stream
    /// the host decodes, [`undecoded`]); 0 with no decoder.
    fn can_accept(&self, message: &Message<'_>) -> Handled {
        let description = message.image_description(names::FORMAT_DESCRIPTION)?;
        let next = description
            .map(ImageDescription::parse)
            .transpose()?
            .as_ref()
            .and_then(config_from_description);
        let can = match (&self.decoder, &self.config, next) {
            (Some(_), Some(current), Some(next)) => {
                next.codec == current.codec
                    && (next.width, next.height) == (current.width, current.height)
                    && read_record(&next).is_ok_and(|r| {
                        r.length_size == self.length_size
                            && r.format.is_some()
                            && undecoded(&*self.backend, &r).is_none()
                    })
            }
            _ => false,
        };
        let mut reply = reply_to(&message.header());
        reply.s32(names::CAN_ACCEPT, i32::from(can));
        self.shared.reply(reply);
        Ok(())
    }
}

/// What a decoder session answers without its thread, and how long its other messages wait
/// ([`Arrivals`]): shared by the thread that delivers them and the session's own, which answers a
/// property's message a save held.
struct Desk {
    patience: Patience,
    /// The properties set (`RealTime`, `MaximizePowerEfficiency`).
    properties: Mutex<Vec<(String, Value)>>,
    /// Whether the `dfrm` whose fragments come is asynchronous, which its first one says.
    asynchronous: AtomicBool,
}

impl Arrivals for Desk {
    /// The messages of properties, whose answers depend on no frame.
    fn answer(&self, shared: &Shared, message: &Message<'_>) -> bool {
        // One that does not read is the session's thread's to log.
        self.answered(shared, message)
            .is_some_and(|handled| handled.is_ok())
    }

    fn waits(&self, message: &Message<'_>) -> Waits {
        let header = message.header();
        match &header.message_type.to_be_bytes() {
            b"dfrm" => {
                if let Ok(Some(flags)) = message.u32(names::DECODE_FLAGS) {
                    let asynchronous = flags & DECODE_ASYNCHRONOUSLY != 0;
                    self.asynchronous.store(asynchronous, Ordering::Relaxed);
                }
                let more = header.flags.contains(MessageFlags::MORE_FRAGMENTS);
                if more || !self.asynchronous.swap(false, Ordering::Relaxed) {
                    return self.patience.coded();
                }
                let mut reply = reply_to(&header);
                reply.s32(names::ERROR, status::NO_ERROR);
                reply.u32(names::INFO_FLAGS, INFO_ASYNCHRONOUS);
                Waits {
                    within: REPLY_WITHIN,
                    soon: Some(reply.finish()),
                }
            }
            b"dtil" => self.patience.coded(),
            _ => Waits::MOST,
        }
    }

    fn patience(&self) -> Patience {
        self.patience
    }
}

impl Desk {
    fn new(patience: Patience) -> Self {
        Self {
            patience,
            properties: Mutex::new(Vec::new()),
            asynchronous: AtomicBool::new(false),
        }
    }

    /// Answers `message`, where it is of properties.
    fn answered(&self, shared: &Shared, message: &Message<'_>) -> Option<Handled> {
        Some(match &message.header().message_type.to_be_bytes() {
            b"dsup" => supported_properties(shared, message),
            b"dcop" => self.copy_property(shared, message),
            b"dset" => self.set_property(shared, message),
            b"dmul" => set_properties(shared, message),
            _ => return None,
        })
    }

    /// `dcop`: a property's value. The key must be a string, or there is no reply.
    fn copy_property(&self, shared: &Shared, message: &Message<'_>) -> Handled {
        let key = message.property_key()?;
        let (status, value) = match key.as_str() {
            USING_HARDWARE => (status::NO_ERROR, Some(Value::Boolean(true))),
            REAL_TIME | MAXIMIZE_POWER_EFFICIENCY => {
                let properties = self.properties.lock();
                let set = properties.iter().find(|(found, _)| *found == key);
                let value = set.map_or(Value::Boolean(false), |(_, value)| value.clone());
                (status::NO_ERROR, Some(value))
            }
            _ => (status::PROPERTY_NOT_SUPPORTED, None),
        };
        shared.reply_property(message, status, value.as_ref())
    }

    /// `dset`: sets a property. The key must be a string and not `Paravirtualized`, or there is
    /// no reply.
    fn set_property(&self, shared: &Shared, message: &Message<'_>) -> Handled {
        let key = message.property_key()?;
        if key == PARAVIRTUALIZED {
            return Err(WireError::Malformed("a property the guest keeps"));
        }
        let value = message.property_list(names::PROPERTY_VALUE)?;
        let status = match key.as_str() {
            REAL_TIME | MAXIMIZE_POWER_EFFICIENCY => {
                let mut properties = self.properties.lock();
                properties.retain(|(found, _)| *found != key);
                if let Some(value) = value {
                    properties.push((key, value));
                }
                status::NO_ERROR
            }
            USING_HARDWARE => status::PROPERTY_READ_ONLY,
            _ => status::PROPERTY_NOT_SUPPORTED,
        };
        shared.reply_status(message, status)
    }
}

/// `dsup`: the properties a decoder has, each with an empty description.
fn supported_properties(shared: &Shared, message: &Message<'_>) -> Handled {
    let supported = [USING_HARDWARE, REAL_TIME, MAXIMIZE_POWER_EFFICIENCY]
        .iter()
        .map(|&key| (key.to_owned(), Value::Dictionary(Vec::new())))
        .collect();
    shared.reply_supported(message, &Value::Dictionary(supported))
}

/// `dmul`: `,pro` without `Paravirtualized` must not be empty, or there is no reply; the
/// properties are not set together, and the guest then sets them one by one.
fn set_properties(shared: &Shared, message: &Message<'_>) -> Handled {
    let entries = match message.property_list(names::PROPERTIES)? {
        Some(Value::Dictionary(entries)) => entries,
        Some(_) => return Err(WireError::Malformed("properties that are no dictionary")),
        None => Vec::new(),
    };
    if !entries.iter().any(|(key, _)| key != PARAVIRTUALIZED) {
        return Err(WireError::Malformed("no properties for the decoder"));
    }
    shared.reply_status(message, status::UNIMPLEMENTED)
}

const NO_ERROR: OsStatus = status::NO_ERROR;

/// The decoder configuration of a `=fds` format description: its codec, size and configuration
/// record.
fn config_from_description(description: &ImageDescription) -> Option<DecoderConfig> {
    let codec = Codec::from_fourcc(description.codec)?;
    let record = match codec {
        Codec::H264 => AVC_CONFIGURATION,
        Codec::Hevc => HEVC_CONFIGURATION,
        Codec::Av1 => AV1_CONFIGURATION,
        Codec::Vp9 => VP_CONFIGURATION,
    };
    Some(DecoderConfig {
        codec,
        width: u32::from(description.width),
        height: u32::from(description.height),
        record: description.extension(record).unwrap_or_default().to_vec(),
    })
}

/// The decoder configuration of a sample buffer's format description.
fn config_from_format(format: &SerializedFormatDescription) -> Option<DecoderConfig> {
    let codec = Codec::from_fourcc(format.codec)?;
    let record = match codec {
        Codec::H264 => "avcC",
        Codec::Hevc => "hvcC",
        Codec::Av1 => "av1C",
        Codec::Vp9 => "vpcC",
    };
    Some(DecoderConfig {
        codec,
        width: u32::try_from(format.width).ok()?,
        height: u32::try_from(format.height).ok()?,
        record: format
            .sample_description_atom(record)
            .unwrap_or_default()
            .to_vec(),
    })
}

/// The CoreVideo format a stream's pictures land in: the two-plane format of its chroma format,
/// depth and range ([`PixelFormat::of`]); `None` for one of none (monochrome, or past 12 bits).
fn pixel_format(stream: &Stream, full_range: bool) -> Option<PixelFormat> {
    PixelFormat::of(
        Chroma::of_idc(stream.chroma_format_idc)?,
        stream.luma_bits,
        full_range,
    )
}

/// A `dtil`'s region from its `,tco`, `,tcd` and `,opb`: `None` for a negative or empty one, one
/// from an odd column or row of the picture, or one off [`TILE_PIXEL_ALIGNMENT`] in its output. Its
/// width and height may be odd, as an image's last column and row of tiles' are.
fn tile_region(origin: (i32, i32), size: (i32, i32), at: (i32, i32)) -> Option<TileRegion> {
    let value = |v: i32| u32::try_from(v).ok();
    let region = TileRegion {
        source_x: value(origin.0)?,
        source_y: value(origin.1)?,
        width: value(size.0)?,
        height: value(size.1)?,
        x: value(at.0)?,
        y: value(at.1)?,
    };
    let even = (region.source_x | region.source_y) & 1 == 0;
    let aligned = (region.x | region.y).is_multiple_of(TILE_PIXEL_ALIGNMENT);
    (even && aligned && region.width != 0 && region.height != 0).then_some(region)
}

/// `Dfub` of session `session`: the buffer `uuid` was let go of unemitted.
fn free_unused(session: GuestUuid, uuid: GuestUuid) -> Vec<u8> {
    let mut message = MessageWriter::new(
        names::FREE_UNUSED_PIXEL_BUFFERS,
        MessageFlags::NONE,
        Some(session),
        0,
    );
    message.uuid_array(names::PIXEL_BUFFER_UUIDS, &[uuid]);
    message.finish()
}

/// What a `Dbuf` reply past its wait gets ([`Late`]): the buffer it lends, which no frame takes,
/// named unused (`Dfub`), so the guest's VideoToolbox has it back; its surface goes back as the
/// reply's other lends do.
fn free_late_buffer(shared: &Shared, reply: &GuestReply) {
    let Ok(message) = Message::parse(&reply.bytes) else {
        return;
    };
    let lent = message.s32(names::ERROR).ok().flatten().unwrap_or(0) == status::NO_ERROR;
    let Ok(Some(uuid)) = message.uuid(names::PIXEL_BUFFER_UUID) else {
        return;
    };
    if lent && !shared.send(&free_unused(shared.uuid, uuid)) {
        log::warn!("hardware video: a late buffer's Dfub was not sent");
    }
}

/// What the host reads of a configuration record.
struct Record {
    /// The bytes before each NAL unit of its samples, or [`WHOLE_SAMPLES`] (AV1's and VP9's).
    length_size: u8,
    /// Its parameter sets, Annex B; AV1's `configOBUs`.
    parameter_sets: Vec<u8>,
    /// The CoreVideo format its pictures land in ([`pixel_format`]), where it has one.
    format: Option<PixelFormat>,
    /// The stream its SPS describes.
    stream: Stream,
    /// Why the codec takes none of the stream's pictures, where it takes none.
    undecoded: Option<Undecoded>,
}

/// A stream whose pictures the host's decoders take none of: what the codec's `check_supported`
/// refuses of its SPS (a profile, chroma format, bit depths or tools outside 4:2:0 at 8 bits,
/// HEVC's at 8 or 10, and HEVC's range extensions at 8, 10 and 12), which every arm's decode of
/// each picture checks, or what the arm declines of it ([`Backend::declines`]), and what the SPS
/// says the stream is, which the refusal's line names.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Undecoded {
    /// What `check_supported` refuses, or the arm declines.
    why: String,
    stream: Stream,
}

impl Stream {
    /// HEVC's: `sps`'s.
    fn of_hevc(sps: &HevcSps) -> Self {
        Self {
            codec: Codec::Hevc,
            profile: sps.profile_tier_level.general_profile_idc,
            chroma_format_idc: sps.chroma_format_idc,
            luma_bits: sps.bit_depth_luma_minus8.saturating_add(8),
            chroma_bits: sps.bit_depth_chroma_minus8.saturating_add(8),
            width: sps.pic_width_in_luma_samples,
            height: sps.pic_height_in_luma_samples,
            range_extensions: hevc::is_range_extensions(sps),
        }
    }

    /// H.264's: `sps`'s.
    fn of_h264(sps: &H264Sps) -> Self {
        Self {
            codec: Codec::H264,
            profile: sps.profile_idc,
            chroma_format_idc: sps.chroma_format_idc,
            luma_bits: sps.bit_depth_luma_minus8.saturating_add(8),
            chroma_bits: sps.bit_depth_chroma_minus8.saturating_add(8),
            width: sps.coded_width(),
            height: sps.coded_height(),
            range_extensions: false,
        }
    }
}

impl Undecoded {
    /// The kind of its refusal's line (docs/conventions.md, "Each degradation is logged once per
    /// boot, then counted"): the stream's codec, profile, chroma format and bit depths, so that
    /// the first stream of each is named, and the rest counted. They are spelled out, as the
    /// logger reads a kind up to its first digit; the size is left out, so that images of one
    /// kind at many sizes make one.
    fn kind(&self) -> String {
        let codec = match self.stream.codec {
            Codec::H264 => "AVC",
            Codec::Hevc => "HEVC",
            Codec::Av1 => "AV1",
            Codec::Vp9 => "VP9",
        };
        format!(
            "{codec} profile {} chroma format {}, luma {} bits, chroma {} bits",
            spelled(self.stream.profile.into()),
            spelled(self.stream.chroma_format_idc.into()),
            spelled(self.stream.luma_bits.into()),
            spelled(self.stream.chroma_bits.into()),
        )
    }
}

impl std::fmt::Display for Undecoded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stream = &self.stream;
        let (codec, profile) = match stream.codec {
            Codec::H264 => ("H.264", "profile_idc"),
            Codec::Hevc => ("HEVC", "general_profile_idc"),
            Codec::Av1 => ("AV1", "seq_profile"),
            Codec::Vp9 => ("VP9", "profile"),
        };
        write!(
            f,
            "{} ({codec} {profile} {}, chroma_format_idc {}, luma {} bits, chroma {} bits, {}x{})",
            self.why,
            stream.profile,
            stream.chroma_format_idc,
            stream.luma_bits,
            stream.chroma_bits,
            stream.width,
            stream.height
        )
    }
}

/// `n`'s digits as words, joined by hyphens: `244` is `two-four-four`.
fn spelled(n: u32) -> String {
    const DIGITS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    let words: Vec<&str> = (n.to_string().chars())
        .filter_map(|c| DIGITS.get(usize::try_from(c.to_digit(10)?).ok()?).copied())
        .collect();
    words.join("-")
}

/// Why the host decodes none of `record`'s stream's pictures on `backend`, where it decodes none:
/// what the codec refuses of it, else what the arm declines.
fn undecoded(backend: &dyn Backend, record: &Record) -> Option<Undecoded> {
    (record.undecoded.clone()).or_else(|| {
        let why = backend.declines(&record.stream)?;
        Some(Undecoded {
            why,
            stream: record.stream,
        })
    })
}

/// Reads `config`'s record, or the status a session on it is refused with: a record that does
/// not read, and 3-byte NAL unit lengths, which ISO/IEC 14496-15 does not allow,
/// `kVTVideoDecoderUnsupportedDataFormatErr`; an H.264 SPS that lets pictures be fields
/// (`frame_mbs_only_flag` 0), `kVTVideoDecoderMalfunctionErr`, as no backend here decodes a field.
/// A stream whose pictures the host decodes none of reads, with why and what its SPS says it is
/// ([`Record::undecoded`]).
fn read_record(config: &DecoderConfig) -> Result<Record, OsStatus> {
    let unsupported = status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT;
    let (length_size, units, full_range, stream, undecoded) = match config.codec {
        Codec::Av1 => return av1::read_record(config),
        Codec::H264 => {
            let record =
                avcc::DecoderConfiguration::parse(&config.record).map_err(|_| unsupported)?;
            let sps = record
                .sequence_parameter_sets
                .first()
                .ok_or(unsupported)
                .and_then(|unit| H264Sps::parse(unit).map_err(|_| unsupported))?;
            if !sps.frame_mbs_only_flag {
                return Err(status::VIDEO_DECODER_MALFUNCTION);
            }
            let units: Vec<&[u8]> = record
                .sequence_parameter_sets
                .iter()
                .chain(&record.picture_parameter_sets)
                .copied()
                .collect();
            let stream = Stream::of_h264(&sps);
            let undecoded = (h264::check_supported(&sps).err()).map(|error| Undecoded {
                why: error.to_string(),
                stream,
            });
            let full_range = sps.is_full_range();
            (record.length_size, units, full_range, stream, undecoded)
        }
        Codec::Hevc => {
            let record =
                hvcc::DecoderConfiguration::parse(&config.record).map_err(|_| unsupported)?;
            let sps = record
                .nal_units
                .iter()
                .find(|unit| {
                    unit.first()
                        .is_some_and(|b| (b >> 1) & 0x3f == nal_type::SPS)
                })
                .ok_or(unsupported)
                .and_then(|unit| HevcSps::parse(unit).map_err(|_| unsupported))?;
            let full = sps
                .vui
                .as_ref()
                .is_some_and(|vui| vui.video_full_range_flag);
            let stream = Stream::of_hevc(&sps);
            let undecoded = (hevc::check_supported(&sps).err()).map(|error| Undecoded {
                why: error.to_string(),
                stream,
            });
            (
                record.length_size,
                record.nal_units,
                full,
                stream,
                undecoded,
            )
        }
        Codec::Vp9 => return read_vp9_record(config),
    };
    if length_size == 3 || !matches!(length_size, 1 | 2 | 4) {
        return Err(unsupported);
    }
    let mut parameter_sets = Vec::new();
    for unit in units {
        parameter_sets.extend_from_slice(&START_CODE);
        parameter_sets.extend_from_slice(unit);
    }
    Ok(Record {
        length_size,
        parameter_sets,
        format: pixel_format(&stream, full_range),
        stream,
        undecoded,
    })
}

/// A VP9 stream's record, from its `vpcC` (the VP codec ISO media file format binding's): the
/// profile, bit depth, chroma subsampling and range it names, which a session is refused on as an
/// SPS's are, at the description's size. VP9 has no parameter sets, and its samples go to the
/// backend whole ([`WHOLE_SAMPLES`]). A record that does not read, or is not there,
/// `kVTVideoDecoderUnsupportedDataFormatErr`.
fn read_vp9_record(config: &DecoderConfig) -> Result<Record, OsStatus> {
    let vpcc = VpCodecConfiguration::parse(&config.record)
        .map_err(|_| status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT)?;
    let stream = Stream {
        codec: Codec::Vp9,
        profile: vpcc.profile,
        // `chromaSubsampling` 2 is 4:2:2 and 3 is 4:4:4, as `chroma_format_idc` numbers them.
        chroma_format_idc: if vpcc.is_4_2_0() {
            1
        } else {
            vpcc.chroma_subsampling
        },
        luma_bits: vpcc.bit_depth,
        chroma_bits: vpcc.bit_depth,
        width: config.width,
        height: config.height,
        range_extensions: false,
    };
    let undecoded = (vp9::check_supported(&vpcc).err()).map(|error| Undecoded {
        why: error.to_string(),
        stream,
    });
    Ok(Record {
        length_size: WHOLE_SAMPLES,
        parameter_sets: Vec::new(),
        format: pixel_format(&stream, vpcc.full_range),
        stream,
        undecoded,
    })
}

/// A sample's NAL units, each after a `length_size`-byte length, in Annex-B form; a sample whose
/// lengths run past it is `kVTVideoDecoderBadDataErr`. A sample of a codec whose samples go whole
/// ([`WHOLE_SAMPLES`], AV1's and VP9's) is itself.
fn annex_b(data: &[u8], length_size: u8) -> Result<Vec<u8>, OsStatus> {
    if length_size == WHOLE_SAMPLES {
        return Ok(data.to_vec());
    }
    let mut out = Vec::with_capacity(data.len() + 16);
    for unit in LengthPrefixed::new(data, length_size) {
        let unit = unit.map_err(|_| status::VIDEO_DECODER_BAD_DATA)?;
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(unit);
    }
    Ok(out)
}

mod av1;
#[cfg(test)]
mod tests;
