//! An encode session's frames written by the runtime device's GPU into inputs of the VA crate's
//! encoder, on Linux ([`DeviceFills`], the arm's [`GpuCopies`]): each input is a buffer of the
//! device's whose memory the encoder's display imports, and the encoder codes the frame from it
//! (`VideoEncoder::encode_target`), as NVENC's filler writes NVENC's input
//! (`nvidia::encode::fill`).
//!
//! - **The input** is a buffer in a dma-buf block of its own
//!   (`new_dma_buf_buffer_of_length_padding_unobserved`), made on a session's first frame, its
//!   memory exported once and imported on the encoder's display as a surface of the encoder's
//!   input shape, its format and coded size (`VideoEncoder::import_input`), laid out as the
//!   encoder says (`VideoEncoder::input_layout`, asked once a shape): as the driver lays out its
//!   own inputs where it lays them out in Intel's Y tiles, as iHD does, since iHD codes a linear
//!   input's frames otherwise than it codes their upload (the VA crate's encoder docs, "Imported
//!   inputs"); linear otherwise, the luma plane's coded rows from its first byte, then the chroma
//!   plane's, half as many, at one pitch, the coded row's bytes rounded up to 256, as the arm's
//!   imports of device caches lie (the VA crate's `target`). The import declares the dma-buf's
//!   bytes to the layout's end, not the block's whole allocation, which can be larger: iHD
//!   26.3.5 on an Iris Xe reads a Y210 input in Y tiles whose dma-buf is declared at its block's
//!   393216 bytes, for a layout of 360448 (336x208), at 8 bytes a pixel, each pixel's luma the
//!   luma of the input's pixel at twice its column, and coded the stream at 9.4 dB luma; declared
//!   at 360448, the same input coded at 59.3 dB luma (job m3-max-78945). The import holds the
//!   buffer. The session keeps its input while the encoder's shape stays and the encoder no
//!   longer holds it, and makes another otherwise: an encoder made for a new sequence of another
//!   shape, or a stalled picture's, which the encoder keeps while the GPU may read it.
//! - **A frame** is written by the platform library's `videoEncodeFill` kernel (`shaders.metal`),
//!   on a queue of the filler's own: one dispatch a plane, a thread a 32-bit word of the input,
//!   stored where the input's layout puts it.
//!   Each word holds the source's bytes, read where they lie, in the surface's pages or its device
//!   caches, by 32-bit loads, the source bound from its plane's first byte rounded down to 256. The
//!   kernel reads the rows the VA crate's upload reads: `height` luma rows and `height / 2`
//!   chroma rows, `width` samples' bytes of each. It fills the margin to the coded size as the
//!   upload fills it: each row past the frame's repeats its last, and each byte past a row's bytes
//!   repeats the row's last sample, or Cb/Cr pair. So the encoder codes the same bytes either way.
//!
//!   A 4:2:2 frame (HEVC Main 4:2:2 10's) is repacked instead, by `videoEncodeFillY210`, into
//!   the encoder's input of one plane of Y210 (the VA crate's `TargetFormat::Y210`), as no input
//!   of the driver's takes the guest's two planes: a thread a pixel, each a 32-bit word of the
//!   input, its luma sample's 16 bits and then its pair's Cb (at an even pixel) or Cr (at an odd
//!   one), read by 32-bit loads from the frame's two planes; the margin repeats the last column's
//!   sample and pair and the last row. The repack is a 4:2:2 frame's one copy, as the plain fill
//!   is a 4:2:0 frame's, but no upload stands behind it: no 4:2:2 frame is uploaded, so one this
//!   way declines fails.
//!
//!   An encode's source read from its plane images, its cache's surface's (`OutputPlane::image`;
//!   `surface_cache::exported`'s "Encodes"), is read from them, as the cache's buffer then lacks
//!   the guest's writes: by `videoEncodeFillTexture` a plane, or `videoEncodeFillTextureY210`,
//!   which write the input's words as the kernels above write them, from unsigned views of the
//!   images (`MTLPixelFormatR8Uint`, `RG8Uint`, `R16Uint` or `RG16Uint`), each texel a sample or
//!   a Cb/Cr pair, the bytes a row's margin repeats. Each such frame is counted as
//!   `video-encode-fills-from-plane`. A frame they decline is uploaded from the images
//!   (`video_host`'s staging copy).
//!   The fill's command buffer hands the input to the driver as it completes (on the rt platform,
//!   the release that ends each submission using an exported block: `rt_platform::export`, "The
//!   hand-over"), and the fill is waited for before the encoder reads the input. The driver never
//!   writes the input, and nothing reads it through the device, so the next frame's fill writes it
//!   anew.
//! - **Refusals** ([`Filled::Declined`]) come before anything is submitted, and the frame is
//!   uploaded instead (a 4:2:2 frame fails, above). The device or the driver may refuse to make
//!   an input, or the device the kernel's pipeline; neither is tried again in the session. The
//!   platform may refuse a command of the fill's pass, or its end (on the rt platform,
//!   metal2vulkan-runtime's refusal, counted under its kind), which records nothing: that frame is
//!   declined, its command buffer never committed, and the next frame's fill tries again. A plane
//!   in its cache's surface, which no encode's source plane is, is declined too. A fill that failed
//!   once submitted is an error: its input is kept out of use while the session lives, as the GPU
//!   may write it still, with its filler, which the session keeps and fills no more frames by
//!   (`encode`'s `Fills`): the session's later frames are uploaded, so a session keeps one such
//!   input at most.
//!
//! Each session logs at its end how many frames went this way, and the fills' times.
//!
//! The same kernel copies a decode session's pictures into their device caches from a scratch
//! the driver's video processing wrote (`gpu_copy`, the copier [`DeviceFills`] makes), each word
//! a plain copy of the scratch's, with no margin: the last word of a row that ends inside it takes
//! the row's bytes alone, and keeps the cache's others.

use std::os::fd::AsFd as _;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::vaapi::{
    InputLayout, TARGET_ALIGNMENT, Target, TargetFormat, TargetPlane, TargetShape, TargetTiling,
    VideoEncoder,
};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Library as _, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlSize, NsRange};
use reims_vgpu_vulkan::core::raise::OnFault;

use super::super::video_host::{
    BackendError, ENCODE_FILLS_FROM_PLANE_CODE, OutputPlane, plane_texel_bytes,
};
use super::gpu_copy::ScratchCopier;
use super::{Filled, GpuCopier, GpuCopies, GpuFiller, NAME, STORAGE_PRIVATE};

/// The platform library's kernel that writes a plane of the encoder's input (`shaders.metal`).
const FILL_KERNEL: &str = "videoEncodeFill";

/// The platform library's kernel that repacks a 4:2:2 frame into a Y210 input (`shaders.metal`).
const REPACK_KERNEL: &str = "videoEncodeFillY210";

/// The platform library's kernel that writes a plane of the encoder's input from the plane's
/// image (`shaders.metal`).
const FILL_TEXTURE_KERNEL: &str = "videoEncodeFillTexture";

/// The platform library's kernel that repacks a 4:2:2 frame into a Y210 input from its planes'
/// images (`shaders.metal`).
const REPACK_TEXTURE_KERNEL: &str = "videoEncodeFillTextureY210";

/// The threads of a fill's threadgroup, along a row.
const GROUP_WIDTH: u64 = 64;

/// Where a plane's source is bound: its first byte rounded down to a multiple of this, which a
/// buffer binding's offset takes on any device.
const BINDING_ALIGNMENT: u64 = 256;

/// The bytes between the chroma plane's arguments and the luma's in the arguments' buffer: a
/// constant buffer's binding offset is a multiple of 256 on any device.
pub(super) const ARGUMENTS_APART: u64 = 256;

/// What `videoEncodeFill` takes of a plane (`shaders.metal`'s `VideoFillPlane`): where the plane
/// lies in its source buffer as bound, its rows and the bytes its margin repeats, or 0 for rows
/// with no margin, whose last word keeps the input's bytes past each row (a decode's copy into its
/// output's planes, `gpu_copy`), the input's words a row, its rows and its words from one row to
/// the next, and how the input lays its words out ([`TILING_LINEAR`] or [`TILING_INTEL_Y`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FillPlane {
    pub(super) first: u32,
    pub(super) source_pitch: u32,
    pub(super) row_bytes: u32,
    pub(super) rows: u32,
    pub(super) unit: u32,
    pub(super) coded_words: u32,
    pub(super) coded_rows: u32,
    pub(super) pitch_words: u32,
    pub(super) tiling: u32,
}

/// `videoEncodeFill` on the CPU (`shaders.metal`), the fake platform's stand-in for it
/// (`reims_vgpu_vulkan::core::testkit::stand_in`), so that a fill or a copy on the fake platform
/// writes the bytes the kernel would. Each thread of the grid, word `x` of row `y`, writes that
/// word of the plane its arguments name (buffer 2, [`FillPlane::bytes`]) from the source (buffer
/// 0) into the input (buffer 1) as the kernel does: past a row's bytes its last `unit` repeated,
/// or with no margin (`unit` 0) the row's last word keeping the input's bytes past the row.
#[cfg(test)]
pub(super) fn fill_stand_in(d: &reims_vgpu_vulkan::core::testkit::Dispatch) {
    let argument = |n: u64| d.load_u32(2, 4 * n);
    let [
        first,
        source_pitch,
        row_bytes,
        rows,
        unit,
        coded_words,
        coded_rows,
        pitch_words,
        tiling,
    ] = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(argument);
    let byte = |at: u32| (d.load_u32(0, u64::from(at & !3)) >> ((at & 3) * 8)) & 0xff;
    let word_at = |x: u32, y: u32| {
        if tiling == TILING_LINEAR {
            return y.wrapping_mul(pitch_words).wrapping_add(x);
        }
        let tile = (y >> 5).wrapping_mul(pitch_words >> 5).wrapping_add(x >> 5);
        tile.wrapping_mul(1024) + ((x & 31) >> 2) * 128 + (y & 31) * 4 + (x & 3)
    };
    let [threads_x, threads_y, _] = d.threads();
    let (across, down) = (
        u32::try_from(threads_x.min(u64::from(coded_words))).unwrap_or(coded_words),
        u32::try_from(threads_y.min(u64::from(coded_rows))).unwrap_or(coded_rows),
    );
    for y in 0..down {
        let row = first.wrapping_add(y.min(rows.saturating_sub(1)).wrapping_mul(source_pitch));
        for word in 0..across {
            let x = word * 4;
            let to = 4 * u64::from(word_at(word, y));
            let value = if x + 4 <= row_bytes {
                (0..4).fold(0, |v, i| v | byte(row + x + i) << (i * 8))
            } else if unit == 0 {
                let bytes = row_bytes.saturating_sub(x).min(4);
                let value = (0..bytes).fold(0, |v, i| v | byte(row + x + i) << (i * 8));
                let kept = u32::MAX.checked_shl(bytes * 8).unwrap_or(0);
                (d.load_u32(1, to) & kept) | value
            } else {
                let last = row_bytes - unit;
                (0..4).fold(0, |v, i| {
                    let at = x + i;
                    let from = if at < row_bytes {
                        at
                    } else {
                        last + (at - row_bytes) % unit
                    };
                    v | byte(row + from) << (i * 8)
                })
            };
            d.store_u32(1, to, value);
        }
    }
}

/// Has the fake platform of `world` run [`fill_stand_in`] for each dispatch of
/// `videoEncodeFill`.
#[cfg(test)]
pub(crate) fn stand_in_fills(world: &reims_vgpu_vulkan::core::testkit::World) {
    world.stand_in(FILL_KERNEL, fill_stand_in);
}

/// `VideoFillPlane`'s `tiling` of a linear input.
pub(super) const TILING_LINEAR: u32 = 0;
/// `VideoFillPlane`'s `tiling` of an input in Intel's Y tiles.
const TILING_INTEL_Y: u32 = 1;

impl FillPlane {
    /// Its bytes, as the kernel reads them.
    fn bytes(&self) -> [u8; 36] {
        let words = [
            self.first,
            self.source_pitch,
            self.row_bytes,
            self.rows,
            self.unit,
            self.coded_words,
            self.coded_rows,
            self.pitch_words,
            self.tiling,
        ];
        let mut bytes = [0; 36];
        for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        bytes
    }

    /// The threadgroups of its dispatch: a thread a word of the input.
    fn threadgroups(&self) -> MtlSize {
        let across = u64::from(self.coded_words).div_ceil(GROUP_WIDTH);
        MtlSize::new(across, u64::from(self.coded_rows), 1)
    }
}

/// What `videoEncodeFillTexture` takes of a plane read from its image (`shaders.metal`'s
/// `VideoFillTexture`, 32 bytes): its [`FillPlane`]'s rows, but for where they lie in a buffer,
/// with the bytes of a sample of the image's texels, whose own bytes are the plane's `unit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FillTexture {
    pub(super) row_bytes: u32,
    pub(super) rows: u32,
    pub(super) unit: u32,
    pub(super) sample: u32,
    pub(super) coded_words: u32,
    pub(super) coded_rows: u32,
    pub(super) pitch_words: u32,
    pub(super) tiling: u32,
}

impl FillTexture {
    /// `plane`'s, read from an image of texels of samples of `sample` bytes.
    pub(super) fn of(plane: &FillPlane, sample: u32) -> Self {
        Self {
            row_bytes: plane.row_bytes,
            rows: plane.rows,
            unit: plane.unit,
            sample,
            coded_words: plane.coded_words,
            coded_rows: plane.coded_rows,
            pitch_words: plane.pitch_words,
            tiling: plane.tiling,
        }
    }

    /// Its bytes, as the kernel reads them.
    fn bytes(&self) -> [u8; 32] {
        let words = [
            self.row_bytes,
            self.rows,
            self.unit,
            self.sample,
            self.coded_words,
            self.coded_rows,
            self.pitch_words,
            self.tiling,
        ];
        let mut bytes = [0; 32];
        for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        bytes
    }

    /// The threadgroups of its dispatch: a thread a word of the input.
    fn threadgroups(&self) -> MtlSize {
        let across = u64::from(self.coded_words).div_ceil(GROUP_WIDTH);
        MtlSize::new(across, u64::from(self.coded_rows), 1)
    }
}

/// Where a source plane lies: its buffer's bytes, its first byte, the bytes from one of its rows
/// to the next, the bytes of a row, the rows of its crop, and the rows it holds, those below the
/// crop for a coded picture among them ([`OutputPlane::rows_held`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub(super) length: u64,
    pub(super) offset: u64,
    pub(super) bytes_per_row: u64,
    pub(super) row_bytes: u64,
    pub(super) height: u64,
    pub(super) rows_held: u64,
}

impl Source {
    pub(super) fn of<P: Platform>(plane: &OutputPlane<P>) -> Self {
        Self {
            length: plane.buffer.length(),
            offset: plane.offset,
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.row_bytes,
            height: plane.height,
            rows_held: plane.rows_held,
        }
    }

    /// A plane's `image`, as its rows lay one after another in a buffer of their own: the rows
    /// [`plane_fills`] and [`repack_fill`] check a plane's reach in, whose kernels read the image
    /// instead (module doc). `Err` where its texels' bytes are unknown.
    pub(super) fn image<P: Platform>(image: &P::Texture) -> Result<Self, String> {
        let format = image.pixel_format();
        let texel = plane_texel_bytes(format).ok_or(format!("a plane image of format {format}"))?;
        let row_bytes = image.width() * texel;
        Ok(Self {
            length: (row_bytes * image.height()).next_multiple_of(4),
            offset: 0,
            bytes_per_row: row_bytes,
            row_bytes,
            height: image.height(),
            rows_held: image.height(),
        })
    }
}

/// An unsigned view of `image`, a plane's image of 8- or 16-bit samples, one or two to a texel,
/// for a texture kernel to read its bytes as they lie (`MTLPixelFormatR8Uint`, `RG8Uint`,
/// `R16Uint` or `RG16Uint`). `Err` says why there is none.
fn unsigned_view<P: Platform>(image: &P::Texture) -> Result<P::Texture, String> {
    let format = match image.pixel_format() {
        10 | 13 => 13,
        20 | 23 => 23,
        30 | 33 => 33,
        60 | 63 => 63,
        format => return Err(format!("a plane image of format {format}")),
    };
    match image.new_texture_view(format) {
        Ok(Some(view)) => Ok(view),
        Ok(None) => Err(format!("no view of a plane image as format {format}")),
        Err(raise) => Err(format!("a plane image's view as format {format}: {raise}")),
    }
}

/// Whether the images `images`, the luma plane's and the chroma's, hold a frame of `pass` of
/// samples of `sample` bytes as its texture kernel reads them: each texel the bytes its margin
/// repeats, a sample or a pair, and a Y210 repack's 16-bit luma samples and Cb/Cr pairs. `Err`
/// says why not.
fn images_hold<P: Platform>(
    images: [&P::Texture; 2],
    pass: &Pass,
    sample: u64,
) -> Result<(), String> {
    let texels = images.map(|image| plane_texel_bytes(image.pixel_format()));
    let wanted = match pass {
        Pass::Planes(fills) => fills.map(|fill| u64::from(fill.plane.unit)),
        Pass::Repack(_) => [2, 4],
    };
    if texels != wanted.map(Some) || !matches!(sample, 1 | 2) {
        return Err(format!(
            "plane images of {texels:?} bytes a texel for {wanted:?} of samples of {sample}"
        ));
    }
    Ok(())
}

/// One plane's dispatch: its source bound from byte `bound`, the input's bytes from `at`, and
/// what the kernel takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlaneFill {
    pub(super) bound: u64,
    pub(super) at: u64,
    pub(super) plane: FillPlane,
}

/// The rows of a Y tile: an input plane's rows in Intel's Y tiles take whole rows of tiles.
const Y_TILE_ROWS: u64 = 32;
/// The bytes of a Y tile's row: an input's pitch in Intel's Y tiles is a whole number of tiles.
const Y_TILE_WIDTH: u64 = 128;

/// The dispatches that write a frame of `size` (luma samples) from `sources`, its luma and chroma
/// planes, into an input of `shape` laid out as `layout` (module doc): `Err` says why none can.
/// The rows read are the upload's: `height` of luma and `height / 2` of chroma, each `width`
/// samples' bytes, its margin repeating a sample, or a Cb/Cr pair.
fn plane_fills(
    sources: [Source; 2],
    (width, height): (u32, u32),
    shape: TargetShape,
    layout: InputLayout,
) -> Result<[PlaneFill; 2], String> {
    let (coded_width, coded_height) = shape.coded;
    if width < 2 || height < 2 || coded_width < width || coded_height < height {
        return Err(format!(
            "a frame of {width}x{height} for an input of {coded_width}x{coded_height}"
        ));
    }
    let sample = shape.format.bytes_per_sample();
    let row_bytes = u64::from(width) * sample;
    let coded_bytes = u64::from(coded_width) * sample;
    let InputLayout {
        tiling,
        pitch,
        chroma_at,
        length,
    } = layout;
    if coded_bytes % 4 != 0 {
        return Err(format!(
            "coded rows of {coded_bytes} bytes, not whole words"
        ));
    }
    // The kernel's word for the tiling, the rows a plane's rows are rounded up to and what its
    // pitch is a multiple of.
    let (tiling, rows_of, pitch_of) = match tiling {
        TargetTiling::Linear => (TILING_LINEAR, 1, 4),
        TargetTiling::IntelY => (TILING_INTEL_Y, Y_TILE_ROWS, Y_TILE_WIDTH),
    };
    if pitch < coded_bytes
        || !pitch.is_multiple_of(pitch_of)
        || !chroma_at.is_multiple_of(BINDING_ALIGNMENT)
    {
        return Err(format!(
            "an input of {coded_bytes} bytes a row at a pitch of {pitch}, its chroma at byte \
             {chroma_at}, as {:?}",
            layout.tiling
        ));
    }
    let narrow = |v: u64, what: &str| u32::try_from(v).map_err(|_| format!("{what} of {v}"));
    // A plane's dispatch: `rows` of the source's rows into the input's `coded_rows` from its byte
    // `at`, in `room` bytes, its margin repeating `unit` bytes.
    let plane = |source: Source,
                 (rows, coded_rows): (u64, u64),
                 unit: u64,
                 (at, room): (u64, u64),
                 which: &str| {
        if source.row_bytes < row_bytes || source.bytes_per_row < row_bytes || source.height < rows
        {
            return Err(format!(
                "a {which} plane of {} rows of {} bytes, {} apart, for a frame of {rows} of \
                 {row_bytes}",
                source.height, source.row_bytes, source.bytes_per_row
            ));
        }
        let bound = source.offset - source.offset % BINDING_ALIGNMENT;
        let first = source.offset - bound;
        // The kernel reads whole words: the word that holds the last byte lies in the buffer.
        let reach = (first + (rows - 1) * source.bytes_per_row + row_bytes).next_multiple_of(4);
        if bound + reach > source.length {
            return Err(format!(
                "a {which} plane whose last row's word ends at byte {} of a buffer of {}",
                bound + reach,
                source.length
            ));
        }
        let pitch_words = pitch / 4;
        narrow(reach, "a source plane's reach")?;
        // The input's bytes the plane's rows take, whole rows of tiles where it is in tiles.
        let span = pitch * coded_rows.next_multiple_of(rows_of);
        if span > room {
            return Err(format!(
                "a {which} plane of {span} bytes in {room} of the input's"
            ));
        }
        narrow(span / 4, "an input plane's words")?;
        Ok(PlaneFill {
            bound,
            at,
            plane: FillPlane {
                first: narrow(first, "a first byte")?,
                source_pitch: narrow(source.bytes_per_row, "a pitch")?,
                row_bytes: narrow(row_bytes, "a row's bytes")?,
                rows: narrow(rows, "rows")?,
                unit: narrow(unit, "a unit")?,
                coded_words: narrow(coded_bytes / 4, "a coded row's words")?,
                coded_rows: narrow(coded_rows, "coded rows")?,
                pitch_words: narrow(pitch_words, "a pitch's words")?,
                tiling,
            },
        })
    };
    let (height, coded_height) = (u64::from(height), u64::from(coded_height));
    Ok([
        plane(
            sources[0],
            (height, coded_height),
            sample,
            (0, chroma_at),
            "luma",
        )?,
        plane(
            sources[1],
            (height / 2, coded_height / 2),
            2 * sample,
            (chroma_at, length.saturating_sub(chroma_at)),
            "chroma",
        )?,
    ])
}

/// What `videoEncodeFillY210` takes (`shaders.metal`'s `VideoRepackY210`, 40 bytes): the first
/// byte of the frame's luma plane in its source as bound, and the bytes from one of its rows to
/// the next; the same of its chroma plane, as many rows; the frame's pixels a row (even) and its
/// rows; the input's pixels a row, a word each, and its rows; its words from one row to the next,
/// and how it lays its words out ([`TILING_LINEAR`] or [`TILING_INTEL_Y`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RepackY210 {
    pub(super) luma_first: u32,
    pub(super) luma_pitch: u32,
    pub(super) chroma_first: u32,
    pub(super) chroma_pitch: u32,
    pub(super) width: u32,
    pub(super) rows: u32,
    pub(super) coded_width: u32,
    pub(super) coded_rows: u32,
    pub(super) pitch_words: u32,
    pub(super) tiling: u32,
}

impl RepackY210 {
    /// Its bytes, as the kernel reads them.
    fn bytes(&self) -> [u8; 40] {
        let words = [
            self.luma_first,
            self.luma_pitch,
            self.chroma_first,
            self.chroma_pitch,
            self.width,
            self.rows,
            self.coded_width,
            self.coded_rows,
            self.pitch_words,
            self.tiling,
        ];
        let mut bytes = [0; 40];
        for (to, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        bytes
    }

    /// The threadgroups of its dispatch: a thread a pixel, a word, of the input.
    fn threadgroups(&self) -> MtlSize {
        let across = u64::from(self.coded_width).div_ceil(GROUP_WIDTH);
        MtlSize::new(across, u64::from(self.coded_rows), 1)
    }
}

/// A 4:2:2 frame's repack into a Y210 input: its luma plane's source bound from byte `bounds[0]`
/// and its chroma plane's from `bounds[1]`, and what the kernel takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Repack {
    pub(super) bounds: [u64; 2],
    pub(super) args: RepackY210,
}

/// The repack of a 4:2:2 frame of `size` (luma samples, an even width) from `sources`, its luma
/// and chroma planes of 16-bit samples, as many rows each, into a Y210 input of `shape` laid out
/// as `layout` (module doc): `Err` says why none can. Each plane's rows and pitch are on 16-bit
/// words, as the kernel reads its samples.
fn repack_fill(
    sources: [Source; 2],
    (width, height): (u32, u32),
    shape: TargetShape,
    layout: InputLayout,
) -> Result<Repack, String> {
    let (coded_width, coded_height) = shape.coded;
    if shape.format != TargetFormat::Y210
        || width < 2
        || !width.is_multiple_of(2)
        || height < 1
        || coded_width < width
        || coded_height < height
    {
        return Err(format!(
            "a 4:2:2 frame of {width}x{height} for an input of {:?} at {coded_width}x{coded_height}",
            shape.format
        ));
    }
    let coded_bytes = u64::from(coded_width) * shape.format.bytes_per_pixel();
    let (tiling, rows_of, pitch_of) = match layout.tiling {
        TargetTiling::Linear => (TILING_LINEAR, 1, 4),
        TargetTiling::IntelY => (TILING_INTEL_Y, Y_TILE_ROWS, Y_TILE_WIDTH),
    };
    let pitch = layout.pitch;
    let span = pitch * u64::from(coded_height).next_multiple_of(rows_of);
    if pitch < coded_bytes || !pitch.is_multiple_of(pitch_of) || span > layout.length {
        return Err(format!(
            "a Y210 input of {coded_bytes} bytes a row at a pitch of {pitch}, {span} bytes in its \
             {} as {:?}",
            layout.length, layout.tiling
        ));
    }
    let narrow = |v: u64, what: &str| u32::try_from(v).map_err(|_| format!("{what} of {v}"));
    let row_bytes = 2 * u64::from(width);
    let rows = u64::from(height);
    // A plane's binding and first byte: its rows of `row_bytes` of 16-bit samples within its
    // buffer, read by whole words.
    let plane = |source: Source, which: &str| {
        let bound = source.offset - source.offset % BINDING_ALIGNMENT;
        let first = source.offset - bound;
        let reach = (first + (rows - 1) * source.bytes_per_row + row_bytes).next_multiple_of(4);
        if source.row_bytes < row_bytes
            || source.bytes_per_row < row_bytes
            || source.height < rows
            || !first.is_multiple_of(2)
            || !source.bytes_per_row.is_multiple_of(2)
            || bound + reach > source.length
        {
            return Err(format!(
                "a {which} plane of {} rows of {} bytes, {} apart from byte {} of {}, for a 4:2:2 \
                 frame of {rows} of {row_bytes}",
                source.height, source.row_bytes, source.bytes_per_row, source.offset, source.length
            ));
        }
        Ok((
            bound,
            narrow(first, "a first byte")?,
            narrow(source.bytes_per_row, "a pitch")?,
        ))
    };
    let (luma_bound, luma_first, luma_pitch) = plane(sources[0], "luma")?;
    let (chroma_bound, chroma_first, chroma_pitch) = plane(sources[1], "chroma")?;
    narrow(span / 4, "an input's words")?;
    Ok(Repack {
        bounds: [luma_bound, chroma_bound],
        args: RepackY210 {
            luma_first,
            luma_pitch,
            chroma_first,
            chroma_pitch,
            width,
            rows: height,
            coded_width,
            coded_rows: coded_height,
            pitch_words: narrow(pitch / 4, "a pitch's words")?,
            tiling,
        },
    })
}

/// A kernel's pipeline on a device, made at a session's first fill or copy (`gpu_copy`) and
/// kept for the device's sessions.
pub(super) struct Pipeline<P: Platform> {
    pub(super) device: P::Device,
    /// The kernel's name in the platform's library.
    kernel: &'static str,
    made: OnceLock<Result<P::ComputePipeline, String>>,
}

impl<P: Platform> Pipeline<P> {
    /// `videoEncodeFill`'s pipeline on `device`, made at its first use.
    pub(super) fn new(device: &P::Device) -> Self {
        Self::of(device, FILL_KERNEL)
    }

    /// `kernel`'s pipeline on `device`, made at its first use.
    pub(super) fn of(device: &P::Device, kernel: &'static str) -> Self {
        Self {
            device: device.clone_ref(),
            kernel,
            made: OnceLock::new(),
        }
    }

    /// The pipeline; `Err` says why the device makes none.
    pub(super) fn get(&self) -> Result<P::ComputePipeline, String> {
        let kernel = self.kernel;
        let made = self.made.get_or_init(|| {
            let library = match self.device.new_shader_library() {
                Ok(Some(library)) => library,
                Ok(None) => return Err("the platform's library is not made".to_owned()),
                Err(error) => return Err(format!("the platform's library: {error}")),
            };
            let function = match library.new_function(OnFault::Return, kernel) {
                Ok(Some(function)) => function,
                Ok(None) => return Err(format!("the platform's library holds no {kernel}")),
                Err(raise) => return Err(format!("{kernel}: {raise}")),
            };
            match self
                .device
                .new_compute_pipeline_state_for_function(Some(&function))
            {
                Ok(Some(pipeline)) => Ok(pipeline),
                Ok(None) => Err(format!("{kernel}'s pipeline is refused")),
                Err(error) => Err(format!("{kernel}'s pipeline: {error}")),
            }
        });
        made.as_ref().map(|p| p.clone_ref()).map_err(Clone::clone)
    }
}

/// The GPU fills of a device's encode sessions (module doc), and the GPU copies of its decode
/// sessions' pictures into their outputs' device caches, by the same kernel, where the driver's
/// video processing declined to write them there in place (`gpu_copy`).
pub(super) struct DeviceFills<P: Platform> {
    pipeline: Arc<Pipeline<P>>,
    /// The repack of 4:2:2 frames' (module doc).
    repack: Arc<Pipeline<P>>,
    /// The fill's and the repack's from plane images (module doc).
    textures: [Arc<Pipeline<P>>; 2],
    runtime: Arc<dyn Runtime>,
}

impl<P: Platform> DeviceFills<P> {
    /// The fills of `device`'s sessions, timed on `runtime`'s clock.
    pub(super) fn new(device: &P::Device, runtime: &Arc<dyn Runtime>) -> Self {
        Self {
            pipeline: Arc::new(Pipeline::new(device)),
            repack: Arc::new(Pipeline::of(device, REPACK_KERNEL)),
            textures: [FILL_TEXTURE_KERNEL, REPACK_TEXTURE_KERNEL]
                .map(|kernel| Arc::new(Pipeline::of(device, kernel))),
            runtime: Arc::clone(runtime),
        }
    }

    /// A session's filler.
    fn device_filler(&self) -> DeviceFiller<P> {
        DeviceFiller {
            pipeline: Arc::clone(&self.pipeline),
            repack: Arc::clone(&self.repack),
            textures: self.textures.each_ref().map(Arc::clone),
            queue: None,
            arguments: None,
            layout: None,
            inputs: Vec::new(),
            refused: None,
            failed: Vec::new(),
            filled: 0,
            runtime: Arc::clone(&self.runtime),
            total: Duration::ZERO,
            longest: Duration::ZERO,
            #[cfg(test)]
            fail_at: None,
        }
    }

    /// A session's filler whose fill fails once done, as one that failed once submitted, where
    /// it filled `at` frames before.
    #[cfg(test)]
    pub(super) fn filler_failing_at(&self, at: u64) -> Box<dyn GpuFiller<P>> {
        let mut filler = self.device_filler();
        filler.fail_at = Some(at);
        Box::new(filler)
    }
}

impl<P: Platform> GpuCopies<P> for DeviceFills<P> {
    fn copier(&self) -> Result<Box<dyn GpuCopier<P>>, String> {
        Ok(Box::new(ScratchCopier::new(
            Arc::clone(&self.pipeline),
            Arc::clone(&self.runtime),
        )))
    }

    fn filler(&self) -> Result<Box<dyn GpuFiller<P>>, String> {
        Ok(Box::new(self.device_filler()))
    }
}

/// An input of the session's (module doc).
struct Input<P: Platform> {
    buffer: P::Buffer,
    /// Its import on the encoder's display, which holds the buffer.
    target: Target,
    shape: TargetShape,
}

/// One encode session's fills of its frames into its encoder's inputs (module doc).
struct DeviceFiller<P: Platform> {
    pipeline: Arc<Pipeline<P>>,
    /// The repack of 4:2:2 frames' (module doc).
    repack: Arc<Pipeline<P>>,
    /// The fill's and the repack's from plane images (module doc).
    textures: [Arc<Pipeline<P>>; 2],
    queue: Option<P::CommandQueue>,
    /// The kernel's arguments, the luma plane's and the chroma's, which the CPU writes before each
    /// fill: the last fill was waited for.
    arguments: Option<P::Buffer>,
    /// The layout the encoder gives its inputs of a shape, asked once a shape: it makes a surface
    /// of the driver's to read it.
    layout: Option<(TargetShape, InputLayout)>,
    inputs: Vec<Input<P>>,
    /// Why no input or pipeline is made, once one was refused: the session's later frames are
    /// declined with it, and no make is tried again.
    refused: Option<String>,
    /// Inputs whose fill failed on the GPU, which may write them still: one at most, as the
    /// session fills no more frames by a filler once its fill failed, and keeps it while the
    /// session lives (`encode`'s `Fills`).
    failed: Vec<Input<P>>,
    /// Frames filled, and the time of their fills from submission to their wait's end.
    filled: u64,
    /// The clock the fills are timed on: the video's runtime's.
    runtime: Arc<dyn Runtime>,
    total: Duration,
    longest: Duration,
    /// The frames filled before the fill the test fails (`DeviceFills::filler_failing_at`).
    #[cfg(test)]
    fail_at: Option<u64>,
}

impl<P: Platform> GpuFiller<P> for DeviceFiller<P> {
    fn fill(
        &mut self,
        encoder: &VideoEncoder,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<Filled, BackendError> {
        if luma.in_surface() || chroma.in_surface() {
            return Ok(Filled::Declined(
                "a plane in its cache's surface".to_owned(),
            ));
        }
        let shape = encoder.input_shape();
        let settings = encoder.settings();
        let size = (settings.width, settings.height);
        let layout = self.layout_for(encoder, shape);
        // An encode's source read from its plane images is read from them, by the texture
        // kernels: its cache's buffer lacks the guest's writes (module doc).
        let images = match (&luma.image, &chroma.image) {
            (Some(luma), Some(chroma)) => Some([luma, chroma]),
            (None, None) => None,
            _ => return Ok(Filled::Declined("one plane's image alone".to_owned())),
        };
        let sources = match images.map(|images| images.map(Source::image::<P>)) {
            Some([Ok(luma), Ok(chroma)]) => [luma, chroma],
            Some([Err(why), _] | [_, Err(why)]) => return Ok(Filled::Declined(why)),
            None => [Source::of(luma), Source::of(chroma)],
        };
        let pass = if shape.format == TargetFormat::Y210 {
            repack_fill(sources, size, shape, layout).map(Pass::Repack)
        } else {
            plane_fills(sources, size, shape, layout).map(Pass::Planes)
        };
        let sample = shape.format.bytes_per_sample();
        let pass = pass.and_then(|pass| match images {
            Some(images) => images_hold::<P>(images, &pass, sample).map(|()| pass),
            None => Ok(pass),
        });
        let pass = match pass {
            Ok(pass) => pass,
            Err(why) => return Ok(Filled::Declined(why)),
        };
        if let Some(why) = &self.refused {
            return Ok(Filled::Declined(why.clone()));
        }
        let kernel = match (&pass, images.is_some()) {
            (Pass::Planes(_), false) => &self.pipeline,
            (Pass::Repack(_), false) => &self.repack,
            (Pass::Planes(_), true) => &self.textures[0],
            (Pass::Repack(_), true) => &self.textures[1],
        };
        let pipeline = match kernel.get() {
            Ok(pipeline) => pipeline,
            Err(why) => return Ok(Filled::Declined(self.refused.insert(why).clone())),
        };
        let views = match images.map(|images| images.map(unsigned_view::<P>)) {
            Some([Ok(luma), Ok(chroma)]) => Some([luma, chroma]),
            Some([Err(why), _] | [_, Err(why)]) => return Ok(Filled::Declined(why)),
            None => None,
        };
        let index = match self.input_for(encoder, shape, layout) {
            Ok(index) => index,
            Err(why) => return Ok(Filled::Declined(self.refused.insert(why).clone())),
        };
        let (destination, target) = {
            let input = &self.inputs[index];
            (input.buffer.clone_ref(), input.target.clone())
        };
        let start = self.runtime.now();
        let read = match &views {
            // `images_hold` saw a sample of 1 or 2 bytes.
            Some([luma, chroma]) => Read::Images([luma, chroma], sample as u32),
            None => Read::Buffers([&luma.buffer, &chroma.buffer]),
        };
        let written = self.write(&pipeline, &destination, read, &pass);
        #[cfg(test)]
        let written = match written {
            Ok(None) if self.fail_at == Some(self.filled) => Err(
                "the GPU's fill of a frame into the encoder's input: a fill the test failed".into(),
            ),
            written => written,
        };
        match written {
            Ok(None) => {
                let took = self.runtime.elapsed_since(start);
                self.filled += 1;
                self.total += took;
                self.longest = self.longest.max(took);
                if views.is_some() {
                    reims_vgpu_vulkan::answer::count_measure(ENCODE_FILLS_FROM_PLANE_CODE);
                }
                Ok(Filled::Written(target))
            }
            Ok(Some(why)) => Ok(Filled::Declined(why)),
            Err(error) => {
                self.failed.push(self.inputs.swap_remove(index));
                Err(error)
            }
        }
    }
}

impl<P: Platform> DeviceFiller<P> {
    /// The layout `encoder` gives its inputs of `shape` (module doc), asked where the session has
    /// not asked it of this shape.
    fn layout_for(&mut self, encoder: &VideoEncoder, shape: TargetShape) -> InputLayout {
        match self.layout {
            Some((of, layout)) if of == shape => layout,
            _ => self.layout.insert((shape, encoder.input_layout())).1,
        }
    }

    /// The index of the session's input of `shape` that `encoder` no longer holds, made where
    /// there is none (module doc), laid out as `layout` says; the others are let go of. `Err`
    /// says why none is made.
    fn input_for(
        &mut self,
        encoder: &VideoEncoder,
        shape: TargetShape,
        layout: InputLayout,
    ) -> Result<usize, String> {
        self.inputs
            .retain(|input| input.shape == shape && !input.target.is_held());
        if self.inputs.is_empty() {
            let input = self.make_input(encoder, shape, layout)?;
            self.inputs.push(input);
        }
        Ok(0)
    }

    /// A new input of `shape`, laid out as `layout` says, imported on `encoder`'s display.
    fn make_input(
        &self,
        encoder: &VideoEncoder,
        shape: TargetShape,
        layout: InputLayout,
    ) -> Result<Input<P>, String> {
        let InputLayout {
            tiling,
            pitch,
            chroma_at,
            length,
        } = layout;
        let made = self
            .pipeline
            .device
            .new_dma_buf_buffer_of_length_padding_unobserved(
                OnFault::Return,
                length,
                STORAGE_PRIVATE,
                Some(0),
            );
        let buffer = match made {
            Ok(Some(buffer)) => buffer,
            Ok(None) => return Err("the device makes no buffer of a dma-buf".to_owned()),
            Err(raise) => return Err(format!("a buffer of a dma-buf's make: {raise}")),
        };
        let exported = buffer.export_dma_buf()?;
        if exported.offset % TARGET_ALIGNMENT != 0 {
            return Err(format!(
                "an input at byte {} of its dma-buf, not on {TARGET_ALIGNMENT}",
                exported.offset
            ));
        }
        let planes = [
            TargetPlane {
                offset: exported.offset,
                bytes_per_row: pitch,
            },
            TargetPlane {
                offset: exported.offset + chroma_at,
                bytes_per_row: pitch,
            },
        ];
        // The dma-buf's bytes to the layout's end, which the allocation holds (module doc).
        let target = encoder
            .import_input(
                exported.fd.as_fd(),
                exported.offset + length,
                planes,
                tiling,
                Box::new(buffer.clone_ref()),
            )
            .map_err(|error| format!("the import of an input: {error}"))?;
        Ok(Input {
            buffer,
            target,
            shape,
        })
    }

    /// Writes `pass` from what `read` names, the luma plane's and the chroma's, into
    /// `destination` by its kernel's `pipeline` and waits for it, on the filler's queue: its
    /// command buffer's completion hands `destination` to the driver. `Some` says why nothing was
    /// submitted; `Err` is a fill that failed once submitted.
    fn write(
        &mut self,
        pipeline: &P::ComputePipeline,
        destination: &P::Buffer,
        read: Read<'_, P>,
        pass: &Pass,
    ) -> Result<Option<String>, BackendError> {
        let device = &self.pipeline.device;
        if self.queue.is_none() {
            let Some(queue) = device.new_command_queue() else {
                return Ok(Some("no command queue".to_owned()));
            };
            queue.set_label("reims-vgpu.graphics-video-fill");
            self.queue = Some(queue);
        }
        if self.arguments.is_none() {
            let made = device.new_buffer_of_length(OnFault::Return, 2 * ARGUMENTS_APART, 0);
            match made {
                Ok(Some(buffer)) => self.arguments = Some(buffer),
                Ok(None) => return Ok(Some("no buffer for the kernel's arguments".to_owned())),
                Err(raise) => return Ok(Some(format!("the arguments' buffer: {raise}"))),
            }
        }
        let (Some(queue), Some(arguments)) = (self.queue.as_ref(), self.arguments.as_ref()) else {
            return Ok(Some("no command queue".to_owned()));
        };
        let cb = match queue.command_buffer(OnFault::Return) {
            Ok(Some(cb)) => cb,
            Ok(None) => return Ok(Some("no command buffer".to_owned())),
            Err(raise) => return Ok(Some(format!("its command buffer: {raise}"))),
        };
        let refused = match read {
            Read::Buffers(sources) => {
                let planes = Planes {
                    pipeline,
                    arguments,
                    destinations: [destination, destination],
                    sources,
                };
                match pass {
                    Pass::Planes(fills) => encode_planes::<P>(&cb, &planes, fills),
                    Pass::Repack(repack) => encode_repack::<P>(&cb, &planes, repack),
                }
            }
            Read::Images(images, sample) => {
                let planes = ImagePlanes {
                    pipeline,
                    arguments,
                    destination,
                    images,
                };
                match pass {
                    Pass::Planes(fills) => {
                        let fills =
                            fills.map(|fill| (fill.at, FillTexture::of(&fill.plane, sample)));
                        encode_image_planes::<P>(&cb, &planes, &fills)
                    }
                    Pass::Repack(repack) => encode_image_repack::<P>(&cb, &planes, repack),
                }
            }
        };
        if let Some(why) = refused {
            return Ok(Some(why));
        }
        if let Err(raise) = cb.commit(OnFault::Return) {
            return Ok(Some(format!("its commit: {raise}")));
        }
        let failed = match cb.wait_until_completed(OnFault::Return) {
            Err(raise) => Some(format!("its wait: {raise}")),
            Ok(()) if cb.status() != CommandBufferStatus::COMPLETED => {
                let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
                Some(format!("the fill failed {error}"))
            }
            Ok(()) => None,
        };
        match failed {
            Some(failed) => {
                Err(format!("the GPU's fill of a frame into the encoder's input: {failed}").into())
            }
            None => Ok(None),
        }
    }
}

/// A frame's pass into its input: a dispatch a plane, or a 4:2:2 frame's repack (module doc).
pub(super) enum Pass {
    Planes([PlaneFill; 2]),
    Repack(Repack),
}

/// What a frame's pass reads, the luma plane's and the chroma's: their buffers, or unsigned views
/// of their images with the bytes of a sample (module doc).
enum Read<'a, P: Platform> {
    Buffers([&'a P::Buffer; 2]),
    Images([&'a P::Texture; 2], u32),
}

/// What a fill's dispatches from plane images bind: the texture kernel's pipeline, the buffer of
/// its arguments, the encoder's input they write, and unsigned views of the luma plane's image
/// and the chroma's they read.
pub(super) struct ImagePlanes<'a, P: Platform> {
    pub(super) pipeline: &'a P::ComputePipeline,
    pub(super) arguments: &'a P::Buffer,
    pub(super) destination: &'a P::Buffer,
    pub(super) images: [&'a P::Texture; 2],
}

/// [`encode_planes`] from plane images: each of `fills`' arguments into `planes.arguments`, 256
/// bytes apart, with its plane's bytes in the input, and one dispatch a plane, its image bound at
/// texture 0. `Some` says why it could not, with nothing committed.
pub(super) fn encode_image_planes<P: Platform>(
    cb: &P::CommandBuffer,
    planes: &ImagePlanes<'_, P>,
    fills: &[(u64, FillTexture); 2],
) -> Option<String> {
    let contents = planes.arguments.contents();
    if contents.is_null() || planes.arguments.length() < 2 * ARGUMENTS_APART {
        return Some("the arguments' buffer has no host bytes for both planes".to_owned());
    }
    let contents = contents.as_ptr::<u8>();
    for (n, (_, fill)) in fills.iter().enumerate() {
        let bytes = fill.bytes();
        // SAFETY: the buffer's host bytes, two planes' arguments apart at least, hold each plane's
        // 32 at its multiple of 256; and no GPU work reads them: the fill before was waited for.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                contents.add(n * ARGUMENTS_APART as usize),
                bytes.len(),
            );
        }
    }
    let compute = match cb.compute_encoder(OnFault::Return) {
        Ok(Some(compute)) => compute,
        Ok(None) => return Some("no compute encoder".to_owned()),
        Err(raise) => return Some(format!("its compute encoder: {raise}")),
    };
    let state = ComputeCmd::SetComputePipelineState {
        state: Some(planes.pipeline),
    };
    if let Some(why) = encode_one::<P>(&compute, state, "its pipeline") {
        return Some(why);
    }
    for ((n, &(at, fill)), image) in fills.iter().enumerate().zip(planes.images) {
        let commands = [
            ComputeCmd::SetTexture {
                texture: Some(image),
                index: 0,
            },
            ComputeCmd::SetBuffers {
                buffers: &[Some(planes.destination), Some(planes.arguments)],
                offsets: &[at, n as u64 * ARGUMENTS_APART],
                range: NsRange {
                    location: 0,
                    length: 2,
                },
            },
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid: fill.threadgroups(),
                threads_per_threadgroup: MtlSize::new(GROUP_WIDTH, 1, 1),
            },
        ];
        for command in commands {
            if let Some(why) = encode_one::<P>(&compute, command, "a plane's dispatch") {
                return Some(why);
            }
        }
    }
    encode_one::<P>(&compute, ComputeCmd::EndEncoding, "its compute end")
}

/// [`encode_repack`] from plane images: `repack`'s arguments into `planes.arguments`, and one
/// dispatch, the luma plane's image and the chroma's bound at textures 0 and 1, the input and the
/// arguments at buffers 0 and 1. `Some` says why it could not, with nothing committed.
pub(super) fn encode_image_repack<P: Platform>(
    cb: &P::CommandBuffer,
    planes: &ImagePlanes<'_, P>,
    repack: &Repack,
) -> Option<String> {
    let contents = planes.arguments.contents();
    let bytes = repack.args.bytes();
    if contents.is_null() || planes.arguments.length() < bytes.len() as u64 {
        return Some("the arguments' buffer has no host bytes for the repack's".to_owned());
    }
    // SAFETY: the buffer's host bytes hold the repack's 40 from its first; and no GPU work reads
    // them: the fill before was waited for.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr::<u8>(), bytes.len());
    }
    let compute = match cb.compute_encoder(OnFault::Return) {
        Ok(Some(compute)) => compute,
        Ok(None) => return Some("no compute encoder".to_owned()),
        Err(raise) => return Some(format!("its compute encoder: {raise}")),
    };
    let [luma, chroma] = planes.images;
    let commands = [
        ComputeCmd::SetComputePipelineState {
            state: Some(planes.pipeline),
        },
        ComputeCmd::SetTextures {
            textures: &[Some(luma), Some(chroma)],
            range: NsRange {
                location: 0,
                length: 2,
            },
        },
        ComputeCmd::SetBuffers {
            buffers: &[Some(planes.destination), Some(planes.arguments)],
            offsets: &[0, 0],
            range: NsRange {
                location: 0,
                length: 2,
            },
        },
        ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: repack.args.threadgroups(),
            threads_per_threadgroup: MtlSize::new(GROUP_WIDTH, 1, 1),
        },
        ComputeCmd::EndEncoding,
    ];
    for (command, what) in commands.into_iter().zip([
        "its pipeline",
        "its textures",
        "its buffers",
        "its dispatch",
        "its compute end",
    ]) {
        if let Some(why) = encode_one::<P>(&compute, command, what) {
            return Some(why);
        }
    }
    None
}

/// Writes `repack`'s arguments into `planes.arguments` and encodes into `cb` the pass that
/// repacks the frame into `planes.destinations[0]` (module doc): one dispatch, the luma plane's
/// source and the chroma's bound with the input and the arguments. `Some` says why it could not,
/// with nothing committed, as [`encode_planes`] says.
pub(super) fn encode_repack<P: Platform>(
    cb: &P::CommandBuffer,
    planes: &Planes<'_, P>,
    repack: &Repack,
) -> Option<String> {
    let contents = planes.arguments.contents();
    let bytes = repack.args.bytes();
    if contents.is_null() || planes.arguments.length() < bytes.len() as u64 {
        return Some("the arguments' buffer has no host bytes for the repack's".to_owned());
    }
    // SAFETY: the buffer's host bytes hold the repack's 40 from its first; and no GPU work reads
    // them: the fill before was waited for.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr::<u8>(), bytes.len());
    }
    let compute = match cb.compute_encoder(OnFault::Return) {
        Ok(Some(compute)) => compute,
        Ok(None) => return Some("no compute encoder".to_owned()),
        Err(raise) => return Some(format!("its compute encoder: {raise}")),
    };
    let state = ComputeCmd::SetComputePipelineState {
        state: Some(planes.pipeline),
    };
    let [luma, chroma] = planes.sources;
    let commands = [
        state,
        ComputeCmd::SetBuffers {
            buffers: &[
                Some(luma),
                Some(chroma),
                Some(planes.destinations[0]),
                Some(planes.arguments),
            ],
            offsets: &[repack.bounds[0], repack.bounds[1], 0, 0],
            range: NsRange {
                location: 0,
                length: 4,
            },
        },
        ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: repack.args.threadgroups(),
            threads_per_threadgroup: MtlSize::new(GROUP_WIDTH, 1, 1),
        },
        ComputeCmd::EndEncoding,
    ];
    for (command, what) in commands.into_iter().zip([
        "its pipeline",
        "its buffers",
        "its dispatch",
        "its compute end",
    ]) {
        if let Some(why) = encode_one::<P>(&compute, command, what) {
            return Some(why);
        }
    }
    None
}

/// What a fill's dispatches bind: the kernel's pipeline, the buffer of its arguments, the
/// buffers they write, the luma plane's and the chroma's (an encoder's input for both, a decode's
/// output's planes for a copy), and the luma plane's buffer and the chroma's they read.
pub(super) struct Planes<'a, P: Platform> {
    pub(super) pipeline: &'a P::ComputePipeline,
    pub(super) arguments: &'a P::Buffer,
    pub(super) destinations: [&'a P::Buffer; 2],
    pub(super) sources: [&'a P::Buffer; 2],
}

/// Writes each of `fills`' arguments into `planes.arguments`, 256 bytes apart, and encodes into
/// `cb` the pass that writes them (module doc): one dispatch a plane. `Some` says why it could
/// not, with nothing committed: a command raised, or the platform refused it.
pub(super) fn encode_planes<P: Platform>(
    cb: &P::CommandBuffer,
    planes: &Planes<'_, P>,
    fills: &[PlaneFill; 2],
) -> Option<String> {
    let contents = planes.arguments.contents();
    if contents.is_null() || planes.arguments.length() < 2 * ARGUMENTS_APART {
        return Some("the arguments' buffer has no host bytes for both planes".to_owned());
    }
    let contents = contents.as_ptr::<u8>();
    for (n, fill) in fills.iter().enumerate() {
        let bytes = fill.plane.bytes();
        // SAFETY: the buffer's host bytes, two planes' arguments apart at least, hold each plane's
        // 36 at its multiple of 256; and no GPU work reads them: a filler's fill before was
        // waited for (a filler whose fill failed fills no more, `encode`'s `Fills`), and a
        // copier's copy before was waited for or ended in an error, or its wait failed and the
        // copier took its arguments out of use (`gpu_copy`'s module doc).
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                contents.add(n * ARGUMENTS_APART as usize),
                bytes.len(),
            );
        }
    }
    let compute = match cb.compute_encoder(OnFault::Return) {
        Ok(Some(compute)) => compute,
        Ok(None) => return Some("no compute encoder".to_owned()),
        Err(raise) => return Some(format!("its compute encoder: {raise}")),
    };
    let state = ComputeCmd::SetComputePipelineState {
        state: Some(planes.pipeline),
    };
    if let Some(why) = encode_one::<P>(&compute, state, "its pipeline") {
        return Some(why);
    }
    let bound = planes.sources.into_iter().zip(planes.destinations);
    for ((n, fill), (source, destination)) in fills.iter().enumerate().zip(bound) {
        let commands = [
            ComputeCmd::SetBuffers {
                buffers: &[Some(source), Some(destination), Some(planes.arguments)],
                offsets: &[fill.bound, fill.at, n as u64 * ARGUMENTS_APART],
                range: NsRange {
                    location: 0,
                    length: 3,
                },
            },
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid: fill.plane.threadgroups(),
                threads_per_threadgroup: MtlSize::new(GROUP_WIDTH, 1, 1),
            },
        ];
        for command in commands {
            if let Some(why) = encode_one::<P>(&compute, command, "a plane's dispatch") {
                return Some(why);
            }
        }
    }
    encode_one::<P>(&compute, ComputeCmd::EndEncoding, "its compute end")
}

/// Encodes `command`, which `what` names, into `compute`. `Some` says why it was not recorded: a
/// raise, or the platform's refusal (on the rt platform, metal2vulkan-runtime's, counted under
/// its kind), which records nothing, so the pass would leave its planes unwritten.
fn encode_one<P: Platform>(
    compute: &P::ComputeEncoder,
    command: ComputeCmd<'_, P>,
    what: &str,
) -> Option<String> {
    match compute.encode(OnFault::Return, command) {
        Ok(encoded) if encoded.recorded() => None,
        Ok(_) => Some(format!("{what}: refused by the platform")),
        Err(raise) => Some(format!("{what}: {raise}")),
    }
}

impl<P: Platform> Drop for DeviceFiller<P> {
    fn drop(&mut self) {
        if self.filled == 0 {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mean = self.total / u32::try_from(self.filled).unwrap_or(u32::MAX);
        log::info!(
            "hardware video: {NAME}: an encode session's frames written by the GPU into the \
             encoder's inputs: {}, {:.3} ms each from submission to the wait's end, {:.3} ms at \
             most",
            self.filled,
            ms(mean),
            ms(self.longest)
        );
    }
}

#[cfg(test)]
mod tests;
