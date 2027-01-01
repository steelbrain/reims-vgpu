//! Render targets over memory of the caller's ([`Target`]): a decode's picture written by the
//! hardware straight into that memory, as a decoder's own surface is, where the caller hands the
//! decode a target for it ([`TargetFor`], `H264Decoder::decode_into`,
//! `HevcDecoder::decode_into`).
//!
//! - **The import.** The memory is one dma-buf, both planes in it at their own offsets and
//!   pitches, imported as a linear surface (`VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2`, one object,
//!   `DRM_FORMAT_MOD_LINEAR`), of the picture's format and coded width, and as tall as its planes
//!   need to be declared to span, from the luma plane's first byte, the chroma plane's rows of the
//!   picture ([`declared_rows`]): the coded height where the chroma plane lies right after the
//!   luma's rows, and more where it lies further on, the luma plane then declared over rows the
//!   decode does not write, the gap's and the chroma plane's first. The driver writes the coded
//!   picture's rows from each plane's first byte. A driver that refuses the import answers it at
//!   `vaCreateSurfaces`, and the decode then takes one of its own surfaces.
//!
//!   **Measured** on radeonsi (Mesa 26.2.6; a Radeon 780M and an RX 7900 XTX; libva 2.24.1,
//!   Linux 7.3.1; 2026-11-08; the target check and a libva program of our own): a decode writes
//!   an imported surface only within the bytes its planes as declared span from the luma plane's
//!   first byte, the luma's pitch times the import's height and the chroma's times half of it.
//!   Of a chroma plane further on than right after the luma's rows, the rows past that are never
//!   written and the luma plane's first row is overwritten, with no error (240x144 NV12 at
//!   256-byte rows: a 256-byte gap lost the chroma's last row, a 4096-byte gap its last 16).
//!   Imported as tall as [`declared_rows`] says, the luma plane declared over the gap and over
//!   the chroma plane's first rows, every sample was written and no byte outside the planes'
//!   rows changed; an import whose declared planes run past the dma-buf is refused. Its video
//!   processing writes the same surfaces at their offsets (docs/video/bugs.md, U29).
//! - **The references.** VA names a picture's references by their render targets. A driver that
//!   reads a reference from its target's memory would read whatever the caller wrote there since,
//!   so a caller hands targets only to a driver its check found keeping its references apart
//!   (`super::target_check`). The target itself, the surface, stays the reference's name while the
//!   decoder holds it: a decoder holds the target of each picture it references, and a target the
//!   decoder still holds ([`Target::is_held`]) is not handed a decode again, a new import of the
//!   same memory being made for it instead.
//! - **What it keeps.** A target holds its memory's descriptor and what the caller gives it to
//!   keep (`Target::import`), until the last of it and its pictures goes; the surface is then
//!   destroyed (`Display::release`).
//! - **An encoder's input** is imported the same way (`VideoEncoder::import_input`, of the
//!   encoder's input shape): another device writes a frame into its memory, its margin to the
//!   coded size filled, and the encoder codes the picture from it (`VideoEncoder::encode_target`).
//!   It may be laid out in Intel's Y tiles or Tile4 instead (`Target::import_as`). A 4:2:2 or
//!   4:4:4 encoder's input is of one plane of packed pixels ([`TargetFormat::Y210`], `Xyuv` and
//!   `Y410`): its rows at the luma plane's offset and pitch, and no chroma plane.
//! - **Intel's Y tiles** ([`TargetTiling::IntelY`]): both planes at one pitch, a multiple of 128
//!   bytes, the luma plane from a tile's first byte and the chroma plane a whole number of rows
//!   of tiles after it, the surface declared as tall as the luma plane's rows to the chroma
//!   plane's, at least the coded height, and the chroma plane's half as many rows, rounded up to
//!   a row of tiles, in the dma-buf: as iHD lays out a surface of its own (the encoder's input,
//!   `VideoEncoder::input_layout`).
//! - **Intel's Tile4** ([`TargetTiling::IntelTile4`]): as Y tiles, whose tiles have the same bytes
//!   and rows, but for where a tile's bytes lie in it. No GPU that has it has run an import in it.

#[cfg(unix)]
use std::os::fd::{AsRawFd as _, BorrowedFd, OwnedFd};
use std::sync::Arc;

use super::display::{Display, Error, check};
#[cfg(unix)]
use super::dma_buf::Import;
use super::ffi;
use super::surface::SurfaceFormat;
use crate::codec::PictureRole;

/// The format of a decode's picture, which its target is imported as: 8-bit 4:2:0 in NV12, 10-bit
/// in P010 (the samples in the high bits of each 16-bit word); and of an encoder's input of
/// another chroma format, four bytes a pixel in one plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetFormat {
    /// NV12: H.264's pictures and HEVC Main's.
    Nv12,
    /// P010: HEVC Main 10's.
    P010,
    /// Y210, HEVC Main 4:2:2 10's encoder input: one plane, a pixel's luma sample then its Cb
    /// sample, or its Cr sample at an odd pixel (Y0 Cb Y1 Cr), each in the high 10 bits of a
    /// little-endian 16-bit word.
    Y210,
    /// XYUV, HEVC Main 4:4:4's encoder input: a pixel's Cr, Cb and luma samples, and a byte that
    /// holds nothing.
    Xyuv,
    /// Y410, HEVC Main 4:4:4 10's: a little-endian 32-bit word a pixel, Cb in its bits 0 to 9,
    /// luma in 10 to 19 and Cr in 20 to 29.
    Y410,
}

impl TargetFormat {
    /// The bytes of a sample in a picture's two planes, luma and chroma: one at 8 bits, two at 10.
    pub fn bytes_per_sample(self) -> u64 {
        match self {
            TargetFormat::Nv12 | TargetFormat::Xyuv => 1,
            TargetFormat::P010 | TargetFormat::Y210 | TargetFormat::Y410 => 2,
        }
    }

    /// The bytes of a pixel in the first plane: its luma sample, or a packed pixel's four.
    pub fn bytes_per_pixel(self) -> u64 {
        if self.planes() == 1 {
            4
        } else {
            self.bytes_per_sample()
        }
    }

    /// Its planes: a luma plane and an interleaved chroma plane, or one of packed pixels.
    pub fn planes(self) -> usize {
        match self {
            TargetFormat::Nv12 | TargetFormat::P010 => 2,
            TargetFormat::Y210 | TargetFormat::Xyuv | TargetFormat::Y410 => 1,
        }
    }

    /// A decode's of `format`; `None` for the range extensions' formats, which no target is of.
    pub(crate) fn of(format: SurfaceFormat) -> Option<TargetFormat> {
        match format {
            SurfaceFormat::Nv12 => Some(TargetFormat::Nv12),
            SurfaceFormat::P010 => Some(TargetFormat::P010),
            _ => None,
        }
    }

    fn surface(self) -> SurfaceFormat {
        match self {
            TargetFormat::Nv12 => SurfaceFormat::Nv12,
            TargetFormat::P010 => SurfaceFormat::P010,
            TargetFormat::Y210 => SurfaceFormat::Y210,
            TargetFormat::Xyuv => SurfaceFormat::Xyuv,
            TargetFormat::Y410 => SurfaceFormat::Y410,
        }
    }
}

/// Where a plane of a target lies in its dma-buf: its first byte, and the bytes from one row to
/// the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetPlane {
    /// The plane's first byte, from the dma-buf's.
    pub offset: u64,
    /// The bytes from one of its rows to the next.
    pub bytes_per_row: u64,
}

/// What a decode asks of its target ([`TargetFor`]): the picture's format and coded size, which
/// the target holds from each plane's first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetShape {
    /// The picture's format.
    pub format: TargetFormat,
    /// The coded picture's width and height in luma samples: every row the hardware writes.
    pub coded: (u32, u32),
}

/// How a target's planes lay their samples out in its dma-buf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetTiling {
    /// Each plane's rows one after another, its pitch apart (`DRM_FORMAT_MOD_LINEAR`).
    Linear,
    /// Intel's Y tiles (`I915_FORMAT_MOD_Y_TILED`, module docs): each plane in tiles of 4 KiB,
    /// 128 bytes by 32 rows, its pitch over 128 of them to a row of tiles; a tile holds 8 columns
    /// of 16 bytes by 32 rows, one after another, each column's rows 16 bytes apart.
    IntelY,
    /// Intel's Tile4 (`I915_FORMAT_MOD_4_TILED`), which GPUs since Xe-HP have in the Y tiles'
    /// place: tiles as large and as wide as those, each holding blocks of 64 bytes by 8 rows, two
    /// to a row of blocks; a block holds pieces of 16 bytes by 4 rows, four to a row of pieces,
    /// each piece's rows 16 bytes apart.
    IntelTile4,
}

impl TargetTiling {
    /// The tiling a DRM format modifier names, where it is one of these.
    pub fn of_modifier(modifier: u64) -> Option<TargetTiling> {
        match modifier {
            ffi::DRM_FORMAT_MOD_LINEAR => Some(TargetTiling::Linear),
            ffi::I915_FORMAT_MOD_Y_TILED => Some(TargetTiling::IntelY),
            ffi::I915_FORMAT_MOD_4_TILED => Some(TargetTiling::IntelTile4),
            _ => None,
        }
    }

    /// The DRM format modifier that names it.
    #[cfg(unix)]
    fn modifier(self) -> u64 {
        match self {
            TargetTiling::Linear => ffi::DRM_FORMAT_MOD_LINEAR,
            TargetTiling::IntelY => ffi::I915_FORMAT_MOD_Y_TILED,
            TargetTiling::IntelTile4 => ffi::I915_FORMAT_MOD_4_TILED,
        }
    }

    /// Where byte `x` of row `y` of a plane laid out so lies, from the plane's first byte, its
    /// rows `pitch` bytes apart: a whole number of tiles in Intel's Y tiles and Tile4.
    pub fn byte_at(self, pitch: u64, x: u64, y: u64) -> u64 {
        match self {
            TargetTiling::Linear => y * pitch + x,
            TargetTiling::IntelY => {
                let tile = (y / Y_TILE_ROWS) * (pitch / Y_TILE_WIDTH) + x / Y_TILE_WIDTH;
                let column = (x % Y_TILE_WIDTH) / Y_COLUMN_WIDTH;
                tile * Y_TILE_BYTES
                    + column * Y_COLUMN_WIDTH * Y_TILE_ROWS
                    + (y % Y_TILE_ROWS) * Y_COLUMN_WIDTH
                    + x % Y_COLUMN_WIDTH
            }
            TargetTiling::IntelTile4 => {
                let tile = (y / Y_TILE_ROWS) * (pitch / Y_TILE_WIDTH) + x / Y_TILE_WIDTH;
                let block = (y % Y_TILE_ROWS) / 8 * 2 + (x % Y_TILE_WIDTH) / 64;
                let piece = (y % 8) / 4 * 4 + (x % 64) / 16;
                tile * Y_TILE_BYTES + block * 512 + piece * 64 + (y % 4) * 16 + x % 16
            }
        }
    }
}

/// A Y tile's width in bytes ([`TargetTiling::IntelY`]), and a tile's in Tile4, whose rows and
/// bytes are a Y tile's too.
pub(crate) const Y_TILE_WIDTH: u64 = 128;
/// A Y tile's rows.
pub(crate) const Y_TILE_ROWS: u64 = 32;
/// A Y tile's bytes.
const Y_TILE_BYTES: u64 = Y_TILE_WIDTH * Y_TILE_ROWS;
/// The bytes of a column of a Y tile's rows.
const Y_COLUMN_WIDTH: u64 = 16;

/// A target for a decode's picture, made as the picture's storage is: asked once, with the
/// picture's shape and whether a later picture may predict from it (its [`PictureRole`]), as the
/// decoder makes the decode's picture; `None` where the caller has none for it, and the picture
/// is decoded into a surface of the decoder's own. A target of another shape is not used, as if
/// `None` were answered.
pub type TargetFor = Box<dyn FnOnce(TargetShape, PictureRole) -> Option<Target> + Send>;

/// The height a target of a picture `height` rows tall, its planes at `luma` and `chroma`, is
/// imported as (module docs): the least even height, from the picture's, at which the planes as
/// declared, the luma plane's rows and the chroma plane's half as many, span as many bytes as lie
/// from the luma plane's first byte to the end of the chroma plane's rows of the picture. Where
/// the chroma plane lies right after the luma's rows, that is the picture's height made even.
/// The planes' offsets and pitches are each below 4 GiB.
fn declared_rows(height: u32, luma: TargetPlane, chroma: TargetPlane) -> u64 {
    let even = u64::from(height.next_multiple_of(2));
    let chroma_end = chroma.offset + chroma.bytes_per_row * u64::from(height.div_ceil(2));
    let reach = chroma_end.saturating_sub(luma.offset);
    let spanned = luma.bytes_per_row * even + chroma.bytes_per_row * (even / 2);
    // Each two rows more declare two of the luma plane's and one of the chroma's.
    let per_two = 2 * luma.bytes_per_row + chroma.bytes_per_row;
    even + 2 * reach.saturating_sub(spanned).div_ceil(per_two)
}

/// A render target over memory of the caller's (module docs), shared by the decoder's pictures
/// that are decoded into it.
#[derive(Clone)]
pub struct Target(Arc<Imported>);

struct Imported {
    display: Display,
    id: ffi::VASurfaceID,
    shape: TargetShape,
    /// The memory's descriptor, held for the surface's life.
    #[cfg(unix)]
    _dma_buf: OwnedFd,
    /// What the caller gave to keep while the surface lives.
    _keep: Box<dyn Send + Sync>,
}

impl Drop for Imported {
    fn drop(&mut self) {
        let mut id = self.id;
        // SAFETY: made by vaCreateSurfaces on this display, and no picture names it any more:
        // each holds the target. Destroyed once, here, behind every call on it.
        self.display.release(move |raw| unsafe {
            ffi::vaDestroySurfaces(raw, &raw mut id, 1);
        });
    }
}

impl std::fmt::Debug for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Target")
            .field("id", &self.0.id)
            .field("shape", &self.0.shape)
            .finish_non_exhaustive()
    }
}

impl Target {
    /// `dma_buf`, of `size` bytes, imported on `display` as a linear surface of `shape` whose
    /// planes lie at `luma` and `chroma`, keeping `keep` while the surface lives. `Err` where the
    /// driver refuses the import, or the layout does not fit the dma-buf: a plane whose rows do not
    /// hold the coded picture's samples, whose rows run past the dma-buf, or which overlaps the
    /// other. A format of one plane ([`TargetFormat::planes`]) takes `luma` alone, and `chroma` is
    /// not read. Unix's alone: Windows makes no dma-buf.
    #[cfg(unix)]
    pub fn import(
        display: &Display,
        dma_buf: BorrowedFd<'_>,
        size: u64,
        shape: TargetShape,
        [luma, chroma]: [TargetPlane; 2],
        keep: Box<dyn Send + Sync>,
    ) -> Result<Target, Error> {
        let (width, height) = shape.coded;
        let row = u64::from(width).saturating_mul(shape.format.bytes_per_pixel());
        let end = |plane: TargetPlane, rows: u64| {
            (plane.bytes_per_row >= row)
                .then(|| {
                    plane
                        .bytes_per_row
                        .checked_mul(rows.checked_sub(1)?)?
                        .checked_add(row)?
                        .checked_add(plane.offset)
                })
                .flatten()
        };
        let one_plane = shape.format.planes() == 1;
        // A format of one plane: its chroma plane as its luma's, which overlaps nothing else.
        let chroma = if one_plane { luma } else { chroma };
        let luma_end = end(luma, u64::from(height));
        let chroma_end = end(chroma, u64::from(height.div_ceil(2)));
        let fits = match (luma_end, chroma_end) {
            (Some(luma_end), _) if one_plane => luma_end <= size,
            (Some(luma_end), Some(chroma_end)) => {
                luma_end <= size
                    && chroma_end <= size
                    && (luma_end <= chroma.offset || chroma_end <= luma.offset)
            }
            _ => false,
        };
        let fields = (
            u32::try_from(size),
            u32::try_from(luma.offset),
            u32::try_from(chroma.offset),
            u32::try_from(luma.bytes_per_row),
            u32::try_from(chroma.bytes_per_row),
        );
        let (Ok(object_size), Ok(luma_at), Ok(chroma_at), Ok(luma_pitch), Ok(chroma_pitch)) =
            fields
        else {
            return Err(Error::Unsupported("a target past 4 GiB".into()));
        };
        if !fits || width == 0 || height == 0 {
            return Err(Error::Unsupported(format!(
                "a target of {width}x{height} {:?} whose planes do not fit its {size} bytes: \
                 {luma:?}, {chroma:?}",
                shape.format
            )));
        }
        let rows = if one_plane {
            u64::from(height)
        } else {
            declared_rows(height, luma, chroma)
        };
        let declared_end = (luma.offset + luma.bytes_per_row * rows)
            .max(chroma.offset + chroma.bytes_per_row * (rows / 2));
        let (Ok(rows), true) = (u32::try_from(rows), declared_end <= size) else {
            return Err(Error::Unsupported(format!(
                "a target of {width}x{height} {:?} whose planes, declared {rows} rows tall to span \
                 its chroma plane, run past its {size} bytes: {luma:?}, {chroma:?}",
                shape.format
            )));
        };
        create(
            display,
            dma_buf,
            shape,
            Laid {
                object_size,
                offsets: [luma_at, chroma_at],
                pitches: [luma_pitch, chroma_pitch],
                rows,
                modifier: ffi::DRM_FORMAT_MOD_LINEAR,
            },
            keep,
        )
    }

    /// `dma_buf`, of `size` bytes, imported on `display` as a surface of `shape` whose planes lie
    /// at `luma` and `chroma` as `tiling` lays them out, keeping `keep` while the surface lives:
    /// [`Self::import`]'s, linear, or in Intel's Y tiles or Tile4 as that driver lays out a surface
    /// of its own (module docs, "Intel's Y tiles"). `Err` where the driver refuses the import, or the
    /// layout does not fit the dma-buf or the tiling.
    #[cfg(unix)]
    pub fn import_as(
        display: &Display,
        dma_buf: BorrowedFd<'_>,
        size: u64,
        shape: TargetShape,
        [luma, chroma]: [TargetPlane; 2],
        tiling: TargetTiling,
        keep: Box<dyn Send + Sync>,
    ) -> Result<Target, Error> {
        if tiling == TargetTiling::Linear {
            return Self::import(display, dma_buf, size, shape, [luma, chroma], keep);
        }
        let Some(laid) = tiled(tiling, size, shape, luma, chroma) else {
            let (width, height) = shape.coded;
            return Err(Error::Unsupported(format!(
                "a target of {width}x{height} {:?} in {tiling:?} whose planes do not fit its {size} \
                 bytes or the tiles: {luma:?}, {chroma:?}",
                shape.format
            )));
        };
        create(display, dma_buf, shape, laid, keep)
    }

    /// The shape it was imported as.
    pub fn shape(&self) -> TargetShape {
        self.0.shape
    }

    /// Whether a decoder or a frame still holds it: a picture decoded into it that is a
    /// reference, or one not yet let go of. Such a target is not handed a decode again (module
    /// docs).
    pub fn is_held(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    pub(crate) fn id(&self) -> ffi::VASurfaceID {
        self.0.id
    }

    /// Whether it was imported on `display`.
    pub(crate) fn is_on(&self, display: &Display) -> bool {
        self.0.display.is_same(display)
    }
}

/// How an import of `shape` in the tiles of `tiling`, Intel's Y tiles or Tile4, over `size` bytes
/// declares its planes at `luma` and `chroma` (module docs, "Intel's Y tiles"): the surface as
/// tall as the luma plane's rows to the chroma plane's. `None` where the planes do not fit the
/// tiles or the dma-buf: pitches that differ or are not a whole number of tiles wide, narrower
/// than the coded row, a luma plane not at a tile's first byte, a chroma plane not a whole number
/// of rows of tiles after it or fewer rows than the coded height, or a chroma plane whose rows of
/// tiles end past `size`. A format of one plane is declared as tall as the coded height, its
/// plane's rows of tiles within `size`, and `chroma` is not read.
#[cfg(unix)]
fn tiled(
    tiling: TargetTiling,
    size: u64,
    shape: TargetShape,
    luma: TargetPlane,
    chroma: TargetPlane,
) -> Option<Laid> {
    let (width, height) = shape.coded;
    let row = u64::from(width).checked_mul(shape.format.bytes_per_pixel())?;
    if shape.format.planes() == 1 {
        let pitch = luma.bytes_per_row;
        let rows = u64::from(height).next_multiple_of(Y_TILE_ROWS);
        let end = luma.offset.checked_add(pitch.checked_mul(rows)?)?;
        let fits = width != 0
            && height != 0
            && pitch >= row
            && pitch.is_multiple_of(Y_TILE_WIDTH)
            && luma.offset.is_multiple_of(Y_TILE_BYTES)
            && end <= size;
        return fits.then_some(Laid {
            object_size: u32::try_from(size).ok()?,
            offsets: [u32::try_from(luma.offset).ok()?, 0],
            pitches: [u32::try_from(pitch).ok()?, 0],
            rows: height,
            modifier: tiling.modifier(),
        });
    }
    let pitch = luma.bytes_per_row;
    let span = chroma.offset.checked_sub(luma.offset)?;
    let fits = width != 0
        && height != 0
        && chroma.bytes_per_row == pitch
        && pitch >= row
        && pitch.is_multiple_of(Y_TILE_WIDTH)
        && luma.offset.is_multiple_of(Y_TILE_BYTES)
        && span.is_multiple_of(pitch * Y_TILE_ROWS);
    if !fits {
        return None;
    }
    let rows = span / pitch;
    let chroma_rows = (rows / 2).next_multiple_of(Y_TILE_ROWS);
    let chroma_end = chroma.offset.checked_add(pitch.checked_mul(chroma_rows)?)?;
    if rows < u64::from(height) || chroma_end > size {
        return None;
    }
    Some(Laid {
        object_size: u32::try_from(size).ok()?,
        offsets: [
            u32::try_from(luma.offset).ok()?,
            u32::try_from(chroma.offset).ok()?,
        ],
        pitches: [u32::try_from(pitch).ok()?; 2],
        rows: u32::try_from(rows).ok()?,
        modifier: tiling.modifier(),
    })
}

/// A target's planes as its import declares them: its dma-buf's bytes, each plane's first byte
/// and pitch, the surface's height, and the dma-buf's DRM format modifier.
#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
struct Laid {
    object_size: u32,
    offsets: [u32; 2],
    pitches: [u32; 2],
    rows: u32,
    modifier: u64,
}

/// The surface of `shape` over `dma_buf` laid out as `laid` says (`Target::import`), keeping
/// `keep` while it lives; `Err` where the driver refuses it.
#[cfg(unix)]
fn create(
    display: &Display,
    dma_buf: BorrowedFd<'_>,
    shape: TargetShape,
    laid: Laid,
    keep: Box<dyn Send + Sync>,
) -> Result<Target, Error> {
    let format = shape.format.surface();
    let planes = [
        (laid.offsets[0], laid.pitches[0]),
        (laid.offsets[1], laid.pitches[1]),
    ];
    let import = Import {
        fourcc: format.fourcc(),
        rt_format: format.rt_format(),
        drm_format: match shape.format {
            TargetFormat::Nv12 => ffi::DRM_FORMAT_NV12,
            TargetFormat::P010 => ffi::DRM_FORMAT_P010,
            TargetFormat::Y210 => ffi::DRM_FORMAT_Y210,
            TargetFormat::Xyuv => ffi::DRM_FORMAT_XYUV8888,
            TargetFormat::Y410 => ffi::DRM_FORMAT_Y410,
        },
        size: (shape.coded.0, laid.rows),
        fd: dma_buf.as_raw_fd(),
        bytes: laid.object_size,
        modifier: laid.modifier,
        planes: &planes[..shape.format.planes()],
    };
    // The surface's own descriptor, which it holds while it lives.
    let dma_buf = dma_buf
        .try_clone_to_owned()
        .map_err(|e| Error::Unsupported(format!("a target's dma-buf not duplicated: {e}")))?;
    let (status, id) = import.create(display)?;
    check(
        "vaCreateSurfaces (a target over the caller's memory)",
        status,
    )?;
    Ok(Target(Arc::new(Imported {
        display: display.clone_ref(),
        id,
        shape,
        _dma_buf: dma_buf,
        _keep: keep,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(offset: u64, bytes_per_row: u64) -> TargetPlane {
        TargetPlane {
            offset,
            bytes_per_row,
        }
    }

    #[cfg(unix)]
    fn shape(format: TargetFormat, width: u32, height: u32) -> TargetShape {
        TargetShape {
            format,
            coded: (width, height),
        }
    }

    /// [`tiled`] in Intel's Y tiles; Tile4's answer is the same but for its modifier.
    #[cfg(unix)]
    fn y_tiled(
        size: u64,
        shape: TargetShape,
        luma: TargetPlane,
        chroma: TargetPlane,
    ) -> Option<Laid> {
        let laid = tiled(TargetTiling::IntelY, size, shape, luma, chroma);
        let tile4 = tiled(TargetTiling::IntelTile4, size, shape, luma, chroma);
        let as_y = tile4.map(|l| {
            assert_eq!(l.modifier, 0x0100_0000_0000_0009);
            Laid {
                modifier: ffi::I915_FORMAT_MOD_Y_TILED,
                ..l
            }
        });
        assert_eq!(as_y, laid);
        laid
    }

    #[cfg(unix)]
    #[test]
    fn a_y_tiled_import_declares_ihds_own_input_layouts() {
        // iHD's own encoder inputs (module docs): the pitch, the chroma plane's first byte and the
        // object's bytes it exported, and the rows to the chroma plane; HEVC's coded height is not
        // rounded up to 16 rows.
        for (format, width, height, pitch, chroma_at, size, rows) in [
            (TargetFormat::Nv12, 320, 192, 384, 73728, 122880, 192),
            (TargetFormat::Nv12, 336, 208, 384, 86016, 135168, 224),
            (TargetFormat::Nv12, 640, 368, 640, 245760, 368640, 384),
            (TargetFormat::Nv12, 640, 360, 640, 245760, 368640, 384),
            (TargetFormat::Nv12, 1280, 720, 1280, 942080, 1433600, 736),
            (TargetFormat::Nv12, 1920, 1088, 1920, 2088960, 3194880, 1088),
            (TargetFormat::P010, 320, 192, 640, 122880, 204800, 192),
            (TargetFormat::P010, 336, 208, 768, 172032, 270336, 224),
            (TargetFormat::P010, 1920, 1080, 3840, 4177920, 6389760, 1088),
        ] {
            let laid = y_tiled(
                size,
                shape(format, width, height),
                plane(0, pitch),
                plane(chroma_at, pitch),
            );
            assert_eq!(
                laid,
                Some(Laid {
                    object_size: u32::try_from(size).unwrap(),
                    offsets: [0, u32::try_from(chroma_at).unwrap()],
                    pitches: [u32::try_from(pitch).unwrap(); 2],
                    rows,
                    modifier: ffi::I915_FORMAT_MOD_Y_TILED,
                }),
                "{format:?} {width}x{height}"
            );
        }
    }

    /// A Y210 input in Y tiles is one plane, declared as tall as its coded height, its rows of
    /// tiles within the dma-buf; its pitch a whole number of tiles wide and at least the coded
    /// row's 4 bytes a pixel.
    #[cfg(unix)]
    #[test]
    fn a_y_tiled_y210_import_is_one_plane_of_its_coded_rows() {
        let y210 = shape(TargetFormat::Y210, 1920, 1080);
        // 1088 rows of tiles of 7680 bytes.
        let laid = y_tiled(8_355_840, y210, plane(0, 7680), plane(0, 0));
        assert_eq!(
            laid,
            Some(Laid {
                object_size: 8_355_840,
                offsets: [0, 0],
                pitches: [7680, 0],
                rows: 1080,
                modifier: ffi::I915_FORMAT_MOD_Y_TILED,
            })
        );
        assert_eq!(y_tiled(8_355_839, y210, plane(0, 7680), plane(0, 0)), None);
        // Narrower than the row, not whole tiles wide, or not from a tile's first byte.
        assert_eq!(y_tiled(1 << 24, y210, plane(0, 7552), plane(0, 0)), None);
        assert_eq!(y_tiled(1 << 24, y210, plane(0, 7700), plane(0, 0)), None);
        assert_eq!(y_tiled(1 << 24, y210, plane(128, 7680), plane(0, 0)), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_y_tiled_import_is_refused_where_its_planes_do_not_fit_the_tiles_or_the_dma_buf() {
        let nv12 = shape(TargetFormat::Nv12, 320, 192);
        let fits = |size, luma, chroma| y_tiled(size, nv12, luma, chroma).is_some();
        // 384-byte rows, the chroma plane 192 rows on, its 96 rows of tiles in 110592 bytes.
        assert!(fits(110592, plane(0, 384), plane(73728, 384)));
        assert!(fits(
            4096 + 110592,
            plane(4096, 384),
            plane(4096 + 73728, 384)
        ));
        // Its rows of tiles end past the dma-buf.
        assert!(!fits(110591, plane(0, 384), plane(73728, 384)));
        // A pitch not a whole number of tiles wide, or narrower than the coded row.
        assert!(!fits(1 << 20, plane(0, 320), plane(320 * 192, 320)));
        assert!(!fits(1 << 20, plane(0, 256), plane(256 * 192, 256)));
        // Pitches that differ.
        assert!(!fits(1 << 20, plane(0, 384), plane(73728, 512)));
        // A luma plane not at a tile's first byte.
        assert!(!fits(1 << 20, plane(256, 384), plane(256 + 73728, 384)));
        // A chroma plane not a whole number of rows of tiles on, or before the coded height.
        assert!(!fits(1 << 20, plane(0, 384), plane(384 * 200, 384)));
        assert!(!fits(1 << 20, plane(0, 384), plane(384 * 160, 384)));
        assert!(!fits(1 << 20, plane(73728, 384), plane(0, 384)));
        // A P010 row is twice the samples' bytes.
        let p010 = shape(TargetFormat::P010, 320, 192);
        assert!(y_tiled(1 << 20, p010, plane(0, 384), plane(73728, 384)).is_none());
        assert!(y_tiled(1 << 20, p010, plane(0, 640), plane(122880, 640)).is_some());
    }

    #[test]
    fn a_y_tile_holds_columns_of_16_bytes_by_32_rows_one_after_another() {
        let y = TargetTiling::IntelY;
        assert_eq!(y.byte_at(384, 0, 0), 0);
        assert_eq!(y.byte_at(384, 15, 0), 15);
        assert_eq!(y.byte_at(384, 0, 1), 16);
        assert_eq!(y.byte_at(384, 0, 31), 31 * 16);
        assert_eq!(y.byte_at(384, 16, 0), 512);
        assert_eq!(y.byte_at(384, 127, 31), 4095);
        assert_eq!(y.byte_at(384, 128, 0), 4096);
        assert_eq!(y.byte_at(384, 0, 32), 3 * 4096);
        assert_eq!(y.byte_at(384, 383, 63), 6 * 4096 - 1);
        // Every byte of a plane of 3 by 2 tiles has a place of its own in its 24 KiB.
        let mut seen = vec![false; 384 * 64];
        for row in 0..64 {
            for x in 0..384 {
                let at = usize::try_from(y.byte_at(384, x, row)).unwrap();
                assert!(!seen[at], "{x}, {row} at {at} twice");
                seen[at] = true;
            }
        }
        assert_eq!(TargetTiling::Linear.byte_at(384, 5, 2), 773);
    }

    /// Where a tile of Tile4 puts each of its 64 cache lines of 16 bytes by 4 rows, as Intel's
    /// public diagram of the tile has them, 8 across and 8 down, and a byte in its cache line, row
    /// by row: the layout by a table, where `byte_at` computes it.
    fn tile4_by_the_diagram(pitch: u64, x: u64, y: u64) -> u64 {
        const LINES: [[u64; 8]; 8] = [
            [0x000, 0x040, 0x080, 0x0c0, 0x200, 0x240, 0x280, 0x2c0],
            [0x100, 0x140, 0x180, 0x1c0, 0x300, 0x340, 0x380, 0x3c0],
            [0x400, 0x440, 0x480, 0x4c0, 0x600, 0x640, 0x680, 0x6c0],
            [0x500, 0x540, 0x580, 0x5c0, 0x700, 0x740, 0x780, 0x7c0],
            [0x800, 0x840, 0x880, 0x8c0, 0xa00, 0xa40, 0xa80, 0xac0],
            [0x900, 0x940, 0x980, 0x9c0, 0xb00, 0xb40, 0xb80, 0xbc0],
            [0xc00, 0xc40, 0xc80, 0xcc0, 0xe00, 0xe40, 0xe80, 0xec0],
            [0xd00, 0xd40, 0xd80, 0xdc0, 0xf00, 0xf40, 0xf80, 0xfc0],
        ];
        // A row of tiles is as many bytes as its 32 rows.
        let tile = (y >> 5) * 32 * pitch + ((x >> 7) << 12);
        let line = LINES[(y as usize >> 2) & 7][(x as usize >> 4) & 7];
        tile + line + ((y & 3) << 4) + (x & 15)
    }

    /// Every byte of a plane of 3 by 2 tiles in Tile4 lies where the diagram has it, each in a
    /// place of its own.
    #[test]
    fn a_tile4_byte_lies_where_intels_diagram_has_it() {
        let tile4 = TargetTiling::IntelTile4;
        let mut seen = vec![false; 384 * 64];
        for row in 0..64 {
            for x in 0..384 {
                let at = tile4.byte_at(384, x, row);
                assert_eq!(at, tile4_by_the_diagram(384, x, row), "{x}, {row}");
                let at = usize::try_from(at).unwrap();
                assert!(!seen[at], "{x}, {row} at {at} twice");
                seen[at] = true;
            }
        }
    }

    #[test]
    fn the_modifiers_name_their_tilings() {
        assert_eq!(TargetTiling::of_modifier(0), Some(TargetTiling::Linear));
        assert_eq!(
            TargetTiling::of_modifier(0x0100_0000_0000_0002),
            Some(TargetTiling::IntelY)
        );
        assert_eq!(
            TargetTiling::of_modifier(0x0100_0000_0000_0009),
            Some(TargetTiling::IntelTile4)
        );
        // AMD's 64 KiB swizzle, as radeonsi gives its own inputs, and Intel's Tile4 compressed as
        // Meteor Lake, Lunar Lake and Battlemage do it.
        assert_eq!(TargetTiling::of_modifier(0x0200_0000_1040_1b04), None);
        for compressed in [14, 15, 16, 17] {
            assert_eq!(TargetTiling::of_modifier((1 << 56) | compressed), None);
        }
    }

    #[test]
    fn a_target_is_declared_as_tall_as_its_planes_need_to_span_its_chroma_rows() {
        // The shapes measured on radeonsi (module docs): 240x144 NV12 at 256-byte rows, the luma
        // plane 256 bytes in; the least height that was written whole at each gap.
        let luma = plane(256, 256);
        let after_luma = 256 + 256 * 144;
        assert_eq!(declared_rows(144, luma, plane(after_luma, 256)), 144);
        assert_eq!(declared_rows(144, luma, plane(after_luma + 256, 256)), 146);
        assert_eq!(declared_rows(144, luma, plane(after_luma + 512, 256)), 146);
        assert_eq!(declared_rows(144, luma, plane(after_luma + 4096, 256)), 156);
        // P010 of 240x136 at 512-byte rows, the chroma 256 bytes past the luma's rows.
        let luma = plane(256, 512);
        assert_eq!(
            declared_rows(136, luma, plane(256 + 512 * 136 + 256, 512)),
            138
        );
        // An odd height is made even; a chroma plane before the luma takes the picture's height.
        assert_eq!(declared_rows(9, plane(0, 64), plane(64 * 10, 64)), 10);
        assert_eq!(declared_rows(16, plane(4096, 64), plane(0, 64)), 16);
    }

    #[test]
    fn the_declared_planes_span_the_chroma_rows_and_no_two_rows_fewer_do() {
        for (height, pitch, gap) in [
            (144u32, 256u64, 0u64),
            (144, 256, 256),
            (136, 512, 4096),
            (1088, 1920, 4096),
            (2160, 7680, 4096),
            (1080, 1376, 3104),
        ] {
            let luma = plane(256, pitch);
            let chroma = plane(256 + pitch * u64::from(height) + gap, pitch);
            let rows = declared_rows(height, luma, chroma);
            let reach = chroma.offset + pitch * u64::from(height.div_ceil(2)) - luma.offset;
            let span = |rows: u64| pitch * rows + pitch * (rows / 2);
            assert_eq!(rows % 2, 0);
            assert!(span(rows) >= reach, "{height} {pitch} {gap}");
            assert!(
                rows == u64::from(height) || span(rows - 2) < reach,
                "{height} {pitch} {gap}"
            );
        }
    }
}
