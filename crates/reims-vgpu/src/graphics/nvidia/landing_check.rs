//! Whether the platform's device reads right what CUDA writes into the memory it exports
//! ([`check`]), asked once, before the first cache the video may write, and by a bug report.
//!
//! **What it is for.** On NVIDIA's Linux driver 580.196.07 it does not: the exported memory is
//! compressed, a block that compresses is stored so by CUDA's copy, and a linear image over the
//! memory reads the stored bytes as texels, where CUDA reads its own bytes back (**measured** by a
//! user on an RTX 4060 Laptop GPU, metal2vulkan's pull request 127). A picture then shows green
//! and black runs of 256 bytes wherever it is smooth, as issue 184's pictures from an RTX 5060
//! Laptop GPU at 580.178.04 do. A driver's version says nothing sure of it, so the arm asks the
//! memory.
//!
//! **How.** Each of [`SHAPES`] in both of the forms a device cache takes: a surface of the
//! platform's with its two planes, made as a cache's is (`surface_cache::exported`), whichever form
//! the platform makes it in, and an exportable buffer as a cache's own. CUDA writes both by the
//! copy a picture lands by, from its own device memory
//! ([`reims_vgpu_video::nvidia::copy_and_read_back`]), bytes that compress well and bytes that do
//! not ([`word`]), and is asked what it reads there; then the platform is told of the write and
//! copies each plane out of its image, and out of the buffer, and the CPU compares.
//!
//! **What follows** ([`Reads::imports`]): where every read is right, pictures land in the caches'
//! surfaces, as they did before the check. Where the images alone are wrong, the caches keep no
//! surface: each picture lands in its cache's buffer, which the platform copies into the guest's
//! textures. Where the buffer is wrong too, or the check did not run, CUDA is given no memory of
//! the device's: each picture goes through host memory, which the driver does not compress
//! (`super::super::video_host`'s staging pages).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::nvidia::{CheckPlane, Gpu, ImportedBuffer, copy_and_read_back};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, ExportedSurface, SurfaceHandle};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize, NsRange};

use super::{NAME, import, import_exported};
use crate::graphics::decode::{CacheImports, video_planes, video_surface};
use crate::graphics::video_blit::blits;
use crate::graphics::video_host::queue_in;
use crate::graphics::video_pass::exportable;

/// The code of a check that found the platform's images over exported memory to read other bytes
/// than CUDA wrote (the module docs): counted once a device's video.
const IMAGE_MISREAD_CODE: &str = "video-export-image-misread";

/// The code of a check that found the platform's buffer over exported memory, or CUDA itself, to
/// read other bytes than CUDA wrote: counted once a device's video.
const BUFFER_MISREAD_CODE: &str = "video-export-buffer-misread";

/// The target of the check's line, which reims-ctl has logged with a VM's logs off too
/// (`LOGS_OFF` in its `qemu.rs`): with it, a log says of any NVIDIA host whether its pictures are
/// read right.
const LOG_TARGET: &str = "reims_vgpu::graphics::nvidia::landing_check";

/// A surface the check writes: a 4:2:0 picture's two planes.
struct Shape {
    /// The log's word for it.
    name: &'static str,
    /// The bytes of a luma sample.
    sample: u64,
    width: u64,
    height: u64,
    /// The luma rows written and compared, from the first; half as many chroma rows.
    rows: u64,
}

/// A HEIC image's tile whole, the smallest of issue 184's damaged pictures, and the first rows of
/// a 4K 10-bit picture, whose memory is as large as a cache's gets.
const SHAPES: [Shape; 2] = [
    Shape {
        name: "512x512 NV12",
        sample: 1,
        width: 512,
        height: 512,
        rows: 512,
    },
    Shape {
        name: "3840x2160 P010",
        sample: 2,
        width: 3840,
        height: 2160,
        rows: 64,
    },
];

/// The kinds of bytes a plane holds, a band of its rows each ([`word`]).
const BANDS: u64 = 4;

/// The 16-bit word at `x` of row `y`, in the plane's band `band`: one value, blocks of one value,
/// a slow gradient, or noise, which no memory compresses.
fn word(band: u64, x: u64, y: u64) -> u16 {
    let v = match band {
        0 => 0x5a5a,
        1 => 0x3c01 ^ (x / 32 * 31 + y / 8 * 17),
        2 => 0x1234 + x / 16 + y,
        _ => {
            let v = (y << 24 ^ x ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (v ^ v >> 27).wrapping_mul(0x94d0_49bb_1331_11eb) >> 32
        }
    };
    let [low, high, ..] = v.to_le_bytes();
    u16::from_le_bytes([low, high])
}

/// The bytes of a plane of `rows` rows of `row_bytes`, one row after another.
fn pattern(row_bytes: u64, rows: u64) -> Vec<u8> {
    let band = |y| y * BANDS / rows.max(1);
    (0..rows)
        .flat_map(|y| (0..row_bytes / 2).flat_map(move |x| word(band(y), x, y).to_le_bytes()))
        .collect()
}

/// What a reader found of the bytes CUDA wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Read {
    /// Every one of them.
    Right,
    /// Others.
    Wrong(Wrong),
    /// Nothing: the platform makes no such memory.
    NotMade,
}

/// The first wrong word a reader found, and how many.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Wrong {
    /// The plane it lies in: its shape's name, and 0 for the luma or 1 for the chroma.
    pub(crate) plane: (&'static str, usize),
    /// Its row, and its place there in 16-bit words.
    pub(crate) row: u64,
    pub(crate) word: u64,
    pub(crate) expected: u16,
    pub(crate) got: u16,
    /// How many of the plane's words are wrong, and how many it has.
    pub(crate) wrong: u64,
    pub(crate) of: u64,
}

impl fmt::Display for Read {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Right => f.write_str("right"),
            Self::NotMade => f.write_str("not made"),
            Self::Wrong(w) => write!(
                f,
                "wrong ({}, plane {}, row {}, word {}: expected {:#06x}, got {:#06x}; {} of {} \
                 words wrong)",
                w.plane.0, w.plane.1, w.row, w.word, w.expected, w.got, w.wrong, w.of
            ),
        }
    }
}

/// `got` against `want`, the bytes of the plane `plane` in rows of `row_bytes`.
fn compare(plane: (&'static str, usize), row_bytes: u64, want: &[u8], got: &[u8]) -> Read {
    if want == got {
        return Read::Right;
    }
    let words = |bytes: &[u8]| -> Vec<u16> {
        let (words, _) = bytes.as_chunks::<2>();
        words.iter().copied().map(u16::from_le_bytes).collect()
    };
    let (want, got) = (words(want), words(got));
    let mut wrong = (0u64..)
        .zip(want.iter().zip(&got))
        .filter(|(_, (w, g))| w != g);
    let across = (row_bytes / 2).max(1);
    let (at, expected, found) = match wrong.next() {
        Some((at, (&w, &g))) => (at, w, g),
        // Fewer bytes read than written.
        None => (u64::try_from(got.len()).unwrap_or(u64::MAX), 0, 0),
    };
    Read::Wrong(Wrong {
        plane,
        row: at / across,
        word: at % across,
        expected,
        got: found,
        wrong: 1 + u64::try_from(wrong.count()).unwrap_or(u64::MAX - 1),
        of: u64::try_from(want.len()).unwrap_or(u64::MAX),
    })
}

/// What each reader found, over every shape: the first that was wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reads {
    /// The platform's images over a surface's memory.
    pub(crate) image: Read,
    /// Its buffer over an exportable buffer's memory.
    pub(crate) buffer: Read,
    /// CUDA itself, of both.
    pub(crate) cuda: Read,
}

impl Reads {
    /// Whether a reader found other bytes than CUDA wrote.
    pub(crate) fn any_wrong(&self) -> bool {
        [&self.image, &self.buffer, &self.cuda]
            .into_iter()
            .any(|read| matches!(read, Read::Wrong(_)))
    }

    /// The caches CUDA may write into (the module docs).
    pub(crate) fn imports(&self) -> CacheImports {
        match (&self.image, &self.buffer, &self.cuda) {
            (Read::Right, Read::Right, Read::Right) => CacheImports::Surfaces,
            (_, Read::Right, Read::Right) => CacheImports::Buffers,
            _ => CacheImports::None,
        }
    }
}

/// A check's answer: what a log line and a bug report say of it.
#[derive(Clone, Debug)]
pub(crate) struct LandingCheck {
    pub(crate) reads: Reads,
    /// Whether the platform made every surface in place, its planes in the memory CUDA writes;
    /// `false` where it copies one into images of its own (`SurfaceMemory::in_place`).
    pub(crate) in_place: bool,
    /// How long the check took.
    pub(crate) took: Duration,
}

impl fmt::Display for LandingCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let form = match self.in_place {
            true => "in place",
            false => "copied by the platform",
        };
        let Reads {
            image,
            buffer,
            cuda,
        } = &self.reads;
        write!(
            f,
            "CUDA's writes into exported memory: a surface's images ({form}) {image}, a buffer \
             {buffer}, CUDA's own read {cuda}; pictures land {}, checked in {} µs",
            self.reads.imports(),
            self.took.as_micros()
        )
    }
}

/// One shape's memory, in both forms.
struct Made<P: Platform> {
    shape: &'static Shape,
    /// The surface with CUDA's import of it; `None` where the platform makes none.
    surface: Option<(ExportedSurface<P>, Arc<ImportedBuffer>)>,
    buffer: P::Buffer,
    import: Arc<ImportedBuffer>,
    /// The buffer's planes' first bytes, rows a row's bytes apart.
    starts: [u64; 2],
    /// Its planes' bytes.
    bytes: [Vec<u8>; 2],
}

impl Shape {
    fn row_bytes(&self) -> u64 {
        self.width * self.sample
    }

    /// The rows of the plane `plane` written.
    fn rows_of(&self, plane: usize) -> u64 {
        if plane == 0 { self.rows } else { self.rows / 2 }
    }

    fn make<P: Platform>(
        &'static self,
        device: &P::Device,
        gpu: &Arc<Gpu>,
    ) -> Result<Made<P>, String> {
        let half = (self.width / 2, self.height / 2);
        let planes = video_planes(self.sample, [(self.width, self.height), half])
            .ok_or_else(|| format!("no planes of {}", self.name))?;
        let surface =
            match device.new_exported_surface(&video_surface(SurfaceHandle::Opaque, &planes)) {
                Some(made) => {
                    let import = import_exported(made.memory.export()?, gpu)?;
                    Some((made, Arc::new(import)))
                }
                None => None,
            };
        let luma = self.row_bytes() * self.height;
        let buffer = exportable::<P>(device, luma + luma / 2, Some(0), SurfaceHandle::Opaque)?;
        let import = Arc::new(import::<P>(&buffer, gpu)?);
        Ok(Made {
            shape: self,
            surface,
            buffer,
            import,
            starts: [0, luma],
            bytes: [0, 1].map(|plane| pattern(self.row_bytes(), self.rows_of(plane))),
        })
    }
}

/// A plane of `bytes`, `shape`'s plane `plane`, at `offset` of `import`, its rows `pitch` apart.
fn check_plane<'a>(
    (shape, plane): (&Shape, usize),
    import: &'a Arc<ImportedBuffer>,
    (offset, pitch): (u64, u64),
    bytes: &'a [u8],
) -> Option<CheckPlane<'a>> {
    Some(CheckPlane {
        buffer: import,
        offset: usize::try_from(offset).ok()?,
        bytes_per_row: usize::try_from(pitch).ok()?,
        row_bytes: usize::try_from(shape.row_bytes()).ok()?,
        rows: u32::try_from(shape.rows_of(plane)).ok()?,
        bytes,
    })
}

/// Has CUDA write into memory `device` exports, on `gpu`, the device's own GPU with its context
/// open, and reads it back in each way a picture is read (the module docs). `Err` says why the check
/// did not run.
pub(crate) fn check<P: Platform>(
    device: &P::Device,
    gpu: &Arc<Gpu>,
    runtime: &Arc<dyn Runtime>,
) -> Result<LandingCheck, String> {
    let start = runtime.now();
    let mut made = Vec::with_capacity(SHAPES.len());
    for shape in &SHAPES {
        made.push(shape.make::<P>(device, gpu)?);
    }
    let mut queue = None;
    let queue = queue_in::<P>(&mut queue, device, "reims-vgpu.graphics-video-check")?;
    // Zeros of the check's own first: the platform's, of a new buffer, may come with its next
    // command buffer, after CUDA's write.
    blits::<P>(queue, "the check's zeros", |blits| {
        for m in &made {
            let range = NsRange::new(0, m.buffer.length());
            let fill = BlitCmd::FillBuffer {
                buffer: &m.buffer,
                range,
                value: 0,
            };
            blits.one("a fill", fill)?;
        }
        Ok(())
    })
    .map_err(|why| why.to_string())?;

    // The surfaces' planes first, then the buffers', each shape's luma then its chroma.
    let mut planes = Vec::new();
    for m in &made {
        let Some((surface, import)) = &m.surface else {
            continue;
        };
        for (n, laid) in surface.memory.layout().iter().take(2).enumerate() {
            let place = (laid.offset, laid.row_pitch);
            planes.extend(check_plane((m.shape, n), import, place, &m.bytes[n]));
        }
    }
    for m in &made {
        for (n, start) in m.starts.into_iter().enumerate() {
            let place = (start, m.shape.row_bytes());
            planes.extend(check_plane((m.shape, n), &m.import, place, &m.bytes[n]));
        }
    }
    let imports: Vec<Arc<ImportedBuffer>> = planes.iter().map(|p| Arc::clone(p.buffer)).collect();
    // SAFETY: each plane is another's memory or lies apart from it, in the check's own surfaces
    // and buffers, which no work of the platform's reaches until this returns; and the imports,
    // held until the GPU is done, keep the memory.
    let by_cuda = unsafe { copy_and_read_back(gpu, &planes, Box::new(imports)) }
        .map_err(|error| error.to_string())?;
    drop(planes);
    for m in &made {
        if let Some((surface, _)) = &m.surface {
            surface.memory.external_writes_done()?;
        }
        m.buffer.external_write_done()?;
    }

    // Each plane's place in the buffer the CPU reads, in the order of `by_cuda`.
    let mut ends = 0;
    let mut place = |m: &Made<P>, n: usize| {
        let at = ends;
        ends += m.shape.row_bytes() * m.shape.rows_of(n);
        at
    };
    let mut images = Vec::new();
    for m in made.iter().filter(|m| m.surface.is_some()) {
        images.extend([0, 1].map(|n| (m, n, place(m, n))));
    }
    let mut buffers = Vec::new();
    for m in &made {
        buffers.extend([0, 1].map(|n| (m, n, place(m, n))));
    }
    let to = (device.new_buffer_of_length(ends, 0))
        .filter(|b| !b.contents().is_null())
        .ok_or("no buffer for the CPU to read")?;
    blits::<P>(queue, "the check's reads", |blits| {
        for &(m, n, at) in &images {
            let Some((surface, _)) = &m.surface else {
                continue;
            };
            let (row_bytes, rows) = (m.shape.row_bytes(), m.shape.rows_of(n));
            let read = BlitCmd::CopyTextureToBuffer {
                source_texture: surface.planes.get(n),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(m.shape.width >> n, rows, 1),
                destination_buffer: Some(&to),
                destination_offset: at,
                destination_bytes_per_row: row_bytes,
                destination_bytes_per_image: row_bytes * rows,
                options: None,
            };
            blits.one("a plane's image", read)?;
        }
        for &(m, n, at) in &buffers {
            let read = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&m.buffer),
                source_offset: m.starts[n],
                destination_buffer: Some(&to),
                destination_offset: at,
                size: m.shape.row_bytes() * m.shape.rows_of(n),
            };
            blits.one("a buffer's plane", read)?;
        }
        Ok(())
    })
    .map_err(|why| why.to_string())?;
    let length = usize::try_from(ends).map_err(|_| "a check past the address space")?;
    // SAFETY: the buffer's `ends` host bytes, which the copies above, waited for, wrote whole, and
    // which nothing writes while this borrow lives.
    let read = unsafe { std::slice::from_raw_parts(to.contents().as_ptr::<u8>(), length) };

    let found = |of: &[(&Made<P>, usize, u64)]| {
        first_wrong(of.iter().map(|&(m, n, at)| {
            let want = &m.bytes[n];
            let at = usize::try_from(at).unwrap_or(usize::MAX);
            let got = read.get(at..).and_then(|b| b.get(..want.len()));
            let plane = (m.shape.name, n);
            compare(plane, m.shape.row_bytes(), want, got.unwrap_or_default())
        }))
    };
    let all_made = made.iter().all(|m| m.surface.is_some());
    let reads = Reads {
        image: match found(&images) {
            Read::Right if !all_made => Read::NotMade,
            read => read,
        },
        buffer: found(&buffers),
        cuda: first_wrong((images.iter().chain(&buffers)).zip(&by_cuda).map(
            |(&(m, n, _), got)| compare((m.shape.name, n), m.shape.row_bytes(), &m.bytes[n], got),
        )),
    };
    let in_place = (made.iter())
        .all(|m| (m.surface.as_ref()).is_some_and(|(surface, _)| surface.memory.in_place()));
    Ok(LandingCheck {
        reads,
        in_place,
        took: runtime.elapsed_since(start),
    })
}

/// Where the check's answer has pictures land, logged once a device's video, with the version of
/// the `driver` it ran on: at info ([`LOG_TARGET`]) where every read was right or the check did not
/// run, and at warn, counted, where one was wrong.
pub(super) fn landing_of(driver: &str, checked: &Result<LandingCheck, String>) -> CacheImports {
    let check = match checked {
        Ok(check) => check,
        Err(why) => {
            log::info!(
                target: LOG_TARGET,
                "hardware video: {NAME} on driver {driver}: pictures land in host memory, not in \
                 device caches: {why}"
            );
            return CacheImports::None;
        }
    };
    let Reads {
        image,
        buffer,
        cuda,
    } = &check.reads;
    let wrong = |read: &Read| matches!(read, Read::Wrong(_));
    let line = format_args!("hardware video: {NAME} on driver {driver}: {check}");
    if wrong(buffer) || wrong(cuda) {
        reims_vgpu_vulkan::counted_warn!(BUFFER_MISREAD_CODE, "{line}");
    } else if wrong(image) {
        reims_vgpu_vulkan::counted_warn!(IMAGE_MISREAD_CODE, "{line}");
    } else {
        log::info!(target: LOG_TARGET, "{line}");
    }
    check.reads.imports()
}

/// The first of `reads` that is not right.
fn first_wrong(reads: impl Iterator<Item = Read>) -> Read {
    { reads }
        .find(|read| *read != Read::Right)
        .unwrap_or(Read::Right)
}

#[cfg(test)]
mod tests;
