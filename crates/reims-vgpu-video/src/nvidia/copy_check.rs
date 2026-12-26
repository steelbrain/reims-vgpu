//! A picture's copy within the GPU, with known bytes in the picture's place
//! ([`copy_and_read_back`]), for the exporter of the memory to check that it reads what CUDA
//! wrote.
//!
//! NVIDIA's Linux driver 580.196.07 keeps memory a Vulkan device exported as an opaque file
//! descriptor compressed: a block of it that compresses, written by CUDA's copy from other device
//! memory, is stored compressed, and Vulkan reads the stored bytes as they lie, while CUDA reads
//! back what it wrote and a copy from host memory reads right through Vulkan too (**measured** by a
//! user on an RTX 4060 Laptop GPU, metal2vulkan's pull request 127). Whether a driver does so is
//! nothing CUDA or Vulkan answers, so the check writes as a picture lands
//! ([`crate::nvidia::AnnexBPicture::write_into_device`]) and the exporter reads.
//!
//! So the bytes go to device memory of CUDA's first (`cuMemAlloc`), as NVDEC's mapped picture is,
//! at a pitch that is a multiple of 256, and from there into the import by the decoder's own copy
//! (`nvdec::decoder::copy_plane`), then back from the import into host memory.

use std::any::Any;
use std::sync::Arc;

use crate::nvidia::cuda::ffi::{
    CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CUDA_MEMCPY2D, CUdeviceptr,
};
use crate::nvidia::cuda::{Gpu, Pinned, Stream};
use crate::nvidia::error::Error;
use crate::nvidia::external::ImportedBuffer;
use crate::nvidia::nvdec::decoder::{Destination, Memory, copy_plane};
use crate::nvidia::wait::{self, Unfinished};

/// What the source's pitch is a multiple of, as NVDEC's mapped pictures' is.
const SOURCE_PITCH: usize = 256;

/// What the log calls the check's copies.
const NAME: &str = "the check of its copies into exported memory";

/// A plane the check writes: `rows` rows of `row_bytes` of `buffer`, the first at `offset`,
/// `bytes_per_row` apart, which are to hold `bytes`, the rows one after another.
pub struct CheckPlane<'a> {
    /// The import the plane lies in.
    pub buffer: &'a Arc<ImportedBuffer>,
    /// The plane's first byte in it.
    pub offset: usize,
    /// Bytes from one of its rows to the next.
    pub bytes_per_row: usize,
    /// The bytes of one of its rows.
    pub row_bytes: usize,
    /// Its rows.
    pub rows: u32,
    /// What it is to hold: `rows` times `row_bytes` bytes.
    pub bytes: &'a [u8],
}

/// Device memory of CUDA's (`cuMemAlloc`), freed as it drops.
struct DeviceBytes {
    gpu: Arc<Gpu>,
    at: CUdeviceptr,
}

impl DeviceBytes {
    fn new(gpu: &Arc<Gpu>, len: usize) -> Result<Self, Error> {
        let cuda = gpu.cuda();
        let _current = gpu.push()?;
        let mut at: CUdeviceptr = 0;
        // SAFETY: the pointer is to a live CUdeviceptr; the GPU's context is current.
        cuda.check("cuMemAlloc", unsafe {
            (cuda.f.cuMemAlloc_v2)(&raw mut at, len)
        })?;
        Ok(Self {
            gpu: Arc::clone(gpu),
            at,
        })
    }
}

impl Drop for DeviceBytes {
    fn drop(&mut self) {
        let cuda = self.gpu.cuda();
        let Ok(_current) = self.gpu.push() else {
            log::warn!("device memory stays allocated: its GPU's context is not to be had");
            return;
        };
        // SAFETY: allocated by `new`, freed once, with no copy of it in flight: `Work` keeps it
        // while its stream runs one.
        let freed = unsafe { (cuda.f.cuMemFree_v2)(self.at) };
        if let Err(error) = cuda.check("cuMemFree", freed) {
            log::warn!(kind:% = error; "{error}");
        }
    }
}

/// The check's copies, with what they read and write. Kept past the deadline until the GPU is
/// done with them ([`wait::keep`]).
struct Work {
    /// Before the memory its copies use, so that it is destroyed first.
    stream: Stream,
    source: DeviceBytes,
    host: Pinned,
    _holds: Box<dyn Any + Send>,
}

impl Unfinished for Work {
    fn finished(&mut self) -> bool {
        // An error says nothing of the copies' writes.
        self.stream.is_done().unwrap_or(false)
    }
}

/// Writes each of `planes`' bytes into its import as a decoded picture's plane is written, by one
/// `cuMemcpy2DAsync` from device memory of CUDA's, waits for the copies, and answers what CUDA
/// reads of each plane then, its rows one after another. `hold` is let go of once the GPU is done
/// with the copies, which on an error may be after this returned.
///
/// # Safety
///
/// The planes' rows lie apart, and are the caller's for the GPU to write while `hold` lives:
/// nothing else reads or writes them until this returns, and the memory the buffers were imported
/// from stays allocated.
pub unsafe fn copy_and_read_back(
    gpu: &Arc<Gpu>,
    planes: &[CheckPlane<'_>],
    hold: Box<dyn Any + Send>,
) -> Result<Vec<Vec<u8>>, Error> {
    // Where each plane lies in the source and in the host's memory, and its pitch there.
    let mut places = Vec::with_capacity(planes.len());
    let mut total = 0usize;
    for plane in planes {
        let rows = usize::try_from(plane.rows).unwrap_or(usize::MAX);
        let end = (rows.checked_sub(1))
            .and_then(|before| before.checked_mul(plane.bytes_per_row))
            .and_then(|last| last.checked_add(plane.offset)?.checked_add(plane.row_bytes));
        if plane.row_bytes == 0
            || plane.row_bytes > plane.bytes_per_row
            || rows.checked_mul(plane.row_bytes) != Some(plane.bytes.len())
            || !end.is_some_and(|end| end <= plane.buffer.length())
        {
            return Err(Error::Unsupported(
                "a check's plane outside its buffer or unlike its bytes".into(),
            ));
        }
        let pitch = plane.row_bytes.next_multiple_of(SOURCE_PITCH);
        places.push((total, pitch, rows));
        total += pitch * rows;
    }
    let mut work = Work {
        stream: Stream::new(gpu)?,
        source: DeviceBytes::new(gpu, total)?,
        host: Pinned::new(gpu, total)?,
        _holds: hold,
    };
    let host = work.host.bytes_mut();
    for (plane, &(at, pitch, _)) in planes.iter().zip(&places) {
        let to = host.get_mut(at..).unwrap_or_default().chunks_mut(pitch);
        for (row, bytes) in to.zip(plane.bytes.chunks_exact(plane.row_bytes)) {
            row[..plane.row_bytes].copy_from_slice(bytes);
        }
    }
    // SAFETY: as the caller says of the planes, each checked against its import above.
    let queued = unsafe { queue_writes(gpu, &work, planes, &places, total) };
    let mut work = done(work)?;
    queued?;
    // What a read back leaves unwritten is no plane's bytes.
    work.host.bytes_mut().fill(!0);
    let queued = queue_reads(gpu, &mut work, planes, &places);
    let work = done(work)?;
    queued?;
    let read = work.host.bytes();
    let packed = |plane: &CheckPlane<'_>, &(at, pitch, rows): &(usize, usize, usize)| {
        (read.get(at..).unwrap_or_default().chunks(pitch).take(rows))
            .flat_map(|row| &row[..plane.row_bytes])
            .copied()
            .collect()
    };
    let each = planes.iter().zip(&places);
    Ok(each.map(|(plane, place)| packed(plane, place)).collect())
}

/// Queues on `work`'s stream the copy of its host memory's `total` bytes into its device memory,
/// and then of each plane, at its place there, into its import, as a decoder queues a picture's.
///
/// # Safety
///
/// As [`copy_and_read_back`]'s, each plane's rows inside its import. `work` lives until its stream
/// is done, whatever this answers.
unsafe fn queue_writes(
    gpu: &Gpu,
    work: &Work,
    planes: &[CheckPlane<'_>],
    places: &[(usize, usize, usize)],
    total: usize,
) -> Result<(), Error> {
    let cuda = gpu.cuda();
    let _current = gpu.push()?;
    let whole = CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: CU_MEMORYTYPE_HOST,
        srcHost: work.host.bytes().as_ptr().cast(),
        srcDevice: 0,
        srcArray: std::ptr::null_mut(),
        srcPitch: total,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: work.source.at,
        dstArray: std::ptr::null_mut(),
        dstPitch: total,
        WidthInBytes: total,
        Height: 1,
    };
    // SAFETY: both are `total` bytes of `work`'s, which lives until the stream is done; the
    // stream is live, on the context current here.
    cuda.check("cuMemcpy2DAsync", unsafe {
        (cuda.f.cuMemcpy2DAsync_v2)(&raw const whole, work.stream.raw())
    })?;
    for (plane, &(at, pitch, _)) in planes.iter().zip(places) {
        let to = Destination {
            at: Memory::Device(plane.buffer.address_at(plane.offset)),
            len: plane.buffer.length() - plane.offset,
            bytes_per_row: plane.bytes_per_row,
            rows: plane.rows,
        };
        let from = (work.source.at + at as CUdeviceptr, pitch, 0, 0);
        let (row_bytes, rows) = (plane.row_bytes, plane.rows);
        // SAFETY: the source's rows lie in `work`'s device memory, the destination's in the
        // import, the caller's word for the GPU to write; the context is current.
        unsafe { copy_plane(cuda, work.stream.raw(), from, row_bytes, rows, to) }?;
    }
    Ok(())
}

/// Queues on `work`'s stream the copy of each plane out of its import to its place in the host
/// memory. `work` lives until its stream is done, whatever this answers.
fn queue_reads(
    gpu: &Gpu,
    work: &mut Work,
    planes: &[CheckPlane<'_>],
    places: &[(usize, usize, usize)],
) -> Result<(), Error> {
    let cuda = gpu.cuda();
    let _current = gpu.push()?;
    let host = work.host.bytes_mut();
    for (plane, &(at, pitch, rows)) in planes.iter().zip(places) {
        let to = Destination {
            at: Memory::Host(host[at..].as_mut_ptr()),
            len: pitch * rows,
            bytes_per_row: pitch,
            rows: plane.rows,
        };
        let first = plane.buffer.address_at(plane.offset);
        let from = (first, plane.bytes_per_row, 0, 0);
        let (row_bytes, rows) = (plane.row_bytes, plane.rows);
        // SAFETY: the source's rows lie in the import (`copy_and_read_back`'s check), the
        // destination's in `work`'s host memory, which nothing else reaches until the stream is
        // done; the context is current.
        unsafe { copy_plane(cuda, work.stream.raw(), from, row_bytes, rows, to) }?;
    }
    Ok(())
}

/// `work`, once the GPU is done with what its stream was given; kept where that is not by the
/// module's deadline ([`wait::keep`]).
fn done(work: Work) -> Result<Work, Error> {
    let ended = wait::poll(wait::deadline(), || match work.stream.is_done() {
        Ok(false) => None,
        Ok(true) => Some(Ok(())),
        Err(error) => Some(Err(error)),
    });
    match ended {
        Some(ended) => ended.map(|()| work),
        None => {
            wait::keep(NAME.to_owned(), Box::new(work));
            Err(Error::Stalled(NAME.to_owned()))
        }
    }
}
