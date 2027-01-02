//! An NVENC encode session's frames written by the runtime device's GPU into memory NVENC reads
//! ([`Filler`]), as the VA-API arm's are written into its encoder's input surfaces: a buffer of
//! the device's made exportable, its memory exported and imported on the session's CUDA GPU (the
//! device's own, `super::super`'s module doc), which NVENC registers as input
//! (`NvencEncoder::encode_device`).
//!
//! - **The input** is one buffer a session, made on its first frame: the frame's luma rows from
//!   its first byte, then its chroma rows, half as many, rounded up, at one pitch, as NVENC reads
//!   registered memory. The pitch is the source's own where its planes share one NVENC takes (a
//!   multiple of 4 that holds a row), so that each plane is one copy; else the row's bytes
//!   rounded up to 256, and each row is a copy of its own. A frame of another size, which only a
//!   new encoder takes, makes the input again. The import holds the buffer, and NVENC's session
//!   the import until it is destroyed, so the memory outlives every registration of it, a late
//!   frame's in a session that closed before NVENC was done with it among them. NVENC reads it
//!   one frame at a time: the encoder's frames come out before the next goes in (B-frames are
//!   none, `super`'s module doc).
//! - **A frame** is copied from the source's planes, where they lie, in the surface's pages or
//!   its device caches, by a blit on a queue of the filler's own: each plane's rows of the
//!   frame's samples, as NVENC's upload copies them, so NVENC encodes the same bytes either way.
//!   The blit's command buffer hands the input to CUDA as it completes (on the rt platform, the
//!   release that ends each submission using an exported block: `rt_platform::export`, "The
//!   hand-over"), and the copy is waited for before NVENC maps the input, as the upload is.
//!   Nothing reads the input through the device: the next frame's copy writes it anew.
//!   A plane an encode reads from its image, its cache's surface's (`OutputPlane::image`;
//!   `surface_cache::exported`'s "Encodes"), is one copy of the image's rows into the input at
//!   its pitch (`copyFromTexture:...toBuffer:`), counted as `video-encode-fills-from-plane`: the
//!   cache's buffer then lacks the guest's writes. NVENC's input takes no margin and no tiling
//!   (the input's layout above, registered as `NV_ENC_BUFFER_FORMAT_NV12` or `YUV420_10BIT`,
//!   linear at the pitch, by `NvencEncoder::encode_device`), so the image's rows are all it
//!   takes.
//! - **A 4:4:4 frame** (HEVC Main 4:4:4's and Main 4:4:4 10's, which only VideoToolbox's encoders
//!   take) has its Cb and its Cr in a plane each of the input, below the luma's, as many rows, where
//!   its source interleaves them: one dispatch of the platform library's `videoEncodeSplit444`
//!   (`shaders.metal`) writes the three, in the copy's place, reading each word of the source once,
//!   by 32-bit loads. The input's pitch is then the row's bytes rounded up to 256.
//! - **Refusals** ([`Filled::Declined`]) come before anything is submitted, and the frame is
//!   uploaded instead; an input the device or CUDA refuses to make is not tried again in the
//!   session. A copy that failed once submitted is an error, and the session's later frames are
//!   uploaded (`super::Fills`).
//! - **A command of the copy the platform refuses** ([`Filled::Refused`]), which records nothing
//!   (on the rt platform, metal2vulkan-runtime's refusal, counted under its kind), leaves the
//!   input unwritten: nothing is submitted, NVENC is handed nothing of it, and the frame is
//!   uploaded instead, as a declined one is, so that NVENC codes the frame's own bytes. The
//!   session's next frames are copied as before.
//!
//! Each session logs at its end how many frames went this way, and the copies' times, and how
//! many frames were uploaded as the platform refused their copy.

use std::sync::Arc;

use reims_vgpu_video::codec::encode::InputFormat;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::nvidia::{GpuSource, ImportedBuffer};
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, SurfaceHandle, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
use zerocopy::{Immutable, IntoBytes};

use super::super::super::video_blit::{Unblitted, blits};
use super::super::super::video_host::{
    BackendError, ENCODE_FILLS_FROM_PLANE_CODE, OutputPlane, Timed, begin, ended,
    plane_texel_bytes, queue_in,
};
use super::super::super::video_pass::{
    Dispatch, GROUP_WIDTH, Pipeline, arguments_in, encode, exportable,
};
use super::super::ENCODE_NAME;

/// The alignment of the input's rows where the source's pitch is not taken: 256 bytes.
const PITCH_ALIGNMENT: u64 = 256;

/// The platform library's kernel that writes a 4:4:4 frame into the input (`shaders.metal`).
const SPLIT_KERNEL: &str = "videoEncodeSplit444";

/// The split's pipeline on `device`, made at its first frame and kept for the device's sessions.
pub(in super::super) fn split_pipeline<P: Platform>(device: &P::Device) -> Arc<Pipeline<P>> {
    Arc::new(Pipeline::of(device, SPLIT_KERNEL))
}

/// The frames whose GPU copy into NVENC's input the platform refused, uploaded by the CPU
/// instead ([`Filled::Refused`]): counted per frame, its line logged once a boot for each kind of
/// reason (docs/conventions.md, "Each degradation is logged once per boot, then counted").
const NVENC_COPY_REFUSED: &str = "video-nvenc-copy-refused";

/// Counts a frame whose GPU copy into NVENC's input the platform refused for `why`
/// ([`NVENC_COPY_REFUSED`]), and logs it once a boot for each kind of reason.
fn copy_refused(why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        NVENC_COPY_REFUSED, kind: why,
        "hardware video: {ENCODE_NAME}: the platform refused the GPU's copy of a frame into \
         NVENC's input ({why}): the frame is uploaded by the CPU, as is each frame whose copy it \
         refuses"
    );
}

/// What came of a frame's fill.
pub(super) enum Filled {
    /// The frame lies in `input` at `pitch`, written and waited for.
    Written {
        input: Arc<ImportedBuffer>,
        pitch: u32,
    },
    /// Nothing was written, for the reason given: the frame is uploaded.
    Declined(String),
    /// The platform refused a command of the copy, which recorded nothing, for the reason given:
    /// nothing was submitted, the input holds no frame, and the frame is uploaded.
    Refused(String),
}

/// One session's input, made as its first frame was filled.
struct Input<P: Platform> {
    buffer: P::Buffer,
    /// Its import on the session's GPU, which holds the buffer.
    import: Arc<ImportedBuffer>,
    pitch: u64,
    /// The frames it was made for: their format and size.
    of: (InputFormat, (u32, u32)),
}

/// An encode session's fills of its frames into memory NVENC reads (module doc).
pub(in super::super) struct Filler<P: Platform> {
    /// The split of 4:4:4 frames (module doc), and the device the filler is of.
    split: Arc<Pipeline<P>>,
    /// The split's arguments, which the CPU writes before each: the last one was waited for.
    arguments: Option<P::Buffer>,
    /// Where its memory's importer is had from: the session's lease.
    gpu: GpuSource,
    queue: Option<P::CommandQueue>,
    input: Option<Input<P>>,
    /// Why no input is made, once a make was refused: the session's later frames are declined
    /// with it, and no make is tried again.
    refused: Option<String>,
    /// Frames uploaded as the platform refused a command of their copy ([`Filled::Refused`]).
    refused_copies: u64,
    /// The copies the test refuses before they are made.
    #[cfg(test)]
    pub(super) refuse_copies: usize,
    /// The copies the test fails once they are done, as one that failed once submitted.
    #[cfg(test)]
    pub(super) fail_copies: usize,
    /// The frames filled, each timed from its copy's submission to its wait's end.
    filled: Timed,
}

impl<P: Platform> Filler<P> {
    /// A filler on `split`'s device, whose memory `gpu`, the device's own GPU, imports, its copies
    /// timed on `runtime`'s clock.
    pub(in super::super) fn new(
        split: &Arc<Pipeline<P>>,
        gpu: impl Into<GpuSource>,
        runtime: &Arc<dyn Runtime>,
    ) -> Self {
        Self {
            split: Arc::clone(split),
            arguments: None,
            gpu: gpu.into(),
            queue: None,
            input: None,
            refused: None,
            refused_copies: 0,
            #[cfg(test)]
            refuse_copies: 0,
            #[cfg(test)]
            fail_copies: 0,
            filled: Timed::on(Arc::clone(runtime)),
        }
    }

    /// Frames filled so far.
    #[cfg(test)]
    pub(super) fn filled(&self) -> u64 {
        self.filled.count()
    }

    /// The memory it writes the session's frames into, once made.
    #[cfg(test)]
    pub(super) fn input(&self) -> Option<std::sync::Weak<ImportedBuffer>> {
        self.input.as_ref().map(|i| Arc::downgrade(&i.import))
    }

    /// Writes the frame of `size` in `format`, in `luma` and `chroma` where they lie, into the
    /// session's input (module doc), and returns once the GPU wrote it.
    /// [`Filled::Refused`] where the platform refused a command of the copy: nothing was
    /// submitted, and the frame is uploaded. `Err` where the copy failed once submitted: the
    /// caller fills no more frames of the session.
    pub(super) fn fill(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        size: (u32, u32),
        format: InputFormat,
    ) -> Result<Filled, BackendError> {
        let (width, height) = (u64::from(size.0), u64::from(size.1));
        let row_bytes = width * format.bytes_per_sample().to_u64();
        let (chroma_bytes, chroma_rows) = if format.is_444() {
            (2 * row_bytes, height)
        } else {
            (row_bytes, height.div_ceil(2))
        };
        if row_bytes == 0 || height == 0 {
            return Ok(Filled::Declined("an empty frame".to_owned()));
        }
        for (plane, rows, row_bytes, which) in [
            (luma, height, row_bytes, "luma"),
            (chroma, chroma_rows, chroma_bytes, "chroma"),
        ] {
            if plane.row_bytes < row_bytes || plane.height < rows {
                return Ok(Filled::Declined(format!(
                    "a {which} plane of {} rows of {} bytes for a frame of {rows} of {row_bytes}",
                    plane.height, plane.row_bytes
                )));
            }
        }
        let input = match self.input_for(luma, chroma, row_bytes, (format, size)) {
            Ok(input) => input,
            Err(why) => return Ok(Filled::Declined(why)),
        };
        let (pitch, import) = (input.pitch, Arc::clone(&input.import));
        let Ok(pitch_u32) = u32::try_from(pitch) else {
            return Ok(Filled::Declined(format!("a pitch of {pitch}")));
        };
        let destination = input.buffer.clone_ref();
        let start = self.filled.now();
        let copies = [(luma, 0, height), (chroma, pitch * height, chroma_rows)];
        #[cfg(test)]
        let copied = if self.refuse_copies > 0 {
            self.refuse_copies -= 1;
            Err(Unblitted::Refused("a copy the test refuses".to_owned()))
        } else {
            match self.copy(&destination, &copies, pitch, row_bytes, format) {
                Ok(()) if self.fail_copies > 0 => {
                    self.fail_copies -= 1;
                    Err(Unblitted::Failed("a copy the test failed".to_owned()))
                }
                copied => copied,
            }
        };
        #[cfg(not(test))]
        let copied = self.copy(&destination, &copies, pitch, row_bytes, format);
        match copied {
            Ok(()) => self.filled.done(start),
            Err(Unblitted::NoEncoder(why) | Unblitted::Declined(why)) => {
                return Ok(Filled::Declined(why));
            }
            Err(Unblitted::Refused(why)) => {
                copy_refused(&why);
                self.refused_copies += 1;
                return Ok(Filled::Refused(why));
            }
            Err(Unblitted::Failed(failed)) => {
                return Err(
                    format!("the GPU's copy of a frame into NVENC's input: {failed}").into(),
                );
            }
        }
        Ok(Filled::Written {
            input: import,
            pitch: pitch_u32,
        })
    }

    /// The session's input for frames of the format and size `of`, `row_bytes` a row, from `luma`
    /// and `chroma`: the one made for them on the context its GPU has now, else a new one (module
    /// doc). `Err` says why none is made.
    fn input_for(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        row_bytes: u64,
        of: (InputFormat, (u32, u32)),
    ) -> Result<&Input<P>, String> {
        if let Some(why) = &self.refused {
            return Err(why.clone());
        }
        let gpu = self.gpu.gpu().map_err(|error| error.to_string())?;
        let made = self.input.take();
        // Another context takes a stuck one's place (`reims_vgpu_video::nvidia::OnDemand`).
        let input = match made.filter(|i| i.of == of && i.import.is_on(&gpu)) {
            Some(input) => input,
            None => match self.make_input(luma, chroma, row_bytes, of) {
                Ok(input) => input,
                Err(why) => return Err(self.refused.insert(why).clone()),
            },
        };
        Ok(self.input.insert(input))
    }

    /// A new input for frames of the format and size `of`, `row_bytes` a row, at `luma`'s and
    /// `chroma`'s pitch where NVENC takes it.
    fn make_input(
        &self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        row_bytes: u64,
        of: (InputFormat, (u32, u32)),
    ) -> Result<Input<P>, String> {
        let source = luma.bytes_per_row;
        let (split, rows) = (of.0.is_444(), u64::from(of.1.1));
        let taken = source == chroma.bytes_per_row && source % 4 == 0 && source >= row_bytes;
        let pitch = if taken && !split {
            source
        } else {
            row_bytes.next_multiple_of(PITCH_ALIGNMENT)
        };
        let chroma_rows = if split { 2 * rows } else { rows.div_ceil(2) };
        let length = (rows + chroma_rows)
            .checked_mul(pitch)
            .ok_or_else(|| format!("an input of {rows} rows at {pitch}"))?;
        let buffer = exportable::<P>(&self.split.device, length, None, SurfaceHandle::Opaque)?;
        let exported = buffer.export_memory()?;
        let gpu = self.gpu.gpu().map_err(|error| error.to_string())?;
        let import = super::super::import_exported(exported, &gpu)?;
        let import = Arc::new(import.holding(Box::new(buffer.clone_ref())));
        Ok(Input {
            buffer,
            import,
            pitch,
            of,
        })
    }

    /// [`copy_frame`], or of a 4:4:4 frame [`split_frame`], on the filler's queue, made on its first
    /// frame.
    fn copy(
        &mut self,
        destination: &P::Buffer,
        copies: &[(&OutputPlane<P>, u64, u64); 2],
        pitch: u64,
        row_bytes: u64,
        format: InputFormat,
    ) -> Result<(), Unblitted> {
        let device = &self.split.device;
        let label = "reims-vgpu.graphics-video-fill";
        let queue = queue_in::<P>(&mut self.queue, device, label).map_err(Unblitted::Declined)?;
        if !format.is_444() {
            return copy_frame::<P>(queue, destination, copies, pitch, row_bytes);
        }
        let [(luma, _, rows), (chroma, ..)] = *copies;
        let planes = [luma, chroma];
        let frame = SplitFrame::of(planes, (row_bytes, rows), pitch, format);
        let frame = frame.map_err(Unblitted::Declined)?;
        let pipeline = self.split.get().map_err(Unblitted::Declined)?;
        let arguments = arguments_in::<P>(&mut self.arguments, device);
        let arguments = arguments.map_err(Unblitted::Declined)?;
        split_frame::<P>(queue, (&pipeline, arguments), destination, planes, &frame)
    }
}

/// What `videoEncodeSplit444` takes (`shaders.metal`'s `VideoSplit`, 32 bytes): the first word of
/// the frame's luma plane in its buffer and the words from one of its rows to the next, the same of
/// its chroma plane; the words of a row of each of the input's planes and its rows, and the input's
/// words from one row to the next; and the bytes of a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoBytes, Immutable)]
#[repr(C)]
struct SplitFrame {
    luma_first: u32,
    luma_pitch: u32,
    chroma_first: u32,
    chroma_pitch: u32,
    row_words: u32,
    rows: u32,
    pitch_words: u32,
    sample: u32,
}

impl SplitFrame {
    /// The split of a 4:4:4 frame in `format` of `rows` rows of `row_bytes` of luma, in the planes
    /// `luma` and `chroma`, into an input whose rows are `pitch` apart. `Err` says why there is
    /// none: a plane whose rows do not lie on whole words of its buffer, or read from an image.
    fn of<P: Platform>(
        [luma, chroma]: [&OutputPlane<P>; 2],
        (row_bytes, rows): (u64, u64),
        pitch: u64,
        format: InputFormat,
    ) -> Result<Self, String> {
        let narrow = |v: u64| u32::try_from(v).map_err(|_| format!("a split of {v} words"));
        let words = row_bytes.div_ceil(4);
        let plane = |plane: &OutputPlane<P>, words: u64, which: &str| {
            let (first, apart) = (plane.offset, plane.bytes_per_row);
            let end = first + (rows - 1) * apart + 4 * words;
            if first % 4 != 0
                || apart % 4 != 0
                || end > plane.buffer.length()
                || plane.image.is_some()
            {
                return Err(format!(
                    "a {which} plane of {rows} rows {apart} apart from byte {first} of {}",
                    plane.buffer.length()
                ));
            }
            Ok((narrow(first / 4)?, narrow(apart / 4)?))
        };
        let (luma_first, luma_pitch) = plane(luma, words, "luma")?;
        let (chroma_first, chroma_pitch) = plane(chroma, 2 * words, "chroma")?;
        Ok(Self {
            luma_first,
            luma_pitch,
            chroma_first,
            chroma_pitch,
            row_words: narrow(words)?,
            rows: narrow(rows)?,
            pitch_words: narrow(pitch / 4)?,
            sample: narrow(format.bytes_per_sample().to_u64())?,
        })
    }
}

/// Writes the 4:4:4 frame in the planes `luma` and `chroma` into `destination` as `frame` says, by
/// the split's `pipeline`, its arguments in `arguments`, on `queue`, and waits for it. Where the
/// platform refuses a command of it ([`Unblitted::Refused`]), nothing is submitted and the input
/// holds no frame.
fn split_frame<P: Platform>(
    queue: &P::CommandQueue,
    (pipeline, arguments): (&P::ComputePipeline, &P::Buffer),
    destination: &P::Buffer,
    [luma, chroma]: [&OutputPlane<P>; 2],
    frame: &SplitFrame,
) -> Result<(), Unblitted> {
    let cb = begin::<P>(queue).map_err(Unblitted::Declined)?;
    let across = u64::from(frame.row_words).div_ceil(GROUP_WIDTH);
    let dispatch = Dispatch {
        what: "the split",
        textures: &[],
        buffers: &[(&luma.buffer, 0), (&chroma.buffer, 0), (destination, 0)],
        bytes: frame.as_bytes(),
        groups: MtlSize::new(across, frame.rows.into(), 1),
    };
    encode::<P>(&cb, pipeline, arguments, &[dispatch]).map_err(Unblitted::Refused)?;
    (cb.commit()).map_err(|raise| Unblitted::Declined(format!("the split's commit: {raise}")))?;
    ended::<P>(&cb, "the split").map_err(Unblitted::Failed)
}

/// Copies each of `copies`, a plane, the input's byte its first row goes to and its rows, into
/// `destination`, rows `pitch` apart, `row_bytes` of each, on `queue`, and waits for the copy.
/// Where the platform refuses a command of it ([`Unblitted::Refused`]), nothing is submitted and
/// the input holds no frame.
fn copy_frame<P: Platform>(
    queue: &P::CommandQueue,
    destination: &P::Buffer,
    copies: &[(&OutputPlane<P>, u64, u64); 2],
    pitch: u64,
    row_bytes: u64,
) -> Result<(), Unblitted> {
    blits::<P>(queue, "the copy", |blits| {
        for &(plane, at, rows) in copies {
            // A plane read from its image, its cache's surface's (`OutputPlane::image`), is one
            // copy of the image's rows at the input's pitch: the cache's buffer lacks the guest's
            // writes.
            if let Some(texture) = &plane.image {
                let format = texture.pixel_format();
                let texel = plane_texel_bytes(format)
                    .filter(|&t| row_bytes.is_multiple_of(t) && pitch.is_multiple_of(t))
                    .ok_or_else(|| blits.declined(&format!("a plane image of format {format}")))?;
                let copy = BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(texture),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::default(),
                    source_size: MtlSize::new(row_bytes / texel, rows, 1),
                    destination_buffer: Some(destination),
                    destination_offset: at,
                    destination_bytes_per_row: pitch,
                    destination_bytes_per_image: pitch * rows,
                    options: None,
                };
                blits.one("a copy out of a plane image", copy)?;
                continue;
            }
            for (from, to, size) in row_copies(plane, at, rows, pitch, row_bytes) {
                let copy = BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(&plane.buffer),
                    source_offset: from,
                    destination_buffer: Some(destination),
                    destination_offset: to,
                    size,
                };
                blits.one("a copy", copy)?;
            }
        }
        Ok(())
    })?;
    if copies.iter().any(|(plane, _, _)| plane.image.is_some()) {
        reims_vgpu_vulkan::answer::count_measure(ENCODE_FILLS_FROM_PLANE_CODE);
    }
    Ok(())
}

/// The copies of `rows` rows of `row_bytes` from `plane` into an input whose rows are `pitch`
/// apart from its byte `at`, each (source offset, input offset, size): one where the plane's
/// rows are `pitch` apart too, from its first row's first byte to its last row's last, else one a
/// row.
fn row_copies<P: Platform>(
    plane: &OutputPlane<P>,
    at: u64,
    rows: u64,
    pitch: u64,
    row_bytes: u64,
) -> Vec<(u64, u64, u64)> {
    if plane.bytes_per_row == pitch {
        return vec![(plane.offset, at, pitch * (rows - 1) + row_bytes)];
    }
    (0..rows)
        .map(|row| {
            (
                plane.offset + row * plane.bytes_per_row,
                at + row * pitch,
                row_bytes,
            )
        })
        .collect()
}

impl<P: Platform> Drop for Filler<P> {
    fn drop(&mut self) {
        if self.filled.count() == 0 && self.refused_copies == 0 {
            return;
        }
        let refused = if self.refused_copies > 0 {
            format!(
                "; {} uploaded as the platform refused their copy",
                self.refused_copies
            )
        } else {
            String::new()
        };
        log::info!(
            "hardware video: {ENCODE_NAME}: an encode session's frames copied by the GPU into \
             NVENC's input: {}{refused}",
            (self.filled).says("from submission to the wait's end")
        );
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform};

    use super::*;

    /// A plane of `bytes_per_row` at `offset`, of rows of 100 bytes, in a buffer of the fake's.
    fn plane(p: &FakePlatform, offset: u64, bytes_per_row: u64) -> OutputPlane<FakePlatform> {
        let buffer = p
            .device()
            .new_buffer_of_length(1 << 16, 0)
            .unwrap_or_else(|| unreachable!("the fake makes buffers"));
        OutputPlane {
            buffer,
            offset,
            bytes_per_row,
            row_bytes: 100,
            width: 100,
            height: 4,
            rows_held: 4,
            cached: false,
            host: None,
            pages: None,
            cache: None,
            image: None,
            surface: None,
            #[cfg(windows)]
            drawn: None,
        }
    }

    /// A copy the platform refuses, recording nothing (on the rt platform, metal2vulkan-runtime's
    /// refusal, counted under its kind), writes no frame: the command buffer is not committed, so
    /// nothing is submitted and the frame's fill answers refused, for its frame to be uploaded;
    /// the next frame's copy is written as any.
    #[test]
    fn a_copy_the_platform_refuses_writes_no_frame_and_submits_nothing() {
        use reims_vgpu_vulkan::core::testkit::{CompleteOn, Step};
        const COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";
        let p = FakePlatform::new();
        p.world().set_auto_complete(Some(CompleteOn::Caller));
        let queue = p
            .device()
            .new_command_queue()
            .expect("the fake makes queues");
        let input = p
            .device()
            .new_buffer_of_length(1 << 16, 0)
            .expect("the fake makes buffers");
        let (luma, chroma) = (plane(&p, 0, 128), plane(&p, 0, 128));
        let copies = [(&luma, 0, 4), (&chroma, 4 * 128, 2)];
        p.script().push(COPY, Step::Nil);
        let refused = copy_frame::<FakePlatform>(&queue, &input, &copies, 128, 100);
        assert!(matches!(refused, Err(Unblitted::Refused(_))), "{refused:?}");
        assert_eq!(p.call_log().count(COPY), 1, "the refused copy alone");
        assert_eq!(p.call_log().count("commit"), 0, "nothing submitted");

        let next = copy_frame::<FakePlatform>(&queue, &input, &copies, 128, 100);
        assert_eq!(next, Ok(()));
        assert_eq!(p.call_log().count(COPY), 3, "the next frame's two copies");
        assert_eq!(p.call_log().count("commit"), 1);
    }

    /// An encode's plane read from its image, its cache's surface's (`OutputPlane::image`), is
    /// one copy of the image's rows into the input at the input's pitch, the frame's texels of
    /// each, and none of the plane's buffer, which lacks the guest's writes; the frame is written,
    /// and counted. An image whose texels the row does not divide into declines the frame, for it
    /// to be uploaded from the image.
    #[test]
    fn a_plane_read_from_its_image_is_one_copy_of_the_images_rows() {
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;
        use reims_vgpu_vulkan::core::testkit::CompleteOn;
        const FROM_TEXTURE: &str = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:\
            sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:";
        const FROM_BUFFER: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";
        let p = FakePlatform::new();
        p.world().set_auto_complete(Some(CompleteOn::Caller));
        let queue = (p.device().new_command_queue()).expect("the fake makes queues");
        let input = p
            .device()
            .new_buffer_of_length(1 << 16, 0)
            .expect("the fake makes buffers");
        let image = |format, width| {
            let made = p.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width,
                height: 4,
                ..TextureDesc::default()
            });
            p.device()
                .new_texture(&made)
                .expect("the fake makes textures")
        };
        let (y, uv) = (image(10, 112), image(30, 56));
        let luma = OutputPlane {
            image: Some(y.clone_ref()),
            ..plane(&p, 0, 128)
        };
        let chroma = OutputPlane {
            image: Some(uv.clone_ref()),
            ..plane(&p, 0, 128)
        };
        let copies = [(&luma, 0, 4), (&chroma, 4 * 128, 2)];
        let mark = p.call_log().mark();
        let written = copy_frame::<FakePlatform>(&queue, &input, &copies, 128, 100);
        assert_eq!(written, Ok(()));
        let calls = p.call_log().since(mark);
        let from: Vec<_> = (calls.iter())
            .filter(|c| c.sel == FROM_TEXTURE)
            .map(|c| {
                (
                    c.args[0].as_obj(),
                    c.args[4].clone(),
                    c.args[6].as_u64(),
                    c.args[7].as_u64(),
                )
            })
            .collect();
        let size = |w, h| Arg::val(&MtlSize::new(w, h, 1));
        assert_eq!(
            from,
            [
                (Some(y.id()), size(100, 4), Some(0), Some(128)),
                (Some(uv.id()), size(50, 2), Some(512), Some(128)),
            ]
        );
        assert!(
            !calls.iter().any(|c| c.sel == FROM_BUFFER),
            "nothing of the buffers"
        );

        let odd = OutputPlane {
            image: Some(image(20, 56)),
            ..plane(&p, 0, 128)
        };
        let declined =
            copy_frame::<FakePlatform>(&queue, &input, &[(&odd, 0, 4), (&odd, 512, 2)], 128, 99);
        assert!(
            matches!(declined, Err(Unblitted::Declined(_))),
            "{declined:?}"
        );
    }

    /// On the host's GPU, the split writes a 4:4:4 frame's two planes into the input's three: each
    /// luma row as it lies, each row's Cb samples and its Cr samples, one plane after another at the
    /// input's pitch, and nothing in a row past its last word. Frames of bytes and of 16-bit samples,
    /// of rows that end on a word and inside one.
    #[test]
    fn on_rt_the_split_writes_a_444_frames_planes_apart() {
        use reims_vgpu_vulkan::RtPlatform;

        const UNTOUCHED: u8 = 0xa5;
        let platform = crate::rt_test_end::platform();
        crate::entry::run(|| {
            let device = platform.system_default_device().expect("an rt device");
            let pipeline = split_pipeline::<RtPlatform>(&device);
            let pipeline = pipeline.get().expect("the split's pipeline");
            let queue = device.new_command_queue().expect("a queue");
            let shared = |bytes: &[u8]| {
                let length = bytes.len() as u64;
                let buffer = device.new_buffer_of_length(length, 0).expect("a buffer");
                // SAFETY: the buffer's host bytes, which no GPU work reaches yet.
                unsafe {
                    let to = buffer.contents().as_ptr::<u8>();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
                }
                buffer
            };
            let mut arguments = None;
            let arguments = arguments_in::<RtPlatform>(&mut arguments, &device).expect("arguments");
            for (format, (width, height)) in [
                (InputFormat::Nv24, (640usize, 36usize)),
                (InputFormat::Nv24, (1366, 9)),
                (InputFormat::P410, (640, 36)),
                (InputFormat::P410, (1366, 9)),
            ] {
                let what = format!("{format:?} {width}x{height}");
                let sample = format.bytes_per_sample();
                let row = width * sample;
                let (pitches, pitch) = ([row, 2 * row].map(|r| r.next_multiple_of(64)), 4096);
                let chroma_at = 64 + pitches[0] * height;
                let bytes: Vec<u8> = (0..chroma_at + pitches[1] * height)
                    .map(|i| (i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(29)) as u8)
                    .collect();
                let source = shared(&bytes);
                let plane = |offset: usize, bytes_per_row: usize| OutputPlane::<RtPlatform> {
                    buffer: source.clone_ref(),
                    offset: offset as u64,
                    bytes_per_row: bytes_per_row as u64,
                    row_bytes: bytes_per_row as u64,
                    width: width as u64,
                    height: height as u64,
                    rows_held: height as u64,
                    cached: false,
                    host: None,
                    pages: None,
                    cache: None,
                    image: None,
                    surface: None,
                    #[cfg(windows)]
                    drawn: None,
                };
                let (luma, chroma) = (plane(64, pitches[0]), plane(chroma_at, pitches[1]));
                let size = (row as u64, height as u64);
                let frame = SplitFrame::of([&luma, &chroma], size, pitch as u64, format);
                let input = shared(&vec![UNTOUCHED; 3 * pitch * height]);
                let split = split_frame::<RtPlatform>(
                    &queue,
                    (&pipeline, arguments),
                    &input,
                    [&luma, &chroma],
                    &frame.expect(&what),
                );
                assert_eq!(split, Ok(()), "{what}");
                // SAFETY: the input's host bytes, which the GPU wrote and the wait saw done.
                let written = unsafe {
                    std::slice::from_raw_parts(input.contents().as_ptr::<u8>(), 3 * pitch * height)
                };
                for (y, line) in written.chunks(pitch).enumerate() {
                    let (plane, y) = (y / height, y % height);
                    // The row's first sample of this plane, and the bytes from it to the next.
                    let (from, step) = match plane {
                        0 => (64 + y * pitches[0], sample),
                        _ => (
                            chroma_at + y * pitches[1] + (plane - 1) * sample,
                            2 * sample,
                        ),
                    };
                    for x in 0..width {
                        let want = &bytes[from + x * step..][..sample];
                        let got = &line[x * sample..][..sample];
                        assert_eq!(got, want, "{what}: plane {plane}, row {y}, sample {x}");
                    }
                    let end = row.next_multiple_of(4);
                    assert!(
                        line[end..].iter().all(|&byte| byte == UNTOUCHED),
                        "{what}: past row {y} of plane {plane}"
                    );
                }
            }
        });
    }

    /// A 4:4:4 frame whose planes the split's kernel does not read, by whole words of their
    /// buffers, is declined, for it to be uploaded: one off a word, of rows off a word apart, past
    /// its buffer, or read from its image.
    #[test]
    fn a_444_frame_off_the_kernels_words_is_declined() {
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;
        let p = FakePlatform::new();
        let good = || plane(&p, 64, 256);
        let split = |planes: [&OutputPlane<FakePlatform>; 2]| {
            SplitFrame::of(planes, (100, 4), 256, InputFormat::Nv24)
        };
        let frame = split([&good(), &good()]).expect("a split");
        assert_eq!((frame.luma_first, frame.chroma_pitch), (16, 64));
        assert_eq!(
            (frame.row_words, frame.pitch_words, frame.sample),
            (25, 64, 1)
        );
        let made = p.texture_descriptor(&TextureDesc::default());
        let image = p.device().new_texture(&made);
        let bad = [
            plane(&p, 66, 256),
            plane(&p, 64, 254),
            plane(&p, (1 << 16) - 3 * 256 - 99, 256),
            OutputPlane { image, ..good() },
        ];
        for (n, bad) in bad.iter().enumerate() {
            assert!(split([bad, &good()]).is_err(), "luma plane {n}");
            assert!(split([&good(), bad]).is_err(), "chroma plane {n}");
        }
    }

    /// A plane at the input's pitch is one copy, from its first row to its last row's last byte;
    /// one at another pitch is a copy a row, of the row's bytes alone.
    #[test]
    fn a_plane_at_the_inputs_pitch_is_one_copy_else_one_a_row() {
        let p = FakePlatform::new();
        let same = plane(&p, 32, 128);
        assert_eq!(row_copies(&same, 0, 4, 128, 100), [(32, 0, 3 * 128 + 100)]);
        let other = plane(&p, 32, 192);
        assert_eq!(
            row_copies(&other, 512, 3, 128, 100),
            [(32, 512, 100), (224, 640, 100), (416, 768, 100)]
        );
    }
}
