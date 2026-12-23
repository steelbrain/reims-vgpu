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
//! - **Refusals** ([`Filled::Declined`]) come before anything is submitted, and the frame is
//!   uploaded instead; an input the device or CUDA refuses to make is not tried again in the
//!   session. A copy that failed once submitted is an error: its input is kept out of
//!   use while the session lives, as the GPU may write it still, with its filler, which the
//!   session keeps and fills no more frames by (`super::Fills`): the session's later frames are
//!   uploaded, so a session keeps one such input at most.
//! - **A command of the copy the platform refuses** ([`Filled::Refused`]), which records nothing
//!   (on the rt platform, metal2vulkan-runtime's refusal, counted under its kind), leaves the
//!   input unwritten: nothing is submitted, NVENC is handed nothing of it, and the frame is
//!   uploaded instead, as a declined one is, so that NVENC codes the frame's own bytes. The
//!   session's next frames are copied as before.
//!
//! Each session logs at its end how many frames went this way, and the copies' times, and how
//! many frames were uploaded as the platform refused their copy.

use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::nvidia::{Gpu, ImportedBuffer};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, SurfaceHandle, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::raise::OnFault;

use super::super::super::video_host::{
    BackendError, ENCODE_FILLS_FROM_PLANE_CODE, OutputPlane, plane_texel_bytes,
};
use super::super::{ENCODE_NAME, STORAGE_PRIVATE};

/// The alignment of the input's rows where the source's pitch is not taken: 256 bytes.
const PITCH_ALIGNMENT: u64 = 256;

/// The frames whose GPU copy into NVENC's input the platform refused, uploaded by the CPU
/// instead ([`Filled::Refused`]): counted per frame, its line logged once a boot for each kind of
/// reason (docs/conventions.md, "Each degradation is logged once per boot, then counted").
const NVENC_COPY_REFUSED: &str = "video-nvenc-copy-refused";

/// Counts a frame whose GPU copy into NVENC's input the platform refused for `why`
/// ([`NVENC_COPY_REFUSED`]), and logs it once a boot for each kind of reason.
fn copy_refused(why: &str) {
    reims_vgpu_vulkan::answer::count_kind(NVENC_COPY_REFUSED);
    log::warn!(
        kind:% = why;
        "hardware video: {ENCODE_NAME}: the platform refused the GPU's copy of a frame into \
         NVENC's input ({why}): the frame is uploaded by the CPU, as is each frame whose copy it \
         refuses ({NVENC_COPY_REFUSED}; the rest are counted)"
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

/// What came of a frame's copy into the input ([`copy_frame`]).
#[derive(Debug, PartialEq, Eq)]
enum Copied {
    /// The frame was written, and the copy waited for.
    Written,
    /// Nothing was submitted, for the reason given.
    Declined(String),
    /// The platform refused a command of the copy, which recorded nothing: nothing was submitted.
    Refused(String),
    /// The copy failed once submitted: the GPU may write the input still.
    Failed(String),
}

/// One session's input, made as its first frame was filled.
struct Input<P: Platform> {
    buffer: P::Buffer,
    /// Its import on the session's GPU, which holds the buffer.
    import: Arc<ImportedBuffer>,
    pitch: u64,
    /// The bytes of a row, and the luma rows, of the frames it was made for.
    row_bytes: u64,
    rows: u64,
}

/// An encode session's fills of its frames into memory NVENC reads (module doc).
pub(in super::super) struct Filler<P: Platform> {
    device: P::Device,
    gpu: Arc<Gpu>,
    queue: Option<P::CommandQueue>,
    input: Option<Input<P>>,
    /// Why no input is made, once a make was refused: the session's later frames are declined
    /// with it, and no make is tried again.
    refused: Option<String>,
    /// Inputs whose copy failed on the GPU, which may write them still: one at most, as the
    /// session's `Fills` fills no more frames by a filler once its copy failed, and keeps it while
    /// the session lives (`super::Fills::encode_filled`).
    failed: Vec<Input<P>>,
    /// Frames uploaded as the platform refused a command of their copy ([`Filled::Refused`]).
    refused_copies: u64,
    /// The copies the test refuses before they are made.
    #[cfg(test)]
    pub(super) refuse_copies: usize,
    /// The copies the test fails once they are done, as one that failed once submitted.
    #[cfg(test)]
    pub(super) fail_copies: usize,
    /// Frames filled, and the time of their copies from submission to their wait's end.
    filled: u64,
    /// The clock the copies are timed on: the video's runtime's.
    runtime: Arc<dyn Runtime>,
    total: Duration,
    longest: Duration,
}

impl<P: Platform> Filler<P> {
    /// A filler of `device`'s, whose memory `gpu`, the device's own GPU, imports, its copies timed
    /// on `runtime`'s clock.
    pub(in super::super) fn new(
        device: &P::Device,
        gpu: &Arc<Gpu>,
        runtime: &Arc<dyn Runtime>,
    ) -> Self {
        Self {
            device: device.clone_ref(),
            gpu: Arc::clone(gpu),
            queue: None,
            input: None,
            refused: None,
            failed: Vec::new(),
            refused_copies: 0,
            #[cfg(test)]
            refuse_copies: 0,
            #[cfg(test)]
            fail_copies: 0,
            filled: 0,
            runtime: Arc::clone(runtime),
            total: Duration::ZERO,
            longest: Duration::ZERO,
        }
    }

    /// Frames filled so far.
    #[cfg(test)]
    pub(super) fn filled(&self) -> u64 {
        self.filled
    }

    /// The memory it writes the session's frames into, once made.
    #[cfg(test)]
    pub(super) fn input(&self) -> Option<std::sync::Weak<ImportedBuffer>> {
        self.input.as_ref().map(|i| Arc::downgrade(&i.import))
    }

    /// The inputs it keeps out of use, their copies failed.
    #[cfg(test)]
    pub(super) fn kept_out_of_use(&self) -> usize {
        self.failed.len()
    }

    /// Writes the frame of `size`, of samples of `sample` bytes, in `luma` and `chroma` where
    /// they lie, into the session's input (module doc), and returns once the GPU wrote it.
    /// [`Filled::Refused`] where the platform refused a command of the copy: nothing was
    /// submitted, and the frame is uploaded. `Err` where the copy failed once submitted: the
    /// input is kept out of use, and the caller fills no more frames of the session.
    pub(super) fn fill(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        size: (u32, u32),
        sample: u32,
    ) -> Result<Filled, BackendError> {
        let (width, height) = (u64::from(size.0), u64::from(size.1));
        let row_bytes = width * u64::from(sample);
        let chroma_rows = height.div_ceil(2);
        if row_bytes == 0 || height == 0 {
            return Ok(Filled::Declined("an empty frame".to_owned()));
        }
        for (plane, rows, which) in [(luma, height, "luma"), (chroma, chroma_rows, "chroma")] {
            if plane.row_bytes < row_bytes || plane.height < rows {
                return Ok(Filled::Declined(format!(
                    "a {which} plane of {} rows of {} bytes for a frame of {rows} of {row_bytes}",
                    plane.height, plane.row_bytes
                )));
            }
        }
        let input = match self.input_for(luma, chroma, row_bytes, height) {
            Ok(input) => input,
            Err(why) => return Ok(Filled::Declined(why)),
        };
        let (pitch, import) = (input.pitch, Arc::clone(&input.import));
        let Ok(pitch_u32) = u32::try_from(pitch) else {
            return Ok(Filled::Declined(format!("a pitch of {pitch}")));
        };
        let destination = input.buffer.clone_ref();
        let start = self.runtime.now();
        let copies = [(luma, 0, height), (chroma, pitch * height, chroma_rows)];
        #[cfg(test)]
        let copied = if self.refuse_copies > 0 {
            self.refuse_copies -= 1;
            Copied::Refused("a copy the test refuses".to_owned())
        } else {
            match self.copy(&destination, &copies, pitch, row_bytes) {
                Copied::Written if self.fail_copies > 0 => {
                    self.fail_copies -= 1;
                    Copied::Failed("a copy the test failed".to_owned())
                }
                copied => copied,
            }
        };
        #[cfg(not(test))]
        let copied = self.copy(&destination, &copies, pitch, row_bytes);
        match copied {
            Copied::Written => {
                let took = self.runtime.elapsed_since(start);
                self.filled += 1;
                self.total += took;
                self.longest = self.longest.max(took);
            }
            Copied::Declined(why) => return Ok(Filled::Declined(why)),
            Copied::Refused(why) => {
                copy_refused(&why);
                self.refused_copies += 1;
                return Ok(Filled::Refused(why));
            }
            Copied::Failed(failed) => {
                self.failed.extend(self.input.take());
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

    /// The session's input for frames of `rows` rows of `row_bytes` from `luma` and `chroma`: the
    /// one made, where it holds them, else a new one (module doc). `Err` says why none is made.
    fn input_for(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        row_bytes: u64,
        rows: u64,
    ) -> Result<&Input<P>, String> {
        if let Some(why) = &self.refused {
            return Err(why.clone());
        }
        let kept = self
            .input
            .take()
            .filter(|i| i.row_bytes == row_bytes && i.rows == rows);
        let input = match kept {
            Some(input) => input,
            None => match self.make_input(luma, chroma, row_bytes, rows) {
                Ok(input) => input,
                Err(why) => return Err(self.refused.insert(why).clone()),
            },
        };
        Ok(self.input.insert(input))
    }

    /// A new input for frames of `rows` rows of `row_bytes`, at `luma`'s and `chroma`'s pitch
    /// where NVENC takes it.
    fn make_input(
        &self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        row_bytes: u64,
        rows: u64,
    ) -> Result<Input<P>, String> {
        let source = luma.bytes_per_row;
        let pitch = if source == chroma.bytes_per_row && source % 4 == 0 && source >= row_bytes {
            source
        } else {
            row_bytes.next_multiple_of(PITCH_ALIGNMENT)
        };
        let length = (rows + rows.div_ceil(2))
            .checked_mul(pitch)
            .ok_or_else(|| format!("an input of {rows} rows at {pitch}"))?;
        let made = (self.device).new_exportable_buffer_of_length(
            OnFault::Return,
            length,
            STORAGE_PRIVATE,
            None,
            SurfaceHandle::Opaque,
            false,
        );
        let buffer = match made {
            Ok(Some(buffer)) => buffer,
            Ok(None) => return Err("the device makes no exportable buffer".to_owned()),
            Err(raise) => return Err(format!("an exportable buffer's make: {raise}")),
        };
        let exported = buffer.export_memory()?;
        let import = super::super::import_exported(exported, &self.gpu)?;
        let import = Arc::new(import.holding(Box::new(buffer.clone_ref())));
        Ok(Input {
            buffer,
            import,
            pitch,
            row_bytes,
            rows,
        })
    }

    /// [`copy_frame`] on the filler's queue, made on its first frame.
    fn copy(
        &mut self,
        destination: &P::Buffer,
        copies: &[(&OutputPlane<P>, u64, u64); 2],
        pitch: u64,
        row_bytes: u64,
    ) -> Copied {
        if self.queue.is_none() {
            let Some(queue) = self.device.new_command_queue() else {
                return Copied::Declined("no command queue".to_owned());
            };
            queue.set_label("reims-vgpu.graphics-video-fill");
            self.queue = Some(queue);
        }
        match self.queue.as_ref() {
            Some(queue) => copy_frame::<P>(queue, destination, copies, pitch, row_bytes),
            None => Copied::Declined("no command queue".to_owned()),
        }
    }
}

/// Copies each of `copies`, a plane, the input's byte its first row goes to and its rows, into
/// `destination`, rows `pitch` apart, `row_bytes` of each, on `queue`, and waits for the copy.
/// A command the platform refuses, recording nothing, is [`Copied::Refused`]: the command buffer
/// is not committed, so nothing is submitted and the input holds no frame.
fn copy_frame<P: Platform>(
    queue: &P::CommandQueue,
    destination: &P::Buffer,
    copies: &[(&OutputPlane<P>, u64, u64); 2],
    pitch: u64,
    row_bytes: u64,
) -> Copied {
    let cb = match queue.command_buffer(OnFault::Return) {
        Ok(Some(cb)) => cb,
        Ok(None) => return Copied::Declined("no command buffer".to_owned()),
        Err(raise) => return Copied::Declined(format!("its command buffer: {raise}")),
    };
    let blit = match cb.blit_encoder(OnFault::Return) {
        Ok(Some(blit)) => blit,
        Ok(None) => return Copied::Declined("no blit encoder".to_owned()),
        Err(raise) => return Copied::Declined(format!("its blit encoder: {raise}")),
    };
    for &(plane, at, rows) in copies {
        // A plane read from its image, its cache's surface's (`OutputPlane::image`), is one copy
        // of the image's rows at the input's pitch: the cache's buffer lacks the guest's writes.
        if let Some(texture) = &plane.image {
            let Some(texel) = (plane_texel_bytes(texture.pixel_format()))
                .filter(|&t| row_bytes.is_multiple_of(t) && pitch.is_multiple_of(t))
            else {
                return Copied::Declined(format!(
                    "a plane image of format {}",
                    texture.pixel_format()
                ));
            };
            let copy = BlitCmd::CopyTextureToBuffer {
                source_texture: texture,
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::default(),
                source_size: MtlSize::new(row_bytes / texel, rows, 1),
                destination_buffer: destination,
                destination_offset: at,
                destination_bytes_per_row: pitch,
                destination_bytes_per_image: pitch * rows,
            };
            match blit.encode(OnFault::Return, copy) {
                Ok(encoded) if encoded.recorded() => continue,
                Ok(_) => return Copied::Refused("a copy out of a plane image".to_owned()),
                Err(raise) => {
                    return Copied::Declined(format!("a copy out of a plane image: {raise}"));
                }
            }
        }
        for (from, to, size) in row_copies(plane, at, rows, pitch, row_bytes) {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&plane.buffer),
                source_offset: from,
                destination_buffer: Some(destination),
                destination_offset: to,
                size,
            };
            match blit.encode(OnFault::Return, copy) {
                Ok(encoded) if encoded.recorded() => {}
                Ok(_) => return Copied::Refused(format!("a copy of {size} bytes")),
                Err(raise) => return Copied::Declined(format!("a copy: {raise}")),
            }
        }
    }
    match blit.encode(OnFault::Return, BlitCmd::EndEncoding) {
        Ok(encoded) if encoded.recorded() => {}
        Ok(_) => return Copied::Refused("its end".to_owned()),
        Err(raise) => return Copied::Declined(format!("its end: {raise}")),
    }
    if let Err(raise) = cb.commit(OnFault::Return) {
        return Copied::Declined(format!("its commit: {raise}"));
    }
    match cb.wait_until_completed(OnFault::Return) {
        Err(raise) => Copied::Failed(format!("its wait: {raise}")),
        Ok(()) if cb.status() != CommandBufferStatus::COMPLETED => {
            let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
            Copied::Failed(format!("the copy failed {error}"))
        }
        Ok(()) => {
            if copies.iter().any(|(plane, _, _)| plane.image.is_some()) {
                reims_vgpu_vulkan::answer::count_measure(ENCODE_FILLS_FROM_PLANE_CODE);
            }
            Copied::Written
        }
    }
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
        if self.filled == 0 && self.refused_copies == 0 {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mean = self.total / u32::try_from(self.filled.max(1)).unwrap_or(u32::MAX);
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
             NVENC's input: {}, {:.3} ms each from submission to the wait's end, {:.3} ms at \
             most{refused}",
            self.filled,
            ms(mean),
            ms(self.longest)
        );
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform};

    use super::*;

    /// A plane of `bytes_per_row` at `offset`, of rows of 100 bytes, in a buffer of the fake's.
    fn plane(p: &FakePlatform, offset: u64, bytes_per_row: u64) -> OutputPlane<FakePlatform> {
        let buffer = (p.device().new_buffer_of_length(OnFault::Return, 1 << 16, 0))
            .ok()
            .flatten()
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
        let input = (p.device().new_buffer_of_length(OnFault::Return, 1 << 16, 0))
            .ok()
            .flatten()
            .expect("the fake makes buffers");
        let (luma, chroma) = (plane(&p, 0, 128), plane(&p, 0, 128));
        let copies = [(&luma, 0, 4), (&chroma, 4 * 128, 2)];
        p.script().push(COPY, Step::Nil);
        let refused = copy_frame::<FakePlatform>(&queue, &input, &copies, 128, 100);
        assert!(matches!(refused, Copied::Refused(_)), "{refused:?}");
        assert_eq!(p.call_log().count(COPY), 1, "the refused copy alone");
        assert_eq!(p.call_log().count("commit"), 0, "nothing submitted");

        let next = copy_frame::<FakePlatform>(&queue, &input, &copies, 128, 100);
        assert_eq!(next, Copied::Written);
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
        let input = (p.device().new_buffer_of_length(OnFault::Return, 1 << 16, 0))
            .ok()
            .flatten()
            .expect("the fake makes buffers");
        let image = |format, width| {
            let made = p.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width,
                height: 4,
                ..TextureDesc::default()
            });
            (p.device().new_texture(OnFault::Return, &made))
                .ok()
                .flatten()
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
        assert_eq!(written, Copied::Written);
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
        assert!(matches!(declined, Copied::Declined(_)), "{declined:?}");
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

    /// Each frame whose GPU copy the platform refused is counted ([`NVENC_COPY_REFUSED`]), and
    /// logged at WARN once a boot for each kind of reason: two of one and one of another make
    /// two lines.
    #[test]
    fn each_refused_copy_is_counted_and_logged_once_a_kind() {
        use reims_vgpu_vulkan::core::logging;
        use reims_vgpu_vulkan::core::sync::Mutex;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
        ));
        let before = crate::platform::counted(NVENC_COPY_REFUSED);
        for why in [
            "the blit encoder of command buffer 1",
            "the blit encoder of command buffer 2",
            "a command buffer",
        ] {
            copy_refused(why);
        }
        logging::clear_hook();
        let refused = crate::platform::counted(NVENC_COPY_REFUSED) - before;
        assert_eq!(refused, 3);
        let lines = lines.lock().clone();
        let said = (lines.iter())
            .filter(|line| line.contains("the platform refused the GPU's copy"))
            .count();
        assert_eq!(said, 2, "{lines:?}");
    }
}
