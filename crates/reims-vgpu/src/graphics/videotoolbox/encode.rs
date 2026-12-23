//! VideoToolbox's paravirtual encoders on a Mac host's own VideoToolbox ([`VtGuestEncoder`],
//! `super::super::vt`): an arm64 guest's encoders, one for each codec of which the host's hardware
//! encodes a profile (`super::VtVideo::guest_encoders`), each a hardware session made with the
//! properties the guest set (`reims_vgpu_video::videotoolbox::Encoder`, whose module doc says how
//! they are given back to VideoToolbox, why no frame is reordered or held back, and how many are
//! under way at once).
//!
//! - **A frame is not encoded in place.** VideoToolbox's hardware encoder reads an IOSurface, and
//!   no public call makes one over memory the process already has: IOSurface's properties name no
//!   memory for the surface. `CVPixelBufferCreateWithPlanarBytes` makes a pixel buffer over the
//!   guest's pages with no IOSurface, which VideoToolbox encodes, but it costs 2 ms more wall time
//!   and 0.7 ms more CPU a frame: on the M3 Max a 4K H.264 frame so given took 23.5 ms at the
//!   median and 994 µs of the process's CPU, against 21.4 ms and 287 µs in a pool buffer, the copy
//!   into it left out (**measured**, macOS 27.0.1, job m3-max-85287; `docs/video/bugs.md`, D35).
//!   The guest's pages would have to be an IOSurface's own: QEMU mapping a host IOSurface's memory
//!   into the guest at its surface's pages under HVF, with the C API carrying the surface. So each
//!   frame goes by one copy.
//! - **A frame goes by one GPU copy.** The device's GPU copies each plane's rows of the stream
//!   from the Shared buffer over the guest surface's pages, which the session hands over, into a
//!   pixel buffer of the session's own pool, an IOSurface whose memory the platform imports as the
//!   decoder's are (`super::Imports`): one copy a plane where the two pitches agree, else one a
//!   row, under the surface's write lock. Each frame so copied is counted ([`GPU_COPIED`]), with
//!   the KiB of its planes' rows ([`GPU_COPIED_KIB`]), and so is each import, as made or kept
//!   ([`IMPORTS_MADE`], [`IMPORTS_REUSED`]). A real Mac's encoder reads the guest's surface
//!   itself, so this is a copy a frame more than a Mac makes: 3.1 MB a 1080p 8-bit frame.
//! - **The CPU's copy is the fallback**, through the host's view of the guest's pages, where the
//!   session hands no buffer or the platform takes no import: counted ([`CPU_COPIED`], logged once
//!   a reason). It follows only a GPU copy refused before anything was committed; a copy that
//!   fails once committed fails the frame, as the decoder's does.
//! - **Its samples** are VideoToolbox's, each given back with its frame's own times (a decode
//!   time VideoToolbox gave none of is the frame's presentation time), an IDR picture's type where
//!   it is a sync sample and a P picture's otherwise, its attachments' flags, and the
//!   configuration record with the first sample and the first after it changes. A frame
//!   VideoToolbox dropped comes back with no data. A frame's output comes back from its own call,
//!   a later one or [`GuestEncoder::come_out`], as it came; frames still out where a call's wait
//!   for an output ended without it are counted ([`OUTPUTS_LATE`]).
//! - **The guest's surface is read before its call returns**: the copy into the pool buffer is
//!   waited for, and VideoToolbox then holds that buffer alone until the frame is out.
//! - **A change** before the first frame makes a new session of it. After the first frame the
//!   running session takes the bitrate, the frame rate, the key-frame interval and
//!   `MaxFrameDelayCount` from the next frame, its rate control `rate_past_first_frame`'s, and
//!   the rest is taken and left out, the running sequence keeping it to its end, as the other
//!   arms' encoders do.

use std::collections::VecDeque;
use std::sync::Arc;

use reims_vgpu_video::codec::encode::{Coded, EncodedSample, FailedSample, FrameType, InputFormat};
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::core::surfaces::PlaneLayout;
use reims_vgpu_video::paravirt::{EncoderConfig, Ready, SourceFrame};
use reims_vgpu_video::videotoolbox::{self as vt, Encoder, Output};
use reims_vgpu_vulkan::core::num::ToUsize as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};

use super::super::decode::{GuestEncoder, GuestSource, rate_past_first_frame};
use super::super::vt::surface_view;
use super::super::vt_encode::source_planes;
use super::{Imports, PAGE, PlaneCopy, Uncopied, gpu_copy};

/// The counts' code of a source frame the GPU copied into VideoToolbox's surface (module doc).
pub(crate) const GPU_COPIED: &str = "video-vt-frames-gpu-copied";

/// The counts' code of the KiB of the planes' rows the GPU copied (module doc), counted per frame.
pub(crate) const GPU_COPIED_KIB: &str = "video-vt-encode-gpu-copied-kib";

/// The counts' code of a source frame the CPU copied into VideoToolbox's surface (module doc).
pub(crate) const CPU_COPIED: &str = "video-vt-frames-cpu-copied";

/// The counts' code of an import of a pool buffer's IOSurface made for a frame's copy.
pub(crate) const IMPORTS_MADE: &str = "video-vt-encode-imports-made";

/// The counts' code of an import of a pool buffer's IOSurface kept from an earlier frame.
pub(crate) const IMPORTS_REUSED: &str = "video-vt-encode-imports-reused";

/// The counts' code of a frame still out where a call's wait for an output ended (module doc).
pub(crate) const OUTPUTS_LATE: &str = "video-vt-encode-outputs-late";

/// A VideoToolbox paravirtual encoder on the host's own (module doc), its source frames read from
/// the surfaces the guest lends.
pub(super) struct VtGuestEncoder<P: Platform> {
    device: P::Device,
    runtime: Arc<dyn Runtime>,
    encoder: Encoder,
    config: EncoderConfig,
    /// Whether VideoToolbox took a frame: until then, a change makes a new session.
    encoded: bool,
    imports: Imports<P>,
    /// The queue of its frames' copies, made at the first.
    queue: Option<P::CommandQueue>,
    /// The frames VideoToolbox took whose output has not come, oldest first.
    pending: VecDeque<SourceFrame>,
    /// What to ring as an output comes, which a new session is told too.
    ready: Option<Ready>,
}

/// The error of a session's make, to the arm: a stream or property VideoToolbox does not take
/// (`kVTPropertyNotSupportedErr` -12900, `kVTParameterErr` -12902,
/// `kVTCouldNotFindVideoEncoderErr` -12908) is one it does not encode, anything else its
/// malfunction.
fn open_error(error: vt::VtError) -> VideoError {
    match error.status {
        -12900 | -12902 | -12908 => VideoError::Unsupported(error.to_string()),
        _ => VideoError::Malfunction(error.to_string()),
    }
}

/// The error of a frame's encode, to the arm: `kVTParameterErr` (-12902) a frame it does not
/// take, anything else its malfunction.
fn encode_error(error: vt::VtError) -> VideoError {
    match error.status {
        -12902 => VideoError::Unsupported(error.to_string()),
        _ => VideoError::Malfunction(error.to_string()),
    }
}

impl<P: Platform> VtGuestEncoder<P> {
    /// An encoder of `config` on the host's hardware encoder, its frames copied by `device`'s
    /// GPU, its waits on `runtime`'s clock.
    pub(super) fn new(
        device: &P::Device,
        runtime: &Arc<dyn Runtime>,
        config: &EncoderConfig,
    ) -> Result<Self, VideoError> {
        let encoder = Encoder::new(config, Arc::clone(runtime)).map_err(open_error)?;
        Ok(Self {
            device: device.clone_ref(),
            runtime: Arc::clone(runtime),
            encoder,
            config: config.clone(),
            encoded: false,
            imports: Imports::counted(IMPORTS_MADE, IMPORTS_REUSED),
            queue: None,
            pending: VecDeque::new(),
            ready: None,
        })
    }

    /// Writes `source`'s frame into `surface`, a pool buffer's IOSurface locked for writing, by
    /// `copies`: by the GPU where the source has a buffer and the copy is not declined, else by
    /// the CPU (module doc).
    fn fill(
        &mut self,
        source: &GuestSource<'_, P>,
        surface: &vt::Surface,
        copies: &[PlaneCopy],
    ) -> Result<(), VideoError> {
        let length = surface.alloc_size().div_ceil(PAGE) * PAGE;
        let by_gpu = match source.buffer {
            None => Err(Uncopied::Declined(
                "the session handed no buffer over the guest's surface".to_owned(),
            )),
            Some(buffer) => (self.imports.of(&self.device, surface, length))
                .map_err(Uncopied::Declined)
                .and_then(|target| {
                    let queue = match &self.queue {
                        Some(queue) => queue,
                        None => {
                            let made = self.device.new_command_queue().ok_or_else(|| {
                                Uncopied::Declined(
                                    "the frames' copies: no command queue".to_owned(),
                                )
                            })?;
                            self.queue.insert(made)
                        }
                    };
                    gpu_copy::<P>(queue, buffer, &target, copies)
                }),
        };
        match by_gpu {
            Ok(()) => {
                let bytes: usize = copies.iter().map(PlaneCopy::bytes).sum();
                reims_vgpu_vulkan::answer::count_kind(GPU_COPIED);
                let kib = bytes.div_ceil(1024) as u64;
                reims_vgpu_vulkan::answer::count_measure_by(GPU_COPIED_KIB, kib);
                Ok(())
            }
            Err(Uncopied::Declined(why)) => {
                copied_by_cpu(&why);
                cpu_fill(source, surface, copies)
            }
            Err(Uncopied::Failed(why)) => Err(VideoError::Malfunction(why)),
        }
    }

    /// The results of `outputs`, each given back as its frame came (module doc); an output of no
    /// frame taken, which VideoToolbox never gives, is logged and left out.
    fn coded(&mut self, outputs: Vec<Output>) -> Vec<Coded<VideoError>> {
        let mut coded = Vec::with_capacity(outputs.len());
        for output in outputs {
            let at = self.pending.iter().position(|f| f.id == output.tag);
            let Some(frame) = at.and_then(|at| self.pending.remove(at)) else {
                log::warn!(
                    "hardware video: a VideoToolbox output of frame {}, which it was not given",
                    output.tag
                );
                continue;
            };
            let sample = |data, sync, depends_on_others, is_depended_on, dts, configuration| {
                EncodedSample {
                    id: frame.id,
                    data,
                    pts: frame.pts,
                    dts,
                    duration: frame.duration,
                    // A sample's type has no I picture but an IDR one; its flags say what it is.
                    frame_type: match sync {
                        true => FrameType::Idr,
                        false => FrameType::P,
                    },
                    is_sync: sync,
                    depends_on_others,
                    is_depended_on,
                    configuration,
                }
            };
            coded.push(match output.result {
                Ok(Some(s)) => Ok(sample(
                    s.data,
                    s.sync,
                    s.depends_on_others,
                    s.is_depended_on,
                    s.dts.unwrap_or(frame.pts),
                    s.configuration,
                )),
                // Dropped: no data, which the session emits as `kVTEncodeInfo_FrameDropped`.
                Ok(None) => Ok(sample(Vec::new(), false, true, false, frame.pts, None)),
                Err(error) => Err(FailedSample {
                    id: frame.id,
                    error: Some(encode_error(error)),
                }),
            });
        }
        coded
    }
}

impl<P: Platform> GuestEncoder<P> for VtGuestEncoder<P> {
    fn encode(
        &mut self,
        source: &GuestSource<'_, P>,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<VideoError>>, VideoError> {
        let settings = &self.config.settings;
        let planes = source_planes(source, settings)?;
        let size = (settings.width, settings.height);
        let format = settings.input_format();
        let buffer = (self.encoder.frame_buffer()).map_err(encode_error)?;
        let surface = (buffer.surface())
            .ok_or_else(|| VideoError::Malfunction("a pool buffer in no IOSurface".to_owned()))?;
        let layout = (surface.planes())
            .ok_or_else(|| VideoError::Malfunction("a pool buffer's planes".to_owned()))?;
        let copies = source_copies(
            &planes,
            &layout,
            size,
            format,
            source.memory.length(),
            surface.alloc_size(),
        )
        .map_err(VideoError::Unsupported)?;
        {
            let _lock = surface.lock_write().map_err(encode_error)?;
            self.fill(source, &surface, &copies)?;
        }
        let encoded = (self.encoder)
            .encode(
                &buffer,
                frame.pts,
                frame.duration,
                frame.force_key_frame,
                frame.id,
            )
            .map_err(encode_error)?;
        self.encoded = true;
        self.pending.push_back(*frame);
        if encoded.late > 0 {
            reims_vgpu_vulkan::answer::count_kind_by(OUTPUTS_LATE, encoded.late as u64);
        }
        Ok(self.coded(encoded.outputs))
    }

    fn rings(&mut self, ready: Ready) {
        self.encoder.rings(ready.clone());
        self.ready = Some(ready);
    }

    fn come_out(&mut self) -> Vec<Coded<VideoError>> {
        let outputs = self.encoder.come_out();
        self.coded(outputs)
    }

    /// Every frame VideoToolbox holds, and each frame's result; a frame taken that gives nothing
    /// back is the session's to answer as lost.
    fn flush(&mut self) -> Result<Vec<Coded<VideoError>>, VideoError> {
        let flushed = self.encoder.flush().map_err(encode_error);
        let coded = flushed.map(|outputs| self.coded(outputs));
        // Whatever came of it, the session has answered every frame taken: an output of one that
        // comes later is no frame's.
        self.pending.clear();
        coded
    }

    /// Before the first frame a new session of `config`; after it the bitrate, the frame rate, the
    /// key-frame interval and `MaxFrameDelayCount` from the next frame, its rate control `rate_past_first_frame`'s, and
    /// the rest left out (module doc). A change the session refuses leaves it as it was.
    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), VideoError> {
        if !self.encoded {
            if *config != self.config {
                self.encoder =
                    Encoder::new(config, Arc::clone(&self.runtime)).map_err(open_error)?;
                if let Some(ready) = &self.ready {
                    self.encoder.rings(ready.clone());
                }
                self.config = config.clone();
            }
            return Ok(());
        }
        let running = &self.config.settings;
        let mut taken = self.config.clone();
        let asked = &config.settings;
        taken.settings.rate_control =
            rate_past_first_frame(running.rate_control, asked.rate_control);
        taken.settings.frame_rate = asked.frame_rate;
        taken.settings.key_frame_interval = asked.key_frame_interval;
        taken.settings.key_frame_interval_duration = asked.key_frame_interval_duration;
        taken.settings.max_frame_delay = asked.max_frame_delay;
        if taken != self.config {
            self.encoder.retune(&taken).map_err(open_error)?;
            self.config = taken;
        }
        Ok(())
    }
}

/// The copies of a frame of `width` by `height` samples of `format` from the guest's surface,
/// its planes `planes` inside `source_length` bytes, into a pool buffer's IOSurface whose planes
/// lie as `surface` inside `surface_length` bytes: each plane's rows of the stream (chroma's half
/// of them in 4:2:0), `width` samples' bytes each; `Err` says why not.
pub(crate) fn source_copies(
    planes: &[PlaneLayout; 2],
    surface: &[vt::SurfacePlane],
    (width, height): (u32, u32),
    format: InputFormat,
    source_length: usize,
    surface_length: usize,
) -> Result<Vec<PlaneCopy>, String> {
    if surface.len() != planes.len() {
        return Err(format!("a pool buffer of {} planes", surface.len()));
    }
    let row_bytes = width.to_usize() * format.bytes_per_sample();
    let rows = [height.to_usize(), format.chroma_rows(height).to_usize()];
    (planes.iter().zip(surface).zip(rows))
        .map(|((plane, target), rows)| {
            let copy = PlaneCopy {
                source: plane.offset,
                source_pitch: plane.bytes_per_row,
                destination: target.offset,
                destination_pitch: target.bytes_per_row,
                row_bytes,
                rows,
            };
            if row_bytes > plane.bytes_per_row
                || row_bytes > target.bytes_per_row
                || row_bytes > target.width * target.bytes_per_element
                || rows > target.height
            {
                return Err(format!(
                    "a frame's {rows} rows of {row_bytes} bytes pass a plane of the pool buffer"
                ));
            }
            let (source_end, destination_end) = copy.ends();
            if source_end > source_length || destination_end > surface_length {
                return Err("a plane passes its memory".to_owned());
            }
            Ok(copy)
        })
        .collect()
}

/// Notes `why` a frame was copied by the CPU: counted ([`CPU_COPIED`]), the first of each kind of
/// `why` logged, whatever encoder copied it, the rest at debug (docs/conventions.md).
pub(super) fn copied_by_cpu(why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        CPU_COPIED, kind: why,
        "hardware video: a VideoToolbox source frame copied by the CPU: {why}"
    );
}

/// Copies `copies` from `source`'s pages, through the host's view of them, into `surface`, locked
/// for writing, by the CPU.
fn cpu_fill<P: Platform>(
    source: &GuestSource<'_, P>,
    surface: &vt::Surface,
    copies: &[PlaneCopy],
) -> Result<(), VideoError> {
    let base = (surface.base_address())
        .ok_or_else(|| VideoError::Malfunction("an IOSurface with no base address".to_owned()))?;
    let view = surface_view(source.memory)?;
    for copy in copies {
        for (from, to, size) in copy.runs() {
            // SAFETY: `from..from + size` lies inside the guest surface's `length` bytes, which
            // lie inside the view ([`surface_view`]), which `view.hold` keeps mapped, and `to..to +
            // size` inside the IOSurface's allocation (`source_copies`' checks), locked for
            // writing; the guest's kext holds its surface lent, its pages wired, until the host's
            // `rels`, sent once the frame is encoded and emitted.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    view.first.as_ptr().add(view.offset + from),
                    base.as_ptr().add(to),
                    size,
                );
            }
        }
    }
    drop(view);
    Ok(())
}
