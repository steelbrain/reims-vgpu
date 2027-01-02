//! VideoToolbox's paravirtual decoders on the host's hardware video ([`VtBackend`]): the backend
//! of the decoder sessions of [`Host`](reims_vgpu_video::paravirt::Host), which an arm64 guest's
//! VideoToolbox, and an x86-64 macOS 14 guest's where the host decodes AV1 (`vt_lists` in
//! `graphics.rs`), runs over the device's `VT_MESSAGE`s. Each
//! session's decoder is one of the video arm's [`GuestDecoder`]s, and each of its pictures lands
//! in the IOSurface the guest's kext lent for it ([`GuestSurface`]), through a view of the
//! surface's guest RAM pages
//! ([`LentViews::view`]), laid out as the kext read the surface ([`layout_of`]). The arm's decoder
//! answers once the picture is there; the session then emits the frame, and lets go of the
//! surface with a `rels`. A decode that fails while the hardware's work, which may still write the
//! surface, ran past its deadline is answered once the device is done with that work, up to
//! [`STALL_HOLD`], and the process dies past it ([`answered_once_written`]): the surface goes back
//! to the guest only once nothing of the host's can write it. A decoder whose 4:4:4 pictures the
//! device's GPU writes ([`GuestDecoder::lands_4_4_4_by_gpu`]) is handed, for a 4:4:4 surface, a
//! Shared buffer of the device's over the surface's pages ([`LentViews::buffer_over`]), which the
//! GPU writes them in place through. Every other decoder may ask for that buffer at a picture
//! ([`GuestOutput::buffer_on_ask`]): VA-API's, whose GPU copies a picture into the surface only
//! once the driver declined to write it there in place; it is made at the surface's first such
//! picture and kept with its view, and no surface whose pictures land otherwise has one.
//!
//! Its paravirtual encoders are the arm's too ([`VtEncoderBackend`]): each session's encoder is
//! one of the arm's [`GuestEncoder`]s, which reads each source frame from the IOSurface the guest
//! lent for it, through a view of its pages laid out as the kext read the surface, and a Shared
//! buffer of the device's over them, for the device's GPU to read them in place
//! ([`LentViews::buffer_over`]); or, where the GPU wrote the frame and it lies in the surface's
//! device cache alone ([`lent_frame`]), in the GPU's own memory (`super::vt_stage`). The session
//! emits the samples, and lets go of each frame's surface once it is encoded and emitted.
//!
//! A decoder or encoder keeps the views of the last [`VIEWS_KEPT`] surfaces it used, by their
//! runs, as VideoToolbox's pool lends the same few surfaces again and again: a view maps the
//! guest's RAM, so a kept one never goes stale, and what the arm made of its memory (the driver's
//! import of it) is kept with it, as is a buffer over it.
//!
//! Measured on 12-02 (an arm64 macOS 27 guest on an M3 Max, job 80347): a movie player's
//! decoder session of a 1080p H.264 or HEVC movie (libx264's and libx265's default presets) was
//! lent 11 to 14 surfaces in rotation, each lent again after up to 11 others, and never on other
//! pages. A decoder that kept 8 views made a new view, and the arm a new import of it, for 79 to
//! 95% of those sessions' pictures; one that keeps each of its pool's views makes one a surface.
//! A decoder session of the guest's own decode check was lent one surface.

use std::cell::OnceCell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE,
    RGFX_VT_SURFACE_PLANES, RgfxVtSurface,
};
use reims_vgpu_video::codec::encode::{Coded, FailedSample};
use reims_vgpu_video::core::backend::{BackendError as VideoError, Chroma, PixelFormat};
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView};
use reims_vgpu_video::core::device_wait::KeptMark;
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceLayout};
use reims_vgpu_video::paravirt::status::{self, OsStatus};
use reims_vgpu_video::paravirt::{
    Backend, BackendDecoder, BackendEncoder, Codec, DecodeError, Decoded, DecoderConfig,
    EncoderBackend, EncoderConfig, LentSurface, OutputAlignment, Ready, SourceFrame, Stream,
    TileLimits, TileRegion,
};
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::platform::values::PagesPlane;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};

use super::decode::{
    GraphicsVideo, GuestDecoder, GuestEncoder, GuestOutput, GuestSource, LentFrame, LentPlane,
    LentView, LentViews,
};
use super::video_host::{STALL_HOLD, hold_while_kept, kept_since};
use super::vt_stage::Stage;
use super::{GuestSurface, VtSurface};

/// Counted at each VideoToolbox picture whose decode failed while the hardware's work into the
/// guest's surface ran past its deadline, its answer held until the device is done with the work
/// ([`answered_once_written`]).
pub(super) const VT_DECODE_STALL_HELD: &str = "vt-decode-stall-held";

/// Counted at each VideoToolbox decode that failed, the guest answered its status: its line is
/// logged once a boot for each kind of reason ([`decode_failed`]; docs/conventions.md, "Each
/// degradation is logged once per boot, then counted").
pub(super) const VT_DECODE_FAILED: &str = "vt-decode-failed";

/// Counted at each VideoToolbox picture that predicts from a reference picture its session's
/// decoder does not hold (a session that starts at a picture that is no random access point), the
/// guest answered `kVTVideoDecoderReferenceMissingErr` with the frame dropped and no buffer: no
/// failed decode, and not counted as one ([`reference_missing`]). Logged once a boot. What the
/// guest sees: docs/video/devices.md, "A picture whose reference is missing".
pub(super) const VT_DECODE_REFERENCE_MISSING: &str = "vt-decode-reference-missing";

/// Counted at each VideoToolbox encode that failed, as [`VT_DECODE_FAILED`] is
/// ([`encode_failed`]).
pub(super) const VT_ENCODE_FAILED: &str = "vt-encode-failed";

/// Counted at each VideoToolbox source frame read in its surface's device cache, in the GPU's own
/// memory ([`lent_frame`]). No degradation.
const VT_SOURCES_IN_CACHE: &str = "vt-encode-sources-in-cache";

/// Counted at each message that names a device cache the host can't read the frame in, which the
/// guest sends again by the surface's pages ([`lent_frame`]). No degradation: the frame is the same.
pub(super) const VT_SOURCES_PAGES_FIRST: &str = "vt-encode-sources-pages-first";

/// Counted at each VideoToolbox encoder session the arm made no encoder for, the guest's session
/// refused at its start: its line is logged once a boot for each kind of reason
/// (`VtEncoderBackend`'s `open`; docs/conventions.md).
pub(super) const VT_ENCODER_OPEN_FAILED: &str = "vt-encoder-open-failed";

/// The counts' code of a VideoToolbox picture the device's GPU copied into the surface the guest
/// lent: on a Mac host from VideoToolbox's IOSurface (`videotoolbox`'s module doc), on VA-API from
/// a scratch the driver's video processing wrote, where the driver declined to write the surface
/// in place (`vaapi`'s `VaGuestDecoder`). Counted per picture: one GPU pass a picture that a Mac,
/// whose decoder writes the guest's surface, does not make. The Mac host's copy:
/// docs/video/bugs.md, D29.
pub(crate) const GPU_COPIED: &str = "video-vt-pictures-gpu-copied";

/// The counts' code of the KiB of the planes' rows the GPU copied into a surface the guest lent
/// ([`GPU_COPIED`]), counted per picture. No Windows arm copies so. One GPU pass a picture that a
/// Mac does not make. The Mac host's copy: docs/video/bugs.md, D29.
#[cfg(unix)]
pub(crate) const GPU_COPIED_KIB: &str = "video-vt-gpu-copied-kib";

/// The counts' code of a VideoToolbox picture the CPU copied into the surface the guest lent, the
/// arm's GPU copy not taken (`videotoolbox`'s module doc; on VA-API, `vaapi`'s
/// `VaGuestDecoder`): the fallback, a degradation, counted per picture, its reason logged once a
/// decoder.
pub(crate) const CPU_COPIED: &str = "video-vt-pictures-cpu-copied";

/// The landing [`answered_once_written`] holds, as its death names it.
const IN_SURFACE: &str = "a VideoToolbox picture's landing in the surface the guest lent";

/// The views a decoder or encoder keeps, of the surfaces it used last: past the measured pools
/// of 11 to 14 surfaces (the module doc), with room for a pool of a stream that keeps more
/// reference pictures. A kept view holds a mapping of guest RAM and the arm's import of it, and
/// no copy of its bytes.
const VIEWS_KEPT: usize = 32;

/// The host's view of the pages of a surface the guest lent, whose memory is `memory`, for the
/// CPU to reach them: from its offset, the view holds the surface's length whole.
pub(super) fn surface_view(memory: &dyn DeviceMemory) -> Result<HostView, VideoError> {
    let view = (memory.host_view()).map_err(|error| VideoError::Malfunction(error.to_string()))?;
    if (view.offset.checked_add(memory.length())).is_none_or(|end| end > view.size) {
        return Err(VideoError::Malfunction(
            "the host's view is shorter than the surface".to_owned(),
        ));
    }
    Ok(view)
}

/// The host's hardware video as VideoToolbox's decoder sessions take it.
pub(super) struct VtBackend<P: Platform> {
    video: Arc<dyn GraphicsVideo<P>>,
    views: LentViews<P>,
    device: P::Device,
    clock: Arc<dyn Runtime>,
}

impl<P: Platform> VtBackend<P> {
    /// The backend of `video`'s guest decoders, landing in views `views` makes, and in buffers
    /// of `device`'s over them where a decoder's GPU writes them, a stalled decode's answer held
    /// on `clock` ([`answered_once_written`]).
    pub(super) fn new(
        video: Arc<dyn GraphicsVideo<P>>,
        views: LentViews<P>,
        device: P::Device,
        clock: Arc<dyn Runtime>,
    ) -> Self {
        Self {
            video,
            views,
            device,
            clock,
        }
    }
}

/// The device's number of `codec` (`RGFX_VIDEO_CODEC_*`); AV1's is the host's own
/// (`super::av1::HOST_VIDEO_CODEC_AV1`).
fn codec_of(codec: Codec) -> u32 {
    match codec {
        Codec::H264 => RGFX_VIDEO_CODEC_H264,
        Codec::Hevc => RGFX_VIDEO_CODEC_HEVC,
        Codec::Av1 => super::av1::HOST_VIDEO_CODEC_AV1,
        Codec::Vp9 => RGFX_VIDEO_CODEC_VP9,
    }
}

impl<P: Platform> Backend for VtBackend<P> {
    /// The arm's answer ([`GraphicsVideo::guest_declines`]).
    fn declines(&self, stream: &Stream) -> Option<String> {
        self.video.guest_declines(codec_of(stream.codec), stream)
    }

    /// The arm's answer ([`GraphicsVideo::guest_output_alignment`]).
    fn output_alignment(&self, width: u32, height: u32, sample_bytes: u32) -> OutputAlignment {
        self.video
            .guest_output_alignment(width, height, sample_bytes)
    }

    /// The arm's answer ([`GraphicsVideo::guest_tile_alignment`]).
    fn tile_alignment(&self) -> OutputAlignment {
        self.video.guest_tile_alignment()
    }

    fn is_gone(&self) -> bool {
        self.video.is_gone()
    }

    fn open(&self, config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        let codec = codec_of(config.codec);
        let decoder =
            (self.video.guest_decoder(codec)).ok_or(status::COULD_NOT_FIND_VIDEO_DECODER)?;
        // Tiles as large and small as the arm decodes pictures of the codec, where it lands parts.
        let tiles = (decoder.decodes_regions())
            .then(|| self.video.caps())
            .and_then(|caps| {
                let entry =
                    (caps.iter()).find(|c| c.codec == codec && c.direction == RGFX_VIDEO_DECODE)?;
                Some(TileLimits {
                    max_width: entry.max_size[0],
                    max_height: entry.max_size[1],
                    min_width: entry.min_size[0],
                    min_height: entry.min_size[1],
                })
            });
        Ok(Box::new(VtDecoder {
            decoder,
            views: self.views.clone(),
            device: self.device.clone_ref(),
            clock: Arc::clone(&self.clock),
            kept: VecDeque::new(),
            tiles,
            told_slow: false,
            landed: false,
        }))
    }
}

/// One session's decoder, and the views of the surfaces it landed in last, each with the buffer
/// over its pages, or why there is none, once one was asked for.
struct VtDecoder<P: Platform> {
    decoder: Box<dyn GuestDecoder<P>>,
    views: LentViews<P>,
    device: P::Device,
    /// The clock a stalled decode's answer is held on ([`answered_once_written`]).
    clock: Arc<dyn Runtime>,
    kept: Kept<OnceCell<Result<P::Buffer, String>>>,
    /// The tiles it decodes into regions of an output, where the arm lands parts of pictures.
    tiles: Option<TileLimits>,
    /// Whether a decode of [`SLOW_DECODE`] was logged: a session's first one is.
    told_slow: bool,
    /// Whether a picture landed: the driver's code its decodes used is then in memory.
    landed: bool,
}

/// Keeps what of the driver's code a session that landed a picture had in use, for the next one's
/// first decode.
impl<P: Platform> Drop for VtDecoder<P> {
    fn drop(&mut self) {
        if self.landed {
            reims_vgpu_video::library_pages::remember_used();
        }
    }
}

/// How long a decode takes, from the surface's mapping to its picture landed, to be logged with
/// the steps it stood in: a person sees such a picture come late.
const SLOW_DECODE: Duration = Duration::from_secs(1);

/// The views (`V`) a decoder or encoder keeps, by their runs and bytes, the newest last, each
/// with what it made of the view (`T`: an encoder's buffer over it).
type Kept<T, V = LentView> = VecDeque<(Vec<(u64, u64)>, u64, V, T)>;

/// The view of the surface of `length` bytes in `runs`, and what was made of it: one of `kept`,
/// or one `views` makes now, kept with `T`'s default ([`kept_or_made`]).
fn view_of<'a, P: Platform, T: Default>(
    kept: &'a mut Kept<T>,
    views: &LentViews<P>,
    runs: &[(u64, u64)],
    length: u64,
) -> Result<(&'a LentView, &'a mut T), String> {
    kept_or_made(kept, runs, length, || views.view(runs, length))
}

/// The view of the surface of `length` bytes in `runs`, and what was made of it: one of `kept`,
/// or one `make` makes now, kept with `T`'s default. It is kept as the newest, and the oldest
/// goes where [`VIEWS_KEPT`] are kept.
fn kept_or_made<'a, V, T: Default>(
    kept: &'a mut Kept<T, V>,
    runs: &[(u64, u64)],
    length: u64,
    make: impl FnOnce() -> Result<V, String>,
) -> Result<(&'a V, &'a mut T), String> {
    let at = (kept.iter()).position(|(r, n, _, _)| r.as_slice() == runs && *n == length);
    let view = match at.and_then(|at| kept.remove(at)) {
        Some(found) => found,
        None => (runs.to_vec(), length, make()?, T::default()),
    };
    if kept.len() == VIEWS_KEPT {
        kept.pop_front();
    }
    kept.push_back(view);
    let (_, _, view, made) = kept.back_mut().ok_or("no view kept")?;
    Ok((view, made))
}

/// `status`, of a decode that failed for `why`: counted ([`VT_DECODE_FAILED`]), and logged
/// once a boot for each kind of reason, the logger's kind being the reason's class
/// (docs/conventions.md).
fn decode_failed(status: OsStatus, why: &str) -> OsStatus {
    reims_vgpu_vulkan::counted_warn!(
        VT_DECODE_FAILED, kind: why,
        "hardware video: a VideoToolbox decode failed ({status}): {why}"
    );
    status
}

/// [`decode_failed`], ahead of the decoder.
fn untaken(status: OsStatus, why: &str) -> DecodeError {
    DecodeError::Untaken(decode_failed(status, why))
}

/// [`decode_failed`], by the decoder, which its next pictures' decodes take into account.
fn taken(status: OsStatus, why: &str) -> DecodeError {
    DecodeError::Taken(decode_failed(status, why))
}

/// The answer to a picture whose reference picture the decoder does not hold, for `why`: counted
/// ([`VT_DECODE_REFERENCE_MISSING`]) and logged once a boot, and answered
/// [`Decoded::ReferenceMissing`], which the session emits as `kVTVideoDecoderReferenceMissingErr`
/// with the frame dropped and no buffer, as every arm's decoder answers it, for every codec. A
/// Mac's hardware decoders answer such a picture each their own way (docs/video/devices.md, "A
/// picture whose reference is missing").
fn reference_missing(why: &str) -> Decoded {
    reims_vgpu_vulkan::answer::count_kind(VT_DECODE_REFERENCE_MISSING);
    log::info!(
        kind:% = VT_DECODE_REFERENCE_MISSING;
        "hardware video: a VideoToolbox picture predicts from a reference its decoder does not \
         hold ({why}): answered {} with the frame dropped ({VT_DECODE_REFERENCE_MISSING}; the \
         rest are counted)",
        status::VIDEO_DECODER_REFERENCE_MISSING
    );
    Decoded::ReferenceMissing
}

impl<P: Platform> BackendDecoder for VtDecoder<P> {
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
    ) -> Result<Decoded, DecodeError> {
        self.land(parameter_sets, access_unit, output, None)
    }

    fn forget_pictures(&mut self) {
        self.decoder.forget_pictures();
    }

    fn tile_limits(&self) -> Option<TileLimits> {
        self.tiles
    }

    fn decode_tile(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
        region: TileRegion,
    ) -> Result<Decoded, DecodeError> {
        if self.tiles.is_none() {
            return Err(DecodeError::Untaken(status::UNIMPLEMENTED));
        }
        self.land(parameter_sets, access_unit, output, Some(region))
    }
}

impl<P: Platform> VtDecoder<P> {
    /// Decodes `access_unit` after `parameter_sets` into `output`: its picture into the whole
    /// surface, or `region` of it at the region's place. An output that takes no picture leaves the
    /// access unit to be handed over again ([`DecodeError::Untaken`]).
    fn land(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
        region: Option<TileRegion>,
    ) -> Result<Decoded, DecodeError> {
        let Some(GuestSurface(surface, ..)) = output.as_any().downcast_ref::<GuestSurface>() else {
            return Err(untaken(status::PARAMETER, "an output no guest lent"));
        };
        let layout = match layout_of(&surface.surface) {
            Ok(layout) => layout,
            Err(why) => {
                return Err(untaken(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT, &why));
            }
        };
        let layout = match region.map(|region| region_layout(&layout, region)) {
            None => layout,
            Some(Ok(layout)) => layout,
            Some(Err(why)) => return Err(untaken(status::PARAMETER, &why)),
        };
        let began = self.clock.now();
        let (view, buffer) = match view_of(
            &mut self.kept,
            &self.views,
            &surface.runs,
            surface.surface.length,
        ) {
            Ok(view) => view,
            Err(why) => return Err(untaken(status::VIDEO_DECODER_MALFUNCTION, &why)),
        };
        // A buffer over the surface's pages, for a decoder whose GPU writes every picture, or
        // over an 8-bit 4:4:4 surface's, for one whose GPU writes those; for any other, made at
        // its ask, once a picture of the surface needs it.
        let four_four_four = PixelFormat::from_fourcc(layout.pixel_format)
            .is_some_and(|format| format.is_4_4_4() && format.bit_depth() == 8);
        let by_gpu =
            self.decoder.lands_by_gpu() || (four_four_four && self.decoder.lands_4_4_4_by_gpu());
        let (views, device): (&LentViews<P>, &P::Device) = (&self.views, &self.device);
        let buffer: &OnceCell<Result<P::Buffer, String>> = buffer;
        let made = || buffer.get_or_init(|| views.buffer_over(device, view));
        let on_ask = || made().as_ref().map_err(Clone::clone);
        let buffer = match by_gpu {
            false => None,
            true => match made() {
                Ok(buffer) => Some(buffer),
                Err(why) => {
                    log::info!(
                        kind:% = why;
                        "hardware video: a VideoToolbox picture lands with no buffer over its \
                         surface: {why}"
                    );
                    None
                }
            },
        };
        let output = GuestOutput {
            layout,
            memory: &**view.memory(),
            buffer,
            buffer_on_ask: Some(&on_ask),
        };
        let since = KeptMark::here();
        let region = region.map(|r| [r.source_x, r.source_y, r.width, r.height]);
        let mapped = self.clock.now();
        let decoded = (self.decoder).decode(parameter_sets, access_unit, &output, region);
        let answered = self.clock.now();
        let decoded = answered_once_written(&*self.clock, since, STALL_HOLD, decoded);
        let took = self.clock.elapsed_since(began);
        if took >= SLOW_DECODE && !self.told_slow {
            self.told_slow = true;
            let (mapping, decode) = (
                mapped.saturating_duration_since(began),
                answered.saturating_duration_since(mapped),
            );
            log::info!(
                "hardware video: a VideoToolbox picture took {:.0} ms: {:.0} ms to map its \
                 surface, {:.0} ms to decode, {:.0} ms held for a late write (a session's first \
                 of over a second)",
                took.as_secs_f64() * 1e3,
                mapping.as_secs_f64() * 1e3,
                decode.as_secs_f64() * 1e3,
                took.saturating_sub(mapping + decode).as_secs_f64() * 1e3
            );
        }
        self.landed |= matches!(decoded, Ok(Decoded::Landed(_)));
        match decoded {
            Ok(decoded) => Ok(decoded),
            Err(VideoError::SkippedLeadingPicture(_)) => Ok(Decoded::Skipped),
            Err(VideoError::MissingReference(why)) => Ok(reference_missing(&why)),
            Err(VideoError::BadData(why)) => Err(taken(status::VIDEO_DECODER_BAD_DATA, &why)),
            Err(VideoError::Unsupported(why)) => {
                Err(taken(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT, &why))
            }
            Err(VideoError::Malfunction(why)) => Err(DecodeError::Lost(decode_failed(
                status::VIDEO_DECODER_MALFUNCTION,
                &why,
            ))),
        }
    }
}

/// The host's hardware video as VideoToolbox's encoder sessions take it.
pub(super) struct VtEncoderBackend<P: Platform> {
    video: Arc<dyn GraphicsVideo<P>>,
    views: LentViews<P>,
    device: P::Device,
}

impl<P: Platform> VtEncoderBackend<P> {
    /// The backend of `video`'s guest encoders, reading source frames through views `views`
    /// makes, and buffers of `device`'s over them.
    pub(super) fn new(
        video: Arc<dyn GraphicsVideo<P>>,
        views: LentViews<P>,
        device: P::Device,
    ) -> Self {
        Self {
            video,
            views,
            device,
        }
    }
}

/// The status a VideoToolbox encoder answers for `error`: a source or setting the encoder does
/// not take is `kVTParameterErr`, anything else its malfunction.
fn encoder_status(error: &VideoError) -> OsStatus {
    match error {
        VideoError::Unsupported(_) | VideoError::BadData(_) => status::PARAMETER,
        VideoError::Malfunction(_)
        | VideoError::SkippedLeadingPicture(_)
        | VideoError::MissingReference(_) => status::VIDEO_ENCODER_MALFUNCTION,
    }
}

impl<P: Platform> EncoderBackend for VtEncoderBackend<P> {
    fn is_gone(&self) -> bool {
        self.video.is_gone()
    }

    fn open(&self, config: &EncoderConfig) -> Result<Box<dyn BackendEncoder>, OsStatus> {
        let encoder = self.video.guest_encoder(config).map_err(|error| {
            reims_vgpu_vulkan::counted_warn!(
                VT_ENCODER_OPEN_FAILED, kind: error,
                "hardware video: no VideoToolbox encoder of {:?} at {}x{}: {error}",
                config.settings.profile, config.settings.width, config.settings.height
            );
            encoder_status(&error)
        })?;
        Ok(Box::new(VtEncoder {
            encoder,
            views: self.views.clone(),
            device: self.device.clone_ref(),
            kept: VecDeque::new(),
            stage: Stage::new(&self.device),
        }))
    }
}

/// One session's encoder, and the views of the surfaces it read last, each with the buffer over
/// its pages, or why there is none, once one was asked for; and the stage of the frames it reads
/// in their surfaces' device caches.
struct VtEncoder<P: Platform> {
    encoder: Box<dyn GuestEncoder<P>>,
    views: LentViews<P>,
    device: P::Device,
    kept: Kept<Option<Result<P::Buffer, String>>>,
    stage: Stage<P>,
}

/// The status of an encode that `error` failed: counted ([`VT_ENCODE_FAILED`]), and logged once
/// a boot for each kind of reason, the logger's kind being the reason's class
/// (docs/conventions.md).
fn encode_failed(error: &VideoError) -> OsStatus {
    reims_vgpu_vulkan::counted_warn!(
        VT_ENCODE_FAILED, kind: error,
        "hardware video: a VideoToolbox encode failed: {error}"
    );
    encoder_status(error)
}

/// `coded` as the session takes it: each failed frame with its status.
fn statuses(coded: Vec<Coded<VideoError>>) -> Vec<Coded<OsStatus>> {
    (coded.into_iter())
        .map(|coded| {
            coded.map_err(|failed| FailedSample {
                id: failed.id,
                error: failed.error.map(|error| encode_failed(&error)),
            })
        })
        .collect()
}

impl<P: Platform> BackendEncoder for VtEncoder<P> {
    fn encode(
        &mut self,
        source: &dyn LentSurface,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<OsStatus>>, OsStatus> {
        let Some(GuestSurface(surface, _, cached)) = source.as_any().downcast_ref::<GuestSurface>()
        else {
            return Err(encode_failed(&VideoError::Malfunction(
                "a source no guest lent".to_owned(),
            )));
        };
        let layout = layout_of(&surface.surface)
            .map_err(|why| encode_failed(&VideoError::Unsupported(why)))?;
        if let Some(planes) = (cached.as_ref()).and_then(|c| c.downcast_ref::<[LentPlane<P>; 2]>())
        {
            reims_vgpu_vulkan::answer::count_measure(VT_SOURCES_IN_CACHE);
            let coded = (self.stage.take(planes, surface.surface.length))
                .map_err(|why| VideoError::Malfunction(why.to_string()))
                .and_then(|staged| {
                    let source = GuestSource {
                        layout,
                        memory: &staged,
                        buffer: Some(staged.buffer),
                    };
                    self.encoder.encode(&source, frame)
                });
            return coded.map(statuses).map_err(|error| encode_failed(&error));
        }
        let view = view_of(
            &mut self.kept,
            &self.views,
            &surface.runs,
            surface.surface.length,
        )
        .map_err(VideoError::Malfunction);
        let coded = match view {
            Ok((view, buffer)) => {
                let buffer =
                    buffer.get_or_insert_with(|| self.views.buffer_over(&self.device, view));
                let buffer = match buffer {
                    Ok(buffer) => Some(&*buffer),
                    Err(why) => {
                        log::info!(
                            kind:% = why;
                            "hardware video: a VideoToolbox source frame read by the CPU: {why}"
                        );
                        None
                    }
                };
                let source = GuestSource {
                    layout,
                    memory: &**view.memory(),
                    buffer,
                };
                self.encoder.encode(&source, frame)
            }
            Err(error) => Err(error),
        };
        match coded {
            Ok(coded) => Ok(statuses(coded)),
            Err(error) => Err(encode_failed(&error)),
        }
    }

    fn rings(&mut self, ready: Ready) {
        self.encoder.rings(ready);
    }

    fn come_out(&mut self) -> Vec<Coded<OsStatus>> {
        statuses(self.encoder.come_out())
    }

    fn flush(&mut self) -> Result<Vec<Coded<OsStatus>>, OsStatus> {
        match self.encoder.flush() {
            Ok(coded) => Ok(statuses(coded)),
            Err(error) => Err(encode_failed(&error)),
        }
    }

    fn set_qp(&mut self, qp: u8) -> Result<(), OsStatus> {
        (self.encoder.set_qp(qp)).map_err(|error| encode_failed(&error))
    }

    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), OsStatus> {
        self.encoder
            .reconfigure(config)
            .map_err(|error| match error {
                VideoError::Unsupported(_) => status::PROPERTY_NOT_SUPPORTED,
                error => encode_failed(&error),
            })
    }
}

/// The arm's answer `decoded` to a decode that began at `since`: at once, but where it failed
/// while work the hardware began, which may still write the guest's surface, ran past its
/// deadline and is kept until the device is done with it ([`kept_since`]; NVDEC's copies into the
/// surface's registered pages, and VA-API's video processing into its import). That answer waits on
/// `clock` until the device is done, counted ([`VT_DECODE_STALL_HELD`]) and logged once a boot
/// for each kind of its error, up to `within`; past it, the process dies ([`hold_while_kept`]).
/// The session gives the surface back to the guest only with the answer, so no write of the
/// hardware's lands in it once it is the guest's again, and a device reset's wait for the
/// session's message in hand outlasts them.
fn answered_once_written<T>(
    clock: &dyn Runtime,
    since: KeptMark,
    within: Duration,
    decoded: Result<T, VideoError>,
) -> Result<T, VideoError> {
    if let Err(error) = &decoded
        && kept_since(since)
    {
        reims_vgpu_vulkan::counted_warn!(
            VT_DECODE_STALL_HELD, kind: error,
            "hardware video: a VideoToolbox decode failed ({error}) while the hardware's work, \
             which may still write the guest's surface, ran past its deadline: its answer, and the \
             surface's return to the guest, wait until the device is done, up to {within:?}, and \
             the process dies past it"
        );
        hold_while_kept(clock, since, within, IN_SURFACE, error);
    }
    decoded
}

/// Where the frame of `surface`, its own runs read, lies, which the guest lent and named the
/// device cache at `block` of ([`LentViews::frame`]). `None` where its pages are to take the cache
/// first, as those of a surface no encoder reads are.
pub(super) fn lent_frame<P: Platform>(
    views: &LentViews<P>,
    block: u64,
    surface: &VtSurface,
) -> Option<LentFrame<P>> {
    let record = &surface.surface;
    let layout = layout_of(record).ok()?;
    let sample = PixelFormat::from_fourcc(layout.pixel_format)?.bytes_per_sample();
    let [luma, chroma] = layout.planes[..] else {
        return None;
    };
    let place = |plane: PlaneLayout, texel: usize| PagesPlane {
        offset: plane.offset.to_u64(),
        bytes_per_row: plane.bytes_per_row.to_u64(),
        row_bytes: u64::from(plane.width) * texel.to_u64(),
        rows: plane.height.into(),
    };
    let planes = [place(luma, sample), place(chroma, 2 * sample)];
    views.frame(block, (&surface.runs, record.length), planes)
}

/// The layout of the surface `record` describes, as the kext read it of the IOSurface: its
/// format, size and two planes, each from its offset at its own pitch. `Err` says why a surface
/// is not one a picture lands in: not of two planes.
pub(super) fn layout_of(record: &RgfxVtSurface) -> Result<SurfaceLayout, String> {
    if record.plane_count as usize != RGFX_VT_SURFACE_PLANES {
        return Err(format!(
            "a surface of {} planes, '{}'",
            record.plane_count,
            FourCc(record.pixel_format)
        ));
    }
    let planes = (record.planes.iter())
        .map(|plane| -> Result<PlaneLayout, String> {
            Ok(PlaneLayout {
                offset: usize::try_from(plane.offset).map_err(|_| "a plane past 2^64")?,
                bytes_per_row: plane.bytes_per_row.to_usize(),
                width: plane.width,
                height: plane.height,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(SurfaceLayout {
        pixel_format: FourCc(record.pixel_format),
        width: record.width,
        height: record.height,
        planes,
        bytes_per_row: 0,
    })
}

/// The part of a surface laid out as `layout` that a tile's `region` lands in: each plane from the
/// region's first row and column, `region.width` by `region.height` luma samples (of pairs, half
/// as many, rounded up, across a 4:2:0 or 4:2:2 chroma plane and down a 4:2:0 one; as many of a
/// 4:4:4 one's), with the surface's rows. A region past the surface, or one from an odd column
/// or row, is refused, as is a surface of a format other than the two-plane ones a picture lands
/// in ([`PixelFormat`]): a tile session starts only on a stream of pictures the arm decodes
/// (`reims_vgpu_video::paravirt`'s decoder refuses the rest at the session's `dsts`), and its
/// `TDsr` names their format.
pub(super) fn region_layout(
    layout: &SurfaceLayout,
    region: TileRegion,
) -> Result<SurfaceLayout, String> {
    let format = layout.pixel_format;
    let Some(pixels) = PixelFormat::from_fourcc(format) else {
        return Err(format!("tiles in '{format}'"));
    };
    let sample = pixels.bytes_per_sample();
    // The luma columns and rows a chroma pair stands for.
    let (across, down) = match pixels.chroma() {
        Chroma::Yuv420 => (2, 2),
        Chroma::Yuv422 => (2, 1),
        Chroma::Yuv444 => (1, 1),
    };
    let fits = (region.x.checked_add(region.width)).is_some_and(|end| end <= layout.width)
        && (region.y.checked_add(region.height)).is_some_and(|end| end <= layout.height);
    if !fits || (region.x | region.y) & 1 != 0 {
        return Err(format!(
            "a tile of {}x{} at ({}, {}) of a surface of {}x{}",
            region.width, region.height, region.x, region.y, layout.width, layout.height
        ));
    }
    let [luma, chroma] = layout.planes[..] else {
        return Err(format!("a surface of {} planes", layout.planes.len()));
    };
    let moved = |plane: PlaneLayout, (columns, rows): (u32, u32), per_column: usize, size| {
        let down = plane.bytes_per_row.checked_mul(rows.to_usize())?;
        let across = columns.to_usize().checked_mul(per_column)?;
        let (width, height) = size;
        Some(PlaneLayout {
            offset: plane.offset.checked_add(down)?.checked_add(across)?,
            width,
            height,
            ..plane
        })
    };
    let pairs = (region.width.div_ceil(across), region.height.div_ceil(down));
    let planes = [
        moved(
            luma,
            (region.x, region.y),
            sample,
            (region.width, region.height),
        ),
        moved(
            chroma,
            (region.x / across, region.y / down),
            2 * sample,
            pairs,
        ),
    ];
    let [Some(luma), Some(chroma)] = planes else {
        return Err("a tile past 2^64 bytes".to_owned());
    };
    Ok(SurfaceLayout {
        width: region.width,
        height: region.height,
        planes: vec![luma, chroma],
        ..layout.clone()
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::platform::counted;
    use reims_vgpu_graphics::wire::RgfxVtSurfacePlane;
    use reims_vgpu_video::core::device_wait::{Lingering, Unfinished};
    use reims_vgpu_video::core::runtime::{Counted, StdRuntime};
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    /// The error a stalled write's decode fails with.
    const STALLED: &str = "the hardware's write ran past its deadline";

    /// A stalled write's work, kept until its device is done with it, once the flag is set.
    struct Stuck(Arc<AtomicBool>);

    impl Unfinished for Stuck {
        fn finished(&mut self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }

    /// The arm's answer to a decode whose write into the guest's surface ran past its deadline,
    /// as NVDEC's copy into the surface's registered pages, or VA-API's video processing into its
    /// import, fails: the work kept on this thread until `done` is set.
    fn stalled(done: &Arc<AtomicBool>) -> Result<Decoded, VideoError> {
        let kept = Box::new(Stuck(Arc::clone(done)));
        Lingering::process(&StdRuntime::shared()).keep("a test's stalled write", kept);
        Err(VideoError::Malfunction(STALLED.to_owned()))
    }

    /// How long, in real time, a test waits for its hold to wait ([`done_while`]).
    const REAL: Duration = Duration::from_secs(10);

    /// `f`'s value, run on this thread, with `done` set on a thread of its own once `f` waits on
    /// `clock` (the decode's hold), as a device that finishes the stalled write while the hold
    /// waits for it. The test fails where `f` never waited.
    fn done_while<R>(clock: &Counted<StdRuntime>, done: &AtomicBool, f: impl FnOnce() -> R) -> R {
        let holder = std::thread::current().id();
        let looks = clock.looks(holder);
        let returned = AtomicBool::new(false);
        let value = std::thread::scope(|scope| {
            scope.spawn(|| {
                clock.wait_for_looks(holder, looks + 1, REAL, || returned.load(Ordering::SeqCst));
                done.store(true, Ordering::SeqCst);
            });
            let value = f();
            returned.store(true, Ordering::SeqCst);
            value
        });
        assert!(
            clock.looks(holder) > looks,
            "the hold never waited for the device"
        );
        value
    }

    /// An arm's video that makes no encoder: a width past 4096 is one it does not encode, any
    /// other its malfunction.
    struct NoEncoders;

    impl GraphicsVideo<FakePlatform> for NoEncoders {
        fn caps(&self) -> Vec<reims_vgpu_graphics::wire::RgfxVideoCodecCaps> {
            Vec::new()
        }

        fn session(
            &self,
            _codec: u32,
            _direction: u32,
        ) -> Option<Arc<dyn super::super::decode::GraphicsVideoSession<FakePlatform>>> {
            None
        }

        fn guest_encoder(
            &self,
            config: &EncoderConfig,
        ) -> Result<Box<dyn GuestEncoder<FakePlatform>>, VideoError> {
            let width = config.settings.width;
            Err(if width > 4096 {
                VideoError::Unsupported(format!("a width of {width}"))
            } else {
                VideoError::Malfunction("no session 1".to_owned())
            })
        }
    }

    /// An arm's video that asks its decoders' output buffers in the pictures' own alignments, as
    /// VideoToolbox's on a Mac host does (`super::super::videotoolbox`).
    struct PicturesOwn;

    impl GraphicsVideo<FakePlatform> for PicturesOwn {
        fn caps(&self) -> Vec<reims_vgpu_graphics::wire::RgfxVideoCodecCaps> {
            Vec::new()
        }

        fn session(
            &self,
            _codec: u32,
            _direction: u32,
        ) -> Option<Arc<dyn super::super::decode::GraphicsVideoSession<FakePlatform>>> {
            None
        }

        fn guest_output_alignment(&self, _: u32, _: u32, _: u32) -> OutputAlignment {
            OutputAlignment::PICTURES_OWN
        }

        fn guest_tile_alignment(&self) -> OutputAlignment {
            OutputAlignment::PICTURES_OWN
        }
    }

    /// The decoders' output buffers are asked in their arm's alignments: those the host's
    /// drivers write in place by default, the VA-API and NVDEC arms' answer, which neither
    /// overrides (rows of 512 bytes at 1080p, 4096 at 240x135, planes on a page; tiles' rows of
    /// 512), and the pictures' own where the arm answers them, as VideoToolbox's does.
    #[test]
    fn the_decoders_ask_the_output_buffers_in_their_arms_alignments() {
        use reims_vgpu_graphics::region::Region;

        use super::super::decode::GraphicsDecoder;

        let p = Arc::new(FakePlatform::new());
        let region = Arc::new(Region::new(0x10_0000).unwrap());
        let dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let backend = |video: Arc<dyn GraphicsVideo<FakePlatform>>| {
            VtBackend::new(video, dec.lent_views(), p.device(), StdRuntime::shared())
        };
        let drivers = backend(Arc::new(NoEncoders));
        for (width, height, sample_bytes, row) in [
            (1920, 1080, 1, 512),
            (1920, 1080, 2, 512),
            (3840, 2160, 1, 512),
            (240, 135, 1, 4096),
        ] {
            let alignment = drivers.output_alignment(width, height, sample_bytes);
            let what = format!("{width}x{height}, {sample_bytes}-byte samples");
            assert_eq!(
                alignment,
                OutputAlignment::in_place_of_drivers(width, height, sample_bytes),
                "{what}"
            );
            assert_eq!(alignment, OutputAlignment { row, plane: 4096 }, "{what}");
        }
        assert_eq!(
            drivers.tile_alignment(),
            OutputAlignment::TILES_IN_PLACE_OF_DRIVERS
        );
        let own = backend(Arc::new(PicturesOwn));
        for (width, height, sample_bytes) in [(1920, 1080, 1), (1920, 1080, 2), (240, 135, 1)] {
            assert_eq!(
                own.output_alignment(width, height, sample_bytes),
                OutputAlignment {
                    row: 64,
                    plane: 256
                },
                "{width}x{height}, {sample_bytes}-byte samples"
            );
        }
        assert_eq!(own.tile_alignment(), OutputAlignment::PICTURES_OWN);
    }

    /// Each encoder session the arm makes no encoder for is refused with the error's status,
    /// counted ([`VT_ENCODER_OPEN_FAILED`]), and logged at WARN once a boot for each kind of
    /// reason: two widths it does not encode and one malfunction make two lines.
    #[test]
    fn an_encoder_the_arm_makes_none_of_is_counted_each_time_and_logged_once_a_kind() {
        use reims_vgpu_graphics::region::Region;
        use reims_vgpu_video::codec::encode::{EncoderSettings, Profile};

        use super::super::decode::GraphicsDecoder;

        let p = Arc::new(FakePlatform::new());
        let region = Arc::new(Region::new(0x10_0000).unwrap());
        let dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let backend = VtEncoderBackend::new(Arc::new(NoEncoders), dec.lent_views(), p.device());
        let config = |width| EncoderConfig {
            settings: EncoderSettings::new(Profile::H264High, width, 1080),
            quality: None,
        };
        let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
        let before = counted(VT_ENCODER_OPEN_FAILED);
        for (width, refused) in [
            (8192, status::PARAMETER),
            (6144, status::PARAMETER),
            (1920, status::VIDEO_ENCODER_MALFUNCTION),
        ] {
            assert_eq!(backend.open(&config(width)).err(), Some(refused));
        }
        let lines = lines.end();
        assert_eq!(counted(VT_ENCODER_OPEN_FAILED), before + 3);
        let said = (lines.iter())
            .filter(|line| line.contains("no VideoToolbox encoder of"))
            .count();
        assert_eq!(said, 2, "{lines:?}");
    }

    /// A decode that failed while the hardware's write into the guest's surface ran past its
    /// deadline, the device done with the write inside the hold, is answered only once the
    /// device is done: its error as the arm gave it, the process living, the held stall counted.
    /// The session gives the surface back with the answer (`rels`), so not before either.
    #[test]
    fn a_stalled_decode_is_answered_once_the_device_is_done_with_its_write() {
        let runtime = Counted::new(StdRuntime);
        let held = counted(VT_DECODE_STALL_HELD);
        let done = Arc::new(AtomicBool::new(false));
        let since = KeptMark::here();
        let decoded = stalled(&done);
        let within = Duration::from_secs(10);
        let answer = done_while(&runtime, &done, || {
            catch_death(|| answered_once_written(&runtime, since, within, decoded))
        });
        assert!(
            done.load(Ordering::SeqCst),
            "answered once the device was done"
        );
        assert_eq!(answer, Ok(Err(VideoError::Malfunction(STALLED.to_owned()))));
        assert_eq!(counted(VT_DECODE_STALL_HELD), held + 1);
    }

    /// One whose write the device is not done with within the hold ends the process, at a fault
    /// of the decode: the surface never goes back to the guest while the hardware may write it.
    #[test]
    fn a_stalled_decode_whose_write_outlives_the_hold_ends_the_process() {
        let runtime = StdRuntime::shared();
        let stuck = Arc::new(AtomicBool::new(false));
        let since = KeptMark::here();
        let decoded = stalled(&stuck);
        let within = Duration::from_millis(300);
        let started = runtime.now();
        let died = catch_death(|| answered_once_written(&*runtime, since, within, decoded));
        assert_eq!(died, Err(super::super::decode::op_fault("").site()));
        assert!(
            runtime.elapsed_since(started) >= within,
            "held to its bound"
        );
        stuck.store(true, Ordering::SeqCst);
    }

    /// A decode that fails with no work of the hardware's kept since it began, or lands, is
    /// answered at once, whatever was kept before it or by another thread, and counts nothing.
    #[test]
    fn a_decode_with_no_work_kept_since_it_began_is_answered_at_once() {
        let runtime = StdRuntime::shared();
        let held = counted(VT_DECODE_STALL_HELD);
        let before = Arc::new(AtomicBool::new(false));
        let _ = stalled(&before);
        let since = KeptMark::here();
        let elsewhere = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            scope.spawn(|| stalled(&elsewhere));
        });
        let within = Duration::from_secs(10);
        let started = runtime.now();
        let bad: Result<bool, VideoError> = Err(VideoError::BadData(
            "a slice that does not parse".to_owned(),
        ));
        let answer = answered_once_written(&*runtime, since, within, bad.clone());
        assert_eq!(answer, bad);
        assert_eq!(
            answered_once_written(&*runtime, since, within, Ok(true)),
            Ok(true)
        );
        assert!(runtime.elapsed_since(started) < within, "held for nothing");
        assert_eq!(counted(VT_DECODE_STALL_HELD), held);
        for done in [&before, &elsewhere] {
            done.store(true, Ordering::SeqCst);
        }
    }

    /// An arm whose every decode's write into the guest's surface runs past its deadline
    /// ([`stalled`]), its work kept until `done` is set; it counts its decodes.
    struct StallingArm {
        done: Arc<AtomicBool>,
        decodes: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl GuestDecoder<FakePlatform> for StallingArm {
        fn forget_pictures(&mut self) {}

        fn decode(
            &mut self,
            _parameter_sets: &[u8],
            _au: &[u8],
            _output: &GuestOutput<'_, FakePlatform>,
            _region: Option<[u32; 4]>,
        ) -> Result<Decoded, VideoError> {
            self.decodes.fetch_add(1, Ordering::SeqCst);
            stalled(&self.done)
        }
    }

    /// A session's decoder (`VtDecoder`) over an arm's decoder, and an NV12 surface the guest lent
    /// it, mapped through the decoder's views of guest RAM as a `VT_MESSAGE`'s lend is; with the
    /// RAM and the device's decoder those views map it through.
    struct Lent {
        decoder: VtDecoder<FakePlatform>,
        surface: GuestSurface,
        _dec: super::super::decode::GraphicsDecoder<FakePlatform>,
        _ram: reims_vgpu_vulkan::core::testkit::GuestRam,
    }

    /// [`Lent`] over `arm`, a stalled decode's answer held on `clock`.
    fn lent(arm: Box<dyn GuestDecoder<FakePlatform>>, clock: Arc<dyn Runtime>) -> Lent {
        use reims_vgpu_graphics::region::Region;
        use reims_vgpu_vulkan::core::memory::descriptor::{
            GuestPhysicalRange, MemoryMapDescriptor,
        };
        use reims_vgpu_vulkan::core::memory::map::MemoryMap;
        use reims_vgpu_vulkan::core::testkit::GuestRam;

        use super::super::VtSurface;
        use super::super::decode::GraphicsDecoder;

        /// The guest RAM's first byte.
        const RAM: u64 = 0x10_0000;
        let p = Arc::new(FakePlatform::new());
        let page = (p.vm().page_size())
            .max(reims_vgpu_vulkan::core::memory::PAGE_SIZE)
            .max(4096);
        let region = Arc::new(Region::new(0x10_0000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let ram = GuestRam::with_range(RAM, 8 * page).unwrap();
        p.fake_vm().adopt(&ram);
        let mut desc = MemoryMapDescriptor::new();
        for r in ram.ranges() {
            desc.add_range(GuestPhysicalRange {
                physical_address: r.physical_address,
                physical_length: r.physical().physical_length,
                host_address: r.host(),
            });
        }
        dec.set_guest_memory(MemoryMap::new(Arc::clone(&p), &desc).unwrap(), Arc::new(()));
        let decoder = VtDecoder {
            decoder: arm,
            views: dec.lent_views(),
            device: p.device(),
            clock,
            kept: VecDeque::new(),
            tiles: None,
            told_slow: false,
            landed: false,
        };
        let record = nv12();
        let surface = GuestSurface::new(VtSurface {
            surface: record,
            runs: vec![(RAM, record.length.next_multiple_of(page))],
            table: false,
            cache: None,
        });
        Lent {
            decoder,
            surface,
            _dec: dec,
            _ram: ram,
        }
    }

    /// A session's decoder (`VtDecoder`) whose arm's write into the surface the guest lent stalls
    /// answers the session only once the device is done with the write: `land` holds the arm's
    /// error ([`answered_once_written`]) until then, the process living, the held stall counted,
    /// and the session's `rels` of the surface comes only with the answer. The surface is mapped
    /// through the decoder's views of guest RAM as a `VT_MESSAGE`'s lend is.
    #[test]
    fn a_session_s_stalled_decode_is_answered_once_the_device_is_done_with_its_write() {
        let done = Arc::new(AtomicBool::new(false));
        let decodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runtime = Arc::new(Counted::new(StdRuntime));
        let arm = Box::new(StallingArm {
            done: Arc::clone(&done),
            decodes: Arc::clone(&decodes),
        });
        let Lent {
            mut decoder,
            surface,
            ..
        } = lent(arm, Arc::clone(&runtime) as Arc<dyn Runtime>);
        let held = counted(VT_DECODE_STALL_HELD);
        let answer = done_while(&runtime, &done, || {
            catch_death(|| decoder.decode(&[], &[0, 0, 0, 1, 0x26, 0x01], &surface))
        });
        assert_eq!(decodes.load(Ordering::SeqCst), 1, "the arm decoded it");
        assert!(
            done.load(Ordering::SeqCst),
            "answered once the device was done"
        );
        assert_eq!(
            answer,
            Ok(Err(DecodeError::Lost(status::VIDEO_DECODER_MALFUNCTION)))
        );
        assert_eq!(counted(VT_DECODE_STALL_HELD), held + 1);
        // The session lets go of it with its `rels`, which this test stands in for.
        surface.letting_go();
    }

    /// An arm whose every decode takes over [`SLOW_DECODE`].
    struct SlowArm;

    impl GuestDecoder<FakePlatform> for SlowArm {
        fn forget_pictures(&mut self) {}

        fn decode(
            &mut self,
            _parameter_sets: &[u8],
            _au: &[u8],
            _output: &GuestOutput<'_, FakePlatform>,
            _region: Option<[u32; 4]>,
        ) -> Result<Decoded, VideoError> {
            std::thread::sleep(SLOW_DECODE);
            Ok(Decoded::Skipped)
        }
    }

    /// A session's first decode of over a second is logged with the step it stood in, and no
    /// later one.
    #[test]
    fn a_session_s_first_slow_decode_is_logged_with_its_step() {
        let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Info);
        let Lent {
            mut decoder,
            surface,
            ..
        } = lent(Box::new(SlowArm), StdRuntime::shared());
        for _ in 0..2 {
            let answer = decoder.decode(&[], &[0, 0, 0, 1, 0x41, 0x9a], &surface);
            assert_eq!(answer, Ok(Decoded::Skipped));
        }
        let lines = lines.end();
        let said: Vec<&String> = (lines.iter())
            .filter(|line| line.contains("a VideoToolbox picture took"))
            .collect();
        let decode = (said.first())
            .and_then(|line| line.split("surface, ").nth(1)?.split(" ms").next())
            .and_then(|ms| ms.parse::<u64>().ok());
        assert_eq!(said.len(), 1, "{lines:?}");
        assert!(decode >= Some(1000), "{said:?}");
        surface.letting_go();
    }

    /// An arm whose every picture lands.
    #[cfg(target_os = "linux")]
    struct LandingArm;

    #[cfg(target_os = "linux")]
    impl GuestDecoder<FakePlatform> for LandingArm {
        fn forget_pictures(&mut self) {}

        fn decode(
            &mut self,
            _parameter_sets: &[u8],
            _au: &[u8],
            _output: &GuestOutput<'_, FakePlatform>,
            _region: Option<[u32; 4]>,
        ) -> Result<Decoded, VideoError> {
            Ok(Decoded::Landed(
                reims_vgpu_video::paravirt::LandedBy::Hardware,
            ))
        }
    }

    /// A session that landed a picture keeps what of the driver's code it had in use as it ends,
    /// for the next one's to be read ahead; one that landed none leaves what was kept.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_session_that_landed_a_picture_keeps_the_code_it_used() {
        use reims_vgpu_video::library_pages::testkit::DriverLibrary;

        let end_of = |arm: Box<dyn GuestDecoder<FakePlatform>>| {
            let Lent {
                mut decoder,
                surface,
                ..
            } = lent(arm, StdRuntime::shared());
            decoder
                .decode(&[], &[0, 0, 0, 1, 0x41, 0x9a], &surface)
                .unwrap();
            drop(decoder);
            surface.letting_go();
        };
        let library = DriverLibrary::loaded();
        assert!(!library.is_kept());
        end_of(Box::new(LandingArm));
        assert!(library.is_kept());
        // The process has few of its pages in use now.
        library.take_back();
        end_of(Box::new(NoReferenceArm));
        assert!(library.is_kept());
    }

    /// An arm whose decoder holds no reference picture for any picture it is given, as a
    /// session's that starts at a picture that is no random access point.
    struct NoReferenceArm;

    impl GuestDecoder<FakePlatform> for NoReferenceArm {
        fn forget_pictures(&mut self) {}

        fn decode(
            &mut self,
            _parameter_sets: &[u8],
            _au: &[u8],
            _output: &GuestOutput<'_, FakePlatform>,
            _region: Option<[u32; 4]>,
        ) -> Result<Decoded, VideoError> {
            Err(VideoError::MissingReference(
                "a reference frame is missing".to_owned(),
            ))
        }
    }

    /// A picture that predicts from a reference the arm's decoder does not hold is answered
    /// [`Decoded::ReferenceMissing`], which the session emits as
    /// `kVTVideoDecoderReferenceMissingErr` with the frame dropped and no buffer: counted as its
    /// own kind (`vt-decode-reference-missing`), its line logged once a boot, and no failed decode
    /// (`vt-decode-failed` does not move).
    #[test]
    fn a_picture_whose_reference_is_missing_is_answered_dropped_not_failed() {
        let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Info);
        let Lent {
            mut decoder,
            surface,
            ..
        } = lent(Box::new(NoReferenceArm), StdRuntime::shared());
        let (missing, failed) = (
            counted(VT_DECODE_REFERENCE_MISSING),
            counted(VT_DECODE_FAILED),
        );
        for _ in 0..3 {
            let answer = decoder.decode(&[], &[0, 0, 0, 1, 0x41, 0x9a], &surface);
            assert_eq!(answer, Ok(Decoded::ReferenceMissing));
        }
        let lines = lines.end();
        assert_eq!(counted(VT_DECODE_REFERENCE_MISSING), missing + 3);
        assert_eq!(counted(VT_DECODE_FAILED), failed, "no decode failed");
        let said = (lines.iter())
            .filter(|line| line.contains("predicts from a reference its decoder does not hold"))
            .count();
        assert_eq!(said, 1, "{lines:?}");
        surface.letting_go();
    }

    /// The runs of the `n`th of a pool's 1080p `420v` surfaces, each in a run of its own.
    fn pool_runs(n: u64) -> Vec<(u64, u64)> {
        vec![(0x1_0000_0000 + n * 0x40_0000, 0x30_0000)]
    }

    /// A pool lends its surfaces in rotation, as a movie player's decoder session's does (the
    /// module doc: 14 surfaces, each lent again after up to 11 others): each surface's view is
    /// made once, and every later lend of it finds its view kept.
    #[test]
    fn a_pool_lent_in_rotation_makes_each_surface_s_view_once() {
        let mut kept: Kept<(), u64> = VecDeque::new();
        let mut made = Vec::new();
        for _ in 0..3 {
            for n in 0..14 {
                let view = kept_or_made(&mut kept, &pool_runs(n), 0x2f_7600, || {
                    made.push(n);
                    Ok(n)
                });
                assert_eq!(view.map(|(v, _)| *v), Ok(n));
            }
        }
        assert_eq!(made, (0..14).collect::<Vec<_>>());
    }

    /// Past [`VIEWS_KEPT`] surfaces the oldest view goes: a surface lent again after as many
    /// others is made again, and the newest are kept.
    #[test]
    fn past_the_views_kept_the_oldest_view_goes() {
        let mut kept: Kept<(), u64> = VecDeque::new();
        let mut made = 0;
        let mut lend = |kept: &mut Kept<(), u64>, n: u64| {
            kept_or_made(kept, &pool_runs(n), 0x2f_7600, || {
                made += 1;
                Ok(n)
            })
            .map(|(v, _)| *v)
        };
        let all = VIEWS_KEPT as u64 + 1;
        for n in 0..all {
            assert_eq!(lend(&mut kept, n), Ok(n));
        }
        assert_eq!(lend(&mut kept, all - 1), Ok(all - 1));
        assert_eq!(lend(&mut kept, 0), Ok(0));
        assert_eq!(kept.len(), VIEWS_KEPT);
        assert_eq!(made, all + 1);
    }

    /// A 64x48 `420v` surface of two planes, as the kext writes its record.
    fn nv12() -> RgfxVtSurface {
        RgfxVtSurface {
            lend: 3,
            length: 0x4000,
            surface_id: 9,
            pixel_format: u32::from_be_bytes(*b"420v"),
            width: 64,
            height: 48,
            plane_count: 2,
            run_count: 1,
            planes: [
                RgfxVtSurfacePlane {
                    offset: 0x400,
                    bytes_per_row: 64,
                    width: 64,
                    height: 48,
                    reserved_14: 0,
                },
                RgfxVtSurfacePlane {
                    offset: 0x1000,
                    bytes_per_row: 64,
                    width: 32,
                    height: 24,
                    reserved_14: 0,
                },
            ],
        }
    }

    #[test]
    fn a_two_plane_surface_lays_out_as_its_record_says() {
        let layout = layout_of(&nv12()).unwrap();
        assert_eq!(layout.pixel_format, FourCc::new(*b"420v"));
        assert_eq!((layout.width, layout.height), (64, 48));
        assert_eq!(
            layout.planes,
            vec![
                PlaneLayout {
                    offset: 0x400,
                    bytes_per_row: 64,
                    width: 64,
                    height: 48,
                },
                PlaneLayout {
                    offset: 0x1000,
                    bytes_per_row: 64,
                    width: 32,
                    height: 24,
                },
            ]
        );
    }

    /// A tile's region of [`nv12`]: luma from its row and column, chroma from half its row, of
    /// half its columns and rows rounded up.
    #[test]
    fn a_tiles_region_moves_each_plane_to_its_place() {
        let layout = layout_of(&nv12()).unwrap();
        let region = TileRegion {
            source_x: 0,
            source_y: 0,
            width: 23,
            height: 15,
            x: 40,
            y: 32,
        };
        let part = region_layout(&layout, region).unwrap();
        assert_eq!((part.width, part.height), (23, 15));
        assert_eq!(
            part.planes,
            vec![
                PlaneLayout {
                    offset: 0x400 + 32 * 64 + 40,
                    bytes_per_row: 64,
                    width: 23,
                    height: 15,
                },
                PlaneLayout {
                    offset: 0x1000 + 16 * 64 + 40,
                    bytes_per_row: 64,
                    width: 12,
                    height: 8,
                },
            ]
        );
        let whole = TileRegion {
            width: 64,
            height: 48,
            x: 0,
            y: 0,
            ..region
        };
        assert_eq!(region_layout(&layout, whole).unwrap().planes, layout.planes);
    }

    /// A 10-bit surface's samples are two bytes each; a region past the surface, or at an odd
    /// column or row, is refused.
    #[test]
    fn a_tiles_region_past_its_surface_or_off_its_pairs_is_refused() {
        let mut ten = nv12();
        ten.pixel_format = u32::from_be_bytes(*b"x420");
        let layout = layout_of(&ten).unwrap();
        let region = TileRegion {
            source_x: 0,
            source_y: 0,
            width: 16,
            height: 16,
            x: 8,
            y: 8,
        };
        let part = region_layout(&layout, region).unwrap();
        assert_eq!(part.planes[0].offset, 0x400 + 8 * 64 + 16);
        assert_eq!(part.planes[1].offset, 0x1000 + 4 * 64 + 16);
        for (x, y, width) in [(50, 8, 16), (8, 40, 16), (7, 8, 16), (8, 9, 16), (0, 0, 65)] {
            let off = TileRegion {
                x,
                y,
                width,
                ..region
            };
            assert!(region_layout(&layout, off).is_err(), "{x}, {y}, {width}");
        }
        let mut odd = nv12();
        odd.pixel_format = u32::from_be_bytes(*b"BGRA");
        assert!(region_layout(&layout_of(&odd).unwrap(), region).is_err());
    }

    /// A 4:4:4 surface's chroma has a Cb and Cr pair for every luma sample: its region is from
    /// the region's row, two bytes a column across, as many columns and rows as luma's.
    #[test]
    fn a_tiles_region_of_a_4_4_4_surface_moves_its_chroma_a_pair_a_column() {
        let mut full = nv12();
        full.pixel_format = u32::from_be_bytes(*b"444f");
        full.planes[1].bytes_per_row = 128;
        full.planes[1].width = 64;
        full.planes[1].height = 48;
        let layout = layout_of(&full).unwrap();
        let region = TileRegion {
            source_x: 0,
            source_y: 0,
            width: 23,
            height: 15,
            x: 40,
            y: 32,
        };
        let part = region_layout(&layout, region).unwrap();
        assert_eq!(
            part.planes,
            vec![
                PlaneLayout {
                    offset: 0x400 + 32 * 64 + 40,
                    bytes_per_row: 64,
                    width: 23,
                    height: 15,
                },
                PlaneLayout {
                    offset: 0x1000 + 32 * 128 + 80,
                    bytes_per_row: 128,
                    width: 23,
                    height: 15,
                },
            ]
        );
    }

    /// A 4:2:2 surface's chroma has a pair for every two columns of every row, and a 12-bit
    /// one's samples are two bytes each: its region is from the region's row and half its
    /// column, four bytes a pair across, half as many columns, rounded up, and as many rows.
    #[test]
    fn a_tiles_region_of_a_4_2_2_surface_moves_its_chroma_a_row_a_row() {
        let mut deep = nv12();
        deep.pixel_format = u32::from_be_bytes(*b"tv22");
        deep.planes[0].bytes_per_row = 128;
        deep.planes[1].bytes_per_row = 128;
        deep.planes[1].height = 48;
        let layout = layout_of(&deep).unwrap();
        let region = TileRegion {
            source_x: 0,
            source_y: 0,
            width: 23,
            height: 15,
            x: 40,
            y: 32,
        };
        let part = region_layout(&layout, region).unwrap();
        assert_eq!(
            part.planes,
            vec![
                PlaneLayout {
                    offset: 0x400 + 32 * 128 + 80,
                    bytes_per_row: 128,
                    width: 23,
                    height: 15,
                },
                PlaneLayout {
                    offset: 0x1000 + 32 * 128 + 80,
                    bytes_per_row: 128,
                    width: 12,
                    height: 15,
                },
            ]
        );
    }

    /// An encode the arm refuses for its source or settings is a parameter error to the guest,
    /// any other failure the encoder's malfunction.
    #[test]
    fn an_encode_failure_is_a_parameter_error_or_a_malfunction() {
        let error = |make: fn(String) -> VideoError| encoder_status(&make(String::new()));
        assert_eq!(error(VideoError::Unsupported), status::PARAMETER);
        assert_eq!(error(VideoError::BadData), status::PARAMETER);
        assert_eq!(
            error(VideoError::Malfunction),
            status::VIDEO_ENCODER_MALFUNCTION
        );
    }

    #[test]
    fn a_surface_without_two_planes_takes_no_picture() {
        let mut record = nv12();
        record.plane_count = 0;
        assert_eq!(
            layout_of(&record),
            Err("a surface of 0 planes, '420v'".to_owned())
        );
    }
}
