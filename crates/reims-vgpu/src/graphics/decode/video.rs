//! The video encoders of the guest's command buffers (`tag >> 12 ==`
//! [`RGFX_OP_GROUP_VIDEO`](reims_vgpu_graphics::ops::RGFX_OP_GROUP_VIDEO)): the hardware video work of
//! the guest's video driver, a picture a command buffer, on a session
//! ([`RGFX_CMD_VIDEO_SESSION_CREATE`](reims_vgpu_graphics::wire::RGFX_CMD_VIDEO_SESSION_CREATE)) the
//! platform's [`GraphicsVideo`] makes. The decoder resolves each op's objects (the bitstream's
//! buffer, the buffers the output surface's planes lie in) and hands the work to the session,
//! which starts it at once, as the host takes the committed buffer, after the session's earlier
//! work; the buffer's later work, and its completion, wait for the session's shared event to
//! reach the value the work signals once done. The work does not wait for the buffer's earlier
//! encoders: the guest's video driver encodes none before it. It does wait for the buffers of
//! other queues the command buffer runs after (its `SURFACE_ORDER`), on the CPU, as the session's
//! queue is not the command buffer's ([`super::surface_order`]): a decode whose output another
//! process still reads lands once the read is done.
//!
//! A picture the session fails to land after its decode was taken (its planes refused, or a
//! decode the hardware failed once it ran) still signals its value, so the buffer completes; the
//! buffer completes failed, Metal's internal error ([`Landed`]), which the guest's video driver
//! answers as a decode error: an HEVC picture's schedule, waiting for the buffer, fails
//! (`kVTVideoDecoderMalfunctionErr`, docs/graphics-kext/design.md, "A decode the driver cannot
//! complete is a decode error").
//!
//! **Completed at the decode.** A session whose picture lands in its output's device caches by
//! GPU work of its own after the decode is done tells of the decode done as that work is all that
//! is left ([`Landed::decoded`]): the VA-API arm's video processing, as it issues its copy, and
//! on Windows its draw into a cache's surface over Direct3D 11 textures, before the draw
//! (`super::super::vaapi`, `super::super::drawn`). A command buffer of that decode alone, which
//! waits for no event and signals none, then posts its `CB_COMPLETE` there, in its queue's order
//! of records, ahead of its platform end ([`Landed::arm`], `super::cmdbuf`): the guest's decoder
//! hands the picture on while the copy or the draw runs. Everything else stays at the platform
//! end, after the copy or the draw: the session's signal, the buffer's surface timeline and its
//! caches' copies into the pages, which every reader of the output waits for (a GPU reader on
//! another queue, a blit or copy from it among them, a lock's download, a present), the queue's
//! later work, the drain of its context and its place among the queue's buffers in flight. Such
//! a `CB_COMPLETE` carries no GPU times (0 for each), and is posted on the thread that tells of
//! the decode done (one of the session's picture landing threads, `reims-vgpu.graphics-video-land`),
//! or on the buffer's lane where the decode was done before its commit. A picture that then fails
//! to land (its copy, or a draw and the CPU's copy after it), its buffer completed already as
//! landed, fails in its stead the session's next decode whose buffer has not completed so by
//! then, which completes failed at its platform end: the guest is told of the failure a picture
//! late, or more where a busy GPU held the copy (`super::super::video_host::CARRIED_CODE`,
//! counted as a degradation). Where the session ends before another decode, its last picture's
//! among them, no command buffer is left to fail, and the guest is never told
//! (`super::super::video_host::UNTOLD_CODE`, counted and logged).
//!
//! **A walk that faults after a hand-off.** Once the session has answered a decode's or an
//! encode's value, its work runs whatever becomes of the command buffer: the landing writes the
//! output's pages, an encode reads its source in place. A later op of the buffer that faults (the
//! cache's note of the decode, the wait's encode, any op after them) leaves the buffer
//! uncommitted, and its stand-in carries the guest's event ops alone; so each such work is noted
//! as the session answers ([`HandOff`]), and the stand-in waits for its value at its place among
//! those ops ([`GraphicsDecoder::stand_in_for_failed`]), or, where no stand-in is made, the
//! failure's post waits for it on the CPU, up to [`HAND_OFF_WAIT`]
//! ([`GraphicsDecoder::wait_for_hand_offs`]). The guest is told of the failure once the host's
//! work on its surfaces is done, as it would be of the buffer's completion, and a reset's settle,
//! which waits for the stand-in, waits for the work too.

use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_graphics::ops::video::{
    RGFX_OP_VIDEO_DECODE_H264, RGFX_OP_VIDEO_DECODE_H265, RGFX_OP_VIDEO_ENCODE_H264,
    RGFX_OP_VIDEO_ENCODE_H265, RGFX_VIDEO_ENCODE_FORCE_KEYFRAME, RGFX_VIDEO_ENCODE_IN_PLACE,
    RgfxVideoEncodeResult, RgfxVideoEncodeSettings, RgfxVideoOpDecode, RgfxVideoOpEncode,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, RgfxSurfaceFacts,
    RgfxVideoCodecCaps, RgfxVideoDecodeCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::encode::{Coded, EncoderSettings, RateControl};
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::device_memory::{DeviceMemory, HostView, MemoryIdentity};
#[cfg(target_os = "linux")]
use reims_vgpu_video::core::device_memory::{DmaBufError, SurfaceDmaBuf};
use reims_vgpu_video::core::surfaces::{SurfaceError, SurfaceLayout};
use reims_vgpu_video::paravirt::{
    self, Encoder, EncoderConfig, OutputAlignment, Ready, SourceFrame, Stream,
};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::event::EventRef;
use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::resource::SurfaceMemory;
use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
use reims_vgpu_vulkan::core::platform::values::{PagesPlane, RenderPassDesc};
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::FromBytes;

use super::super::video_host::ENCODE_FILLS_FROM_PAGES_CODE;
use super::output_uses::OutputUses;
use super::surface_order::{DecodeLanding, Landing};
use super::worker::Worker;
use super::{Entry, GraphicsDecoder, ObjHandle, bad_reference, op_fault};

/// The longest a failure's post waits on the CPU for the work its command buffer's sessions took
/// ([`GraphicsDecoder::wait_for_hand_offs`]): 15 s, the hardware's deadline
/// (`reims_vgpu_video::core::device_wait::DEVICE_WAIT`) and the hold of a stalled landing after
/// it (`super::super::video_host::STALL_HOLD`), past which the process has died.
pub(super) const HAND_OFF_WAIT: std::time::Duration =
    reims_vgpu_video::core::device_wait::DEVICE_WAIT
        .saturating_add(super::super::video_host::STALL_HOLD);

// A reset that comes while a failure's post waits ([`GraphicsDecoder::stand_in_or_wait`]) waits it
// out within the reset's own bound.
const _: () = assert!(
    HAND_OFF_WAIT.as_nanos() < super::super::RESET_SETTLE_BOUND.as_nanos(),
    "a failure's post waits for handed-off work within a reset's settle bound"
);

// A Windows host's landing of a picture drawn into a cache's planes over Direct3D 11 textures
// ends within the same bound, so that a failure's post's wait for it, and a session's end
// (`super::super::video_host::TEARDOWN_WAIT`), outlast it: its decode's sync and its draw wait by
// its frame's one deadline, and the draw holds past it no longer than a stalled landing does
// (`super::super::drawn::DRAWN_LANDING`).
#[cfg(windows)]
const _: () = assert!(
    super::super::drawn::DRAWN_LANDING.as_nanos() <= HAND_OFF_WAIT.as_nanos()
        && super::super::drawn::DRAWN_LANDING.as_nanos()
            <= super::super::video_host::TEARDOWN_WAIT.as_nanos(),
    "a Windows host's drawn landing ends within a failure's post's wait and a session's end"
);

/// Work of a video op that its session took ([`decode_op`], [`encode_op`]; the module docs, "A
/// walk that faults after a hand-off"): from the session's answer on, the session writes the
/// output or reads the source until its event reaches the value.
pub(super) struct HandOff<P: Platform> {
    /// The session, held as the walk's encoder holds it, let go of on the video worker.
    session: SessionHold<P>,
    /// The value the session's event reaches once the work is done.
    pub(super) value: u64,
    /// How many of the command buffer's event ops come before its op in stream order, as a
    /// stand-in reads them (`super::cmdbuf`'s `event_ops`).
    pub(super) events_before: usize,
}

impl<P: Platform> HandOff<P> {
    /// The session's event, which reaches [`Self::value`] once the work is done.
    pub(super) fn event(&self) -> EventRef<'_, P> {
        self.session.session().event()
    }
}

/// The code of a decode op whose picture lands in the buffer of a device cache made for the host's
/// video, at the IOSurface's own layout, not in the planes of its surface: its textures do not
/// show both planes whole in the one cache, as a tile of a picture's do not, or the cache has no
/// surface (`surface_cache::exported`'s module doc). Counted per decode op.
const LANDING_BUFFER_CODE: &str = "video-landing-buffer";

/// An encode codec, and what an encode of it takes beyond it.
pub type EncodeEntry = (RgfxVideoCodecCaps, RgfxVideoEncodeCaps);

/// Who is told of a codec found later, and of none where it is found gone
/// ([`GraphicsVideo::on_later_codec`]).
pub type LaterCodec = Box<dyn Fn(Option<&EncodeEntry>) + Send>;

/// The device caches the host's video writes by its own GPU work through an import
/// ([`GraphicsVideo::imports_device_caches`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheImports {
    /// None: they are made as any other cache.
    #[default]
    None,
    /// Their buffers alone: each is made exportable and takes no surface, so a picture lands in
    /// the buffer, which the platform copies into the guest's textures. For a device whose images
    /// read other bytes than the video wrote into exported memory (`graphics::nvidia`'s check).
    Buffers,
    /// Their buffers, and the surfaces their planes are images of
    /// ([`VideoPlane::surface`]).
    Surfaces,
}

impl std::fmt::Display for CacheImports {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "in host memory",
            Self::Buffers => "in the caches' buffers",
            Self::Surfaces => "in the caches' surfaces",
        })
    }
}

/// The host's hardware video for a graphics device: the codecs it takes, which the device's video
/// caps answer, and its sessions.
pub trait GraphicsVideo<P: Platform>: Send + Sync {
    /// One answer for each codec and direction the hardware takes.
    fn caps(&self) -> Vec<RgfxVideoCodecCaps>;
    /// What an encode of `codec`, one of [`Self::caps`] in the encode direction, takes beyond
    /// it; all zero for a decode entry, which is what a backend that encodes nothing answers.
    fn encode_caps(&self, _codec: &RgfxVideoCodecCaps) -> RgfxVideoEncodeCaps {
        RgfxVideoEncodeCaps::default()
    }
    /// Has `found` called, from any thread, with the one encode codec that [`Self::caps`] does not
    /// list as it is not known for good, and with what an encode of it takes beyond it
    /// ([`Self::encode_caps`]): from then on [`Self::session`] answers it. It is called again where
    /// the hardware is found to do otherwise, with none where it has no such codec, and
    /// [`Self::session`] then answers none. Whether it may still be called with one, or has been:
    /// an arm that knows its codecs as it opens, the default, never calls it.
    fn on_later_codec(&self, _found: LaterCodec) -> bool {
        false
    }
    /// Has `refused` called, from any thread, where the hardware leaves encodes unfinished again and
    /// again, and the encode entries of [`Self::caps`], all behind its decode entries, are not to
    /// be taken any more. An arm that finds no such thing, the default, never calls it.
    fn on_encodes_refused(&self, _refused: Box<dyn Fn() + Send + Sync>) {}
    /// Has `gives` called, from any thread, each time the GPU has no memory left for what the
    /// hardware video makes: it gives back what the device can do without of the GPU's memory, and
    /// says what, for the log. An arm that asks for none so, the default, drops it.
    fn gives_back_memory(&self, _gives: Box<dyn Fn() -> String + Send + Sync>) {}
    /// Every display of the guest sleeps, or one woke (`SET_DISPLAY_POWER`). It returns at once. An
    /// arm with nothing to do meanwhile, the default, does nothing.
    fn displays_asleep(&self, _asleep: bool) {}
    /// What a decode of `codec`, one of [`Self::caps`] in the decode direction, refuses beyond
    /// it, for the guest's video driver to refuse first: the bounds of the video crate's codec
    /// decoders, which both arms decode through, HEVC's narrowest tile column
    /// ([`MIN_TILE_COLUMN_WIDTH`](reims_vgpu_video::codec::hevc::MIN_TILE_COLUMN_WIDTH)); all
    /// zero for an encode entry.
    fn decode_caps(&self, codec: &RgfxVideoCodecCaps) -> RgfxVideoDecodeCaps {
        codec_decode_caps(codec)
    }
    /// A session of `codec` (`RGFX_VIDEO_CODEC_*`) in `direction` (`RGFX_VIDEO_DECODE` or
    /// `RGFX_VIDEO_ENCODE`); `None` where the hardware has no such codec.
    fn session(&self, codec: u32, direction: u32) -> Option<Arc<dyn GraphicsVideoSession<P>>>;
    /// A decoder of `codec` (`RGFX_VIDEO_CODEC_*`, one of [`Self::caps`] in the decode
    /// direction) whose pictures land in surfaces the guest lends with VideoToolbox's paravirtual
    /// messages ([`GuestDecoder`]); `None` where the arm has none.
    fn guest_decoder(&self, _codec: u32) -> Option<Box<dyn GuestDecoder<P>>> {
        None
    }
    /// What the arm decodes of AV1 for VideoToolbox's decoders, which [`Self::guest_decoder`]
    /// answers a decoder of as `HOST_VIDEO_CODEC_AV1` (`super::super::av1`); `None`, the
    /// default, where it decodes none.
    fn guest_av1(&self) -> Option<super::super::av1::GuestAv1> {
        None
    }
    /// Whether [`Self::guest_decoder`] answers a decoder of each codec [`Self::caps`] decodes.
    fn guest_decodes(&self) -> bool {
        false
    }
    /// The decoders VideoToolbox's paravirtual decoder list names, where the arm answers them
    /// itself; `None`, the default, where they are [`Self::caps`]' decode entries'
    /// (`graphics::vt_decoders`).
    fn guest_decoder_list(&self) -> Option<Vec<reims_vgpu_video::paravirt::Decoder>> {
        None
    }
    /// Why a decoder of `codec` from [`Self::guest_decoder`] decodes none of `stream`'s pictures,
    /// a stream the codec crate's decoder takes, for VideoToolbox's session of it to be refused
    /// at its start (`reims_vgpu_video::paravirt::Backend::declines`); `None` where it decodes
    /// them. The default takes 4:2:0 streams of Main and Main 10 alone, which every arm's caps
    /// answer for.
    fn guest_declines(&self, _codec: u32, stream: &Stream) -> Option<String> {
        if stream.chroma_format_idc != 1 {
            Some("the host's video decodes 4:2:0 pictures alone".to_owned())
        } else {
            (stream.range_extensions)
                .then(|| "the host's video decodes no range extensions pictures".to_owned())
        }
    }
    /// The alignments VideoToolbox's decoder sessions ask the guest's output buffers of `width`
    /// by `height` pictures, whose luma samples are `sample_bytes` bytes, in
    /// (`reims_vgpu_video::paravirt::Backend::output_alignment`). The default lays them as the
    /// host's drivers write them in place, by their video processing
    /// ([`OutputAlignment::in_place_of_drivers`]): the VA-API and NVDEC arms' answer.
    fn guest_output_alignment(
        &self,
        width: u32,
        height: u32,
        sample_bytes: u32,
    ) -> OutputAlignment {
        OutputAlignment::in_place_of_drivers(width, height, sample_bytes)
    }
    /// The alignments of a tile session's output buffers
    /// (`reims_vgpu_video::paravirt::Backend::tile_alignment`), as
    /// [`Self::guest_output_alignment`]'s ([`OutputAlignment::TILES_IN_PLACE_OF_DRIVERS`]).
    fn guest_tile_alignment(&self) -> OutputAlignment {
        OutputAlignment::TILES_IN_PLACE_OF_DRIVERS
    }
    /// The encoders VideoToolbox's paravirtual encoder list names, whose source frames come in
    /// surfaces the guest lends ([`GuestEncoder`]): one for each codec the arm encodes so; none
    /// where it encodes none.
    fn guest_encoders(&self) -> Vec<Encoder> {
        Vec::new()
    }
    /// Whether the arm's hardware video is over for the rest of the run: [`Self::session`] gives
    /// none, and a guest's paravirtual session is refused as on a host without the codec.
    fn is_gone(&self) -> bool {
        false
    }
    /// An encoder of `config`, its codec one of [`Self::guest_encoders`]'; the error the guest's
    /// session is refused with where the arm cannot make it.
    fn guest_encoder(
        &self,
        _config: &EncoderConfig,
    ) -> Result<Box<dyn GuestEncoder<P>>, VideoError> {
        Err(VideoError::Unsupported(
            "the arm encodes no guest's frames".to_owned(),
        ))
    }
    /// Whether, and in which form, it writes a picture into a device cache by its own GPU work,
    /// through an import of the cache's memory, where the cache was made exportable: the device's
    /// laid-out caches of two planes, the decodes' output, are then made so
    /// ([`VideoPlane::cache`]).
    fn imports_device_caches(&self) -> CacheImports {
        CacheImports::None
    }
    /// Whether its hardware writes a picture into a device cache, by its decode or by its video
    /// processing, through an import of the cache's memory as a dma-buf, where the cache was made
    /// so: the device's laid-out caches of two planes, the decodes' output, are then made with
    /// their memory a dma-buf ([`VideoPlane::cache`]).
    fn writes_into_device_caches(&self) -> bool {
        false
    }
    /// The draws that write its pictures into Direct3D 11 textures, where it lands pictures so
    /// (`graphics::drawn`): the device's laid-out caches of two planes, the decodes' output, then
    /// take their planes over such textures. `None` where it lands none so.
    #[cfg(windows)]
    fn plane_draws(&self) -> Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>> {
        None
    }
}

/// A decoder of one codec's Annex-B access units, in decode order, whose pictures land in
/// surfaces the guest lent: VideoToolbox's paravirtual decoders' (`super::super::vt`), one call
/// at a time.
pub trait GuestDecoder<P: Platform>: Send {
    /// Decodes `au`, NAL units in Annex-B form, after `parameter_sets` (Annex-B, where they
    /// changed; else empty), into `output`, and returns once the picture is there:
    /// [`paravirt::Decoded::Landed`] with what wrote it there, which the session counts, or
    /// [`paravirt::Decoded::Skipped`] for an access unit the stream's random access skips,
    /// `output` left as it was. Of a `region`, its first column and row, its width and its height
    /// in samples of the picture, that part alone lands, at the top left of `output`, which is
    /// laid out that size; [`VideoError::Unsupported`] where it lands no parts
    /// ([`Self::decodes_regions`]).
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        au: &[u8],
        output: &GuestOutput<'_, P>,
        region: Option<[u32; 4]>,
    ) -> Result<paravirt::Decoded, VideoError>;

    /// Lets go of the pictures decoded so far
    /// ([`paravirt::BackendDecoder::forget_pictures`]).
    fn forget_pictures(&mut self);

    /// Whether the device's GPU writes its 4:4:4 pictures into the surface, through a buffer of
    /// the device's over the surface's pages ([`GuestOutput::buffer`]), which its caller then
    /// makes for a 4:4:4 surface: false, the default, where none is to be made.
    fn lands_4_4_4_by_gpu(&self) -> bool {
        false
    }

    /// Whether the device's GPU writes every picture of its into the surface, of any format,
    /// through a buffer of the device's over the surface's pages ([`GuestOutput::buffer`]),
    /// which its caller then makes for each surface: false, the default, where only
    /// [`GuestDecoder::lands_4_4_4_by_gpu`]'s are.
    fn lands_by_gpu(&self) -> bool {
        false
    }

    /// Whether [`GuestDecoder::decode`] lands a part of a picture: false, the default, where it
    /// lands only whole pictures.
    fn decodes_regions(&self) -> bool {
        false
    }
}

/// An encoder of one codec whose source frames come in surfaces the guest lent: VideoToolbox's
/// paravirtual encoders' (`super::super::vt`), one call at a time.
pub trait GuestEncoder<P: Platform>: Send {
    /// Encodes `frame` from `source`, whose top left holds the picture at the stream's size, and
    /// returns each frame that comes out, in decode order, with its own result: none while the
    /// encoder holds it back. `Err` is a frame not taken. It returns only once its reads of
    /// `source` are done, the device GPU's through `source.buffer` among them: once it returns,
    /// the session may give the surface back to the guest (`rels`), and a device reset's wait for
    /// the session's message in hand ends (`reims_vgpu_video::paravirt::Host::sessions_left`).
    fn encode(
        &mut self,
        source: &GuestSource<'_, P>,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<VideoError>>, VideoError>;
    /// What to ring where frames come out after the call that took them returned, for
    /// [`Self::come_out`] to be called; an encoder that gives them back in its calls alone rings
    /// nothing.
    fn rings(&mut self, _ready: Ready) {}
    /// Each frame that came out since the last call, in decode order, waiting for none.
    fn come_out(&mut self) -> Vec<Coded<VideoError>> {
        Vec::new()
    }
    /// Encodes the frames it holds back, and returns each with its own result.
    fn flush(&mut self) -> Result<Vec<Coded<VideoError>>, VideoError>;
    /// Codes the frames from the next one on at `qp`: asked of an encoder that takes the guest's
    /// plans alone (`Encoder::takes_plans`).
    fn set_qp(&mut self, _qp: u8) -> Result<(), VideoError> {
        Err(VideoError::Unsupported("a QP for each picture".to_owned()))
    }
    /// Takes `config` from the next frame on: after the first frame, of a change that makes a new
    /// sequence only what a running one takes (`running_takes`), as Apple's hardware encoders do. A
    /// change of the rate control's mode makes a new sequence.
    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), VideoError>;
}

/// The settings a guest encoder running at `running` codes at from the next frame, once its first
/// frame is coded, where `asked` is asked for: its bitrate, as [`rate_past_first_frame`] says, its
/// frame rate and its key-frame interval, the running sequence keeping the rest to its end.
pub(crate) fn running_takes(running: &EncoderSettings, asked: &EncoderSettings) -> EncoderSettings {
    let mut taken = running.clone();
    taken.rate_control = rate_past_first_frame(running.rate_control, asked.rate_control);
    taken.frame_rate = asked.frame_rate;
    taken.key_frame_interval = asked.key_frame_interval;
    taken.key_frame_interval_duration = asked.key_frame_interval_duration;
    taken
}

/// The rate control a guest encoder running at `running` codes at from the next frame, once its
/// first frame is coded, where `asked` is asked for: a new bitrate in the same mode, and else
/// `running`. A constant QP, which a `Quality` with no `DataRateLimits` makes, and a change of
/// mode, are left out, as an M3's encoder leaves out a `Quality` set past the first frame, and an
/// `AverageBitRate` set over a `Quality` (macOS 27.0.1, measured).
pub(crate) fn rate_past_first_frame(running: RateControl, asked: RateControl) -> RateControl {
    match (running, asked) {
        (RateControl::ConstantQp { .. }, _) => running,
        _ if same_rate_mode(running, asked) => asked,
        _ => running,
    }
}

/// Whether `a` and `b` are of one rate control mode, between which a running encoder changes.
pub(crate) fn same_rate_mode(a: RateControl, b: RateControl) -> bool {
    std::mem::discriminant(&a) == std::mem::discriminant(&b)
}

/// A surface the guest lent, as a [`GuestEncoder`] reads a frame from it.
pub struct GuestSource<'a, P: Platform> {
    /// Its layout: its CoreVideo format, its size and its two planes.
    pub layout: SurfaceLayout,
    /// Its memory, the surface's first byte its first.
    pub memory: &'a dyn DeviceMemory,
    /// A buffer of the device's that holds it, the surface's first byte its first, for the device's
    /// GPU to read: a Shared one over its pages, or the stage's of a frame in its device cache
    /// (`super::super::vt_stage`); `None` where the device made none.
    pub buffer: Option<&'a P::Buffer>,
}

/// A surface the guest lent, as a [`GuestDecoder`] lands a picture in it.
pub struct GuestOutput<'a, P: Platform> {
    /// Its layout: its CoreVideo format, its size and its two planes.
    pub layout: SurfaceLayout,
    /// Its memory, the surface's first byte its first.
    pub memory: &'a dyn DeviceMemory,
    /// A Shared buffer of the device's over its pages, the surface's first byte its first, for
    /// the device's GPU to write them in place, where the decoder lands every picture so
    /// ([`GuestDecoder::lands_by_gpu`]), or lands 4:4:4 pictures so
    /// ([`GuestDecoder::lands_4_4_4_by_gpu`]) and the surface is 4:4:4; `None` otherwise, and
    /// where the device made none.
    pub buffer: Option<&'a P::Buffer>,
    /// Makes that buffer at the decoder's ask, where `buffer` is `None`: for a picture its GPU
    /// writes into the surface only once another way declined it (VA-API's, where the driver
    /// declined to write the surface in place), made at the surface's first such picture and
    /// kept with its view. `Err` says why the device made none; `None` where the caller makes
    /// none at an ask.
    pub buffer_on_ask: Option<&'a dyn Fn() -> Result<&'a P::Buffer, String>>,
}

/// What the video crate's codec decoders refuse of `codec` beyond its entry
/// ([`GraphicsVideo::decode_caps`]): HEVC's tile columns under
/// [`MIN_TILE_COLUMN_WIDTH`](reims_vgpu_video::codec::hevc::MIN_TILE_COLUMN_WIDTH); nothing for
/// H.264 or an encode.
pub(crate) fn codec_decode_caps(codec: &RgfxVideoCodecCaps) -> RgfxVideoDecodeCaps {
    let hevc = codec.codec == RGFX_VIDEO_CODEC_HEVC && codec.direction == RGFX_VIDEO_DECODE;
    RgfxVideoDecodeCaps {
        min_tile_width: if hevc {
            reims_vgpu_video::codec::hevc::MIN_TILE_COLUMN_WIDTH
        } else {
            0
        },
        ..RgfxVideoDecodeCaps::default()
    }
}

/// A hold of a video session, the object table's or an open video encoder's. Its drop lets go of
/// the session on the decoder's video worker (`reims-vgpu.graphics-video-<i>`), under the
/// session's id, so one session's holds are let go of in the order they drop and different
/// sessions' beside each other, and the last hold's drop, which ends the session, runs on neither
/// ring 0's threads nor a queue's walk, whichever lets go last: the session's `OBJECT_DESTROY` or
/// the end of the walk of a command buffer that still had it open. A session's end waits for its last decode's signal and lets go of its
/// pictures' memory and the hardware's session: the device's own memory, none of it the guest's.
/// Measured on the RTX 5080 Laptop GPU host: in a guest's boot, a session whose pictures each had
/// a bitstream buffer of their own ended in 7.0 to 10.1 ms, its last signal landed or 1.6 ms from
/// landing; the video crate's session alone, outside a guest, ends in 1.1 ms at 1080p and 1.6 to
/// 4.2 ms at 4K where its pictures are read in place, and in 2.1 to 4.2 ms where they are copied
/// into bitstream buffers.
pub(crate) struct SessionHold<P: Platform> {
    /// The session's object id, which a refused release is logged under.
    id: u64,
    /// The session, which the drop hands to the worker.
    session: ManuallyDrop<Arc<dyn GraphicsVideoSession<P>>>,
    worker: Arc<Worker>,
}

impl<P: Platform> SessionHold<P> {
    /// A hold of `session`, object `id`, let go of on `worker`.
    pub(super) fn new(
        id: u64,
        session: Arc<dyn GraphicsVideoSession<P>>,
        worker: &Arc<Worker>,
    ) -> Self {
        SessionHold {
            id,
            session: ManuallyDrop::new(session),
            worker: Arc::clone(worker),
        }
    }

    /// The session.
    pub(super) fn session(&self) -> &Arc<dyn GraphicsVideoSession<P>> {
        &self.session
    }

    /// Another hold of the same session.
    pub(super) fn another(&self) -> Self {
        Self::new(self.id, Arc::clone(&self.session), &self.worker)
    }
}

impl<P: Platform> Drop for SessionHold<P> {
    fn drop(&mut self) {
        // SAFETY: the drop runs once, and nothing reads the session after it.
        let session = unsafe { ManuallyDrop::take(&mut self.session) };
        self.worker.drop_later(self.id, self.id, session);
    }
}

/// A video session: each picture's work, started in order, and the event it signals.
pub trait GraphicsVideoSession<P: Platform>: Send + Sync {
    /// The event the session's work signals, which command buffers wait for: plain or shared.
    fn event(&self) -> EventRef<'_, P>;

    /// The codec of its access units (`RGFX_VIDEO_CODEC_*`).
    fn codec(&self) -> u32;

    /// Takes a decode op's parameter sets (H.264's SPS and PPS, HEVC's VPS, SPS and PPS), NAL
    /// units in Annex-B form, for that op's access unit and every later one: called before
    /// anything of the op that can fail is looked at, as the guest sends each set once and never
    /// again, whatever becomes of the picture it came with. An `Err` faults the command buffer.
    /// A session that does not decode takes none.
    fn parameter_sets(&self, _sets: &[u8]) -> RaiseResult<()> {
        Ok(())
    }

    /// Starts the decode of `decode`'s access unit, after the session's earlier work, and answers
    /// the value [`Self::event`] reaches once the output holds the picture, or, for a picture the
    /// stream's random access skips, once the session's earlier work is done, and where the
    /// picture may still fail to land after it, what it came to ([`Decoded`]). An `Err` faults the
    /// command buffer, and starts nothing.
    fn decode(&self, decode: &VideoDecode<'_, P>) -> RaiseResult<Decoded>;

    /// Whether it decodes while the guest's GPU work still uses the output, and has only the
    /// picture's landing wait ([`VideoDecode::uses`]): false, the default, where the decode's op
    /// waits for that work before the session is handed it.
    fn lands_after_uses(&self) -> bool {
        false
    }

    /// Takes the settings an encode op carries, for that op's frame and every later one: called
    /// before anything of the op that can be refused for a passing reason is looked at, as the
    /// guest sends its settings when they change and never again, whatever becomes of the frame
    /// they came with. An `Err` faults the command buffer, and leaves the settings before them. A
    /// session that does not encode takes none.
    fn encode_settings(&self, _settings: &RgfxVideoEncodeSettings) -> RaiseResult<()> {
        Ok(())
    }

    /// Starts the encode of `encode`'s frame, at the settings the session last took
    /// ([`Self::encode_settings`]), after the session's earlier work, and answers the
    /// value [`Self::event`] reaches once the frame's access unit and its result are in the
    /// guest's buffers, whatever the result says. An `Err` faults the command buffer, and starts
    /// nothing; a session that does not encode faults every encode.
    fn encode(&self, _encode: &VideoEncode<'_, P>) -> RaiseResult<u64> {
        Err(op_fault("a video encode on a session that does not encode"))
    }

    /// Keeps from now on what a save writes of the session ([`Self::saved`]), where it can; asked
    /// before its first work, of a VM that can be suspended.
    fn keep_for_save(&self) {}

    /// Whether a save can write the session: false, the default, for one that keeps nothing.
    fn is_savable(&self) -> bool {
        false
    }

    /// What makes a session of the same codec, made anew, go on as this one would
    /// ([`Self::restore`]), once its work is done; `None` where nothing does
    /// ([`Self::is_savable`]).
    fn saved(&self) -> Option<Vec<u8>> {
        None
    }

    /// Goes on as the session that answered `saved` would, before the session's first work;
    /// false where it cannot.
    #[must_use]
    fn restore(&self, _saved: &[u8]) -> bool {
        false
    }
}

/// A decode the session took ([`GraphicsVideoSession::decode`]).
pub struct Decoded {
    /// The value the session's event reaches once it is done.
    pub value: u64,
    /// The stream's random access skips its picture, and the output gets nothing.
    pub skipped: bool,
    /// Whether its picture landed, known once the event reaches `value`; `None` where the session
    /// lands every picture it takes, or faults the decode.
    pub landed: Option<Arc<Landed>>,
}

/// Whether a decode's picture landed: set by its session before it signals the decode's value,
/// and read by the command buffer waiting for it as it completes, which completes failed, Metal's
/// internal error, where the picture did not land (the module docs). Where its session tells of
/// the decode done before the picture lands ([`Self::decoded`]), a command buffer of the decode
/// alone posts its completion then ([`Self::arm`]; the module docs, "Completed at the decode"),
/// and its record says what was known then: a picture that fails to land after it was posted
/// leaves the buffer completed ([`Self::fail`]'s answer).
#[derive(Default)]
pub struct Landed(Mutex<Outcome>);

/// [`Landed`]'s state.
#[derive(Default)]
struct Outcome {
    /// The picture did not land.
    failed: bool,
    /// Its session told of its decode done.
    decoded: bool,
    /// Its command buffer's post of its completion, armed at its commit until the decode is
    /// done.
    early: Option<EarlyPost>,
    /// Its command buffer's completion was posted, answering the picture failed or not.
    posted: Option<bool>,
}

/// A command buffer's post of its completion at its decode ([`Landed::arm`]), handed the decode's
/// [`Landed`].
pub(super) type EarlyPost = Box<dyn FnOnce(Arc<Landed>) + Send>;

impl Landed {
    /// The picture did not land. Answers whether its command buffer's completion was posted
    /// already, answering that it landed: the guest has the picture as the landing left it, and
    /// the session is to tell the guest of the failure otherwise.
    pub fn fail(&self) -> bool {
        let (posted, early) = {
            let mut outcome = self.0.lock();
            outcome.failed = true;
            (outcome.posted == Some(false), outcome.early.take())
        };
        drop(early);
        posted
    }

    /// Whether the picture did not land.
    pub fn failed(&self) -> bool {
        self.0.lock().failed
    }

    /// The session's decode of the picture is done, and its landing from here is work the
    /// output's readers wait for (the module docs, "Completed at the decode"): the command
    /// buffer's completion is posted now where its commit armed it, else at its arming.
    pub fn decoded(self: &Arc<Self>) {
        let early = {
            let mut outcome = self.0.lock();
            outcome.decoded = true;
            outcome.early.take()
        };
        if let Some(early) = early {
            early(Arc::clone(self));
        }
    }

    /// Arms `early`, the command buffer's post of its completion, at its commit: run at once
    /// where the decode is done already, else as it is ([`Self::decoded`]); dropped where the
    /// completion was posted already, or the picture failed.
    pub(super) fn arm(self: &Arc<Self>, early: EarlyPost) {
        let now = {
            let mut outcome = self.0.lock();
            if outcome.posted.is_some() || outcome.failed {
                Some(None)
            } else if outcome.decoded {
                Some(Some(early))
            } else {
                outcome.early = Some(early);
                None
            }
        };
        if let Some(Some(early)) = now {
            early(Arc::clone(self));
        }
    }

    /// Arms a post that fixes what its completion answers, as a command buffer's commit arms its
    /// post at the decode ([`Self::arm`]), for the tests of the sessions that land pictures,
    /// which commit no command buffer.
    #[cfg(test)]
    pub(crate) fn arm_answering(self: &Arc<Self>) {
        self.arm(Box::new(|landed| {
            landed.post();
        }));
    }

    /// Whether the command buffer's completion was posted, at the decode or at its end, for the
    /// tests of the sessions that land pictures.
    #[cfg(test)]
    pub(crate) fn posted(&self) -> bool {
        self.0.lock().posted.is_some()
    }

    /// Fixes what the command buffer's completion answers, once: whether the picture failed, to
    /// the first that asks, which posts it; `None` once it is posted. The post armed goes.
    pub(super) fn post(&self) -> Option<bool> {
        let (failed, early) = {
            let mut outcome = self.0.lock();
            if outcome.posted.is_some() {
                return None;
            }
            outcome.posted = Some(outcome.failed);
            (outcome.failed, outcome.early.take())
        };
        drop(early);
        Some(failed)
    }
}

/// Where a texture over a plane of an IOSurface lies in its buffer, as its
/// `TEXTURE_FROM_IOSURFACE` placed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanePlace {
    /// The buffer the texture lies in.
    pub(crate) buffer_obj_id: u64,
    /// The texture's first byte in the buffer, and in its surface.
    pub(crate) offset: u64,
    /// Bytes from one of its rows to the next.
    pub(crate) bytes_per_row: u64,
    /// The bytes of one of its rows ([`row_bytes`]): its width in its format's texels, or in its
    /// blocks for a format of blocks, at most `bytes_per_row`, which it is where the format's size
    /// is unknown.
    pub(crate) row_bytes: u64,
    /// Its width in pixels.
    pub(crate) width: u64,
    /// Its height in pixels.
    pub(crate) height: u64,
    /// The plane of its surface it shows whole, where it does ([`whole_plane`]).
    pub(crate) whole: Option<u32>,
}

/// What a video op does with the planes it names ([`GraphicsDecoder::video_planes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VideoAccess {
    /// An encode reads them.
    Encode,
    /// A decode's picture lands in them: once the guest's GPU work on them ended, which the op
    /// waits for, or, where `after_uses`, the landing ([`GraphicsDecoder::output_uses`]).
    Decode { after_uses: bool },
}

/// Whether `luma` and `chroma` show the two planes of one buffer's surface whole.
fn both_planes(luma: &PlanePlace, chroma: &PlanePlace) -> bool {
    luma.whole == Some(0) && chroma.whole == Some(1) && luma.buffer_obj_id == chroma.buffer_obj_id
}

/// The plane `plane` of a surface whose facts are `facts` that a texture `width` by `height`
/// pixels over it shows whole: plane 0 or 1 of a surface of two planes whose second is half the
/// first's size each way, rounded up (a 4:2:0 picture's luma and chroma), the texture of its
/// plane's size; `None` for any other texture, and where the texture's message gave no facts.
pub(crate) fn whole_plane(
    facts: Option<&RgfxSurfaceFacts>,
    plane: u32,
    width: u32,
    height: u32,
) -> Option<u32> {
    let f = facts.filter(|f| f.plane_count == 2)?;
    let size = match plane {
        0 => (f.width, f.height),
        1 => (f.width.div_ceil(2), f.height.div_ceil(2)),
        _ => return None,
    };
    (size == (width, height)).then_some(plane)
}

/// `MTLPixelFormatInfo`'s flags bit of a format of blocks (the compressed formats, `GBGR422` and
/// `BGRG422`), whose words from +0x18 are its block's bytes, width, height and depth. Any other
/// format's are its texel's bytes, a packed word and two more (R8Unorm `[1, 257, 1, 1]`,
/// RG16Unorm `[4, 514, 4, 4]`, metal2vulkan's table of Metal's answers on the M3 Max).
const BLOCKS: u64 = 0x400;

/// The bytes of a row `width` pixels wide of a texture of the format `info` describes: its texels
/// across, or its blocks across for a format of blocks ([`BLOCKS`]); `bytes_per_row` where the
/// format's size is unknown (no size, or a block of no width), and at most that.
pub(crate) fn row_bytes(info: &PixelFormatInfo, width: u32, bytes_per_row: u64) -> u64 {
    let across = match (info.flags & BLOCKS != 0, info.block_width) {
        (true, 0) => return bytes_per_row,
        (true, block_width) => u64::from(width).div_ceil(block_width),
        (false, _) => u64::from(width),
    };
    if info.block_bytes == 0 {
        return bytes_per_row;
    }
    across.saturating_mul(info.block_bytes).min(bytes_per_row)
}

/// One plane of a picture's output: `height` rows of `width` pixels, `row_bytes` each,
/// `bytes_per_row` apart, from `offset` in `buffer`: its last byte is the last row's last, which
/// may lie less than `bytes_per_row` from the buffer's end (a texture at a place inside a plane
/// whose rows end where the buffer does).
pub struct VideoPlane<'a, P: Platform> {
    /// The buffer the plane lies in.
    pub buffer: &'a P::Buffer,
    /// The plane's first byte in the buffer.
    pub offset: u64,
    /// Bytes from one of its rows to the next.
    pub bytes_per_row: u64,
    /// The bytes of one of its rows.
    pub row_bytes: u64,
    /// Its width in pixels.
    pub width: u64,
    /// Its height in pixels.
    pub height: u64,
    /// Whether the buffer is the surface's device cache, in the GPU's own memory
    /// ([`RGFX_FEATURE_SURFACE_CACHE`](reims_vgpu_graphics::wire::RGFX_FEATURE_SURFACE_CACHE)), rather
    /// than a buffer over its pages.
    pub cached: bool,
    /// The memory the buffer lies in, as a device of the host's video reaches it in place: the
    /// surface's view of its pages, or its block of the region (a copy block); `None` for a device
    /// cache, and for a buffer over memory of another kind.
    pub pages: Option<PlanePages>,
    /// The identity of the device cache the buffer is, where `cached` and the cache's memory was
    /// made for the host's video (exportable, or a dma-buf), which lives as long as the cache:
    /// what a device of the host's video makes of the cache's memory (an import of it) is kept by
    /// it and let go of once it ends. `None` for a cache made as any other buffer, which no
    /// device of the host's video reaches in place.
    pub cache: Option<MemoryIdentity>,
    /// The plane's image in its cache's surface, where the op is an encode that reads the
    /// surface's planes (`surface_cache::exported`'s "Encodes"): the frame there, which the
    /// encode reads rather than the buffer. `None` otherwise.
    pub image: Option<P::Texture>,
    /// Where the plane's cache keeps its planes in a surface of the platform's
    /// ([`super::surface_cache`]'s `exported`) and the op is a decode that shows them whole: the
    /// plane there, which the picture lands in rather than the buffer.
    pub surface: Option<SurfaceTarget<P>>,
    /// Where the plane's cache keeps its planes over Direct3D 11 textures
    /// (`graphics::drawn`) and the op is a decode that shows them whole: the plane there, which
    /// the picture is drawn into rather than landing in the buffer.
    #[cfg(windows)]
    pub(crate) drawn: Option<crate::graphics::drawn::DrawnTarget<P>>,
}

impl<P: Platform> VideoPlane<'_, P> {
    /// Whether a decode's picture lands in the plane's surface rather than in its buffer (on
    /// Windows, over a Direct3D 11 texture too).
    pub(crate) fn in_surface(&self) -> bool {
        #[cfg(unix)]
        return self.surface.is_some();
        #[cfg(windows)]
        {
            self.surface.is_some() || self.drawn.is_some()
        }
    }
}

/// One plane of a video cache's surface, as a decode's picture lands in it
/// ([`VideoPlane::surface`]): the surface's memory, which the host's video imports, the plane's
/// image, and where the plane lies in the memory.
pub struct SurfaceTarget<P: Platform> {
    /// The memory the surface's planes lie in.
    pub memory: Arc<dyn SurfaceMemory>,
    /// The surface's identity, which lives as long as its cache: what a device of the host's
    /// video makes of the memory (an import of it) is kept by it and let go of once it ends.
    pub identity: MemoryIdentity,
    /// The plane's image, the cache's plane shape's.
    pub texture: P::Texture,
    /// The plane's first byte in the memory.
    pub offset: u64,
    /// Bytes from one of its rows to the next, the surface's one pitch.
    pub bytes_per_row: u64,
    /// The rows it holds from its first: its own and the room below them, for a coded picture's.
    pub rows: u64,
    /// The decode took the plane's fill as met (`surface_cache::exported`'s
    /// `take_plane_fills`): its image holds undefined bytes until the picture lands, so a
    /// picture that fails to land has it cleared to the zeros the fill would have left
    /// (`video_host`'s `land_pictures`).
    pub zeros: bool,
}

impl<P: Platform> SurfaceTarget<P> {
    /// The render pass that clears the plane's image to zeros, for a picture shorter than the plane
    /// (`video_host`'s `Landing::writes_only`).
    pub fn clear(&self) -> RenderPassDesc<'_, P> {
        super::surface_cache::shapes::zeros_pass(&self.texture)
    }

    /// Another target of the same plane.
    pub fn clone_ref(&self) -> Self {
        SurfaceTarget {
            memory: Arc::clone(&self.memory),
            identity: self.identity.clone(),
            texture: self.texture.clone_ref(),
            offset: self.offset,
            bytes_per_row: self.bytes_per_row,
            rows: self.rows,
            zeros: self.zeros,
        }
    }
}

/// The memory a plane's buffer lies in, as the host's video devices take it
/// ([`VideoPlane::pages`]): one mapping of it in the host's address space, whose identity lives
/// as long as the mapping is the surface's (its view, or its block until its `BLOCK_RELEASE`),
/// and whose host view is held mapped for as long as the device keeps it. What a device makes of
/// it (a CUDA registration, a dma-buf's import) is kept by the identity and let go of once it
/// ends.
#[derive(Clone)]
pub struct PlanePages {
    /// The mapping.
    pub memory: Arc<dyn DeviceMemory>,
    /// Where the buffer's first byte lies in it, from its first byte.
    pub buffer_offset: u64,
}

/// One access unit to decode, of the session's codec: H.264's ([`RGFX_OP_VIDEO_DECODE_H264`]) or
/// HEVC's ([`RGFX_OP_VIDEO_DECODE_H265`]).
pub struct VideoDecode<'a, P: Platform> {
    /// The buffer that holds the access unit's slices, in Annex-B form.
    pub bitstream: &'a P::Buffer,
    /// The access unit's first byte in the buffer.
    pub offset: u64,
    /// The access unit's bytes.
    pub size: u64,
    /// The output's luma plane (`R8`, or `R16` at 10 bits).
    pub luma: VideoPlane<'a, P>,
    /// The output's chroma plane (`RG8`, a pair of samples a pixel, or `RG16`).
    pub chroma: VideoPlane<'a, P>,
    /// The luma rows the output surface holds from the luma plane's first, `bytes_per_row`
    /// apart, and half as many chroma rows from the chroma plane's (the op's `output_rows`): 0
    /// where the planes are the picture's crop alone.
    pub output_rows: u32,
    /// The guest's GPU work that still uses the output, which the picture may not come over before
    /// it ends; `None` where there is none, or the op waited for it
    /// ([`GraphicsVideoSession::lands_after_uses`]).
    pub(crate) uses: Option<Arc<OutputUses<P>>>,
}

/// One frame to encode, of the session's codec: H.264's ([`RGFX_OP_VIDEO_ENCODE_H264`]) or
/// HEVC's ([`RGFX_OP_VIDEO_ENCODE_H265`]).
pub struct VideoEncode<'a, P: Platform> {
    /// The source's luma plane (`R8`, or `R16` at 10 bits).
    pub luma: VideoPlane<'a, P>,
    /// The source's chroma plane (`RG8`, or `RG16`).
    pub chroma: VideoPlane<'a, P>,
    /// The Shared buffer the access unit goes in.
    pub bitstream: &'a P::Buffer,
    /// Where its first byte goes in it.
    pub bitstream_offset: u64,
    /// The most bytes it may take there: at least one, inside the buffer.
    pub bitstream_capacity: u64,
    /// The Shared buffer the [`RgfxVideoEncodeResult`] goes in.
    pub result: &'a P::Buffer,
    /// Where it goes in it: a multiple of 8, the whole result inside the buffer.
    pub result_offset: u64,
    /// The frame's place in display order.
    pub frame_index: u64,
    /// Whether the frame must be a keyframe.
    pub force_keyframe: bool,
    /// Whether the frame is coded in place of the session's last one
    /// (`RGFX_VIDEO_ENCODE_IN_PLACE`).
    pub in_place: bool,
}

/// A block of the region as the host's video devices take memory ([`PlanePages`]): its bytes in
/// the region's mapping, which stays mapped while the region lives, held by the host view, and
/// the block's life, which its `BLOCK_RELEASE` ends ([`GraphicsDecoder::block_released_keeping`]).
pub(crate) struct RegionMemory {
    identity: MemoryIdentity,
    /// The block's first byte's host address.
    first: u64,
    /// The block's bytes.
    length: usize,
    /// The host's page.
    page: usize,
    region: Arc<reims_vgpu_graphics::region::Region>,
}

impl RegionMemory {
    /// The block of `size` bytes at `block` in `region`, of life `identity`, in host pages of
    /// `page` bytes; `None` past it.
    pub(crate) fn new(
        region: &Arc<reims_vgpu_graphics::region::Region>,
        block: u64,
        size: u64,
        page: u64,
        identity: MemoryIdentity,
    ) -> Option<Self> {
        if !region.contains(block, size) {
            return None;
        }
        let base = u64::try_from(region.base().addr()).ok()?;
        Some(Self {
            identity,
            first: base.checked_add(block)?,
            length: usize::try_from(size).ok()?,
            page: usize::try_from(page).ok().filter(|&p| p > 0)?,
            region: Arc::clone(region),
        })
    }
}

impl DeviceMemory for RegionMemory {
    fn identity(&self) -> MemoryIdentity {
        self.identity.clone()
    }

    fn length(&self) -> usize {
        self.length
    }

    /// A dma-buf of the block's pages behind `ranges`, where the Vulkan platform's backing table
    /// knows the file behind the region's mapping (the platform's region on Linux,
    /// `reims_vgpu_vulkan::os::RegionMemory`); refused where it does not, as for the region's own
    /// private anonymous memory. The region stays mapped while it lives.
    #[cfg(target_os = "linux")]
    fn dma_buf_of(&self, ranges: &[(usize, usize)]) -> Result<SurfaceDmaBuf, DmaBufError> {
        let first = usize::try_from(self.first)
            .ok()
            .and_then(|at| NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(at)))
            .ok_or_else(|| DmaBufError::Refused("a block at no address".to_owned()))?;
        crate::platform::host_dma_buf(first, self.length, ranges)
    }

    /// The block's whole host pages, the block's first byte at its offset in them, held mapped
    /// by the region.
    fn host_view(&self) -> Result<HostView, SurfaceError> {
        let page = self.page;
        let at = usize::try_from(self.first)
            .map_err(|_| SurfaceError::Unreachable("a block past the address space".to_owned()))?;
        let offset = at % page;
        let size = (offset + self.length).next_multiple_of(page);
        let first = NonNull::new((at - offset) as *mut u8)
            .ok_or_else(|| SurfaceError::Unreachable("a block at no address".to_owned()))?;
        Ok(HostView {
            first,
            size,
            offset,
            hold: Box::new(Arc::clone(&self.region)),
        })
    }

    /// The host view: the region is one mapping of its own, which no fold of the views reaches.
    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}

/// The fields the decode ops' bodies share ([`RgfxVideoOpDecode`],
/// [`RgfxVideoOpDecode`]), and the session codec each op is of.
struct DecodeOp {
    codec: u32,
    bitstream_buffer_obj_id: u64,
    bitstream_offset: u64,
    bitstream_size: u64,
    luma_texture_obj_id: u64,
    chroma_texture_obj_id: u64,
    parameter_sets_size: u32,
    output_rows: u32,
}

impl DecodeOp {
    /// The op `tag`'s body at the front of `payload`, and the bytes after it, its parameter sets
    /// first (each body's `*_PARAMETER_SETS_OFFSET` is its size); `None` for a tag that is no
    /// decode.
    fn read(tag: u16, payload: &[u8]) -> Option<RaiseResult<(Self, &[u8])>> {
        macro_rules! body {
            ($body:ty, $codec:expr) => {
                <$body>::read_from_prefix(payload)
                    .map(|(m, rest)| {
                        let op = Self {
                            codec: $codec,
                            bitstream_buffer_obj_id: m.bitstream_buffer_obj_id,
                            bitstream_offset: m.bitstream_offset,
                            bitstream_size: m.bitstream_size,
                            luma_texture_obj_id: m.luma_texture_obj_id,
                            chroma_texture_obj_id: m.chroma_texture_obj_id,
                            parameter_sets_size: m.parameter_sets_size,
                            output_rows: m.output_rows,
                        };
                        (op, rest)
                    })
                    .map_err(|_| op_fault(format_args!("video op {tag:#06x}: body too short")))
            };
        }
        Some(match tag {
            RGFX_OP_VIDEO_DECODE_H264 => body!(RgfxVideoOpDecode, RGFX_VIDEO_CODEC_H264),
            RGFX_OP_VIDEO_DECODE_H265 => body!(RgfxVideoOpDecode, RGFX_VIDEO_CODEC_HEVC),
            _ => return None,
        })
    }
}

/// The luma and chroma textures a decode op `tag` of body `payload` writes; `None` for a tag
/// that is no decode, or a body too short.
pub(super) fn decode_textures(tag: u16, payload: &[u8]) -> Option<(u64, u64)> {
    let (m, _) = DecodeOp::read(tag, payload)?.ok()?;
    Some((m.luma_texture_obj_id, m.chroma_texture_obj_id))
}

/// The source luma and chroma textures an encode op `tag` of body `payload` reads; `None` for a
/// tag that is no encode, or a body too short.
pub(super) fn encode_textures(tag: u16, payload: &[u8]) -> Option<(u64, u64)> {
    encode_codec(tag)?;
    let (m, _) = RgfxVideoOpEncode::read_from_prefix(payload).ok()?;
    Some((m.source_luma_texture_obj_id, m.source_chroma_texture_obj_id))
}

/// The session codec of an encode op `tag`; `None` for a tag that is no encode.
fn encode_codec(tag: u16) -> Option<u32> {
    match tag {
        RGFX_OP_VIDEO_ENCODE_H264 => Some(RGFX_VIDEO_CODEC_H264),
        RGFX_OP_VIDEO_ENCODE_H265 => Some(RGFX_VIDEO_CODEC_HEVC),
        _ => None,
    }
}

/// Decodes one video-encoder op: `tag` its op, `payload` its body (the bytes after its
/// [`RgfxOpHeader`](reims_vgpu_graphics::ops::RgfxOpHeader)), on `session`, and has `cb`'s later work
/// wait for it, and its completion read whether its picture landed, from `landings`; a decode on
/// a session whose picture lands by the host's own work goes in `decodes`, what the buffers of
/// other queues that come after the command buffer are held for until the session signals its
/// value (`super::surface_order`, "A buffer named after a decode whose planes are not yet said
/// written"). `Ok(false)` for a tag the host does not know.
pub(super) fn decode_op<P: Platform>(
    tag: u16,
    payload: &[u8],
    objs: &GraphicsDecoder<P>,
    hold: &SessionHold<P>,
    cb: &P::CommandBuffer,
    (landings, decodes): (&mut Vec<Arc<Landed>>, &mut Vec<Arc<dyn Landing>>),
) -> RaiseResult<bool> {
    if let Some(codec) = encode_codec(tag) {
        encode_op(tag, codec, payload, objs, hold, cb)?;
        return Ok(true);
    }
    let session = hold.session();
    let Some(read) = DecodeOp::read(tag, payload) else {
        return Ok(false);
    };
    let (m, rest) = read?;
    let done = match decode_picture(tag, &m, rest, objs, session) {
        Ok(done) => done,
        Err(fault) => {
            // A decode that fails answers no picture: a new output whose first fill the
            // buffer's begin took as met, its planes' among it, takes the fill now, before
            // anything reads the cache (`surface_cache`, "Fill").
            let device = cb.device();
            for block in objs.decode_blocks(m.luma_texture_obj_id, m.chroma_texture_obj_id) {
                if let Err(raise) = (objs.surface_caches).decode_failed(device.as_ref(), block) {
                    log::warn!(
                        kind:% = raise;
                        "video op {tag:#06x}: the fill of the IOSurface block at {block:#x}'s new \
                         device cache after its decode failed: {raise}"
                    );
                }
            }
            return Err(fault);
        }
    };
    // The session writes the output from here, whatever becomes of the buffer.
    objs.hand_off(hold, done.value);
    // The guest's decodes in flight, this one among them, as many as the spare surfaces of the
    // caches over Direct3D 11 textures an ask keeps (`surface_cache`'s `exported`).
    #[cfg(windows)]
    if let EventRef::Shared(event) = session.event() {
        let in_flight = done.value.saturating_sub(event.signaled_value());
        objs.surface_caches.saw_decodes_in_flight(in_flight);
    }
    // A decoder's new output whose first fill the buffer's begin took as met holds the cache's
    // zeros: a picture lands over them, and none makes the fill, before anything reads the cache
    // (`surface_cache`, "Fill").
    let device = done.skipped.then(|| cb.device()).flatten();
    for block in objs.decode_blocks(m.luma_texture_obj_id, m.chroma_texture_obj_id) {
        (objs.surface_caches).decoded(device.as_ref(), block, !done.skipped)?;
    }
    cb.encode_wait(Some(session.event()), done.value)?;
    // Its picture lands by the host's own work where the session tells whether it landed: its
    // event, which the host signals, reaches the value once the landing is over
    // (`super::super::video_host`).
    if done.landed.is_some()
        && let EventRef::Shared(event) = session.event()
    {
        decodes.push(Arc::new(DecodeLanding::<P> {
            event: event.clone_ref(),
            value: done.value,
        }));
    }
    landings.extend(done.landed);
    Ok(true)
}

/// The picture of decode op `tag`, `m` its body and `rest` the bytes after it, decoded on
/// `session` ([`decode_op`]), once the buffers it runs after on other queues are done.
fn decode_picture<P: Platform>(
    tag: u16,
    m: &DecodeOp,
    rest: &[u8],
    objs: &GraphicsDecoder<P>,
    session: &Arc<dyn GraphicsVideoSession<P>>,
) -> RaiseResult<Decoded> {
    if m.codec != session.codec() {
        return Err(op_fault(format_args!(
            "video op {tag:#06x}: a decode of codec {} on a session of codec {}",
            m.codec,
            session.codec()
        )));
    }
    let sets = usize::try_from(m.parameter_sets_size)
        .ok()
        .and_then(|n| rest.get(..n))
        .ok_or_else(|| {
            op_fault(format_args!(
                "video op {tag:#06x}: {} bytes of parameter sets past its end",
                m.parameter_sets_size
            ))
        })?;
    // The guest's driver sends a stream's sets with the first picture after they change, and
    // not again: a picture refused below must not take them with it, or no picture after it
    // would decode, with nothing said to the guest (its H.264 decoder reads no status).
    if !sets.is_empty() {
        session.parameter_sets(sets)?;
    }
    let bitstream = objs.require_buffer(m.bitstream_buffer_obj_id)?;
    let in_bitstream = m
        .bitstream_offset
        .checked_add(m.bitstream_size)
        .is_some_and(|end| m.bitstream_size > 0 && end <= bitstream.length());
    if !in_bitstream {
        return Err(op_fault(format_args!(
            "video op {tag:#06x}: an access unit of {} bytes at {} past its buffer",
            m.bitstream_size, m.bitstream_offset
        )));
    }
    let ids = (m.luma_texture_obj_id, m.chroma_texture_obj_id);
    let after_uses = session.lands_after_uses();
    let access = VideoAccess::Decode { after_uses };
    let (luma, chroma) = objs.video_planes(tag, ids.0, ids.1, access)?;
    let planes = [
        (m.luma_texture_obj_id, &luma),
        (m.chroma_texture_obj_id, &chroma),
    ];
    objs.coded_rows(planes, m.output_rows);
    // After the buffers of other queues its command buffer runs after: the reads of the
    // output it would land over among them.
    let uses = if after_uses {
        objs.output_uses(ids.0, ids.1)
    } else {
        objs.wait_for_order_on_cpu();
        None
    };
    let decode = VideoDecode {
        bitstream,
        offset: m.bitstream_offset,
        size: m.bitstream_size,
        luma,
        chroma,
        output_rows: m.output_rows,
        uses,
    };
    let decoded = session.decode(&decode)?;
    // The guest plays a video: the window keeps the host's screen on while it shows it.
    reims_vgpu_window::awake::decoded();
    Ok(decoded)
}

/// Decodes one encode op, `tag` of `codec`, its body at the front of `payload` and its settings
/// after it where it has them, on `session`, and has `cb`'s later work wait for it.
fn encode_op<P: Platform>(
    tag: u16,
    codec: u32,
    payload: &[u8],
    objs: &GraphicsDecoder<P>,
    hold: &SessionHold<P>,
    cb: &P::CommandBuffer,
) -> RaiseResult<()> {
    let session = hold.session();
    let fault =
        |what: std::fmt::Arguments<'_>| op_fault(format_args!("video op {tag:#06x}: {what}"));
    let (m, rest) = RgfxVideoOpEncode::read_from_prefix(payload)
        .map_err(|_| fault(format_args!("body too short")))?;
    if codec != session.codec() {
        return Err(fault(format_args!(
            "an encode of codec {codec} on a session of codec {}",
            session.codec()
        )));
    }
    if m.settings_size != 0 {
        let size = m.settings_size;
        let bytes = usize::try_from(size).ok().and_then(|n| rest.get(..n));
        let settings = bytes.and_then(|b| RgfxVideoEncodeSettings::read_from_prefix(b).ok());
        let Some((settings, _)) = settings else {
            return Err(fault(format_args!(
                "settings of {size} bytes: past its end, or fewer than {}",
                size_of::<RgfxVideoEncodeSettings>()
            )));
        };
        // The guest's driver sends its settings where they differ from the last it sent: a frame
        // refused below must not take them with it, or a session's later frames would have none,
        // or be coded at the ones before, with nothing said to the guest.
        session.encode_settings(&settings)?;
    }
    let bitstream = objs.require_buffer(m.bitstream_buffer_obj_id)?;
    let in_bitstream = (m.bitstream_offset.checked_add(m.bitstream_capacity))
        .is_some_and(|end| m.bitstream_capacity > 0 && end <= bitstream.length());
    if !in_bitstream {
        return Err(fault(format_args!(
            "a capacity of {} bytes at {} past its buffer, or none",
            m.bitstream_capacity, m.bitstream_offset
        )));
    }
    let result = objs.require_buffer(m.result_buffer_obj_id)?;
    let result_bytes = size_of::<RgfxVideoEncodeResult>() as u64;
    let in_result = m.result_offset.is_multiple_of(8)
        && (m.result_offset.checked_add(result_bytes)).is_some_and(|end| end <= result.length());
    if !in_result {
        return Err(fault(format_args!(
            "a result at {} past its buffer, or not at a multiple of 8",
            m.result_offset
        )));
    }
    // The host writes both by its own hand, through the buffers' contents.
    for (what, id) in [
        ("an access unit", m.bitstream_buffer_obj_id),
        ("a result", m.result_buffer_obj_id),
    ] {
        if !objs.host_writes_admitted("VIDEO_ENCODE", id) {
            return Err(fault(format_args!(
                "{what} in buffer {id:#x}, over pages its process maps read-only"
            )));
        }
    }
    let (luma, chroma) = objs.video_planes(
        tag,
        m.source_luma_texture_obj_id,
        m.source_chroma_texture_obj_id,
        VideoAccess::Encode,
    )?;
    // After the buffers of other queues its command buffer runs after: the writes of the
    // source among them.
    objs.wait_for_order_on_cpu();
    // A plane whose cache's fill its begin left owed is read from the surface's pages (the
    // `surface_cache` module doc, "Encodes from the pages").
    let luma_pages = objs.plane_from_pages(tag, m.source_luma_texture_obj_id, cb)?;
    let chroma_pages = objs.plane_from_pages(tag, m.source_chroma_texture_obj_id, cb)?;
    if luma_pages.is_some() || chroma_pages.is_some() {
        reims_vgpu_vulkan::answer::count_measure(ENCODE_FILLS_FROM_PAGES_CODE);
    }
    let luma = match &luma_pages {
        Some(copied) => from_pages(copied, luma),
        None => luma,
    };
    let chroma = match &chroma_pages {
        Some(copied) => from_pages(copied, chroma),
        None => chroma,
    };
    let encode = VideoEncode {
        luma,
        chroma,
        bitstream,
        bitstream_offset: m.bitstream_offset,
        bitstream_capacity: m.bitstream_capacity,
        result,
        result_offset: m.result_offset,
        frame_index: m.frame_index,
        force_keyframe: m.flags & RGFX_VIDEO_ENCODE_FORCE_KEYFRAME != 0,
        in_place: m.flags & RGFX_VIDEO_ENCODE_IN_PLACE != 0,
    };
    let value = session.encode(&encode)?;
    // The session reads the source from here, whatever becomes of the buffer.
    objs.hand_off(hold, value);
    cb.encode_wait(Some(session.event()), value)?;
    Ok(())
}

/// `plane`, an encode's, read from `copied`: a Shared buffer of the host's holding its rows, at
/// their pitch, from its first byte, copied out of its surface's pages
/// ([`GraphicsDecoder::plane_from_pages`]), as a plane in the pages is read.
fn from_pages<'b, P: Platform>(
    copied: &'b (P::Buffer, u64),
    plane: VideoPlane<'b, P>,
) -> VideoPlane<'b, P> {
    VideoPlane {
        buffer: &copied.0,
        offset: 0,
        bytes_per_row: copied.1,
        cached: false,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        ..plane
    }
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Notes the work of the video op the walk is at that `session` took, whose event reaches
    /// `value` once it is done ([`HandOff`]), at its place among the buffer's event ops.
    fn hand_off(&self, session: &SessionHold<P>, value: u64) {
        self.handed_off.borrow_mut().push(HandOff {
            session: session.another(),
            value,
            events_before: self.events_walked.get(),
        });
    }

    /// Waits on the CPU, up to [`HAND_OFF_WAIT`] in all, for the work the sessions took of the
    /// message's command buffer, whose walk failed and for which no stand-in waits
    /// ([`Self::stand_in_for_failed`]): the caller posts the buffer's failure once it returns
    /// (the module docs, "A walk that faults after a hand-off"). Work not done by then, or whose
    /// event is a plain one, which the CPU cannot read, is logged, and the failure goes all the
    /// same; past the bound the stalled landing's hold has ended the process.
    pub(super) fn wait_for_hand_offs(&self) {
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
        let handed = std::mem::take(&mut *self.handed_off.borrow_mut());
        if handed.is_empty() {
            return;
        }
        let clock = self.platform.clock();
        let until = clock.now_mono().saturating_add(HAND_OFF_WAIT);
        for h in &handed {
            let left = until.saturating_duration_since(clock.now_mono());
            let millis = u64::try_from(left.as_millis()).unwrap_or(u64::MAX);
            let done = match h.event() {
                EventRef::Shared(event) => event.wait_until_signaled_value(h.value, millis),
                // Only a test fake reaches this: every session the host makes answers a shared
                // event (`video_host`'s `HostVideoSession` and `HostEncodeSession`, whose tests
                // pin it).
                EventRef::Event(_) => false,
            };
            if !done {
                log::warn!(
                    "a command buffer whose walk failed after its video work was taken: the \
                     failure goes before the session's event was seen at {} (the work may still \
                     touch its surfaces)",
                    h.value
                );
            }
        }
    }

    /// The host's hardware video, which `VIDEO_SESSION_CREATE` makes its sessions on.
    pub(crate) fn set_video(&mut self, video: Arc<dyn GraphicsVideo<P>>) {
        // Set once, at the device's make.
        let _ = self.shared.video.set(video);
        // Its open decoded its checks' streams: a first session's decode uses that code.
        reims_vgpu_video::library_pages::remember_used();
    }

    /// Makes the device's laid-out caches of two planes exportable from now on, for the host's
    /// video to import ([`GraphicsVideo::imports_device_caches`]): once, at the device's make,
    /// before any cache.
    pub(crate) fn set_exportable_caches(&self, imports: CacheImports) {
        self.shared.surface_caches.set_exportable(imports);
    }

    /// Makes the device's laid-out caches of two planes dma-bufs from now on, for the host's video
    /// to write into ([`GraphicsVideo::writes_into_device_caches`]): once, at the device's make,
    /// before any cache.
    pub(crate) fn set_dma_buf_caches(&self) {
        self.shared.surface_caches.set_dma_buf();
    }

    /// Makes each laid-out cache of two planes from now on one whose planes may lie over
    /// Direct3D 11 textures that `draw` writes the host's video's pictures into
    /// (`graphics::drawn`): set once, at the device's make, before any cache, where the device's
    /// video lands pictures so, their spares made ahead under the device's `reset_gate` held
    /// shared, an ask's wait for one timed by the platform's clock.
    #[cfg(windows)]
    pub(crate) fn set_drawn_caches(
        &self,
        draw: Arc<reims_vgpu_video::vaapi::PlaneDraw>,
        reset_gate: Arc<parking_lot::RwLock<()>>,
    ) {
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;

        let platform = Arc::clone(&self.platform);
        let now = Arc::new(move || platform.clock().now_mono());
        self.shared.surface_caches.set_drawn(draw, reset_gate, now);
    }

    /// A hold of the session `id` names; an exec fault where it names none, and a refused
    /// reference where its create was refused ([`super::refused`]).
    pub(super) fn require_video_session(&self, id: u64) -> RaiseResult<SessionHold<P>> {
        match self.named(id) {
            Some(ObjHandle::VideoSession(session)) => Ok(session.another()),
            Some(ObjHandle::Refused(r)) => Err(self.refused_named(r, id)),
            _ => Err(bad_reference()),
        }
    }

    /// The planes of the IOSurface textures `luma_id` and `chroma_id` lie over, for a video op
    /// `tag`: each where it lies, in its surface's device cache where its block has one, else in
    /// its pages. A cache the host is filling, or copying a picture out of into the pages, is
    /// waited for first, so a picture never lands over a fill's older bytes and a copy never
    /// reads a picture landing, and a read finds the cache whole. A `decode` whose textures show
    /// their cache's planes whole, where it keeps them in a surface, is given the surface's planes
    /// (`VideoPlane::surface`, on Unix hosts; `VideoPlane::drawn`, on Windows), and the memory of
    /// the cache's buffer, which its picture does not land in, is not made for it (the cache's
    /// module doc, "Deferred memory"); a buffer a plane lies in otherwise has its memory made
    /// first, as [`Self::require_buffer`] makes it. A `decode` whose plane lies over pages its
    /// process maps read-only, which its picture would write, is a fault
    /// ([`Self::host_writes_admitted`]); an encode reads such a plane as any other.
    pub(super) fn video_planes(
        &self,
        tag: u16,
        luma_id: u64,
        chroma_id: u64,
        access: VideoAccess,
    ) -> RaiseResult<(VideoPlane<'_, P>, VideoPlane<'_, P>)> {
        let decode = matches!(access, VideoAccess::Decode { .. });
        // Each plane's buffer is noted, and its memory made where the picture lands there, in
        // the order a lookup of each plane that made it would take: luma's, then chroma's. A
        // cache's memory made so is zeroed for the host's video, which writes it itself, before
        // the waits for the cache's last fill.
        let made = |(place, entry, buffer): (PlanePlace, &Entry<P>, &P::Buffer)| {
            self.cache_memory(place.buffer_obj_id, entry, buffer)?;
            if let (true, Some((block, _))) = (entry.over_cache, entry.span) {
                self.surface_caches.zero_for_video(block);
            }
            Ok(())
        };
        let luma_plane = self.plane_of(luma_id)?;
        self.note_over_cache(luma_plane.1);
        let chroma_plane = match self.plane_of(chroma_id) {
            Ok(plane) => plane,
            Err(raise) => {
                made(luma_plane)?;
                return Err(raise);
            }
        };
        let ((luma_place, _, luma), (chroma_place, _, chroma)) = (luma_plane, chroma_plane);
        for id in [luma_place.buffer_obj_id, chroma_place.buffer_obj_id] {
            if decode && !self.host_writes_admitted("VIDEO_DECODE", id) {
                return Err(op_fault(format_args!(
                    "video op {tag:#06x}: a picture into buffer {id:#x}, over pages its process \
                     maps read-only"
                )));
            }
        }
        // The block of a plane in its surface's device cache.
        let cache_of = |buffer_obj_id| {
            (self.span_of(buffer_obj_id))
                .map(|(block, _)| block)
                .filter(|&block| self.surface_settled(block) && self.surface_caches.has(block))
        };
        let (luma_cache, chroma_cache) = (
            cache_of(luma_place.buffer_obj_id),
            cache_of(chroma_place.buffer_obj_id),
        );
        // A decode of both planes whole, in one cache, lands in the cache's surface where it
        // has one, and the buffer's memory is made only where it lands there after all.
        let both_whole = both_planes(&luma_place, &chroma_place);
        let whole = decode && both_whole;
        let landing_apart = (luma_cache.filter(|_| whole))
            .is_some_and(|block| self.surface_caches.has_surface(block));
        if landing_apart {
            self.note_over_cache(chroma_plane.1);
        } else {
            made(luma_plane)?;
            self.note_over_cache(chroma_plane.1);
            made(chroma_plane)?;
        }
        for block in luma_cache.into_iter().chain(chroma_cache) {
            self.wait_for_cache(tag, block, access)?;
        }
        let [luma_surface, chroma_surface] = match luma_cache.filter(|_| whole) {
            Some(block) => (self.surface_caches.surface_targets(block))
                .map_or([None, None], |targets| targets.map(Some)),
            None => [None, None],
        };
        #[cfg(windows)]
        let [luma_drawn, chroma_drawn] =
            match luma_cache.filter(|_| whole && luma_surface.is_none()) {
                Some(block) => (self.surface_caches.drawn_targets(block))
                    .map_or([None, None], |targets| targets.map(Some)),
                None => [None, None],
            };
        // An encode of both planes whole, in one cache, reads its surface's planes where the
        // cache answers them, after the waits ([`super::surface_cache::Caches::encode_planes`]).
        let [luma_image, chroma_image] = match luma_cache.filter(|_| !decode && both_whole) {
            Some(block) => (self.surface_caches.encode_planes(block))
                .map_or([None, None], |images| images.map(Some)),
            None => [None, None],
        };
        // A surface gone during the waits leaves the picture to the buffer.
        #[cfg(unix)]
        let landed_apart = luma_surface.is_some();
        #[cfg(windows)]
        let landed_apart = luma_surface.is_some() || luma_drawn.is_some();
        if landing_apart && !landed_apart {
            made(luma_plane)?;
            made(chroma_plane)?;
            for block in luma_cache.into_iter().chain(chroma_cache) {
                self.wait_for_cache(tag, block, access)?;
            }
        }
        if decode
            && !landed_apart
            && let Some(block) = luma_cache
            && self.surface_caches.made_for_video(block)
        {
            reims_vgpu_vulkan::counted_warn!(
                LANDING_BUFFER_CODE,
                "video op {tag:#06x}: its picture lands in the buffer of the IOSurface block at \
                 {block:#x}'s device cache, not in its surface's planes (textures over both planes \
                 whole: {whole})"
            );
        }
        let plane = |place: PlanePlace, buffer, cache: Option<u64>| VideoPlane {
            buffer,
            offset: place.offset,
            bytes_per_row: place.bytes_per_row,
            row_bytes: place.row_bytes,
            width: place.width,
            height: place.height,
            cached: cache.is_some(),
            pages: (cache.is_none())
                .then(|| self.plane_pages(place.buffer_obj_id, buffer))
                .flatten(),
            cache: cache.and_then(|block| self.surface_caches.identity(block)),
            image: None,
            surface: None,
            #[cfg(windows)]
            drawn: None,
        };
        let mut luma = plane(luma_place, luma, luma_cache);
        let mut chroma = plane(chroma_place, chroma, chroma_cache);
        (luma.surface, chroma.surface) = (luma_surface, chroma_surface);
        (luma.image, chroma.image) = (luma_image, chroma_image);
        #[cfg(windows)]
        {
            (luma.drawn, chroma.drawn) = (luma_drawn, chroma_drawn);
        }
        Ok((luma, chroma))
    }

    /// Waits on the calling thread, before the video op `tag` reads or writes the device cache of
    /// the block at `block`, for the host's own work on it: the cache's last fill asked before the
    /// begin of the command buffer walked ended (a fill asked since follows the buffer, made at its
    /// finish, after this wait: [`super::surface_cache::Caches::wait_filled`]), then a copy of its
    /// last picture into its pages still in flight, for a decode, a lock's or a release's among
    /// them ([`super::surface_cache::Caches::wait_copied_out`]); and then for the command buffers
    /// committed before it that used the cache with no video op, of every queue, its own buffer's
    /// queue among them ([`super::surface_cache::Caches::wait_users_ended`]): for a decode, which
    /// writes the cache, every such buffer, its readers among them, unless its landing waits for
    /// them (`after_uses`); for an encode, which reads it, the writers alone. The session's work
    /// runs off the queues, so neither the queue's order of its buffers' GPU work nor the command
    /// buffer's GPU waits hold it, as they would on a Mac's GPU. It waits as long as that takes, as
    /// a Mac's video work waits for the GPU's earlier work on its surface, however slow: each ends
    /// as the platform sees its command buffer complete, which it does on every path, failed
    /// where the GPU faulted or its device was lost. A reset of the device ends the wait, as it
    /// ends every wait of the decoder's ([`super::commit_order::Cancel`]), and the op faults. One
    /// that stands is said in the log ([`OpenWait`]), with what it waits on
    /// ([`super::surface_cache::Caches::waits_named`]).
    fn wait_for_cache(&self, tag: u16, block: u64, access: VideoAccess) -> RaiseResult<()> {
        use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;

        let decode = matches!(access, VideoAccess::Decode { .. });
        let waits_for_users = access != VideoAccess::Decode { after_uses: true };
        let cancel = &self.shared.commit_cancel;
        let begun = cancel.now();
        let clock = self.platform.clock();
        let mut open = OpenWait::new("video-cache");
        let mut over = || {
            #[cfg(test)]
            (self.shared.cache_wait_looks).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if cancel.cut_since(begun) {
                return true;
            }
            if open.due() {
                open.say(format!(
                    "video op {tag:#06x} waits for the host's work on its surface's device cache \
                     at {block:#x}: {}",
                    self.surface_caches.waits_named(block)
                ));
            }
            false
        };
        let now = || clock.now_mono();
        let own = self.walk_queue.get();
        let below = self.walk_counted.get();
        let done = self
            .surface_caches
            .wait_filled(block, below, &mut over, &now)
            && (!decode || self.surface_caches.wait_copied_out(block, &mut over))
            && (!waits_for_users
                || (self.surface_caches)
                    .wait_users_ended(block, !decode, own, below, &mut over, &now));
        if done {
            Ok(())
        } else {
            Err(op_fault(format_args!(
                "video op {tag:#06x}: a reset of the device ended its wait for its surface's \
                 device cache"
            )))
        }
    }

    /// The guest's GPU work that still uses the output of the decode being walked, whose textures
    /// are `luma_id` and `chroma_id`, for a session whose landing waits for it: the command
    /// buffers committed before the decode's that use the output's device caches, readers among
    /// them ([`super::surface_cache::Caches::uses_unended`]), and the buffers of other queues its
    /// own runs after, which it takes ([`Self::wait_for_order_on_cpu`]); `None` where all ended.
    /// Waits for nothing.
    fn output_uses(&self, luma_id: u64, chroma_id: u64) -> Option<Arc<OutputUses<P>>> {
        let below = self.walk_counted.get();
        let ends = (self.decode_blocks(luma_id, chroma_id).into_iter())
            .flat_map(|block| self.surface_caches.uses_unended(block, below))
            .collect();
        let order = std::mem::take(&mut *self.order_waits.borrow_mut());
        let uses = OutputUses::new(ends, order, &self.shared.commit_cancel);
        (!uses.ended()).then(|| Arc::new(uses))
    }

    /// The memory the buffer `obj_id`, `buffer`, lies in, as the host's video devices take it
    /// ([`PlanePages`]): its block of the region where it lies in one; `None` for any other
    /// buffer, or one whose bytes lie outside the block.
    fn plane_pages(&self, obj_id: u64, buffer: &P::Buffer) -> Option<PlanePages> {
        let entry = self.entry(obj_id)?;
        let contents = u64::try_from(buffer.contents().addr()).ok()?;
        let length = buffer.length();
        let bytes = entry.bytes.filter(|b| b.ram.is_none())?;
        // The region asked under the lives' lock: a close that takes the block out of it finds
        // the life made here, or this finds no block.
        let mut lives = self.shared.block_lives.lock();
        let (block, size) = self.region.block_of(bytes.at, bytes.length)?;
        let identity = lives.entry(block).or_default().identity();
        drop(lives);
        let page = self.platform.vm().page_size();
        let memory = RegionMemory::new(&self.region, block, size, page, identity)?;
        let first = memory.first;
        let memory: Arc<dyn DeviceMemory> = Arc::new(memory);
        let buffer_offset = contents.checked_sub(first)?;
        let fits = (buffer_offset.checked_add(length))
            .zip(u64::try_from(memory.length()).ok())
            .is_some_and(|(end, bytes)| end <= bytes);
        fits.then_some(PlanePages {
            memory,
            buffer_offset,
        })
    }

    /// The blocks of the surfaces the textures `luma_id` and `chroma_id` of a decode lie over,
    /// each once, in that order.
    pub(super) fn decode_blocks(&self, luma_id: u64, chroma_id: u64) -> Vec<u64> {
        let block = |id| {
            let place = self.entry(id)?.place?;
            self.span_of(place.buffer_obj_id).map(|(block, _)| block)
        };
        let mut blocks: Vec<u64> = [block(luma_id), block(chroma_id)]
            .into_iter()
            .flatten()
            .collect();
        blocks.dedup();
        blocks
    }

    /// The blocks whose surfaces the decodes `decodes` (each one's luma and chroma textures)
    /// write whole, each with the two planes, as laid out in the surface's bytes
    /// ([`Reach::decoded`](super::surface_cache::Reach::decoded)): those whose luma texture
    /// shows plane 0 whole and chroma texture plane 1 whole ([`PlanePlace::whole`]), both in
    /// the same buffer over the block.
    pub(super) fn decoded_whole(&self, decodes: &[(u64, u64)]) -> Vec<(u64, [PagesPlane; 2])> {
        let place = |id| match self.entry(id) {
            Some(e) if matches!(e.handle, ObjHandle::Texture(_)) => e.place,
            _ => None,
        };
        let plane = |p: PlanePlace| PagesPlane {
            offset: p.offset,
            bytes_per_row: p.bytes_per_row,
            row_bytes: p.row_bytes,
            rows: p.height,
        };
        (decodes.iter())
            .filter_map(|&(luma, chroma)| {
                let (luma, chroma) = (place(luma)?, place(chroma)?);
                if !both_planes(&luma, &chroma) {
                    return None;
                }
                let (block, _) = self.span_of(luma.buffer_obj_id)?;
                Some((block, [plane(luma), plane(chroma)]))
            })
            .collect()
    }

    /// The coded rows a decode into `planes` (its luma's and its chroma's, each with the texture
    /// that names it) may write below each plane's own, `output_rows` luma rows and half as many
    /// chroma rows from each plane's first (`OutputPlane::rows_held`), where the plane lies in
    /// its surface's device cache's buffer: that cache's copies move them from now on, as far as
    /// the surface holds rows for the plane
    /// ([`Caches::decoded_rows`](super::surface_cache::Caches::decoded_rows)), so its pages take
    /// the rows below the crop that the decode wrote, as a Mac's decoder writes them. A plane
    /// whose picture lands in its cache's surface ([`VideoPlane::in_surface`]) writes none of the
    /// buffer.
    pub(super) fn coded_rows(&self, planes: [(u64, &VideoPlane<'_, P>); 2], output_rows: u32) {
        let output_rows = u64::from(output_rows);
        let rows = [output_rows, output_rows.div_ceil(2)];
        for ((id, plane), rows) in planes.into_iter().zip(rows) {
            if !plane.cached || plane.in_surface() || rows <= plane.height {
                continue;
            }
            let Some(place) = self.entry(id).and_then(|e| e.place) else {
                continue;
            };
            if let Some((block, _)) = self.span_of(place.buffer_obj_id) {
                (self.surface_caches).decoded_rows(
                    block,
                    (place.offset, place.bytes_per_row),
                    rows,
                );
            }
        }
    }

    /// The blocks whose device caches' buffers the decodes `decodes` write and the encodes
    /// `encodes` read (each one's luma and chroma textures), each once, with whether an encode
    /// reads it ([`Reach::named`](super::surface_cache::Reach::named)): those of the textures
    /// over an IOSurface plane whose buffer lies over its cache's buffer itself.
    pub(super) fn video_named(
        &self,
        decodes: &[(u64, u64)],
        encodes: &[(u64, u64)],
    ) -> Vec<(u64, bool)> {
        let block = |id| {
            let place = self.entry(id)?.place?;
            if !self.over_cache_of(place.buffer_obj_id) {
                return None;
            }
            self.span_of(place.buffer_obj_id).map(|(block, _)| block)
        };
        let mut named: Vec<(u64, bool)> = Vec::new();
        for (pairs, encoded) in [(decodes, false), (encodes, true)] {
            for id in pairs.iter().flat_map(|&(luma, chroma)| [luma, chroma]) {
                let Some(block) = block(id) else {
                    continue;
                };
                match named.iter_mut().find(|(b, _)| *b == block) {
                    Some((_, read)) => *read |= encoded,
                    None => named.push((block, encoded)),
                }
            }
        }
        named
    }

    /// Where texture `id`, one over an IOSurface plane, lies, and the buffer it lies in, with
    /// the buffer's entry, neither noted nor its memory made ([`Self::buffer_entry`]); an exec
    /// fault where `id` names no such texture, and a refused reference where its create was
    /// refused ([`super::refused`]).
    fn plane_of(&self, id: u64) -> RaiseResult<(PlanePlace, &Entry<P>, &P::Buffer)> {
        let place = match self.entry(id).map(|e| (&e.handle, e.place)) {
            Some((ObjHandle::Texture(_), place)) => place,
            Some((ObjHandle::Refused(r), _)) => return Err(self.refused_named(r, id)),
            _ => None,
        }
        .ok_or_else(bad_reference)?;
        let (entry, buffer) = self.buffer_entry(place.buffer_obj_id)?;
        Ok((place, entry, buffer))
    }

    /// The rows of the plane texture `id` lies over, for the encode op `tag` of `cb`, copied out
    /// of its surface's pages where the command buffer's begin left its cache's fill owed, as the
    /// CPU wrote the surface last (`walk_pages`; the `surface_cache` module doc, "Encodes from the
    /// pages"): a Shared buffer of the host's holding them from its first byte, at their
    /// pitch in the surface, and that pitch. `None` where the plane is read where it lies. A
    /// fault where they are not copied: the cache owes its fill, so it holds no frame to read
    /// instead.
    pub(super) fn plane_from_pages(
        &self,
        tag: u16,
        id: u64,
        cb: &P::CommandBuffer,
    ) -> RaiseResult<Option<(P::Buffer, u64)>> {
        let (place, _, _) = self.plane_of(id)?;
        let Some((block, _)) = self.span_of(place.buffer_obj_id) else {
            return Ok(None);
        };
        if !self.walk_pages.borrow().contains(&block) {
            return Ok(None);
        }
        let fault = |what: &dyn std::fmt::Display| {
            op_fault(format_args!(
                "video op {tag:#06x}: a source plane out of its pages: {what}"
            ))
        };
        let (at, pitch) = (place.offset, place.bytes_per_row);
        let end = (pitch.checked_mul(place.height.saturating_sub(1)))
            .and_then(|before| before.checked_add(place.row_bytes))
            .and_then(|length| at.checked_add(length))
            .ok_or_else(|| fault(&format_args!("{} rows of {pitch} bytes", place.height)))?;
        let device = cb.device().ok_or_else(|| fault(&"no device"))?;
        match (self.surface_caches).encode_pages(&device, block, at..end) {
            Ok(buffer) => Ok(Some((buffer, pitch))),
            Err(why) => Err(fault(&why)),
        }
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RgfxBufferOverHostMemory, RgfxMsgHeader,
    };
    use reims_vgpu_video::codec::encode::{FrameRate, Profile};
    use reims_vgpu_vulkan::core::num::ToUsize as _;
    use zerocopy::IntoBytes;

    use super::super::surface_pages::tests::{BLOCK, Rig, rig};
    use super::*;

    /// Metal's answer for a format, its flags and its four words from +0x18, as metal2vulkan's
    /// table of the M3 Max's answers holds them.
    fn info(
        flags: u64,
        [block_bytes, block_width, block_height, block_depth]: [u64; 4],
    ) -> PixelFormatInfo {
        PixelFormatInfo {
            name: None,
            flags,
            cast_class: 0,
            block_bytes,
            block_width,
            block_height,
            block_depth,
        }
    }

    /// R8Unorm, R16Unorm, RG8Unorm and RG16Unorm: a video plane's formats.
    const R8: (u64, [u64; 4]) = (0x0703_019f, [1, 257, 1, 1]);
    const R16: (u64, [u64; 4]) = (0x0703_019f, [2, 513, 2, 2]);
    const RG8: (u64, [u64; 4]) = (0x0503_019f, [2, 258, 2, 2]);
    const RG16: (u64, [u64; 4]) = (0x0703_019f, [4, 514, 4, 4]);
    /// GBGR422, a format of 2-by-1 blocks; BC1_RGBA, of 4-by-4 blocks of 8 bytes (blocks' flag
    /// alone, which is what the row reads).
    const GBGR422: (u64, [u64; 4]) = (0x0003_4405, [4, 2, 1, 1]);
    const BC1: (u64, [u64; 4]) = (BLOCKS, [8, 4, 4, 1]);

    /// A plain format's row is its texels across, whatever its second word (R8Unorm's 257, which a
    /// read of it as a block width made 8 bytes of a 1920-pixel luma row): the luma and chroma of
    /// 8-bit and 10-bit pictures at 1080p and 4K, and at most the pitch.
    #[test]
    fn a_plain_formats_row_is_its_texels_across() {
        let row = |(flags, words), width, pitch| row_bytes(&info(flags, words), width, pitch);
        assert_eq!(row(R8, 1920, 2048), 1920);
        assert_eq!(row(RG8, 960, 2048), 1920);
        assert_eq!(row(R16, 3840, 8192), 7680);
        assert_eq!(row(RG16, 1920, 8192), 7680);
        assert_eq!(row(R8, 3840, 2048), 2048);
    }

    /// The decode caps of HEVC decode name the codec crate's narrowest tile column, and those of
    /// H.264 decode and of an encode of either nothing.
    #[test]
    fn only_hevc_decode_bounds_its_tile_columns() {
        let entry = |codec, direction| RgfxVideoCodecCaps {
            codec,
            direction,
            ..RgfxVideoCodecCaps::default()
        };
        use reims_vgpu_graphics::wire::RGFX_VIDEO_ENCODE;
        assert_eq!(
            codec_decode_caps(&entry(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE)),
            RgfxVideoDecodeCaps {
                min_tile_width: 128,
                ..RgfxVideoDecodeCaps::default()
            }
        );
        for (codec, direction) in [
            (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE),
            (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE),
            (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE),
        ] {
            assert_eq!(
                codec_decode_caps(&entry(codec, direction)),
                RgfxVideoDecodeCaps::default()
            );
        }
    }

    /// A format of blocks has its whole blocks across, at most its pitch, and its pitch where its
    /// size is unknown: a 2-by-1 format, a compressed one of 4-pixel blocks over a partial block,
    /// a block of no width, and a format of no size.
    #[test]
    fn a_block_formats_row_is_its_blocks_across() {
        let row = |(flags, words), width, pitch| row_bytes(&info(flags, words), width, pitch);
        assert_eq!(row(GBGR422, 511, 2048), 1024);
        assert_eq!(row(BC1, 6, 2048), 16);
        assert_eq!(row(BC1, 1024, 2048), 2048);
        assert_eq!(row((BLOCKS, [8, 0, 4, 1]), 6, 2048), 2048);
        assert_eq!(row((0, [0; 4]), 512, 2048), 2048);
    }

    /// Past a guest encoder's first frame a bitrate changes within its mode, while a constant QP
    /// and a change of mode stay as they were.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn past_the_first_frame_only_a_bitrate_changes_within_its_mode() {
        let vbr = |average| RateControl::VariableBitRate {
            average_bits_per_second: average,
            peak_bits_per_second: average * 2,
        };
        let cqp = |qp| RateControl::ConstantQp {
            intra: qp,
            predicted: qp,
            bidirectional: qp,
        };
        assert_eq!(rate_past_first_frame(vbr(1_000), vbr(2_000)), vbr(2_000));
        assert_eq!(rate_past_first_frame(cqp(21), cqp(10)), cqp(21));
        assert_eq!(rate_past_first_frame(cqp(21), vbr(2_000)), cqp(21));
        assert_eq!(rate_past_first_frame(vbr(1_000), cqp(10)), vbr(1_000));
        assert!(same_rate_mode(vbr(1_000), vbr(2_000)));
        assert!(!same_rate_mode(vbr(1_000), cqp(10)));
    }

    /// Past its first frame a guest encoder takes the bitrate, the frame rate and the key-frame
    /// interval it is asked for, and keeps the rest of its sequence's settings.
    #[test]
    fn a_running_encoder_takes_its_rates_and_key_frame_interval_alone() {
        let average = |average_bits_per_second| RateControl::VariableBitRate {
            average_bits_per_second,
            peak_bits_per_second: average_bits_per_second * 2,
        };
        let mut running = EncoderSettings::new(Profile::H264High, 1280, 720);
        running.rate_control = average(1_000_000);
        let mut asked = EncoderSettings::new(Profile::H264Main, 1920, 1080);
        asked.rate_control = average(2_000_000);
        asked.frame_rate = FrameRate::new(24, 1);
        asked.key_frame_interval = Some(48);
        asked.key_frame_interval_duration = Some(2_000);
        asked.max_frame_delay = Some(3);
        let mut taken = running.clone();
        taken.rate_control = asked.rate_control;
        taken.frame_rate = asked.frame_rate;
        taken.key_frame_interval = asked.key_frame_interval;
        taken.key_frame_interval_duration = asked.key_frame_interval_duration;
        assert_ne!(taken, running);
        assert_eq!(running_takes(&running, &asked), taken);
        asked.rate_control = RateControl::ConstantQp {
            intra: 20,
            predicted: 20,
            bidirectional: 20,
        };
        taken.rate_control = running.rate_control;
        assert_eq!(running_takes(&running, &asked), taken, "a change of mode");
    }

    /// The pages of a buffer over a region block, as a decode's plane takes them: the block's own
    /// memory, of the block's size, and of the block's life ([`PlanePages`]).
    fn block_pages(r: &mut Rig, obj_id: u64, block_size: u64) -> PlanePages {
        r.dec.region.grant(0, BLOCK, block_size);
        let m = RgfxBufferOverHostMemory {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, 0, 0),
            obj_id,
            region_offset: BLOCK,
            length: r.page,
            ..RgfxBufferOverHostMemory::default()
        };
        assert_eq!(r.dec.decode(&r.device, m.as_bytes()).unwrap(), Ok(()));
        let Some(ObjHandle::Buffer(buffer)) = r.dec.object(obj_id) else {
            panic!("no buffer {obj_id:#x}");
        };
        r.dec
            .plane_pages(obj_id, buffer)
            .expect("the block's pages")
    }

    /// The device's reset ends the life of each region block a decode's plane took: the kext
    /// grants the blocks afresh, of other sizes at the same offsets, and a block granted after it
    /// is a new mapping, of its own identity and size, for which no device's import of the old
    /// one is taken (an NVIDIA registration of the old block's pages alone, which a plane past
    /// them would be copied beyond).
    #[test]
    fn a_reset_ends_the_lives_of_the_region_s_blocks() {
        let mut r = rig(8);
        let page = r.page;
        let before = block_pages(&mut r, 10, 2 * page);
        let old = before.memory.identity();
        assert!(old.is_live());
        assert_eq!(before.memory.length(), (2 * page).to_usize());
        r.dec.reset(&r.device);
        assert!(!old.is_live(), "the reset ends the block's life");
        // As the device's reset does, after the decoder's.
        r.dec.region.revoke_all();
        let after = block_pages(&mut r, 11, 4 * page);
        let new = after.memory.identity();
        assert!(new.is_live());
        assert_ne!(
            new.key(),
            old.key(),
            "a block granted after the reset is a new mapping"
        );
        assert_eq!(after.memory.length(), (4 * page).to_usize());
    }

    /// The close of the last context that held a block ends its life, as no `BLOCK_RELEASE` of it
    /// comes: a block granted there after it is a new mapping. The close of another context, or of
    /// one of a shared block's holders, ends no life
    #[test]
    fn the_close_of_a_block_s_last_holder_ends_its_life() {
        let mut r = rig(8);
        let page = r.page;
        let before = block_pages(&mut r, 10, 2 * page);
        let old = before.memory.identity();
        for holder in [0, 2] {
            r.dec.region.share(holder, BLOCK, 2 * page);
        }
        // As the device's close does, ahead of the decoder's.
        for context in [1, 2] {
            r.dec.region.revoke_context(context);
            r.dec.drop_context(&r.device, context);
            assert!(old.is_live(), "after the close of context {context}");
        }
        r.dec.region.revoke_context(0);
        r.dec.drop_context(&r.device, 0);
        assert!(
            !old.is_live(),
            "the last holder's close ends the block's life"
        );

        let after = block_pages(&mut r, 11, 4 * page);
        assert_ne!(after.memory.identity().key(), old.key());
        assert_eq!(after.memory.length(), (4 * page).to_usize());
    }
}
