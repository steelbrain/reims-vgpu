//! The reims-graphics device's hardware video on Vulkan Video ([`open_on_rt`]): a GPU's H.264
//! encode through `VK_KHR_video_queue` and `VK_KHR_video_encode_h264`, over the rt platform's
//! physical device, with no second graphics API between the picture and the encoder. It is the
//! Windows host's encoder arm; Linux builds and probes it too, for the same drivers.
//!
//! This arm exists because Windows has no VA-API encoder: the VA-API arm there decodes alone
//! (`super::vaapi::open_on_rt`, `PlatformRules::encodes == false`), so a guest that asks for a
//! hardware H.264 encoder falls back to its software encoder. An AMD or Intel driver that lists
//! `VK_KHR_video_encode_h264` encodes it here instead, and a driver that lists none declines in
//! one line at info, leaving the device on the arms before and after this one
//! (`super::video_choice::rt_graphics_video`) and the guest on its software path.
//!
//! **The design:**
//!
//! 1. **The encode device is the platform's physical device, and a device of the encoder's own.**
//!    `reims-vgpu-vulkan`'s `video_encode` makes a second `VkDevice` on the physical device the rt
//!    device was opened on: the video extensions and `videoMaintenance1` cannot be added to a
//!    device after its creation, and the runtime's device is not ours to reopen. The platform's
//!    device keeps its queues, memory and images untouched.
//! 2. **SPS and PPS are ours.** The access unit's parameter sets are written by this arm
//!    (`video_encode`'s bit writer), from the settings the guest asked for; with HRD/CPB syntax
//!    the driver's `vkGetEncodedVideoSessionParametersKHR` answer is a 47-byte unit no parser takes
//!    (measured on 780M, `docs/phase2-findings.md` §2.4), so it is never called.
//! 3. **The session is resident.** A `VkVideoSessionKHR`, its memory and its
//!    `VkVideoSessionParametersKHR` are made once per (codec, profile, coded extent) and kept in
//!    the encoder's map for the life of the device's video; only a change of resolution rebuilds
//!    them.
//! 4. **Rate control is CBR where asked**, through `VkVideoEncodeRateControlInfoKHR` and
//!    `VkVideoEncodeH264RateControlInfoKHR`; otherwise `DISABLED` with no rate-control layer and
//!    the guest's `qp_i` as the picture's constant QP.
//! 5. **A device without the extensions declines.** Every capability is read before a session is
//!    made; a GPU whose driver lists no `VK_KHR_video_queue`, no queue family with
//!    `VK_VIDEO_CODING_OPERATION_ENCODE_KHR`, no `VK_KHR_video_encode_h264` or no
//!    `VK_KHR_video_maintenance1` returns `None` from [`open_on_rt`] with one line at info, and
//!    [`super::video_choice::rt_graphics_video`] falls through.
//!
//! **The C reference's constraints** (`vkenc.c`, measured on the 780M: CQP 43 KB, CBR 403 KB,
//! both decode whole): every `VIDEO_ENCODE_*` image and buffer chains
//! `VkVideoProfileListInfoKHR`; the feedback query pool chains `VkVideoProfileInfoKHR` itself; the
//! query is recorded with `vkCmdBeginQuery`/`vkCmdEndQuery`, never inline; a disabled rate-control
//! mode carries no layer; the begin's reference slot is `slotIndex -1` and the setup slot is 0;
//! every `RefPicList` entry is `0xFF`; `videoMaintenance1` is enabled at device creation. The
//! bitstream offset is 256-byte aligned and the coded extent 16-byte aligned (1080 becomes 1088,
//! with the SPS cropping back). All of that lives in `video_encode`, whose module docs repeat it at
//! the call sites.
//!
//! **What it encodes, today.** A GOP: an IDR a second, and the pictures between it coded as P
//! pictures each predicting from the one before it; one slice a picture, CABAC, no B pictures. The
//! source's planes are read from the guest buffer's host memory and written into the encoder's
//! linear image (the encode queue family lists no transfer bit, so no copy is recorded on it), and
//! the access unit is copied into the guest's bitstream buffer once the GPU work is waited on.
//! A source whose planes lie in a device cache, which no guest buffer holds in host
//! memory, is read back through the CPU from the textures its cache's planes lie over on Windows:
//! a Direct3D 11 texture the cache draws into, or the platform's own image of a shape
//! (`rt-shape-in-place-refused-video`). rt answers `getBytes:` of a Private texture with a refusal,
//! as Metal's contract has it, and a shape's image is Private: the plane is then read out by a
//! staged copy the GPU makes into a host-visible buffer ([`SourceDownload`]), one GPU pass a frame
//! that a Mac does not make. Elsewhere such a source is declined rather than copied through another
//! API.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_FAILED, RGFX_VIDEO_ENCODE_OK, RGFX_VIDEO_ENCODE_OVERFLOW,
    RGFX_VIDEO_ENCODED_KEYFRAME, RGFX_VIDEO_ENCODED_PARAMETER_SETS, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_RATE_CBR, RGFX_VIDEO_RATE_CQP, RgfxVideoEncodeResult, RgfxVideoEncodeSettings,
};
use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE, RGFX_VIDEO_FORMAT_NV12,
    RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN,
    RgfxVideoCodecCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::resource::Texture as _;
#[cfg(windows)]
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::video_encode;

use super::decode::{
    Decoded, GraphicsVideo, GraphicsVideoSession, VideoDecode, VideoEncode, op_fault,
};
#[cfg(windows)]
use super::video_host::plane_texel_bytes;

/// The name the arm's lines carry.
const NAME: &str = "Vulkan Video";

/// The host's switch for the arm, `RVG_VULKAN_ENCODE`: unset, the arm opens nothing and the
/// choice falls through to the arms that decode (so a build whose encoder is not yet proven can
/// be installed and run with the guest on its software encoder); set to `1`, `on`, `true` or
/// `yes`, it opens. It is the bring-up switch [`open_on_rt`] reads; a build that has proven
/// itself on its host leaves it set, as a host may still want the arm off.
const ENABLE_VAR: &str = "RVG_VULKAN_ENCODE";

/// The marker file [`enabled`] also reads, beside the running binary: a host whose VM a service
/// starts sets no environment, and the build's own directory is what both ways agree on.
const ENABLE_MARKER: &str = "vulkan-encode.on";

/// Whether the host's environment sets [`ENABLE_VAR`] to a yes.
///
/// A host whose VM a service starts (`wsmd`, not a shell) can set no environment, so the arm also
/// answers to a marker file beside the running binary, `vulkan-encode.on`: the build's own
/// directory is the one thing both ways of starting it agree on, and it is where a host flips the
/// arm during bring-up (`tools/win40/swap.ps1`).
fn enabled() -> bool {
    if let Ok(value) = std::env::var(ENABLE_VAR) {
        if matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ) {
            return true;
        }
    }
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    (exe.parent()).is_some_and(|dir| dir.join(ENABLE_MARKER).exists())
}

/// The code of an encode's source plane the CPU's read of was refused, which the GPU's staged copy
/// read out instead ([`SourceDownload`]): one count a plane, its first line at warn for each kind
/// of reason the CPU's read gave (docs/conventions.md, "Each degradation is logged once per boot,
/// then counted"). One GPU pass a frame that a Mac does not make.
#[cfg(windows)]
const SOURCE_STAGED_CODE: &str = "video-encode-source-staged";

/// The KiB those copies moved, rounded up, one a plane (`SOURCE_STAGED_CODE`).
#[cfg(windows)]
const SOURCE_STAGED_KIB_CODE: &str = "video-encode-source-staged-kib";

/// `MTLResourceStorageModeShared`: the staging buffer's storage, host bytes the GPU's copy writes
/// and the CPU reads.
#[cfg(windows)]
const STAGED_STORAGE: u64 = 0;

/// The rt platform's device.
type RtDevice = reims_vgpu_vulkan::rt_platform::RtObj<reims_vgpu_vulkan::rt_platform::RtDevice>;

/// What the probe read of one codec's encoder, before a session exists, in the wire's terms.
#[derive(Clone, Copy, Debug, Default)]
struct EncoderCaps {
    /// `RGFX_VIDEO_CODEC_H264` (HEVC is a later codec).
    codec: u32,
    /// The profiles encoded, `RGFX_VIDEO_H264_*` bits.
    profiles: u32,
    /// The highest level, the codec's `level_idc` numbering.
    max_level: u32,
    /// The smallest coded picture: width, height.
    min_size: [u32; 2],
    /// The largest coded picture: width, height.
    max_size: [u32; 2],
    /// `maxDpbSlots`, the current picture's slot included.
    max_dpb_slots: u32,
    /// `maxActiveReferencePictures`.
    max_active_references: u32,
    /// The output formats, `RGFX_VIDEO_FORMAT_*` bits.
    formats: u32,
    /// Whether `VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR` is listed.
    cbr: bool,
    /// The most consecutive B pictures the encoder takes.
    max_b_frames: u32,
    /// `RGFX_VIDEO_ENCODE_CAP_*` bits the encoder answers.
    flags: u32,
}

/// What [`probe_rt`] read of the device: one entry per codec its driver encodes.
struct Probed {
    /// The encoders, H.264 first.
    encoders: Vec<EncoderCaps>,
    /// The input picture granularity, width by height, which the coded extent is rounded up to
    /// (`encodeInputPictureGranularity`, 16 on the 780M: 1080 becomes 1088).
    input_granularity: [u32; 2],
}

/// Why the rt platform's `device` has no Vulkan Video encoder, or what it answers.
///
/// Reads the device's extensions, finds an encode queue family, and asks
/// `vkGetPhysicalDeviceVideoCapabilitiesKHR` for H.264 High 8-bit 4:2:0, through the platform's
/// raw handles (`RtDevice::rt().raw()`, which answers the instance, the physical device and the
/// device). The platform's encoder, not this arm, decides whether a session can be made
/// (`video_encode::Encoder::open`), so a driver that lists the extensions and then refuses the
/// device still declines before the guest sees caps.
fn probe_rt(device: &RtDevice) -> Result<(Probed, video_encode::Probed), String> {
    let raw = device.rt().raw();
    let probed = video_encode::probe(raw.instance, raw.physical_device)?;
    let encoders = (probed.codecs.iter())
        .map(|codec| {
            // The profiles each codec's one encoder stands for: H.264 is opened for High 8-bit
            // 4:2:0 and every profile's stream decodes it, and HEVC is opened for Main 8-bit 4:2:0
            // alone, which is the one profile this arm codes.
            let (wire, profiles) = if codec.codec == video_encode::CODEC_HEVC {
                (RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN)
            } else {
                (
                    RGFX_VIDEO_CODEC_H264,
                    RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_MAIN | RGFX_VIDEO_H264_HIGH,
                )
            };
            EncoderCaps {
                codec: wire,
                profiles,
                max_level: codec.max_level,
                min_size: codec.min_size,
                max_size: codec.max_size,
                max_dpb_slots: codec.max_dpb_slots,
                max_active_references: codec.max_active_references,
                // NV12 alone: the session's picture format is 8-bit 4:2:0, two planes.
                formats: RGFX_VIDEO_FORMAT_NV12,
                cbr: codec.cbr,
                max_b_frames: codec.max_b_frames,
                flags: codec.flags,
            }
        })
        .collect();
    Ok((
        Probed {
            encoders,
            input_granularity: probed.input_granularity,
        },
        probed,
    ))
}

/// The Vulkan Video encoder of the rt platform's `device`, or `None`, logged at info with why, so
/// the choice falls through to the next arm (module docs, constraint 5).
pub(crate) fn open_on_rt(
    device: &RtDevice,
    runtime: Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>> {
    // The host's switch, before any probe: a build nobody has asked to encode with leaves the
    // device's video to the arms that decode (docs, `ENABLE_VAR`).
    if !enabled() {
        log::info!("hardware video: no {NAME}: {ENABLE_VAR} is not set, so the arm stays off");
        return None;
    }
    let (probed, platform) = match probe_rt(device) {
        Ok(probed) => probed,
        Err(why) => {
            log::info!("hardware video: no {NAME}: {why}");
            return None;
        }
    };
    let raw = device.rt().raw();
    let encoder = match video_encode::Encoder::open(raw.instance, raw.physical_device, &platform) {
        Ok(encoder) => encoder,
        Err(why) => {
            log::info!("hardware video: no {NAME} encoder: {why}");
            return None;
        }
    };
    let caps = caps_of(&probed);
    for entry in &caps {
        let rates = if entry.direction == RGFX_VIDEO_ENCODE {
            let mut r = 1 << RGFX_VIDEO_RATE_CQP;
            if probed
                .encoders
                .iter()
                .any(|e| e.codec == entry.codec && e.cbr)
            {
                r |= 1 << RGFX_VIDEO_RATE_CBR;
            }
            r
        } else {
            0
        };
        log::info!(
            "hardware video: Vulkan Video entry codec={} direction={} rates={rates:#x} max={}x{} dpb={} refs={} formats={:#x}",
            entry.codec,
            entry.direction,
            entry.max_size[0],
            entry.max_size[1],
            entry.max_dpb_pictures,
            entry.max_references,
            entry.formats
        );
    }
    Some(Arc::new(VulkanVideo::<reims_vgpu_vulkan::RtPlatform>::new(
        device, runtime, probed, encoder,
    )))
}

/// A GPU's Vulkan Video encoder, as the graphics device sees it.
struct VulkanVideo<P: Platform> {
    /// The device the sessions' events are made on.
    device: P::Device,
    /// The runtime the encoder's waits and threads will run on.
    _runtime: Arc<dyn Runtime>,
    /// One entry for each codec encoded, the answer to [`GraphicsVideo::caps`].
    caps: Vec<RgfxVideoCodecCaps>,
    /// What the probe read, by codec, for [`GraphicsVideo::encode_caps`].
    encoders: Vec<EncoderCaps>,
    /// The coded extent's granularity, from [`Probed::input_granularity`].
    _input_granularity: [u32; 2],
    /// The platform's encoder: its device, its sessions and the bitstream it writes.
    encoder: Arc<video_encode::Encoder>,
}

impl<P: Platform> VulkanVideo<P> {
    /// The encoder `probe` found on `device`, its waits and threads on `runtime`.
    fn new(
        device: &P::Device,
        runtime: Arc<dyn Runtime>,
        probe: Probed,
        encoder: Arc<video_encode::Encoder>,
    ) -> Self {
        Self {
            device: device.clone_ref(),
            _runtime: runtime,
            caps: caps_of(&probe),
            encoders: probe.encoders,
            _input_granularity: probe.input_granularity,
            encoder,
        }
    }
}

/// [`GraphicsVideo::caps`]' answer from what the probe read: one encode entry for each codec.
fn caps_of(probe: &Probed) -> Vec<RgfxVideoCodecCaps> {
    (probe.encoders.iter())
        .map(|encoder| RgfxVideoCodecCaps {
            codec: encoder.codec,
            direction: RGFX_VIDEO_ENCODE,
            profiles: encoder.profiles,
            max_level: encoder.max_level,
            min_size: encoder.min_size,
            max_size: encoder.max_size,
            // `maxDpbSlots` counts the slot the current picture is activated into, as the wire
            // counts the current picture among the DPB's.
            max_dpb_pictures: encoder.max_dpb_slots,
            max_references: encoder.max_active_references,
            formats: encoder.formats,
            // An encode's access unit goes out through the host, not in: the field is a decode's.
            bitstream_alignment: 0,
        })
        .collect()
}

impl<P: Platform> GraphicsVideo<P> for VulkanVideo<P> {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        self.caps.clone()
    }

    /// An encode entry's rates: the fixed QP every Vulkan Video encoder codes at, CBR where the
    /// driver lists it, and the B pictures and in-place answer the encoder's caps give.
    ///
    /// The QP is never left out: a guest reads an encode entry whose `rate_controls` is 0 as no
    /// encoder (`reims_vgpu_graphics::wire`), so an arm that codes at a fixed QP and says nothing
    /// of it is invisible to the guest — the encoder it makes is never asked for.
    fn encode_caps(&self, codec: &RgfxVideoCodecCaps) -> RgfxVideoEncodeCaps {
        if codec.direction != RGFX_VIDEO_ENCODE {
            return RgfxVideoEncodeCaps::default();
        }
        let Some(encoder) = (self.encoders.iter()).find(|e| e.codec == codec.codec) else {
            return RgfxVideoEncodeCaps::default();
        };
        let mut rate_controls = 1 << RGFX_VIDEO_RATE_CQP;
        if encoder.cbr {
            rate_controls |= 1 << RGFX_VIDEO_RATE_CBR;
        }
        RgfxVideoEncodeCaps {
            rate_controls,
            max_b_frames: encoder.max_b_frames,
            flags: encoder.flags,
            ..RgfxVideoEncodeCaps::default()
        }
    }

    /// A resident H.264 encode session of the codec: the `VkVideoSessionKHR` and its parameters are
    /// made at the first picture, once per coded extent, and kept by the platform's encoder.
    /// No decode is answered: a Windows guest decodes on the VA-API arm or in software.
    fn session(&self, codec: u32, direction: u32) -> Option<Arc<dyn GraphicsVideoSession<P>>> {
        if direction != RGFX_VIDEO_ENCODE {
            return None;
        }
        let listed =
            (self.caps.iter()).any(|c| c.codec == codec && c.direction == RGFX_VIDEO_ENCODE);
        if !listed {
            return None;
        }
        let session = VulkanVideoSession::<P>::new(&self.device, codec, Arc::clone(&self.encoder))?;
        Some(Arc::new(session))
    }
}

/// One codec's encode session: the event its pictures signal, and the platform's encoder, whose
/// per-extent sessions the pictures go through.
struct VulkanVideoSession<P: Platform> {
    /// The event the session's work signals, which the guest's command buffer waits on.
    event: P::SharedEvent,
    /// The session's codec, an `RGFX_VIDEO_CODEC_*`.
    codec: u32,
    /// The device the session's event belongs to.
    _device: P::Device,
    /// The platform's encoder and its resident sessions.
    encoder: Arc<video_encode::Encoder>,
    /// The staged reads of a source whose planes only the GPU reads ([`SourceDownload`]): a cache's
    /// Private image on Windows.
    #[cfg(windows)]
    source: Mutex<SourceDownload<P>>,
    /// The value the last picture's event reached, so each picture's is higher.
    value: AtomicU64,
    /// The settings the guest last sent ([`GraphicsVideoSession::encode_settings`]): the codec's
    /// profile, extent, rate control and QP a frame is coded at.
    settings: Mutex<Option<RgfxVideoEncodeSettings>>,
}

impl<P: Platform> VulkanVideoSession<P> {
    /// A session of `codec` on `device`, its event made at once; `None` where the device makes no
    /// shared event.
    fn new(device: &P::Device, codec: u32, encoder: Arc<video_encode::Encoder>) -> Option<Self> {
        let event = device.new_shared_event()?;
        Some(Self {
            event,
            codec,
            _device: device.clone_ref(),
            encoder,
            #[cfg(windows)]
            source: Mutex::new(SourceDownload::new(device)),
            value: AtomicU64::new(0),
            settings: Mutex::new(None),
        })
    }

    /// The result of one picture that could not be encoded, written into `encode.result`, with the
    /// event signalled for it: the guest's fallback, not a fault of its command buffer.
    fn failed(&self, encode: &VideoEncode<'_, P>, why: &str) -> RaiseResult<u64> {
        log::warn!(
            "{NAME}: an encode of frame {} failed: {why}",
            encode.frame_index
        );
        let result = RgfxVideoEncodeResult {
            status: RGFX_VIDEO_ENCODE_FAILED,
            flags: 0,
            bitstream_size: 0,
            frame_index: encode.frame_index,
            picture_type: 0,
            reserved_1c: 0,
        };
        self.write_result(encode, &result);
        self.signal()
    }

    /// The value the picture's event reaches: one more than the last.
    fn signal(&self) -> RaiseResult<u64> {
        let value = self.value.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        self.event.set_signaled_value(value);
        Ok(value)
    }

    /// Writes `result` into the guest's result buffer at the op's offset.
    fn write_result(&self, encode: &VideoEncode<'_, P>, result: &RgfxVideoEncodeResult) {
        let bytes = <RgfxVideoEncodeResult as zerocopy::IntoBytes>::as_bytes(result);
        let at = encode
            .result
            .contents()
            .wrapping_add(encode.result_offset)
            .as_ptr::<u8>();
        // SAFETY: the op's result offset and the whole result are inside the buffer
        // (`encode_op` checked them), and `bytes` is the structure's own representation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
    }
}

impl<P: Platform> GraphicsVideoSession<P> for VulkanVideoSession<P> {
    fn event(&self) -> EventRef<'_, P> {
        EventRef::Shared(&self.event)
    }

    fn codec(&self) -> u32 {
        self.codec
    }

    /// Keeps the settings the guest sent, for this frame and every later one.
    fn encode_settings(&self, settings: &RgfxVideoEncodeSettings) -> RaiseResult<()> {
        *self.settings.lock() = Some(*settings);
        Ok(())
    }

    /// This arm encodes alone; a decode faults as a session that does not decode.
    fn decode(&self, decode: &VideoDecode<'_, P>) -> RaiseResult<Decoded> {
        let _ = decode;
        Err(op_fault(format_args!(
            "{NAME} decodes no picture: its arm encodes alone"
        )))
    }

    /// Encodes one frame: the source's planes -- from the guest buffer's host memory, or read
    /// back through the CPU from a device cache's Direct3D 11 textures on Windows -- become the
    /// encoder's linear image, the picture is coded as an IDR and waited for, and the access unit
    /// and its `RgfxVideoEncodeResult` are written into the guest's buffers. The event is
    /// signalled with the value the guest's command buffer waits on, the encode being done.
    fn encode(&self, encode: &VideoEncode<'_, P>) -> RaiseResult<u64> {
        if encode.frame_index < 3 {
            log::info!(
                "hardware video: encode ENTER frame {} luma {}x{} cached={} chroma {}x{} cached={}",
                encode.frame_index,
                encode.luma.width,
                encode.luma.height,
                encode.luma.cached,
                encode.chroma.width,
                encode.chroma.height,
                encode.chroma.cached
            );
        }
        let settings = *self.settings.lock();
        if let Some(settings) = &settings
            && settings.format != RGFX_VIDEO_FORMAT_NV12
        {
            return self.failed(encode, "only NV12 pictures are encoded");
        }
        // A device cache holds no bytes the CPU reads in its pages: on Windows each plane lies
        // over a Direct3D 11 texture (`VideoPlane::drawn`, `graphics::drawn`), read back here into
        // buffers that outlive the encoder's source. Other hosts' caches have neither, and this
        // arm still owes the read (module docs).
        #[cfg(windows)]
        let mut read_back: Option<([Vec<u8>; 2], [usize; 2])> = None;
        #[cfg(not(windows))]
        let read_back: Option<([Vec<u8>; 2], [usize; 2])> = None;
        if encode.luma.cached || encode.chroma.cached {
            #[cfg(not(windows))]
            return self.failed(encode, "a cached source frame is not encoded yet");
            #[cfg(windows)]
            {
                if encode.frame_index < 3 {
                    log::info!("hardware video: encode reading back cached planes");
                }
                let mut download = self.source.lock();
                match read_cached_planes(encode, &mut download) {
                    Ok(read) => {
                        if encode.frame_index < 3 {
                            log::info!(
                                "hardware video: encode read back {} + {} bytes",
                                read.0[0].len(),
                                read.0[1].len()
                            );
                        }
                        read_back = Some(read)
                    }
                    Err(why) => {
                        // A cache the platform made no readable surface for: its buffer's host
                        // memory is not the guest's picture (a device cache answers an address it
                        // never mapped), and reading it faults the process. Refusing the frame is
                        // what a guest can act on; taking the VM down with a null read is not.
                        return self.failed(
                            encode,
                            &format!("a cached source frame has no surface the CPU reads: {why}"),
                        );
                    }
                }
            }
        }
        let width = u32::try_from(encode.luma.width)
            .ok()
            .filter(|width| *width > 0)
            .unwrap_or_else(|| settings.as_ref().map_or(0, |s| s.width));
        let height = u32::try_from(encode.luma.height)
            .ok()
            .filter(|height| *height > 0)
            .unwrap_or_else(|| settings.as_ref().map_or(0, |s| s.height));
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return self.failed(encode, "a picture of no even extent");
        }

        let luma = match source_plane(
            &encode.luma,
            height,
            read_back
                .as_ref()
                .map(|([luma, _], rows)| (luma.as_slice(), rows[0])),
        ) {
            Some(plane) => plane,
            None => {
                return self.failed(encode, "the luma plane is past its buffer or its read-back");
            }
        };
        let chroma = match source_plane(
            &encode.chroma,
            height / 2,
            read_back
                .as_ref()
                .map(|([_, chroma], rows)| (chroma.as_slice(), rows[1])),
        ) {
            Some(plane) => plane,
            None => {
                return self.failed(
                    encode,
                    "the chroma plane is past its buffer or its read-back",
                );
            }
        };
        #[cfg(windows)]
        if encode.frame_index < 3
            && let Some((planes, _)) = read_back.as_ref()
        {
            log::info!(
                "hardware video: encode frame {} of {width}x{height}: the source is a device cache, \
                 read back {} luma and {} chroma bytes through the CPU",
                encode.frame_index,
                planes[0].len(),
                planes[1].len()
            );
        }

        let (bitrate, frame_rate) = match &settings {
            Some(settings) if settings.rate_control == RGFX_VIDEO_RATE_CBR => (
                settings.average_bitrate.max(1),
                (
                    settings.frame_rate_num.max(1),
                    settings.frame_rate_den.max(1),
                ),
            ),
            _ => (0, (60, 1)),
        };
        let qp = settings
            .as_ref()
            .map_or(26, |settings| i32::try_from(settings.qp_i).unwrap_or(26))
            .clamp(0, 51);
        let level = settings
            .as_ref()
            .map_or(40, |settings| {
                u32::from(u8::try_from(settings.level).unwrap_or(40))
            })
            .max(10);
        // One IDR a second: the interval the encoder codes, its pictures after the first predicting
        // from the one before it (`video_encode`'s `Source::gop`). A keyframe the guest asks for
        // opens one where it says.
        let gop = (frame_rate.0 / frame_rate.1.max(1)).clamp(1, 300);
        let source = video_encode::Source {
            luma,
            chroma,
            width,
            height,
            keyframe: encode.force_keyframe,
            gop,
            bitrate,
            frame_rate,
            qp,
            level_idc: level,
        };

        let session = match self.encoder.session(self.codec, width, height) {
            Ok(session) => session,
            Err(why) => return self.failed(encode, &why),
        };
        if encode.frame_index < 3 {
            log::info!(
                "hardware video: encode frame {} of {width}x{height} qp={qp} bitrate={bitrate}: the session is open",
                encode.frame_index
            );
        }
        let encoded = match session.encode(&source) {
            Ok(encoded) => encoded,
            Err(why) => return self.failed(encode, &why),
        };
        if encode.frame_index < 3 {
            log::info!(
                "hardware video: encode frame {}: {} bytes",
                encode.frame_index,
                encoded.bytes.len()
            );
        }

        let capacity = usize::try_from(encode.bitstream_capacity).unwrap_or(0);
        if encoded.bytes.len() > capacity {
            let result = RgfxVideoEncodeResult {
                status: RGFX_VIDEO_ENCODE_OVERFLOW,
                flags: 0,
                bitstream_size: encoded.bytes.len() as u64,
                frame_index: encode.frame_index,
                picture_type: RGFX_VIDEO_PICTURE_I,
                reserved_1c: 0,
            };
            self.write_result(encode, &result);
            return self.signal();
        }
        let at = encode
            .bitstream
            .contents()
            .wrapping_add(encode.bitstream_offset)
            .as_ptr::<u8>();
        // SAFETY: the op's capacity was checked inside the buffer (`encode_op`), and the access
        // unit fits it.
        unsafe {
            std::ptr::copy_nonoverlapping(encoded.bytes.as_ptr(), at, encoded.bytes.len());
        }

        let result = RgfxVideoEncodeResult {
            status: RGFX_VIDEO_ENCODE_OK,
            flags: RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS,
            bitstream_size: encoded.bytes.len() as u64,
            frame_index: encode.frame_index,
            // Every picture is an IDR today (module docs): the wire's I picture.
            picture_type: RGFX_VIDEO_PICTURE_I,
            reserved_1c: 0,
        };
        self.write_result(encode, &result);
        self.signal()
    }
}

/// `plane`'s rows as the encoder reads them: from its buffer's host memory, from the plane's
/// first byte, one row's bytes at a time. `None` where the plane's rows do not fit its buffer.
fn plane<'a, P: Platform>(
    plane: &'a super::decode::VideoPlane<'a, P>,
    rows: u32,
) -> Option<video_encode::PlaneSource<'a>> {
    let bytes_per_row = usize::try_from(plane.bytes_per_row).ok()?;
    let row_bytes = usize::try_from(plane.row_bytes).ok()?;
    let rows = usize::try_from(rows).ok()?;
    let length = bytes_per_row.checked_mul(rows)?;
    let offset = usize::try_from(plane.offset).ok()?;
    if offset.checked_add(length)? as u64 > plane.buffer.length() {
        return None;
    }
    if bytes_per_row == 0 || row_bytes == 0 {
        return None;
    }
    // A device cache's buffer may have no host memory at all (`Buffer::contents` answers nothing
    // for it): its base must be tested before the plane's offset joins it, since NULL + an offset
    // is a small non-null address (to the guest's picture at 0x20, `0x20`) that a test after the
    // add cannot catch — a slice there faults the encoder's copy on its first row.
    let base = plane.buffer.contents();
    if base.is_null() {
        return None;
    }
    let first = base.wrapping_add(plane.offset).as_ptr::<u8>();
    if first.is_null() {
        return None;
    }
    // SAFETY: the rows are inside the buffer, whose host memory the platform keeps readable for
    // it (`Buffer::contents`), and the slice lives no longer than this call.
    let bytes = unsafe { std::slice::from_raw_parts(first, length) };
    Some(video_encode::PlaneSource {
        bytes,
        bytes_per_row,
        row_bytes,
        rows,
    })
}

/// `plane`'s first `rows` rows as the encoder reads them: from `read_back` where a device
/// cache's planes were read back through the CPU for this picture (each row tight, `row_bytes`
/// of them), else from the buffer's host memory ([`plane`]). `None` where they do not fit their
/// bytes.
fn source_plane<'a, P: Platform>(
    plane_source: &'a super::decode::VideoPlane<'a, P>,
    rows: u32,
    read_back: Option<(&'a [u8], usize)>,
) -> Option<video_encode::PlaneSource<'a>> {
    let Some((bytes, row_bytes)) = read_back else {
        return plane(plane_source, rows);
    };
    let rows = usize::try_from(rows).ok()?;
    let length = row_bytes.checked_mul(rows)?;
    if row_bytes == 0 || rows == 0 || length > bytes.len() {
        return None;
    }
    Some(video_encode::PlaneSource {
        bytes: &bytes[..length],
        bytes_per_row: row_bytes,
        row_bytes,
        rows,
    })
}

/// One plane a staged read copies: the texture its rows lie in, the rows and their bytes, and where
/// the CPU reads them once the GPU's copy landed ([`SourceDownload::read`]).
#[cfg(windows)]
struct PlaneRead<'a, P: Platform> {
    /// The plane's image, level 0 and slice 0 whole: a device cache's shape, or a Direct3D 11
    /// texture the cache draws into.
    texture: &'a P::Texture,
    /// The bytes of one of its rows.
    row_bytes: u64,
    /// The rows read: the picture's own of a luma plane, half as many of a chroma.
    rows: u64,
    /// Where the CPU reads the rows once the copy landed, tight: `row_bytes` a row.
    bytes: &'a mut [u8],
}

/// A session's staged reads of its sources: the queue the GPU's copies go on and the host-visible
/// buffer they land in, each made at the first frame that needs one.
///
/// rt answers `getBytes:` of a Private or Memoryless texture with a refusal, as Metal's contract
/// has it, and a device cache's plane images are Private (a shape's, `graphics/decode/surface_cache`
/// 's "Encodes"). The GPU reads them all the same: a blit on a queue of the session's own writes the
/// plane's rows into a Shared buffer, and the CPU reads them once the copy's wait returned, as the
/// host's video reads an encode's source out of its cache (`super::video_host`'s `Stage`). The copy
/// is not on the encoder's queue: its family lists no transfer bit (`video_encode`'s module docs,
/// constraint 1).
///
/// The code of a session's staged reads that ended: a second copy whose wait failed once
/// committed, so the GPU may still write its buffer (`SourceDownload`'s `read`); each later frame
/// that would stage a plane fails. Counted, its first line at warn for each kind of why
/// (docs/conventions.md, "Each degradation is logged once per boot, then counted").
#[cfg(windows)]
const SOURCE_STAGED_ENDED_CODE: &str = "video-encode-source-staged-ended";

/// A buffer whose copy failed once committed is kept out of use while the session lives: the GPU
/// may write it still, so no later frame stages its rows there. At a second such copy the
/// session's staged reads end ([`SOURCE_STAGED_ENDED_CODE`]).
#[cfg(windows)]
struct SourceDownload<P: Platform> {
    /// The device the queue and the buffer are made on.
    device: P::Device,
    /// The queue the copies go on, made at the first frame that needs one.
    queue: Option<P::CommandQueue>,
    /// The buffer the last frame's plane landed in, kept for the next: a plane of no more bytes
    /// stages in it again, and one of more makes a new buffer.
    buffer: Option<P::Buffer>,
    /// The buffers of copies whose wait failed once committed ([`Self::read`]): never reused.
    parked: Vec<P::Buffer>,
    /// Why the session's staged reads ended, once a second copy's wait failed.
    ended: Option<String>,
}

#[cfg(windows)]
impl<P: Platform> SourceDownload<P> {
    /// The session's staged reads on `device`, nothing made yet.
    fn new(device: &P::Device) -> Self {
        Self {
            device: device.clone_ref(),
            queue: None,
            buffer: None,
            parked: Vec::new(),
            ended: None,
        }
    }

    /// The queue the copies go on, made at the first frame's: a queue of the device's own, whose
    /// family takes the copy the encode family does not.
    fn queue(&mut self) -> Result<&P::CommandQueue, String> {
        if self.queue.is_none() {
            let queue = (self.device)
                .new_command_queue()
                .ok_or_else(|| "the device makes no command queue".to_owned())?;
            // A label of the code's own, which no host or guest reads (docs/conventions.md).
            queue.set_label("reims-vgpu.graphics-video-encode-read");
            self.queue = Some(queue);
        }
        self.queue
            .as_ref()
            .ok_or_else(|| "no command queue".to_owned())
    }

    /// The staging buffer, of at least `len` bytes: the last one where it is that long, else a new
    /// one. `None` once the session's staging ended (`Self::read`).
    fn buffer_of(&mut self, len: u64) -> Result<&P::Buffer, String> {
        if let Some(why) = &self.ended {
            return Err(format!("the staged reads ended: {why}"));
        }
        let kept = (self.buffer.take()).filter(|buffer| buffer.length() >= len);
        let buffer = match kept {
            Some(buffer) => buffer,
            None => (self.device)
                .new_buffer_of_length(len, STAGED_STORAGE)
                .filter(|buffer| !buffer.contents().is_null())
                .ok_or_else(|| format!("no staging buffer of {len} bytes"))?,
        };
        Ok(self.buffer.insert(buffer))
    }

    /// `read`'s plane read out of its texture by the GPU into the staging buffer, and its bytes
    /// copied into `read.bytes` once the copy completed.
    ///
    /// A copy the platform refuses records nothing: the command buffer is not committed, so the
    /// plane is not read and the frame fails rather than the encoder being handed the buffer's
    /// earlier bytes. A copy that failed once committed is an error too: where its wait failed or
    /// returned with it unfinished, the GPU may write the buffer still, so the buffer is kept out of
    /// use for the session ([`Self::buffer_of`]), and at a second such copy the session's staging
    /// ends (`staging_ended`), each later frame that would stage a plane failing.
    fn read(&mut self, read: PlaneRead<'_, P>) -> Result<(), String> {
        let Some(texel) = (plane_texel_bytes(read.texture.pixel_format()))
            .filter(|&texel| texel != 0 && read.row_bytes.is_multiple_of(texel))
        else {
            return Err(format!(
                "a plane image of format {}",
                read.texture.pixel_format()
            ));
        };
        let length = read
            .row_bytes
            .checked_mul(read.rows)
            .and_then(|len| usize::try_from(len).ok())
            .filter(|_| read.row_bytes != 0 && read.rows != 0);
        let Some(length) = length.filter(|&length| length == read.bytes.len()) else {
            return Err("a plane of no extent, or more rows than its bytes hold".to_owned());
        };
        let bytes = u64::try_from(length).map_err(|_| "a plane past the address space")?;
        let queue = (self.queue())?.clone_ref();
        let buffer = (self.buffer_of(bytes))?.clone_ref();
        let cb = (queue.command_buffer())
            .ok_or_else(|| "the staged read: no command buffer".to_owned())?;
        let blit =
            (cb.blit_encoder()).ok_or_else(|| "the staged read: no blit encoder".to_owned())?;
        // The plane's rows are whole texels across, and its first row is the buffer's first byte:
        // the copy reads the texture's level 0 and slice 0 from its origin.
        let copy = BlitCmd::CopyTextureToBuffer {
            source_texture: Some(read.texture),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::default(),
            source_size: MtlSize::new(read.row_bytes / texel, read.rows, 1),
            destination_buffer: Some(&buffer),
            destination_offset: 0,
            destination_bytes_per_row: read.row_bytes,
            destination_bytes_per_image: bytes,
            options: None,
        };
        if !blit.encode(copy).recorded() {
            return Err("the platform refused the copy of a plane image".to_owned());
        }
        if !blit.encode(BlitCmd::EndEncoding).recorded() {
            return Err("the platform refused its end".to_owned());
        }
        (cb.commit()).map_err(|raise| format!("the staged read's commit: {raise}"))?;
        cb.wait_until_completed();
        // The wait returned before the copy finished: the GPU may run it still, as where the wait
        // failed.
        let waited: Result<(), String> = match cb.status() {
            CommandBufferStatus::COMPLETED | CommandBufferStatus::ERROR => Ok(()),
            status => Err(format!(
                "the staged read's wait returned with the copy unfinished, at status {}",
                status.raw()
            )),
        };
        if let Err(failed) = waited {
            // The buffer the failed copy wrote may be written still: it is never staged in again.
            if let Some(buffer) = self.buffer.take() {
                self.parked.push(buffer);
            }
            if self.parked.len() >= 2 && self.ended.is_none() {
                self.ended = Some(failed.clone());
                reims_vgpu_vulkan::counted_warn!(
                    SOURCE_STAGED_ENDED_CODE, kind: failed,
                    "hardware video: a second staged read of an encode source failed to wait: the \
                     session stages no more frames ({SOURCE_STAGED_ENDED_CODE}): {failed}"
                );
            }
            return Err(failed);
        }
        if cb.status() != CommandBufferStatus::COMPLETED {
            let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
            return Err(format!("the staged read failed {error}"));
        }
        // SAFETY: the copy wrote the plane's rows into the buffer from its first byte, whose host
        // memory the platform keeps readable (`buffer_of`), and the wait returned with the copy
        // completed, so the GPU's writes are there.
        let landed =
            unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), length) };
        read.bytes.copy_from_slice(landed);
        reims_vgpu_vulkan::answer::count_kind_by(SOURCE_STAGED_KIB_CODE, bytes.div_ceil(1024));
        Ok(())
    }
}

/// A plane the CPU could not read from its image, which the GPU's staged copy read out instead
/// ([`SourceDownload`]): counted one a plane, its line written once a boot for each kind of reason
/// the CPU's read gave (docs/conventions.md, "Each degradation is logged once per boot, then
/// counted").
#[cfg(windows)]
fn staged_read(why: &str) {
    reims_vgpu_vulkan::answer::count_kind(SOURCE_STAGED_CODE);
    log::warn!(
        kind:% = why;
        "hardware video: {NAME}: the source's plane is read through a staged copy the GPU makes \
         into a host-visible buffer, rt refusing the CPU's read ({why}; {SOURCE_STAGED_CODE}, the \
         rest are counted)"
    );
}

/// The bytes of both planes of a device cache's frame, read back through the CPU from the textures
/// the planes lie over (Windows), each plane with the bytes of one of its rows: the copy this arm
/// makes of a source no guest buffer holds in host memory. A plane rt refuses the CPU's read of, a
/// Private texture's, is read out by the GPU's staged copy into `download`'s buffer instead
/// ([`SourceDownload`]). `Err` with why where a plane has no such texture, or neither read answers.
#[cfg(windows)]
fn read_cached_planes<P: Platform>(
    encode: &VideoEncode<'_, P>,
    download: &mut SourceDownload<P>,
) -> Result<([Vec<u8>; 2], [usize; 2]), String> {
    if !(encode.luma.cached && encode.chroma.cached) {
        return Err("one of the source's planes is cached and the other is not".to_owned());
    }
    let planes = [&encode.luma, &encode.chroma];
    let ten_bit = planes
        .iter()
        .find_map(|plane| {
            let drawn = plane.drawn.as_ref()?;
            Some(drawn.planes.targets().is_10_bit())
        })
        .unwrap_or(false);
    if ten_bit {
        return Err("a cached source of 16-bit samples is not encoded".to_owned());
    }
    let mut buffers: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let mut rows_bytes = [0_usize; 2];
    for (n, plane) in planes.into_iter().enumerate() {
        let name = if n == 0 { "luma" } else { "chroma" };
        // A Windows cache's plane is read from the Direct3D 11 texture the cache draws into, and
        // from the platform's own image where the platform made one instead (a cache it refused
        // to make in place over its pages, logged as `rt-shape-in-place-refused-*`): both are
        // rt textures, and `getBytes:` reads either.
        let read_from: &P::Texture = match (plane.drawn.as_ref(), plane.image.as_ref()) {
            (Some(target), _) => &target.texture,
            (None, Some(image)) => image,
            (None, None) => {
                return Err(format!(
                    "the source's {name} plane is cached with no surface the CPU reads (neither \
                     a Direct3D 11 texture nor the platform's own image)"
                ));
            }
        };
        let width = u32::try_from(plane.width)
            .map_err(|_| format!("the source's {name} plane is wider than a picture"))?;
        let height = u32::try_from(plane.height)
            .map_err(|_| format!("the source's {name} plane is taller than a picture"))?;
        let row_bytes = usize::try_from(plane.row_bytes)
            .map_err(|_| format!("the source's {name} plane's rows are past the address space"))?;
        let length = usize::try_from(height)
            .ok()
            .and_then(|height| row_bytes.checked_mul(height))
            .filter(|_| width != 0 && row_bytes != 0)
            .ok_or_else(|| format!("the source's {name} plane is of no extent"))?;
        let mut bytes = vec![0_u8; length];
        // The cache downloaded the plane's rows already, through its own copies
        // (`surface_cache::exported`'s "Encodes"): they are the frame, and no read of the image is
        // asked (its texture is Private, and rt refuses the CPU's read of it).
        if let Some((downloaded, pitch)) = plane.downloaded.as_ref() {
            if downloaded.len() != length || usize::try_from(*pitch) != Ok(row_bytes) {
                return Err(format!(
                    "the source's {name} plane was downloaded as {} bytes of rows {pitch} apart, \
                     not {length} of {row_bytes}",
                    downloaded.len()
                ));
            }
            bytes.copy_from_slice(downloaded);
            buffers[n] = bytes;
            rows_bytes[n] = row_bytes;
            continue;
        }
        match read_texture::<P>(read_from, &mut bytes, (width, height), row_bytes) {
            Ok(()) => {}
            // rt answers a Private texture's read with a refusal, as Metal's contract has it, and
            // the platform's image of a shape is Private: the GPU's copy into the session's staging
            // buffer reads the plane's rows instead ([`SourceDownload::read`]).
            Err(why) => {
                let rows = u64::from(height);
                let pitch = u64::try_from(row_bytes).map_err(|_| {
                    format!("the source's {name} plane's rows are past the address space")
                })?;
                staged_read(&why);
                download
                    .read(PlaneRead {
                        texture: read_from,
                        row_bytes: pitch,
                        rows,
                        bytes: &mut bytes,
                    })
                    .map_err(|staged| {
                        format!("{why}; the GPU's staged copy of the plane: {staged}")
                    })?;
            }
        }
        buffers[n] = bytes;
        rows_bytes[n] = row_bytes;
    }
    Ok((buffers, rows_bytes))
}

/// `texture`'s whole of level 0 and slice 0 into `bytes`, its rows `row_bytes` apart, a picture
/// `(width, height)`: rt's `getBytes:`, which submits the copy and waits for it, so the guest's
/// work that wrote the plane has ended when this returns (Metal's contract, and
/// [`Caches::wait_for_cache`](super::decode) waited for it before the op).
#[cfg(windows)]
fn read_texture<P: Platform>(
    texture: &P::Texture,
    bytes: &mut [u8],
    (width, height): (u32, u32),
    row_bytes: usize,
) -> Result<(), String> {
    use metal2vulkan_runtime as rt;

    // The arm is the rt platform's alone (`open_on_rt`): a texture of any other platform's is
    // declined rather than read through an API that is not this host's.
    type RtPlane = reims_vgpu_vulkan::rt_platform::RtObj<reims_vgpu_vulkan::rt_platform::RtTexture>;
    let texture = (texture as &dyn std::any::Any)
        .downcast_ref::<RtPlane>()
        .ok_or_else(|| "the source's plane is not the rt platform's texture".to_owned())?;
    let row = u64::try_from(row_bytes).map_err(|_| "a row past the u64's bytes".to_owned())?;
    let region = rt::Region {
        origin: [0; 3],
        size: [width, height, 1],
    };
    (texture.rt().get_bytes(
        bytes,
        row,
        row.saturating_mul(u64::from(height)),
        region,
        0,
        0,
    ))
    .map_err(|error| format!("rt refused the read-back of a device cache's plane: {error}"))
}
