//! The reims-graphics device's hardware video on VA-API ([`open`]): H.264 and HEVC decode on the
//! render node of the runtime device's GPU, whatever its vendor, through the VA-API crate's own
//! decoders, in a [`HostVideoSession`] whose event the host signals; and H.264 and HEVC encode
//! there, in a [`HostEncodeSession`] (`encode`'s module doc).
//!
//! - **What it answers** ([`caps_of`]) is the driver's: the VLD profiles it lists, with the
//!   formats its configs' `VAConfigAttribRTFormat` names, and the sizes its configs and their
//!   surfaces give. VA knows no level limit and no DPB bound of its own, so the levels are each
//!   codec's top and the DPB its picture structures' bounds (H.264 `ReferenceFrames[16]`, HEVC
//!   `ReferenceFrames[15]`). A picture references as many as H.264's lists name, 16 frames, and
//!   for HEVC the 8 its current reference sets hold together at most (va.h's `NumPocTotalCurr`,
//!   the VA-API crate's `MAX_CURRENT_REFERENCES`), which the guest's video driver checks each
//!   picture against before it schedules it. The access unit is copied into VA's slice buffers by
//!   the decoder, as every VA client's is, so it is read at any place and length
//!   (`bitstream_alignment` 1).
//! - **A decode** hands the access unit to the decoder (`H264Decoder`, `HevcDecoder` on Annex B,
//!   in decode order), which starts the hardware's work and answers the access unit's frame: one,
//!   or none for parameter sets and for a picture the stream's random access skips.
//! - **The device's caches are made dma-bufs** ([`CacheTargets`], `writes_into_device_caches`)
//!   where the platform makes caches of dma-bufs and either of the driver's checks passed anything
//!   (`cache_writes`, on Unix): the check of decodes into targets (the VA crate's `TargetChecks`,
//!   kept under `device-checks/va-targets` in the platform's cache directory) a codec and format,
//!   or the import check (the VA crate's `import_check`) NV12 or P010. iHD fails the first for
//!   every kind, its decodes writing their render target tiled whatever the import says
//!   (`docs/video/bugs.md`, U30), and passes the second, so on iHD every picture is written into
//!   its cache by the driver's video processing (the first way below).
//! - **A picture is decoded into its output's device cache** where it can be: where both planes
//!   lie in one cache made a dma-buf, the driver's check passed the codec and format, the planes'
//!   rows and starts lie on multiples of 256 bytes of the memory, and they hold the coded
//!   picture's rows. The cache's memory is exported once, and imported as the
//!   decode's render target once a cache, a new import made while the decoder still holds the
//!   last (a reference's). The picture is then there once its decode is done and the platform
//!   acquired what the driver wrote (`Buffer::external_write_done`, which the device's next
//!   submission records before its commands), and nothing is copied. Each reason a session's
//!   pictures are not, of a cache made so, is logged once. A picture later ones predict from is
//!   decoded there too, as a Mac's decoder writes it into the guest's surface: the guest may write
//!   the cache, or have another picture decoded into it, while the stream still predicts from it,
//!   and the platform reads it, so the driver may not read the reference there. The check passes
//!   only a driver that reads it elsewhere (its first three steps). What reads it is the stand-in
//!   for a lost frame of a stream that allows no gap (the VA crate's `VaH264::conceal`), a copy of
//!   what the cache holds by then: the frame before, or what the guest had written over it. A
//!   session counts the pictures it asked a cache for that later ones predict from, and those none
//!   does, and those of each decoded there, and logs them at its end.
//! - **Otherwise a picture lands** in the output's planes one of three ways, each the fallback at
//!   the last's refusal, the session counting each:
//!   1. **In the surface's pages or its device cache, by the driver's video processing** (the VA
//!      crate's `Frame::write_to_guest`): a run from the decode surface into a linear VA surface
//!      imported over a dma-buf of the planes' pages, or of the cache's memory, at their own
//!      pitches. It is taken where both planes lie in one memory a dma-buf is made of
//!      ([`PlanePages`]), or in one device cache made a dma-buf for the video
//!      ([`CacheTargets`]), whose pictures the driver's check refused to decode there or whose
//!      planes do not lie as a target's must, and where the driver's import check found it writes
//!      imports of the frame's format right, at the alignment the planes' rows and starts are a
//!      multiple of, and in whole rows where it writes them so. A picture written into a cache is
//!      acquired as a decode into it is (`Buffer::external_write_done`, or the cache's surface's
//!      `SurfaceMemory::external_writes_done`). The run writes the planes' whole even width and
//!      height within the coded picture, and where the planes' crop is no taller than the
//!      picture's, the coded rows below it that the planes hold ([`Place::coded`]: 1088 of a
//!      1080-row crop's), as a Mac's decoder writes its coded picture into its surface.
//!      CoreVideo's planes, 32 bytes into their pages, are written so by no driver: radeonsi
//!      imports planes 256 bytes apart alone, iHD writes its luma plane only at its dma-buf's
//!      first byte and its chroma plane only whole rows after it (`docs/video/bugs.md`, U26). A
//!      cache's surface, where the guest's textures show its planes whole (the decode's, as the
//!      guest's video driver makes them), lays its luma plane at its memory's first byte and its
//!      chroma plane whole rows of a pitch on 256 bytes after it, which iHD writes, a picture whose
//!      rows are not whole 64 bytes (a 1080-wide one's) with the rest of its last 64 zeroed: those
//!      bytes are no texel of a plane's image, and nothing reads them. A cache's
//!      buffer keeps CoreVideo's layout, its luma plane off its dma-buf's first byte, which iHD's
//!      run declines.
//!   2. **By the device's GPU** ([`GpuCopies`]): each plane copied into the plane's buffer at its
//!      own rows and offset, the crop and the coded rows below it as the CPU's copy writes them,
//!      where the open made a copier. On Linux the rt platform's copier (`gpu_copy`) takes planes
//!      in device caches outside their surfaces: the driver's video processing writes the
//!      picture into a scratch of the session's that lies as its imports must, and the GPU
//!      copies those rows from it into the cache, so that a cache whose layout the driver's
//!      import refuses (CoreVideo's planes 32 bytes into their memory, rows narrower than the
//!      driver's pitch) is still written on the GPU; it declines a plane in the guest's pages. On
//!      Windows a picture is drawn into its cache's surface before this way is asked
//!      (`graphics::drawn`), and the rt platform's copier declines each picture that is not,
//!      counted, so that it lands by the CPU (`rt_windows`).
//!   3. **By the CPU**: the frame read back (staged, or `vaGetImage`, the VA crate's way back),
//!      and copied into the planes' host bytes, or into the session's staging for a plane in a
//!      device cache, with the coded rows below the crop that the planes hold where the first
//!      way writes them (`ReadBack::copy_coded_into`).
//!
//!   Each reason a session's pictures take the third way is logged once, the GPU's copy's
//!   refusal with the in-place write's: the copier's own where the session has none.
//! - **VideoToolbox's paravirtual decoders** (`VaGuestDecoder`, `super::vt`): an arm64 guest's
//!   decode lands in the IOSurface its kext lent, written there by the driver's video processing
//!   (`Frame::write_to_guest`, the first way above) where the import check takes the surface's
//!   layout and memory; where the driver declines that, a 4:2:0 picture is copied there by the
//!   session's copier, on Linux (`gpu_copy`, as the second way above copies a cache): the
//!   driver's video processing writes it into a scratch of the session's, and the GPU copies its
//!   crop into the surface through a buffer over its pages, made once a picture of the surface
//!   needs it; else it is read back and copied by the CPU into the surface's pages. Each picture
//!   copied by the GPU or the CPU is counted (`vt::GPU_COPIED`, `vt::CPU_COPIED`), and why it was
//!   logged once a process and reason. A 4:2:0
//!   stream of H.264, or of HEVC's Main or Main 10, decodes where the driver's decoder the VA
//!   crate's decoder picks for it takes its coded size (`declines_4_2_0`, from the driver's own
//!   answers: the least size its surfaces list, the largest its config and its surfaces list);
//!   elsewhere its session is refused at its start, and the guest decodes it in software. An HEVC
//!   stream of the range extensions decodes where the driver's decoder of its chroma format and
//!   depth takes it (`declines_range_extensions`, from the driver's own answers: the profile, its
//!   render-target format, its surfaces' FOURCC and sizes; the VA crate's
//!   `range_extensions_decoders`), into the guest's two-plane format of the stream
//!   (`PixelFormat::of`). Per host surface: P012 (4:2:0 at 12 bits) is read back and copied into
//!   `tv20`/`tf20` as it is, the two laid out alike, and so is P012 of a 10-bit stream into
//!   `x420`/`xf20`, where the driver's Main 12 decoder makes those streams' surfaces in P012
//!   alone, as iHD's does; P012 of an 8-bit stream is read back and narrowed by the CPU into
//!   `420v`/`420f`, each sample's top byte, each picture counted; the packed ones are split into
//!   the surface's two planes, luma and interleaved Cb and Cr: YUY2 into `422v`/`422f`, Y210
//!   into `x422`/`xf22`, Y212 into `tv22`/`tf22`, Y410 into `x444`/`xf44` (its 10-bit fields
//!   moved to the top of 16 bits), Y412 into `tv44`/`tf44`, and XYUV into `444v`/`444f`, on Linux
//!   by the runtime device's GPU where the import check passed XYUV (`xyuv`). The rest are read
//!   back and split by the CPU, each picture counted (`video-pictures-cpu-converted`). Every
//!   other stream that is not 4:2:0 Main or Main 10 is refused at its session's start, naming
//!   why.
//!   VP9 decodes there alone (`Vp9Decoder`, each sample a frame or a superframe whole): profile 0
//!   and profile 2 at 10 bits where the driver lists them, landing as H.264's and HEVC's 4:2:0
//!   pictures do; and profile 2 at 12 bits and profiles 1 and 3, 4:2:2 and 4:4:4 at their depths,
//!   where the driver's decoder of the profile makes the stream's surfaces (`declines_vp9`, the VA
//!   crate's `vp9_decoder`), landing as the range extensions' pictures of the same chroma format
//!   and depth do.
//! - **VideoToolbox's paravirtual encoders** (`encode::VaGuestEncoder`, `super::vt`): an arm64
//!   guest's encoder reads each source frame from the IOSurface its kext lent: written by the
//!   runtime device's GPU from a buffer over its pages into an input of the encoder's, as an x86
//!   guest's frames are (`encode`'s module doc), else through the host's view of its pages, which
//!   the VA crate's encoder uploads. HEVC Main 4:2:2 10, an `x422` or `xf22` source, and Main 4:4:4
//!   and Main 4:4:4 10, a `444f` or `xf44` one, are listed where the driver encodes them and the
//!   runtime device's GPU repacks a frame (`repacked_profiles`): each frame is repacked into the
//!   encoder's input of one plane of packed pixels (`fill`'s `videoEncodeFillPacked`), and none is
//!   uploaded, so a frame the repack declines fails.

#[cfg(unix)]
use std::os::fd::{AsFd as _, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE,
    RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE, RGFX_VIDEO_ENCODE, RGFX_VIDEO_HEVC_MAIN_10,
    RgfxVideoCodecCaps, RgfxVideoDecodeCaps, RgfxVideoEncodeCaps,
};
#[cfg(unix)]
use reims_vgpu_video::codec::PictureRole;
use reims_vgpu_video::codec::PictureStart;
use reims_vgpu_video::core::backend::{
    BackendError as VideoError, Chroma, DeviceWrite, PixelFormat,
};
use reims_vgpu_video::core::device_memory::{self, DeviceMemory, GuestTarget};
#[cfg(unix)]
use reims_vgpu_video::core::device_memory::{
    DeviceImports, DmaBufError, HostView, MemoryIdentity, MemoryLife, SurfaceDmaBuf,
};
#[cfg(unix)]
use reims_vgpu_video::core::device_wait::KeptMark;
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::Runtime;
#[cfg(unix)]
use reims_vgpu_video::core::surfaces::SurfaceError;
use reims_vgpu_video::core::surfaces::{PlaneLayout, SurfaceLayout};
use reims_vgpu_video::vaapi::{AV1_PROFILE0, Av1Decoder, av1_decodes_ten_bit, av1_limits};
use reims_vgpu_video::vaapi::{
    Capabilities, ConfigCapabilities, Display, EncoderSupport, Entrypoint, Frame, GuestWrites,
    H264_MAX_MACROBLOCKS, H264Decoder, HevcDecoder, ImportWrites, PlaneRows, Profile, SPARE_FRAMES,
    Target, TargetCodec, TargetFor, VideoEncoder, Vp9Decoder, encoder_support,
};
use reims_vgpu_video::vaapi::{
    Fourcc, SurfaceCapabilities, range_extensions_decoders, rt_format_names, vp9_decoder,
};
#[cfg(unix)]
use reims_vgpu_video::vaapi::{TARGET_ALIGNMENT, TargetChecks, TargetPlane, TargetShape};
use reims_vgpu_video::vaapi::{h264_decoder_profiles, hevc_main_decoder};
#[cfg(unix)]
use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::num::ToUsize as _;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
#[cfg(unix)]
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer as _, ExportedMemory, SurfaceHandle, SurfaceMemory,
};
use reims_vgpu_vulkan::core::sync::Mutex;

use super::av1::{GuestAv1, HOST_VIDEO_CODEC_AV1};
use super::decode::{
    GraphicsVideo, GraphicsVideoSession, GuestDecoder, GuestEncoder, GuestOutput, PlanePages,
    codec_decode_caps,
};
use super::decode_sizes::DecodeSizes;
use reims_vgpu_video::paravirt::{Decoded, Encoder, EncoderConfig, LandedBy, Stream};

#[cfg(unix)]
use super::gather::gather_pipeline;
#[cfg(unix)]
use super::video_blit::Unblitted;
#[cfg(unix)]
use super::video_host::Failed;
use super::video_host::{
    BackendError, CONVERTED_CODE, DecodeOutput, Extent, HostDecoder, HostEncodeSession,
    HostPicture, HostPlane, HostVideoSession, Landing, OutputPlane, PassedPicture, h264_entry,
    hevc_entry, once_a_device, picture_error, vp9_entry,
};
#[cfg(unix)]
use super::video_pass::{Pipeline, exportable};
use super::vt::surface_view;

mod encode;
#[cfg(unix)]
mod fill;
#[cfg(unix)]
mod gpu_copy;
// The GPU copy's pieces the video harness's fake arm copies its pictures with.
/// The VA crate's settings of an encode's, which the Media Foundation arm's encoder takes too.
#[cfg(windows)]
pub(super) use encode::settings_of;
#[cfg(all(test, target_os = "linux"))]
pub(super) use fill::stand_in_fills;
#[cfg(all(test, target_os = "linux"))]
pub(super) use gpu_copy::{ScratchCopier, ScratchSource};
#[cfg(windows)]
mod rt_windows;
#[cfg(windows)]
mod tried_hevc;
#[cfg(any(windows, test))]
mod try_once;
#[cfg(windows)]
pub(crate) use tried_hevc::{losses, work_of as try_hevc_encode};
#[cfg(windows)]
pub(in crate::graphics) use {
    tried_hevc::checks_directory,
    try_once::{Kept, State},
};
#[cfg(unix)]
mod xyuv;

/// The backend's name in the session's log lines.
const NAME: &str = "VA-API";

/// `VA_RT_FORMAT_YUV420` and `VA_RT_FORMAT_YUV420_10` (va.h): 8-bit and 10-bit 4:2:0.
const RT_YUV420: u32 = 0x0000_0001;
const RT_YUV420_10: u32 = 0x0000_0100;

/// The smallest picture a decode answers where its configs' surfaces give no minimum.
const MIN_SIZE: u32 = 16;

/// The widest H.264 picture answered where the driver's largest size holds more than
/// `H264_MAX_MACROBLOCKS`: the widest either driver decodes. radeonsi answers 4096; iHD answers
/// 8192 in `VAConfigAttribMaxPictureWidth`, but its surfaces' bound is 4096x4096 and it refuses
/// every wider picture, from 4112x2160 to 8192x1024 (measured, Iris Xe of an i9-13900H, iHD
/// 26.3.5, 2026-11-08).
const H264_WIDEST: u32 = 4096;

/// Where a VA display is opened ([`open`]): a render node, or on Windows a DXGI adapter by its
/// LUID.
pub(crate) enum DisplayAt<'a> {
    /// A DRM render node (`/dev/dri/renderD128`, say).
    #[cfg(unix)]
    Node(&'a Path),
    /// The DXGI adapter of this LUID, as Vulkan's `deviceLUID` holds it.
    #[cfg(windows)]
    Adapter([u8; 8], std::marker::PhantomData<&'a ()>),
}

impl DisplayAt<'_> {
    /// A display opened there, its work on `runtime`.
    fn open(&self, runtime: Arc<dyn Runtime>) -> Result<Display, reims_vgpu_video::vaapi::Error> {
        match self {
            #[cfg(unix)]
            DisplayAt::Node(node) => Display::open(node, runtime),
            #[cfg(windows)]
            DisplayAt::Adapter(luid, _) => Display::open_adapter(Some(*luid), runtime),
        }
    }
}

impl std::fmt::Display for DisplayAt<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(unix)]
            DisplayAt::Node(node) => write!(f, "{}", node.display()),
            #[cfg(windows)]
            DisplayAt::Adapter(luid, _) => {
                write!(
                    f,
                    "the DXGI adapter of LUID {:#x}",
                    u64::from_le_bytes(*luid)
                )
            }
        }
    }
}

/// The VA-API video of the rt platform's `device`, on its GPU's render node
/// (`host_gpus::render_node_at`), as [`open`] opens it; `None`, logged, where its GPU has none.
/// Its pictures land by the driver's video processing, then by the GPU's copy from a scratch the
/// driver wrote, for a plane in a device cache (`gpu_copy`, the copier of [`fill::DeviceFills`]),
/// then by the CPU's copy; and the driver's encoders are answered, their sessions' frames written
/// into the encoders' inputs by the GPU (`fill`), else uploaded by the CPU.
#[cfg(unix)]
pub(crate) fn open_on_rt(
    device: &RtDevice,
    runtime: Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>> {
    let gpu = device.host_gpu();
    let Some(node) = reims_vgpu_vulkan::host_gpus::render_node_at(gpu.render, gpu.pci) else {
        log::info!("hardware video: no VA-API: the device's GPU has no render node");
        return None;
    };
    let checks = reims_vgpu_vulkan::os::cache_directory()
        .map(|dir| dir.join("device-checks").join("va-targets"));
    let copies: Arc<dyn GpuCopies<reims_vgpu_vulkan::RtPlatform>> =
        Arc::new(fill::DeviceFills::new(device, &runtime));
    open::<reims_vgpu_vulkan::RtPlatform>(
        device,
        device.facts().registry_id,
        DisplayAt::Node(&node),
        runtime,
        copies,
        checks,
        true,
    )
}

/// The VA-API video of the rt platform's `device` on Windows: on the DXGI adapter of its GPU, by
/// the LUID Vulkan answers for it (`rt_platform::HostGpu`), over Mesa's VA-on-D3D12 driver, as
/// [`open`] opens it; `None`, logged, where its GPU names none. Its pictures land by the CPU's
/// copy, at the GPU's copy's refusal of each, counted (`rt_windows`). Of VA-API's encoders HEVC's
/// alone is answered, where it passed a trial in an earlier run (`tried_hevc`): H.264 is encoded
/// through Media Foundation, where the driver's encoder there does what a guest asks
/// (`super::media_foundation`).
#[cfg(windows)]
pub(crate) fn open_on_rt(
    device: &RtDevice,
    runtime: Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<reims_vgpu_vulkan::RtPlatform>>> {
    let Some(luid) = device.host_gpu().luid else {
        log::info!("hardware video: no VA-API: the device's GPU names no DXGI adapter");
        return None;
    };
    let copies: Arc<dyn GpuCopies<reims_vgpu_vulkan::RtPlatform>> =
        Arc::new(rt_windows::RtCopies::new(luid, Arc::clone(&runtime), {
            let device = device.clone_ref();
            Arc::new(move || device.committed())
        }));
    open::<reims_vgpu_vulkan::RtPlatform>(
        device,
        device.facts().registry_id,
        DisplayAt::Adapter(luid, std::marker::PhantomData),
        runtime,
        copies,
        None,
        false,
    )
}

/// The rt platform's device.
type RtDevice = reims_vgpu_vulkan::rt_platform::RtObj<reims_vgpu_vulkan::rt_platform::RtDevice>;

/// The VA-API video of `device`'s GPU, on its render node `at` (on Windows its adapter), its
/// decoders' threads and waits on `runtime`, its pictures copied by the GPU through `copies`, the
/// driver's check of decodes into device caches kept in `checks` where given, and the driver's
/// encoders answered where `encodes`, as where the platform reads their sources for them
/// (`encode`'s module doc); one per device while it lives, by `registry_id`. `None`, logged at
/// `info` with why, where libva does not load, the node opens no display, or the driver decodes
/// neither H.264 nor HEVC (and, where `encodes`, encodes neither).
pub(crate) fn open<P: Platform>(
    device: &P::Device,
    registry_id: u64,
    at: DisplayAt<'_>,
    runtime: Arc<dyn Runtime>,
    copies: Arc<dyn GpuCopies<P>>,
    checks: Option<PathBuf>,
    encodes: bool,
) -> Option<Arc<dyn GraphicsVideo<P>>> {
    let video = once_a_device(registry_id, || {
        VaapiVideo::<P>::new(device, &at, runtime, copies, checks.as_deref(), encodes)
            .inspect_err(|why| log::info!("hardware video: no VA-API at {at}: {why}"))
            .ok()
    })?;
    Some(video)
}

/// A GPU's VA-API video, as the graphics device sees it.
struct VaapiVideo<P: Platform> {
    /// Flush cached decoder cycles before the display and device are let go.
    #[cfg(windows)]
    _decoder_cache: reims_vgpu_video::vaapi::DecoderCache,
    display: Display,
    /// The device the sessions' events are made on.
    device: P::Device,
    caps: Vec<RgfxVideoCodecCaps>,
    /// The profiles the driver encodes, which the encode entries of `caps` list.
    encoders: Arc<[EncoderSupport]>,
    /// What the driver's video processing writes into imports, as the display's check found it.
    writes_imports: ImportWrites,
    /// The imports of the outputs' memory, which the sessions share.
    imports: Arc<GuestWrites>,
    /// What makes each session's GPU copies of its pictures (the module doc's second way).
    copies: Arc<dyn GpuCopies<P>>,
    /// The driver's HEVC encoder, where its trial has passed, and the trial where none was run.
    #[cfg(windows)]
    hevc: tried_hevc::TriedHevc,
    /// What writes pictures into device caches through their memory, where the platform makes
    /// caches of dma-bufs and the driver's checks passed anything (`cache_writes`, on Unix): made
    /// at its first ask ([`Self::targets`]), as it takes GPU memory, which a graphics device made
    /// to load a snapshot does only after the load took its guest's.
    targets: OnceLock<Option<Arc<CacheTargets<P>>>>,
    /// Where the answers of the driver's check of decodes into device caches are kept, if
    /// anywhere.
    checks: Option<PathBuf>,
    /// The driver's H.264 and HEVC decoders it lists: what VideoToolbox's sessions decode on,
    /// checked at each one's start ([`declines`]).
    decoders: Vec<ConfigCapabilities>,
    /// What the driver decodes of AV1 for VideoToolbox's decoders (`super::av1`): its
    /// `AV1Profile0` decoder's largest and smallest frames and depths; `None` where it lists
    /// none.
    av1: Option<GuestAv1>,
    /// The kernel that writes VideoToolbox's 4:4:4 pictures into their surfaces (`xyuv`), made at
    /// its first use and kept for the device's decoders.
    #[cfg(unix)]
    gathers: Arc<Pipeline<P>>,
}

impl<P: Platform> VaapiVideo<P> {
    fn new(
        device: &P::Device,
        at: &DisplayAt<'_>,
        runtime: Arc<dyn Runtime>,
        copies: Arc<dyn GpuCopies<P>>,
        checks: Option<&Path>,
        encodes: bool,
    ) -> Result<Self, String> {
        let started = runtime.now();
        let display = at.open(Arc::clone(&runtime)).map_err(|e| e.to_string())?;
        // Before anything asks for one: a start that finds them there gives the video engine no
        // work of ours (docs/video/bugs.md, U27).
        if let Some(checks) = checks {
            display.keep_answers_in(checks);
        }
        let capabilities = display.capabilities().map_err(|e| e.to_string())?;
        #[cfg(windows)]
        let hevc = {
            let DisplayAt::Adapter(luid, _) = at;
            let committed = copies.committed();
            let work = Box::new(move || committed());
            tried_hevc::TriedHevc::open(&display, *luid, &capabilities, &runtime, work)
        };
        #[cfg(windows)]
        let tried = hevc.found().map(|(support, _)| support.clone());
        #[cfg(not(windows))]
        let tried: Option<EncoderSupport> = None;
        let encoders: Arc<[EncoderSupport]> = if encodes {
            encoder_support(&display).into()
        } else {
            tried.into_iter().collect()
        };
        let encoders = repacked_profiles(encoders, &*copies, at);
        let mut caps = caps_of(&capabilities);
        caps.extend(encode::encode_caps_of(&encoders, &capabilities));
        let decoders = [
            Profile::H264_CONSTRAINED_BASELINE,
            Profile::H264_MAIN,
            Profile::H264_HIGH,
            Profile::HEVC_MAIN,
            Profile::HEVC_MAIN10,
            Profile::HEVC_MAIN12,
            Profile::HEVC_MAIN422_10,
            Profile::HEVC_MAIN422_12,
            Profile::HEVC_MAIN444,
            Profile::HEVC_MAIN444_10,
            Profile::HEVC_MAIN444_12,
            Profile::VP9_PROFILE1,
            Profile::VP9_PROFILE2,
            Profile::VP9_PROFILE3,
        ]
        .into_iter()
        .filter_map(|profile| capabilities.find(profile, Entrypoint::VLD).cloned())
        .collect();
        if caps.is_empty() {
            return Err("the driver decodes and encodes neither H.264 nor HEVC".to_owned());
        }
        let writes_imports = display.import_writes();
        log::info!(
            "hardware video: {NAME} at {at}: {}, opened in {:.2} ms on thread {:?}; in place: NV12 \
             {:?}, P010 {:?}, XYUV {:?}",
            display.vendor(),
            runtime.elapsed_since(started).as_secs_f64() * 1e3,
            reims_vgpu_vulkan::core::work::thread_name()
                .as_deref()
                .unwrap_or("unnamed"),
            writes_imports.nv12(),
            writes_imports.p010(),
            writes_imports.xyuv(),
        );
        // The smallest frame is the AV1 decoder's surfaces' where the driver lists one.
        let av1_surfaces = (capabilities.find(AV1_PROFILE0, Entrypoint::VLD))
            .and_then(|config| config.surfaces.as_ref().ok());
        let av1 = av1_limits(&display).map(|limits| GuestAv1 {
            max_width: limits.max_width,
            max_height: limits.max_height,
            ten_bit: av1_decodes_ten_bit(&display),
            min_width: av1_surfaces.and_then(|s| s.min_width).unwrap_or(0),
            min_height: av1_surfaces.and_then(|s| s.min_height).unwrap_or(0),
        });
        super::av1::said(NAME, at, av1);
        // A check the device's making waits for.
        #[cfg(windows)]
        if capabilities
            .find(Profile::HEVC_MAIN10, Entrypoint::VLD)
            .is_some()
        {
            display.decodes_main10_at_every_size();
        }
        let imports = Arc::new(GuestWrites::new(&display));
        Ok(Self {
            #[cfg(windows)]
            _decoder_cache: display.cache_decoders(),
            display,
            device: device.clone_ref(),
            caps,
            encoders,
            writes_imports,
            imports,
            copies,
            #[cfg(windows)]
            hevc,
            targets: OnceLock::new(),
            checks: checks.map(Path::to_path_buf),
            decoders,
            av1,
            #[cfg(unix)]
            gathers: gather_pipeline(device),
        })
    }

    /// What writes pictures into device caches, made now where nothing asked yet. A graphics
    /// device asks as it is made, before its guest runs, so the guest sees nothing of when.
    fn targets(&self) -> Option<Arc<CacheTargets<P>>> {
        let targets = self.targets.get_or_init(|| {
            CacheTargets::new(
                &self.device,
                &self.display,
                self.display.runtime(),
                self.checks.as_deref(),
                &self.writes_imports,
            )
            .map(Arc::new)
        });
        targets.clone()
    }

    /// Whether the driver lists an HEVC Main 10 decoder.
    fn lists_main10(&self) -> bool {
        (self.decoders.iter()).any(|config| config.profile == Profile::HEVC_MAIN10)
    }

    /// A session's GPU copier; `Err` with why where the device refuses it, which the session's CPU
    /// copies log.
    fn copier(&self) -> SessionCopier<P> {
        Ok(Arc::new(Mutex::new(self.copies.copier()?)))
    }
}

impl<P: Platform> GraphicsVideo<P> for VaapiVideo<P> {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        self.caps.clone()
    }

    fn encode_caps(&self, codec: &RgfxVideoCodecCaps) -> RgfxVideoEncodeCaps {
        encode::encode_caps(codec, &self.encoders)
    }

    /// Media Foundation's encoder is told of here alone, never in [`Self::caps`], as it can be
    /// found gone again (`super::media_foundation`).
    #[cfg(windows)]
    fn on_later_codec(&self, found: super::decode::LaterCodec) -> bool {
        (self.copies.encoders()).is_some_and(|encoders| encoders.on_found(found))
    }

    /// The driver's HEVC encoder is tried while they sleep, where it was not yet (`tried_hevc`).
    #[cfg(windows)]
    fn displays_asleep(&self, asleep: bool) {
        self.hevc.asleep(asleep);
    }

    /// The codec's bounds, and the sizes of HEVC Main 10 the driver decodes wrong
    /// ([`main10_flags`]).
    fn decode_caps(&self, codec: &RgfxVideoCodecCaps) -> RgfxVideoDecodeCaps {
        let every_size = || !self.lists_main10() || self.display.decodes_main10_at_every_size();
        RgfxVideoDecodeCaps {
            flags: main10_flags(codec, every_size),
            ..codec_decode_caps(codec)
        }
    }

    /// Where the platform makes caches of dma-bufs and the driver's checks passed anything
    /// (`cache_writes`, on Unix): a picture is decoded into its cache, or written there by the
    /// driver's video processing (module doc).
    fn writes_into_device_caches(&self) -> bool {
        self.targets().is_some()
    }

    /// The draws the platform's GPU copies make (`GpuCopies::plane_draws`).
    #[cfg(windows)]
    fn plane_draws(&self) -> Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>> {
        self.copies.plane_draws()
    }

    /// After a reset of the GPU, where the driver would end the process at its next work.
    fn is_gone(&self) -> bool {
        self.display.is_cut_off()
    }

    fn session(&self, codec: u32, direction: u32) -> Option<Arc<dyn GraphicsVideoSession<P>>> {
        if self.is_gone() {
            return None;
        }
        #[cfg(windows)]
        if let Some(encoders) = self.copies.encoders()
            && (codec, direction) == (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE)
        {
            return encoders.session(&self.device);
        }
        let entry = (self.caps.iter()).find(|c| c.codec == codec && c.direction == direction)?;
        if direction == RGFX_VIDEO_ENCODE {
            let caps = encode::encode_caps(entry, &self.encoders);
            let encoder = encode::VaEncoder::new(
                &self.display,
                codec,
                Arc::clone(&self.encoders),
                entry,
                &caps,
                self.copies.filler(),
            );
            let clock = Arc::clone(self.display.runtime());
            let session =
                HostEncodeSession::new(&self.device, clock, codec, NAME, Box::new(encoder))?;
            return Some(Arc::new(session));
        }
        if direction != RGFX_VIDEO_DECODE {
            return None;
        }
        let decoder = match codec {
            RGFX_VIDEO_CODEC_H264 => Codec::H264(H264Decoder::new_annex_b(&self.display)),
            RGFX_VIDEO_CODEC_HEVC => Codec::Hevc(HevcDecoder::new_annex_b(&self.display)),
            _ => return None,
        };
        let decoder = VaDecoder {
            stream: VaStream::new(decoder),
            imports: Arc::clone(&self.imports),
            copier: self.copier(),
            targets: self.targets(),
            roles: Arc::new(RoleCounts::default()),
        };
        let clock = Arc::clone(self.display.runtime());
        let session = HostVideoSession::new(&self.device, clock, codec, NAME, Box::new(decoder))?;
        Some(Arc::new(session))
    }

    /// VA-API's decoders land in any memory: by the driver's video processing, or the CPU.
    fn guest_decodes(&self) -> bool {
        true
    }

    /// 4:2:0 streams of Main and Main 10, and HEVC's range extensions where the driver's
    /// decoder of their chroma format and depth decodes them, by the driver's own answers
    /// ([`declines`]); AV1's at the depths and sizes the driver lists (`super::av1::declines`);
    /// and VP9's where the driver decodes the stream's profile, chroma format, depth and size
    /// ([`declines_vp9`]). A Main 10 stream of a size the driver was found to decode wrong is
    /// declined too (`Display::declines_main10`).
    fn guest_declines(&self, codec: u32, stream: &Stream) -> Option<String> {
        if codec == HOST_VIDEO_CODEC_AV1 {
            return super::av1::declines(NAME, self.av1, stream);
        }
        if codec == RGFX_VIDEO_CODEC_VP9 {
            return declines_vp9(&self.display, &self.decoders, stream);
        }
        declines(&self.decoders, codec, stream)
            .or_else(|| declines_main10(codec, stream, |size| self.display.declines_main10(size)))
    }

    /// One for each codec the driver encodes a profile of (`encode::guest_encoders`). None on
    /// Windows, whose one encoder was tried for an x86-64 guest's sessions alone (`tried_hevc`).
    fn guest_encoders(&self) -> Vec<Encoder> {
        if cfg!(windows) {
            return Vec::new();
        }
        encode::guest_encoders(&self.encoders)
    }

    fn guest_encoder(
        &self,
        config: &EncoderConfig,
    ) -> Result<Box<dyn GuestEncoder<P>>, VideoError> {
        let filler = self.copies.filler();
        let encoder = encode::VaGuestEncoder::new(&self.display, &self.encoders, config, filler)?;
        Ok(Box::new(encoder))
    }

    fn guest_av1(&self) -> Option<GuestAv1> {
        self.av1
    }

    /// An HEVC decoder lands the range extensions' pictures too, which [`Self::guest_declines`]
    /// lets through where the driver decodes them. AV1's is the driver's `AV1Profile0` decoder,
    /// where it lists one.
    fn guest_decoder(&self, codec: u32) -> Option<Box<dyn GuestDecoder<P>>> {
        let listed =
            (self.caps.iter()).any(|c| c.codec == codec && c.direction == RGFX_VIDEO_DECODE);
        if !listed && codec != HOST_VIDEO_CODEC_AV1 {
            return None;
        }
        let codec = match codec {
            HOST_VIDEO_CODEC_AV1 => {
                let av1 = self.av1?;
                Codec::Av1(Box::new(Av1Decoder::without_record(
                    &self.display,
                    av1.limits(),
                )))
            }
            RGFX_VIDEO_CODEC_H264 => Codec::H264(H264Decoder::new_annex_b(&self.display)),
            RGFX_VIDEO_CODEC_HEVC => {
                let mut decoder = HevcDecoder::new_annex_b(&self.display);
                decoder.lands_range_extensions();
                Codec::Hevc(decoder)
            }
            RGFX_VIDEO_CODEC_VP9 => Codec::Vp9(Vp9Decoder::new(&self.display)),
            _ => return None,
        };
        Some(Box::new(VaGuestDecoder {
            stream: VaStream::new(codec),
            imports: Arc::clone(&self.imports),
            #[cfg(unix)]
            copier: self.copies.copier(),
            #[cfg(unix)]
            gathers: xyuv::route(&self.writes_imports, &self.gathers, self.display.runtime()),
            #[cfg(windows)]
            _platform: std::marker::PhantomData,
        }))
    }
}

/// The flags of `codec`'s decode caps: for an HEVC decode of Main 10, that the host decodes a
/// stream with an even side alone, where the driver does not decode `every_size` right.
fn main10_flags(codec: &RgfxVideoCodecCaps, every_size: impl FnOnce() -> bool) -> u32 {
    let main10 = codec.codec == RGFX_VIDEO_CODEC_HEVC
        && codec.direction == RGFX_VIDEO_DECODE
        && codec.profiles & RGFX_VIDEO_HEVC_MAIN_10 != 0;
    if main10 && !every_size() {
        RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE
    } else {
        0
    }
}

/// Why the driver decodes `stream`, of `codec`, wrong, as `wrong` says of its coded size where it
/// is one of HEVC Main 10; `None` where it does not.
fn declines_main10(
    codec: u32,
    stream: &Stream,
    wrong: impl FnOnce((u32, u32)) -> Option<String>,
) -> Option<String> {
    let main10 =
        codec == RGFX_VIDEO_CODEC_HEVC && !stream.range_extensions && stream.luma_bits == 10;
    let why = main10.then(|| wrong((stream.width, stream.height)))??;
    Some(format!("{NAME}: {why}"))
}

/// Why the driver's decoders among `configs` take none of `stream`'s pictures, a stream of
/// `codec` the codec module takes: an HEVC stream of the range extensions as
/// [`declines_range_extensions`] says; a 4:2:0 stream of H.264, or of HEVC's Main or Main 10,
/// as [`declines_4_2_0`] says; any other; `None` where they decode it.
fn declines(configs: &[ConfigCapabilities], codec: u32, stream: &Stream) -> Option<String> {
    if codec == RGFX_VIDEO_CODEC_HEVC && stream.range_extensions {
        return declines_range_extensions(configs, stream);
    }
    if stream.chroma_format_idc != 1 || stream.range_extensions {
        return Some(format!(
            "{NAME}'s decoders land 4:2:0 pictures, and HEVC's range extensions where the \
             driver decodes them, alone"
        ));
    }
    declines_4_2_0(configs, codec, stream)
}

/// Why the driver decodes none of a 4:2:0 `stream`'s pictures, of H.264 or of HEVC's Main or
/// Main 10, `None` where it decodes them: on the decoder among `configs` the VA crate's decoder
/// picks for it, the first of its profiles (`h264_decoder_profiles`, `hevc_main_decoder`) the
/// driver lists with its render targets, within its sizes ([`sizes_of`]; and H.264's at most
/// `H264_MAX_MACROBLOCKS`, past which the VA crate's decoder refuses it).
fn declines_4_2_0(configs: &[ConfigCapabilities], codec: u32, stream: &Stream) -> Option<String> {
    let hevc = hevc_main_decoder(stream.luma_bits);
    let (profiles, rt_format, max_macroblocks) = match (codec, &hevc) {
        (RGFX_VIDEO_CODEC_H264, _) => (
            h264_decoder_profiles(stream.profile),
            RT_YUV420,
            Some(H264_MAX_MACROBLOCKS),
        ),
        (RGFX_VIDEO_CODEC_HEVC, Some((profile, rt_format))) => {
            (std::slice::from_ref(profile), *rt_format, None)
        }
        (RGFX_VIDEO_CODEC_HEVC, None) => {
            return Some(format!(
                "{NAME} decodes HEVC Main and Main 10 at 8 and 10 bits, not {}",
                stream.luma_bits
            ));
        }
        (other, _) => return Some(format!("{NAME} decodes no codec {other} here")),
    };
    let decoder = profiles.iter().find_map(|&profile| {
        configs.iter().find(|config| {
            config.profile == profile
                && (config.rt_formats).is_none_or(|formats| formats & rt_format != 0)
        })
    });
    let Some(config) = decoder else {
        let names: Vec<&str> = profiles
            .iter()
            .filter_map(|profile| profile.name())
            .collect();
        return Some(format!(
            "{NAME}: the driver has no {} decoder of {} render targets",
            names.join(" or "),
            rt_format_names(rt_format).join(", ")
        ));
    };
    let name = config.profile.name().unwrap_or("its");
    let sizes = DecodeSizes {
        max_macroblocks,
        ..sizes_of(config, config.surfaces.as_ref().ok())
    };
    sizes.declines(
        &format!("{NAME} decodes {name}"),
        stream.width,
        stream.height,
    )
}

/// The sizes `config`'s decoder takes, of `surfaces`: from the least its surfaces list (0 where
/// they list none) up to the least of the largest the config and its surfaces list, either of
/// which refuses a picture past it (iHD's H.264 config lists 8192x8192, and its surfaces 4096x4096:
/// `docs/video/vaapi.md`, "The H.264 decoder").
fn sizes_of(config: &ConfigCapabilities, surfaces: Option<&SurfaceCapabilities>) -> DecodeSizes {
    let listed = |of: fn(&SurfaceCapabilities) -> Option<u32>| surfaces.and_then(of);
    let least = |a: Option<u32>, b: Option<u32>| match (a, b) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b).unwrap_or(u32::MAX),
    };
    DecodeSizes {
        min: (
            listed(|s| s.min_width).unwrap_or(0),
            listed(|s| s.min_height).unwrap_or(0),
        ),
        max: (
            least(config.max_width, listed(|s| s.max_width)),
            least(config.max_height, listed(|s| s.max_height)),
        ),
        max_macroblocks: None,
    }
}

/// Why the driver decodes none of an HEVC range extensions `stream`'s pictures into the surfaces
/// the VA crate's decoder lands them from, `None` where it decodes them: on the decoder among
/// `configs` of the profile of the stream's chroma format and depth (`range_extensions_decoders`),
/// of its render targets and its surfaces' FOURCC, within its sizes.
fn declines_range_extensions(configs: &[ConfigCapabilities], stream: &Stream) -> Option<String> {
    let (chroma, bits) = (stream.chroma_format_idc, stream.luma_bits);
    let decoders = range_extensions_decoders(chroma, bits);
    let Some(&first) = decoders.first() else {
        return Some(format!(
            "{NAME} decodes HEVC's range extensions of 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 \
             bits, not chroma_format_idc {chroma} at {bits}"
        ));
    };
    // The decoder takes the first of them whose surfaces the driver lists: P012 for a 4:2:0
    // stream of 8 or 10 bits where Main 12 makes no NV12 or P010 surfaces.
    let mut why = declines_on(configs, first, "HEVC", stream)?;
    for &decoder in &decoders[1..] {
        let next = declines_on(configs, decoder, "HEVC", stream)?;
        why = format!("{why}; {next}");
    }
    Some(why)
}

/// Why VA-API's decoders take none of a VP9 `stream`'s pictures, `None` where they take them.
/// Profile 0 at 8 bits and profile 2 at 10, 4:2:0, decode where the driver's VLD config of the
/// profile takes their render targets, surfaces and size (`Vp9Decoder::supports`). The rest of VP9's
/// formats, profile 2 at 12 bits and profiles 1 and 3 at 4:2:2 and 4:4:4, decode where the
/// driver's decoder among `configs` of the stream's profile makes the render targets and the
/// surfaces of its chroma format and depth (`vp9_decoder`), within its sizes, as HEVC's range
/// extensions do ([`declines_on`]), and land as theirs.
fn declines_vp9(
    display: &Display,
    configs: &[ConfigCapabilities],
    stream: &Stream,
) -> Option<String> {
    let (profile, bits) = (stream.profile, stream.luma_bits);
    if stream.chroma_format_idc == 1 && matches!((profile, bits), (0, 8) | (2, 10)) {
        let size = (stream.width, stream.height);
        return Vp9Decoder::supports(display, profile, bits, Chroma::Yuv420, size)
            .err()
            .map(|error| format!("{NAME}: {error}"));
    }
    declines_vp9_formats(configs, stream)
}

/// [`declines_vp9`] of a stream of the formats past profile 0 and profile 2 at 10 bits, by the
/// driver's answers in `configs` alone.
fn declines_vp9_formats(configs: &[ConfigCapabilities], stream: &Stream) -> Option<String> {
    let (profile, bits) = (stream.profile, stream.luma_bits);
    let Some(chroma) = Chroma::of_idc(stream.chroma_format_idc) else {
        return Some(format!(
            "{NAME} decodes VP9 at 4:2:0, 4:2:2 and 4:4:4, not chroma_format_idc {}",
            stream.chroma_format_idc
        ));
    };
    let Some(decoder) = vp9_decoder(profile, chroma, bits) else {
        return Some(format!(
            "{NAME} decodes no VP9 profile {profile} in {chroma:?} at {bits} bits"
        ));
    };
    declines_on(configs, decoder, "VP9", stream)
}

/// Why the driver decodes none of `stream`'s pictures on its decoder among `configs` of
/// `profile`, `None` where it does: the decoder makes `rt_format` render targets and surfaces of
/// `fourcc`, the ones the VA crate's decoder lands the stream's pictures from, within its sizes.
/// `codec` names the codec where va.h names no profile.
fn declines_on(
    configs: &[ConfigCapabilities],
    (profile, rt_format, fourcc): (Profile, u32, Fourcc),
    codec: &str,
    stream: &Stream,
) -> Option<String> {
    let name = profile.name().unwrap_or(codec);
    let Some(config) = configs.iter().find(|config| config.profile == profile) else {
        return Some(format!("{NAME}: the driver has no {name} decoder"));
    };
    if config
        .rt_formats
        .is_some_and(|formats| formats & rt_format == 0)
    {
        return Some(format!(
            "{NAME}: the driver's {name} decoder has no {} render targets",
            rt_format_names(rt_format).join(", ")
        ));
    }
    let surfaces = match &config.surfaces {
        Ok(surfaces) => surfaces,
        Err(error) => {
            return Some(format!("{NAME}: the {name} decoder's surfaces: {error}"));
        }
    };
    if !surfaces.pixel_formats.contains(&fourcc) {
        let formats: Vec<String> = (surfaces.pixel_formats.iter())
            .map(ToString::to_string)
            .collect();
        return Some(format!(
            "{NAME}'s {name} decoder writes [{}], not {fourcc}",
            formats.join(", ")
        ));
    }
    sizes_of(config, Some(surfaces)).declines(
        &format!("{NAME} decodes {name}"),
        stream.width,
        stream.height,
    )
}

/// The caps of H.264, HEVC and VP9 decode the driver's answers give (module doc); an entry for
/// each codec of which it lists a profile it decodes.
pub(crate) fn caps_of(caps: &Capabilities) -> Vec<RgfxVideoCodecCaps> {
    (h264_caps(caps).into_iter())
        .chain(hevc_caps(caps))
        .chain(vp9_caps(caps))
        .collect()
}

/// `profile`'s VLD config where the driver lists one that decodes `rt_format` (or names no
/// formats at all).
fn vld(caps: &Capabilities, profile: Profile, rt_format: u32) -> Option<&ConfigCapabilities> {
    (caps.find(profile, Entrypoint::VLD)).filter(|config| {
        config
            .rt_formats
            .is_none_or(|formats| formats & rt_format != 0)
    })
}

/// An entry of `codec` decode at the least of `configs`' limits: the largest picture each config,
/// else its surfaces, gives, and the smallest its surfaces give ([`MIN_SIZE`] where they give
/// none); `None` where no config gives a largest picture.
fn decode_caps(codec: u32, configs: &[&ConfigCapabilities]) -> Option<RgfxVideoCodecCaps> {
    let mut caps = RgfxVideoCodecCaps {
        codec,
        direction: RGFX_VIDEO_DECODE,
        min_size: [MIN_SIZE; 2],
        max_size: [u32::MAX; 2],
        bitstream_alignment: 1,
        ..RgfxVideoCodecCaps::default()
    };
    let mut sized = false;
    for config in configs {
        let surfaces = config.surfaces.as_ref().ok();
        let max_width = config.max_width.or(surfaces.and_then(|s| s.max_width));
        let max_height = config.max_height.or(surfaces.and_then(|s| s.max_height));
        if let (Some(width), Some(height)) = (max_width, max_height) {
            caps.max_size = [caps.max_size[0].min(width), caps.max_size[1].min(height)];
            sized = true;
        }
        let min = |of: Option<u32>| of.unwrap_or(MIN_SIZE).max(1);
        caps.min_size[0] = caps.min_size[0].max(min(surfaces.and_then(|s| s.min_width)));
        caps.min_size[1] = caps.min_size[1].max(min(surfaces.and_then(|s| s.min_height)));
    }
    sized.then_some(caps)
}

/// H.264 decode ([`h264_entry`]): Baseline where a config of ConstrainedBaseline, Main or High
/// decodes 4:2:0, as the decoder runs a Baseline stream on the first of those the driver has; Main
/// on Main or High; High on High. NV12 out. The largest size is the driver's, but where it holds a
/// picture of more than `H264_MAX_MACROBLOCKS`, which the decoder refuses, it is at most
/// `H264_WIDEST` wide and as tall as the bound leaves at that width: radeonsi's 4096x4096 and
/// iHD's 8192x8192 are answered as 4096x4080, which holds 3840x2160 and 4096x2160.
fn h264_caps(caps: &Capabilities) -> Option<RgfxVideoCodecCaps> {
    let of = |profile| vld(caps, profile, RT_YUV420);
    let (baseline, main, high) = (
        of(Profile::H264_CONSTRAINED_BASELINE),
        of(Profile::H264_MAIN),
        of(Profile::H264_HIGH),
    );
    let configs: Vec<&ConfigCapabilities> = [baseline, main, high].into_iter().flatten().collect();
    let mut entry = decode_caps(RGFX_VIDEO_CODEC_H264, &configs)?;
    let [width, height] = entry.max_size;
    let macroblocks = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    if macroblocks > u64::from(H264_MAX_MACROBLOCKS) {
        let width = width.min(H264_WIDEST);
        let height = height.min(H264_MAX_MACROBLOCKS / width.div_ceil(16) * 16);
        entry.max_size = [width, height];
    }
    let main = main.is_some() || high.is_some();
    Some(h264_entry(entry, main, high.is_some()))
}

/// HEVC decode ([`hevc_entry`]): Main where its config decodes 8-bit 4:2:0, into NV12, and Main 10
/// where its config decodes 10-bit 4:2:0, into P010.
fn hevc_caps(caps: &Capabilities) -> Option<RgfxVideoCodecCaps> {
    let main = vld(caps, Profile::HEVC_MAIN, RT_YUV420);
    let main10 = vld(caps, Profile::HEVC_MAIN10, RT_YUV420_10);
    let configs: Vec<&ConfigCapabilities> = [main, main10].into_iter().flatten().collect();
    let entry = decode_caps(RGFX_VIDEO_CODEC_HEVC, &configs)?;
    Some(hevc_entry(entry, main.is_some(), main10.is_some()))
}

/// VP9 decode ([`vp9_entry`]): profile 0 where its config decodes 8-bit 4:2:0, and profile 2 where
/// its config decodes 10-bit 4:2:0.
fn vp9_caps(caps: &Capabilities) -> Option<RgfxVideoCodecCaps> {
    let zero = vld(caps, Profile::VP9_PROFILE0, RT_YUV420);
    let two = vld(caps, Profile::VP9_PROFILE2, RT_YUV420_10);
    let configs: Vec<&ConfigCapabilities> = [zero, two].into_iter().flatten().collect();
    let entry = decode_caps(RGFX_VIDEO_CODEC_VP9, &configs)?;
    Some(vp9_entry(entry, zero.is_some(), two.is_some()))
}

/// The bytes of the cache the open makes to learn whether the platform makes caches of dma-bufs:
/// a 4K NV12 picture's.
#[cfg(unix)]
const PROBE_BYTES: u64 = 3840 * 2160 * 3 / 2;

/// The most device caches whose memory is kept exported at once: a few decoders' output pools.
#[cfg(unix)]
const MOST_CACHES: usize = 64;

/// What writes the video's pictures into their outputs' device caches through the caches' memory
/// (module doc), by decodes into them or the driver's video processing: the driver's check's
/// answers, and each cache's memory as a dma-buf, by the cache's identity, while the cache lives.
#[cfg(unix)]
struct CacheTargets<P: Platform> {
    display: Display,
    checks: TargetChecks,
    memories: DeviceImports<CacheMemory<P>>,
}

/// A device cache's memory, exported as a dma-buf, and the last target imported over it.
#[cfg(unix)]
struct CacheMemory<P: Platform> {
    dma_buf: OwnedFd,
    /// The allocation's bytes, and the cache's first byte in it.
    size: u64,
    offset: u64,
    /// The cache's buffer, or its surface's memory where its planes land there, which every
    /// import of its memory holds.
    cache: CacheOf<P>,
    /// The last target imported over it, at its planes, handed again while no decoder holds it.
    last: Mutex<Option<(Target, [TargetPlane; 2])>>,
}

/// The memory an output's planes lie in, in a device cache made a dma-buf for the video: the
/// cache's buffer, or the cache's surface where they land there ([`OutputPlane::surface`]).
#[cfg(unix)]
enum CacheOf<P: Platform> {
    Buffer(P::Buffer),
    Surface(Arc<dyn SurfaceMemory>),
}

#[cfg(unix)]
impl<P: Platform> CacheOf<P> {
    /// The memory `plane` lies in.
    fn of(plane: &OutputPlane<P>) -> Self {
        match &plane.surface {
            Some(target) => Self::Surface(Arc::clone(&target.memory)),
            None => Self::Buffer(plane.buffer.clone_ref()),
        }
    }

    /// Another hold of the same memory.
    fn clone_ref(&self) -> Self {
        match self {
            Self::Buffer(buffer) => Self::Buffer(buffer.clone_ref()),
            Self::Surface(memory) => Self::Surface(Arc::clone(memory)),
        }
    }

    /// The memory as a new dma-buf; `Err` says why not.
    fn export(&self) -> Result<ExportedMemory, String> {
        match self {
            Self::Buffer(buffer) => buffer.export_dma_buf(),
            Self::Surface(memory) => memory.export(),
        }
    }
}

/// How the arm writes pictures into device caches made dma-bufs, as the driver's checks let it
/// ([`cache_writes`]).
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheWrites {
    /// A picture of a codec and format the driver's decode check passed is decoded into its
    /// cache, and the others are written there by its video processing where its import check
    /// passed their format.
    Decodes,
    /// The driver's video processing alone writes pictures into caches: its import check passed
    /// a format, and its decode check none, as on a driver whose decodes write their render
    /// target tiled whatever the import says (iHD, `docs/video/bugs.md`, U30).
    VideoProcessing,
}

/// What the driver's checks let the arm write into device caches made dma-bufs: `checks`, the
/// answers of its check of decodes into targets, and `writes`, its import check's. `Err` with
/// both checks' answers where neither passed anything: no cache is then made a dma-buf for the
/// video.
#[cfg(unix)]
fn cache_writes(checks: &TargetChecks, writes: &ImportWrites) -> Result<CacheWrites, String> {
    if [TargetCodec::H264, TargetCodec::Hevc]
        .into_iter()
        .any(|codec| checks.passed_any(codec))
    {
        return Ok(CacheWrites::Decodes);
    }
    match (writes.nv12(), writes.p010()) {
        (Err(nv12), Err(p010)) => Err(format!(
            "the driver's check: {}; and its video processing writes no import: NV12: {nv12}; \
             P010: {p010}",
            checks.summary()
        )),
        _ => Ok(CacheWrites::VideoProcessing),
    }
}

#[cfg(unix)]
impl<P: Platform> CacheTargets<P> {
    /// Where `device`'s platform makes caches of dma-bufs, as a cache of a 4K picture's bytes made
    /// so and exported shows, the answers of the driver's check (kept in `checks` where given),
    /// where it or the import check (`writes`) passed anything ([`cache_writes`]); `None`
    /// otherwise, logged at `info` with why.
    fn new(
        device: &P::Device,
        display: &Display,
        runtime: &Arc<dyn Runtime>,
        checks: Option<&Path>,
        writes: &ImportWrites,
    ) -> Option<Self> {
        let declined = |why: &str| {
            log::info!(
                "hardware video: {NAME}: no device cache is made a dma-buf for the video: {why}"
            );
            None
        };
        let probe = match exportable::<P>(device, PROBE_BYTES, None, SurfaceHandle::DmaBuf) {
            Ok(buffer) => buffer,
            Err(why) => return declined(&why),
        };
        if let Err(why) = probe.export_dma_buf() {
            return declined(&format!("a cache's dma-buf: {why}"));
        }
        drop(probe);
        let checks = TargetChecks::of(display, checks);
        match cache_writes(&checks, writes) {
            Err(why) => return declined(&why),
            Ok(CacheWrites::Decodes) => log::info!(
                "hardware video: {NAME}: pictures are decoded into device caches where the driver's \
                 check passed: {}",
                checks.summary()
            ),
            Ok(CacheWrites::VideoProcessing) => log::info!(
                "hardware video: {NAME}: pictures are written into device caches by the driver's \
                 video processing, none decoded there: the driver's check: {}",
                checks.summary()
            ),
        }
        Some(Self {
            display: display.clone_ref(),
            checks,
            memories: DeviceImports::new(runtime, "VA-API's device caches", MOST_CACHES),
        })
    }

    /// Whether the driver's check of decodes into targets passed a format of `codec`.
    fn decodes(&self, codec: TargetCodec) -> bool {
        self.checks.passed_any(codec)
    }

    /// What gives a decode of `codec` into `output` its picture's target: `None` where the
    /// driver's check passed none of the codec's formats, and where the output's planes do not both
    /// lie in one device cache made for the host's video ([`OutputPlane::cache`]). Each reason a
    /// picture's target is not given then is logged once a process, but the check's, which the open
    /// logged, and the picture's role is counted in `roles`.
    fn target_for(
        self: &Arc<Self>,
        codec: TargetCodec,
        output: &DecodeOutput<P>,
        roles: &Arc<RoleCounts>,
    ) -> Option<TargetFor> {
        if !self.decodes(codec) {
            return None;
        }
        let (luma, chroma) = (&output.luma, &output.chroma);
        let (Some(cache), Some(other)) = (&luma.cache, &chroma.cache) else {
            return None;
        };
        if cache.key() != other.key() {
            outside_its_cache("the output's planes lie in two device caches");
            return None;
        }
        let planes = [
            (Room::of(luma), luma.offset, luma.rows_held),
            (Room::of(chroma), chroma.offset, chroma.rows_held),
        ];
        let (targets, cache, buffer, roles) = (
            Arc::clone(self),
            cache.clone(),
            CacheOf::of(luma),
            Arc::clone(roles),
        );
        Some(Box::new(move |shape, role| {
            let made = targets.target(codec, shape, &cache, &buffer, planes);
            roles.count(role, made.is_ok());
            made.map_err(|why| outside_its_cache(&why)).ok()
        }))
    }

    /// The target of a picture of `shape` and `codec` in the cache `cache` (its memory `buffer`,
    /// the cache's buffer or its surface's), whose planes lie at `planes` (each its room, first
    /// byte and rows held); `Err` says why there is none.
    fn target(
        &self,
        codec: TargetCodec,
        shape: TargetShape,
        cache: &MemoryIdentity,
        buffer: &CacheOf<P>,
        planes: [(Room, u64, u64); 2],
    ) -> Result<Target, String> {
        (self.checks.passed(codec, shape.format)).map_err(|why| {
            format!(
                "the driver's check of {codec:?} into {:?}: {why}",
                shape.format
            )
        })?;
        takes_coded(
            planes.map(|(room, _, rows_held)| (room, rows_held)),
            shape.coded,
            shape.format.bytes_per_sample(),
        )?;
        let memory = self.memory(cache, buffer)?;
        let laid = planes.map(|(room, offset, _)| TargetPlane {
            offset: memory.offset + offset,
            bytes_per_row: room.bytes_per_row,
        });
        if let Some(off) = (laid.iter())
            .find(|p| p.offset % TARGET_ALIGNMENT != 0 || p.bytes_per_row % TARGET_ALIGNMENT != 0)
        {
            return Err(format!(
                "a plane at byte {} of the cache's memory, rows of {}, not on {TARGET_ALIGNMENT}",
                off.offset, off.bytes_per_row
            ));
        }
        let mut last = memory.last.lock();
        if let Some((target, at)) = &*last
            && !target.is_held()
            && target.shape() == shape
            && *at == laid
        {
            return Ok(target.clone());
        }
        let target = Target::import(
            &self.display,
            memory.dma_buf.as_fd(),
            memory.size,
            shape,
            laid,
            Box::new(memory.cache.clone_ref()),
        )
        .map_err(|e| format!("the import of the cache's memory: {e}"))?;
        *last = Some((target.clone(), laid));
        Ok(target)
    }

    /// The memory of the cache `cache` (`buffer`, the cache's buffer or its surface's), exported
    /// as a dma-buf once while the cache lives; `Err` says why not.
    fn memory(
        &self,
        cache: &MemoryIdentity,
        buffer: &CacheOf<P>,
    ) -> Result<Arc<CacheMemory<P>>, String> {
        self.memories.get_or_make(
            cache,
            0,
            || {
                let exported = buffer.export()?;
                Ok(CacheMemory {
                    dma_buf: exported.fd,
                    size: exported.allocation_size,
                    offset: exported.offset,
                    cache: buffer.clone_ref(),
                    last: Mutex::new(None),
                })
            },
            || "the cache went".to_owned(),
        )
    }

    /// Where the driver's video processing writes a picture of `bit_depth` in its output's device
    /// cache (the module doc's first way a picture lands): the layout of the output's planes in the
    /// cache, the rows each holds below its crop among them where `coded` ([`Place::coded`]), and
    /// the cache's memory as a dma-buf, where both planes lie in one cache made a dma-buf for the
    /// video; `Err` with why not.
    fn in_cache(
        &self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        bit_depth: u32,
        coded: bool,
    ) -> Result<(SurfaceLayout, CacheBytes<P>), String> {
        let (Some(cache), Some(other)) = (&luma.cache, &chroma.cache) else {
            return Err("an output in a device cache not made a dma-buf".to_owned());
        };
        if cache.key() != other.key() {
            return Err("an output whose planes lie in two device caches".to_owned());
        }
        let place = |plane| match coded {
            true => Place::of(plane).coded(),
            false => Place::of(plane),
        };
        let layout = in_place_layout(place(luma), place(chroma), bit_depth)?;
        let memory = self.memory(cache, &CacheOf::of(luma))?;
        Ok((
            layout,
            CacheBytes {
                memory,
                identity: cache.clone(),
            },
        ))
    }
}

/// A device cache's bytes as the driver's video processing writes them
/// ([`CacheTargets::in_cache`]): its memory's dma-buf, from the cache's first byte, by the cache's
/// identity, so that an import of it goes as the cache does.
#[cfg(unix)]
struct CacheBytes<P: Platform> {
    memory: Arc<CacheMemory<P>>,
    identity: MemoryIdentity,
}

/// A new Private buffer of `length` bytes on `device` in a dma-buf, and that dma-buf, in which
/// the buffer begins where the driver takes a picture ([`TARGET_ALIGNMENT`]); `Err` says why not.
#[cfg(unix)]
fn dma_buf_buffer<P: Platform>(
    device: &P::Device,
    length: u64,
) -> Result<(P::Buffer, ExportedMemory), String> {
    let buffer = exportable::<P>(device, length, Some(0), SurfaceHandle::DmaBuf)?;
    let exported = buffer.export_dma_buf()?;
    if exported.offset % TARGET_ALIGNMENT != 0 {
        return Err(format!(
            "a buffer at byte {} of its dma-buf, not on {TARGET_ALIGNMENT}",
            exported.offset
        ));
    }
    Ok((buffer, exported))
}

/// A new scratch for a picture the driver's video processing writes: a Private buffer of `length`
/// bytes in a dma-buf on `device`, `zero` having filled it with zeros, its memory as the driver
/// writes it, and the life of that memory's identity. The inner `Err` says why the platform refused
/// its zeros, for the next picture's ask to make one again; the outer why none is made.
#[cfg(unix)]
#[expect(clippy::type_complexity, reason = "the scratch, and its two refusals")]
fn dma_buf_scratch<P: Platform>(
    device: &P::Device,
    length: u64,
    zero: impl FnOnce(&P::Buffer) -> Result<(), Unblitted>,
) -> Result<Result<(P::Buffer, CacheBytes<P>, MemoryLife), String>, String> {
    let (buffer, exported) = dma_buf_buffer::<P>(device, length)?;
    match zero(&buffer) {
        Ok(()) => {}
        Err(Unblitted::Refused(why)) => return Ok(Err(format!("the scratch's {why}"))),
        Err(why) => return Err(format!("the scratch's {why}")),
    }
    let life = MemoryLife::new();
    let bytes = CacheBytes {
        memory: Arc::new(CacheMemory {
            dma_buf: exported.fd,
            size: exported.allocation_size,
            offset: exported.offset,
            cache: CacheOf::Buffer(buffer.clone_ref()),
            last: Mutex::new(None),
        }),
        identity: life.identity(),
    };
    Ok(Ok((buffer, bytes, life)))
}

#[cfg(unix)]
impl<P: Platform> DeviceMemory for CacheBytes<P> {
    fn identity(&self) -> MemoryIdentity {
        self.identity.clone()
    }

    fn length(&self) -> usize {
        let bytes = self.memory.size.saturating_sub(self.memory.offset);
        usize::try_from(bytes).unwrap_or(usize::MAX)
    }

    /// The cache's whole memory, every range at its own byte of it: one dma-buf holds the cache.
    fn dma_buf_of(&self, ranges: &[(usize, usize)]) -> Result<SurfaceDmaBuf, DmaBufError> {
        let fd = (self.memory.dma_buf.try_clone())
            .map_err(|e| DmaBufError::Refused(format!("the cache's dma-buf: {e}")))?;
        let offsets = (ranges.iter())
            .map(|&(start, _)| self.memory.offset.saturating_add(start.to_u64()))
            .collect();
        Ok(SurfaceDmaBuf {
            fd,
            size: self.memory.size,
            offsets,
        })
    }

    fn pinnable_view(&self) -> Result<HostView, SurfaceError> {
        self.host_view()
    }
}

/// On Windows, which makes no dma-buf, nothing decodes into a device cache or writes one in place:
/// none is made ([`CacheTargets::new`] answers `None`), and `target_for` is never called.
#[cfg(windows)]
struct CacheTargets<P: Platform> {
    never: std::convert::Infallible,
    _platform: std::marker::PhantomData<fn() -> P>,
}

#[cfg(windows)]
impl<P: Platform> CacheTargets<P> {
    /// `None`: Windows makes no dma-buf of a device cache.
    fn new(
        _device: &P::Device,
        _display: &Display,
        _runtime: &Arc<dyn Runtime>,
        _checks: Option<&Path>,
        _writes: &ImportWrites,
    ) -> Option<Self> {
        log::info!(
            "hardware video: {NAME}: no device cache is made a dma-buf for the video: this host \
             makes no dma-buf"
        );
        None
    }

    fn decodes(&self, _codec: TargetCodec) -> bool {
        match self.never {}
    }

    fn target_for(
        self: &Arc<Self>,
        _codec: TargetCodec,
        _output: &DecodeOutput<P>,
        _roles: &Arc<RoleCounts>,
    ) -> Option<TargetFor> {
        match self.never {}
    }
}

/// A decode session's counts of the pictures it asked a device cache for, by role (module doc),
/// and of those decoded into theirs, logged at its end where it asked any.
#[derive(Debug, Default)]
struct RoleCounts {
    references: AsksOfCaches,
    non_references: AsksOfCaches,
}

/// The pictures of one role asked a cache for, and those of them decoded into it.
#[derive(Debug, Default)]
struct AsksOfCaches {
    asked: AtomicU64,
    decoded: AtomicU64,
}

impl RoleCounts {
    /// Counts a picture of `role` asked a cache for, and whether it is `decoded` into it.
    #[cfg(unix)]
    fn count(&self, role: PictureRole, decoded: bool) {
        let counts = match role {
            PictureRole::NonReference => &self.non_references,
            PictureRole::Reference => &self.references,
        };
        counts.asked.fetch_add(1, Ordering::Relaxed);
        counts
            .decoded
            .fetch_add(u64::from(decoded), Ordering::Relaxed);
    }

    /// The line a session logs at its end, where it asked a cache for any picture.
    fn line(&self) -> Option<String> {
        let [references, non_references] = [&self.references, &self.non_references].map(|counts| {
            (
                counts.asked.load(Ordering::Relaxed),
                counts.decoded.load(Ordering::Relaxed),
            )
        });
        (references.0 > 0 || non_references.0 > 0).then(|| {
            format!(
                "hardware video: {NAME}: a session's pictures for device caches: {} references, \
                 {} decoded into them, and {} non-references, {} decoded into them",
                references.0, references.1, non_references.0, non_references.1
            )
        })
    }
}

/// Logs why a picture was not decoded into its cache, at info once per process (`kind`).
#[cfg(unix)]
fn outside_its_cache(why: &str) {
    log::info!(
        kind:% = why;
        "hardware video: {NAME}: a picture not decoded into its device cache: {why}"
    );
}

/// A stream's decoder: VP9's VideoToolbox's alone (`VaGuestDecoder`), as no session of the
/// device takes VP9.
enum Codec {
    H264(H264Decoder),
    Hevc(HevcDecoder),
    /// AV1's, which VideoToolbox's decoders alone make, its frames decoded into no cache; boxed,
    /// as its eight slots' state is far larger than the other decoders.
    Av1(Box<Av1Decoder>),
    Vp9(Vp9Decoder),
}

/// A stream's decoder, handed its access units in decode order.
struct VaStream {
    codec: Codec,
    /// The id the next access unit is tagged with.
    next_id: u64,
}

impl VaStream {
    fn new(codec: Codec) -> Self {
        Self { codec, next_id: 0 }
    }

    /// The frames of `au`, its picture decoded into a target `target_for` gives where given.
    fn frames(
        &mut self,
        au: &[u8],
        target_for: Option<TargetFor>,
    ) -> Result<Vec<Frame>, reims_vgpu_video::vaapi::Error> {
        let id = self.next_id;
        self.next_id += 1;
        match &mut self.codec {
            Codec::H264(decoder) => decoder.decode_into(au, id, target_for),
            Codec::Hevc(decoder) => decoder.decode_into(au, id, target_for),
            Codec::Av1(decoder) => decoder.decode(au, id),
            Codec::Vp9(decoder) => decoder.decode(au, id),
        }
    }

    /// Lets go of the frames an AV1 or VP9 stream's next ones may predict from.
    fn forget_pictures(&mut self) {
        match &mut self.codec {
            // Each of theirs names what it predicts from.
            Codec::H264(_) | Codec::Hevc(_) => {}
            Codec::Av1(decoder) => decoder.reset(),
            Codec::Vp9(decoder) => decoder.reset(),
        }
    }

    /// The codec its pictures are decoded into device caches as, where they are.
    fn target_codec(&self) -> Option<TargetCodec> {
        match self.codec {
            Codec::H264(_) => Some(TargetCodec::H264),
            Codec::Hevc(_) => Some(TargetCodec::Hevc),
            Codec::Av1(_) | Codec::Vp9(_) => None,
        }
    }

    /// The picture the last access unit started, of the codecs a session of the device decodes.
    fn last_picture(&self) -> Option<PictureStart> {
        match &self.codec {
            Codec::H264(decoder) => decoder.last_picture(),
            Codec::Hevc(decoder) => decoder.last_picture(),
            Codec::Av1(_) | Codec::Vp9(_) => None,
        }
    }
}

/// `Err`, saying so, where parameter sets answered pictures, `frames`.
fn no_picture(frames: &[Frame]) -> Result<(), String> {
    match frames.len() {
        0 => Ok(()),
        n => Err(format!("parameter sets answered {n} pictures")),
    }
}

/// An access unit's picture, of the `frames` it answered, or none; `Err`, saying so, where it
/// answered several.
fn one_picture(mut frames: Vec<Frame>) -> Result<Option<Frame>, String> {
    match frames.len() {
        0 | 1 => Ok(frames.pop()),
        n => Err(format!("an access unit answered {n} pictures")),
    }
}

/// What a session sees of `error`, an access unit's: one of the stream's pictures that does not
/// decode ([`picture_error`]), or an error that ends its command buffer.
fn session_error(error: reims_vgpu_video::vaapi::Error) -> BackendError {
    if error.is_picture_error() {
        picture_error(error)
    } else {
        error.into()
    }
}

/// A session's decoder, and what its pictures land through.
struct VaDecoder<P: Platform> {
    stream: VaStream,
    imports: Arc<GuestWrites>,
    /// The session's GPU copies of its pictures, or why it has none.
    copier: SessionCopier<P>,
    /// What decodes its pictures straight into their caches, where the video does.
    targets: Option<Arc<CacheTargets<P>>>,
    /// The roles of the pictures it asked a cache for.
    roles: Arc<RoleCounts>,
}

impl<P: Platform> Drop for VaDecoder<P> {
    fn drop(&mut self) {
        if let Some(line) = self.roles.line() {
            log::info!("{line}");
        }
    }
}

impl<P: Platform> HostDecoder<P> for VaDecoder<P> {
    fn parameter_sets(&mut self, sets: &[u8]) -> Result<(), BackendError> {
        no_picture(&self.stream.frames(sets, None)?)?;
        Ok(())
    }

    fn decode(
        &mut self,
        au: &[u8],
        output: &DecodeOutput<P>,
    ) -> Result<Option<Box<dyn HostPicture<P>>>, BackendError> {
        let target_for = (self.targets.as_ref())
            .zip(self.stream.target_codec())
            .and_then(|(targets, codec)| targets.target_for(codec, output, &self.roles));
        let frames = (self.stream.frames(au, target_for)).map_err(session_error)?;
        let Some(frame) = one_picture(frames)? else {
            return Ok(None);
        };
        Ok(Some(Box::new(VaPicture {
            frame,
            imports: Arc::clone(&self.imports),
            copier: self.copier.clone(),
            targets: self.targets.clone(),
        })))
    }

    fn passes(&self) -> bool {
        true
    }

    /// The first picture of an access unit that answered several, which [`Self::decode`] refuses.
    fn pass(&mut self, au: &[u8]) -> Result<Option<Box<dyn PassedPicture>>, BackendError> {
        let frames = (self.stream.frames(au, None)).map_err(session_error)?;
        let frame = frames.into_iter().next();
        Ok(frame.map(|frame| Box::new(VaPassed(frame)) as Box<dyn PassedPicture>))
    }

    /// Where the driver's check of decodes into targets passed a format of its codec.
    fn decodes_into_outputs(&self) -> bool {
        (self.targets.as_ref())
            .zip(self.stream.target_codec())
            .is_some_and(|(targets, codec)| targets.decodes(codec))
    }

    /// A picture holds its decode surface until it lands, and the decoder's pool makes one more
    /// where none is free, as many as [`SPARE_FRAMES`] beyond its own.
    fn most_unlanded(&self) -> usize {
        SPARE_FRAMES
    }

    fn last_picture(&self) -> Option<PictureStart> {
        self.stream.last_picture()
    }
}

/// A decoder of VideoToolbox's paravirtual path ([`GuestDecoder`]), whose pictures land in the
/// surface the guest lent: written there by the driver's video processing where its import check
/// takes the surface's layout and memory (the module doc's first way, `Frame::write_to_guest`),
/// a 4:4:4 one by the runtime device's GPU where the check passed XYUV (`xyuv`); a 4:2:0 one the
/// driver declined to write there, by the session's GPU copier (`gpu_copy`) from a scratch the
/// driver writes, through a buffer over the surface's pages made at its first such picture
/// ([`GuestOutput::buffer_on_ask`]), on Linux, as an x86-64 guest's picture lands in a device
/// cache the driver declined (the module doc's second way); else read back and copied by the CPU
/// into the surface's pages. Each picture copied by the GPU is counted
/// ([`vt::GPU_COPIED`](super::vt::GPU_COPIED)) and its driver's decline logged once a reason, and
/// so is each picture copied by the CPU ([`vt::CPU_COPIED`](super::vt::CPU_COPIED)), the
/// GPU's decline with the driver's.
struct VaGuestDecoder<P: Platform> {
    stream: VaStream,
    imports: Arc<GuestWrites>,
    /// Its GPU copies of the 4:2:0 pictures the driver declined to write in place, or why it has
    /// none.
    #[cfg(unix)]
    copier: Result<Box<dyn GpuCopier<P>>, String>,
    /// Its 4:4:4 pictures' way into their surfaces by the GPU (`xyuv::route`); `Err` says why
    /// there is none, or why it ended.
    #[cfg(unix)]
    gathers: Result<xyuv::XyuvGathers<P>, String>,
    #[cfg(windows)]
    _platform: std::marker::PhantomData<fn() -> P>,
}

impl<P: Platform> VaGuestDecoder<P> {
    /// Counts a picture copied by the CPU ([`vt::CPU_COPIED`](super::vt::CPU_COPIED)), and logs
    /// why, at info once per process (`kind`).
    fn copied_by_cpu(why: &str) {
        use super::vt::CPU_COPIED;
        reims_vgpu_vulkan::answer::count_kind(CPU_COPIED);
        log::info!(
            kind:% = why;
            "hardware video: {NAME}: a VideoToolbox picture copied by the CPU ({CPU_COPIED}; the \
             rest are counted): {why}"
        );
    }

    /// Logs, at info once per process (`kind`), why a picture the GPU copied (counted by the
    /// copier) was not written in place: the driver's decline.
    fn copied_by_gpu(why: &str) {
        log::info!(
            kind:% = why;
            "hardware video: {NAME}: a VideoToolbox picture copied by the GPU from a scratch ({}; \
             the rest are counted): {why}",
            super::vt::GPU_COPIED
        );
    }
}

impl<P: Platform> GuestDecoder<P> for VaGuestDecoder<P> {
    fn forget_pictures(&mut self) {
        self.stream.forget_pictures();
    }

    /// The decoded picture's crop narrows to a region, which then lands as a whole picture does.
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        au: &[u8],
        output: &GuestOutput<'_, P>,
        region: Option<[u32; 4]>,
    ) -> Result<Decoded, VideoError> {
        if !parameter_sets.is_empty() {
            let frames = (self.stream.frames(parameter_sets, None)).map_err(video_error)?;
            no_picture(&frames).map_err(VideoError::Malfunction)?;
        }
        if let Codec::Vp9(decoder) = &mut self.stream.codec {
            decoder.make_room_for((output.layout.width, output.layout.height));
        }
        let frames = self.stream.frames(au, None).map_err(video_error)?;
        let Some(mut frame) = one_picture(frames).map_err(VideoError::Malfunction)? else {
            return Ok(Decoded::Skipped);
        };
        if let Some([x, y, width, height]) = region {
            frame
                .crop_within(x, y, width, height)
                .map_err(video_error)?;
        }
        // The range extensions' 4:2:2 and 4:4:4 pictures are packed in one plane, which the CPU
        // splits into the surface's two planes, as the GPU does XYUV's where it takes them; a
        // 4:2:0 one's are NV12, P010 or P012, which land as they are. The surface is of the
        // picture's chroma format and depth (`paravirt`'s `Dpba` named it).
        let format = output.layout.pixel_format;
        let fits = PixelFormat::from_fourcc(format).is_some_and(|guest| {
            guest.chroma() == frame.chroma() && u32::from(guest.bit_depth()) == frame.bit_depth()
        });
        if !fits {
            return Err(VideoError::Unsupported(format!(
                "a {} picture for a '{format}' surface",
                frame.surface_format_name()
            )));
        }
        let declined = if frame.is_xyuv() {
            match self.gather(&frame, output)? {
                Ok(()) => return Ok(Decoded::Landed(LandedBy::Gpu)),
                Err(why) => format!("a 4:4:4 picture's XYUV samples into two planes: {why}"),
            }
        } else if frame.is_packed() {
            format!(
                "a picture's packed {} samples into two planes",
                frame.surface_format_name()
            )
        } else {
            let in_place = match GuestTarget::new(&output.layout, output.memory) {
                Ok(target) => match frame.write_to_guest(&target, &self.imports) {
                    Ok(DeviceWrite::Written) => return Ok(Decoded::Landed(LandedBy::Hardware)),
                    Ok(DeviceWrite::Declined(why)) => why,
                    Err(error) => return Err(video_error(error)),
                },
                Err(why) => why,
            };
            match self.copy_by_gpu(&frame, output)? {
                Ok(()) => {
                    Self::copied_by_gpu(&in_place);
                    return Ok(Decoded::Landed(LandedBy::Gpu));
                }
                Err(why) => format!("{in_place}; and the GPU's copy: {why}"),
            }
        };
        Self::copied_by_cpu(&declined);
        let [luma, chroma] = (GuestTarget::of_copies(&output.layout, output.memory))
            .map_err(VideoError::Unsupported)?
            .planes();
        let back = frame.read_back().map_err(video_error)?;
        let view = surface_view(output.memory)?;
        let length = output.memory.length();
        // SAFETY: the view's `size` bytes from `first` are the host's mapping of the surface's
        // pages, which `view.hold` keeps mapped until it drops after the copy, and the surface's
        // `length` bytes from `offset` lie inside them ([`surface_view`]); the guest's kext holds
        // the surface lent, its pages wired, until the host's `rels`, sent once this returns.
        let surface =
            unsafe { std::slice::from_raw_parts_mut(view.first.as_ptr().add(view.offset), length) };
        // Luma's rows end before chroma's begin, and chroma's inside the surface (`of_copies`).
        let (before, uv) = surface.split_at_mut(chroma.offset);
        let rows = |bytes, plane: device_memory::TargetPlane| PlaneRows {
            bytes,
            bytes_per_row: plane.bytes_per_row,
            rows: plane.rows.to_usize(),
            row_bytes: plane.row_bytes,
        };
        let (y, uv) = (rows(&mut before[luma.offset..], luma), rows(uv, chroma));
        if frame.is_packed() {
            back.copy_packed_into(y, uv).map_err(video_error)?;
            reims_vgpu_vulkan::answer::count_kind(CONVERTED_CODE);
        } else {
            back.copy_into(y, uv).map_err(video_error)?;
            if frame.copy_converts() {
                reims_vgpu_vulkan::answer::count_kind(CONVERTED_CODE);
            }
        }
        drop(view);
        Ok(Decoded::Landed(LandedBy::Cpu))
    }

    /// Where the display's import check passed XYUV, and the route has not ended (`xyuv`).
    #[cfg(unix)]
    fn lands_4_4_4_by_gpu(&self) -> bool {
        (self.gathers.as_ref()).is_ok_and(xyuv::XyuvGathers::takes_pictures)
    }

    fn decodes_regions(&self) -> bool {
        true
    }
}

impl<P: Platform> VaGuestDecoder<P> {
    /// Copies `frame`, a 4:2:0 one the driver declined to write into `output`'s surface in
    /// place, into it by the session's GPU copier, through the buffer over the surface's pages,
    /// made now where the caller made none. The outer `Err` is the frame's, or a copy that failed
    /// once submitted; the inner says why it was not copied so, for the CPU's copy.
    #[cfg(unix)]
    fn copy_by_gpu(
        &mut self,
        frame: &Frame,
        output: &GuestOutput<'_, P>,
    ) -> Result<Result<(), String>, VideoError> {
        let copier = match &mut self.copier {
            Ok(copier) => copier,
            Err(why) => return Ok(Err(format!("none: {why}"))),
        };
        let surface = || match (output.buffer, output.buffer_on_ask) {
            (Some(buffer), _) => Ok(buffer),
            (None, Some(ask)) => ask(),
            (None, None) => Err("the session makes no buffer over the surface".to_owned()),
        };
        let layout = (&output.layout, output.memory.length().to_u64());
        match copier.copy_into_lent(frame, &self.imports, layout, &surface) {
            Ok(DeviceWrite::Written) => Ok(Ok(())),
            Ok(DeviceWrite::Declined(why)) => Ok(Err(why)),
            Err(error) => Err(VideoError::Malfunction(format!(
                "the GPU's copy of a picture into its surface: {error}"
            ))),
        }
    }

    /// On Windows, which makes no dma-buf of the driver's to write: the CPU copies each picture
    /// the driver's video processing declined.
    #[cfg(windows)]
    fn copy_by_gpu(
        &mut self,
        _frame: &Frame,
        _output: &GuestOutput<'_, P>,
    ) -> Result<Result<(), String>, VideoError> {
        Ok(Err("this host makes no dma-buf".to_owned()))
    }

    /// Writes `frame`, a 4:4:4 one, into `output`'s surface by the GPU (`xyuv`). The outer `Err`
    /// is the frame's, or a pass that failed once submitted (`xyuv::Gathered::Failed`); the inner
    /// says why it was not written so, for the CPU's split.
    #[cfg(unix)]
    fn gather(
        &mut self,
        frame: &Frame,
        output: &GuestOutput<'_, P>,
    ) -> Result<Result<(), String>, VideoError> {
        let route = match &mut self.gathers {
            Ok(route) => route,
            Err(why) => return Ok(Err(why.clone())),
        };
        let planes = match gather_target(&output.layout, output.memory) {
            Ok(target) => target.planes(),
            Err(why) => return Ok(Err(why)),
        };
        let gathered =
            (route.land(frame, &self.imports, &planes, output.buffer)).map_err(video_error)?;
        gathered.written().map_err(VideoError::Malfunction)
    }

    /// On Windows, which makes no dma-buf of the driver's to write: the CPU splits each picture.
    #[cfg(windows)]
    fn gather(
        &mut self,
        _frame: &Frame,
        _output: &GuestOutput<'_, P>,
    ) -> Result<Result<(), String>, VideoError> {
        Ok(Err("this host makes no dma-buf".to_owned()))
    }
}

/// The target the GPU's gather writes a 4:4:4 picture into (`xyuv`): `layout` over `memory`, each
/// plane bounded by its last row's samples ([`GuestTarget::of_copies`]), as the gather's kernel
/// writes each row's samples alone, in whole words its own bound keeps inside the surface
/// (`gather::gathers`). So a tile right of the surface's first column in its bottom row, whose
/// chroma's whole last row runs past the surface, is gathered as any picture.
#[cfg(unix)]
fn gather_target<'a>(
    layout: &SurfaceLayout,
    memory: &'a dyn DeviceMemory,
) -> Result<GuestTarget<'a>, String> {
    GuestTarget::of_copies(layout, memory)
}

/// How the driver's work that `error` failed ended: stopped, for every error but a stall, whose
/// work past its deadline may still write (the VA crate's `wait`), what the landing's thread kept
/// of it from `since` on.
#[cfg(unix)]
fn work_ended(error: &reims_vgpu_video::vaapi::Error, since: KeptMark) -> Failed {
    match error {
        reims_vgpu_video::vaapi::Error::Stalled(_) => Failed::Stalled(since),
        _ => Failed::Stopped,
    }
}

/// What a VideoToolbox decoder sees of `error`: a picture that predicts from a reference the
/// decoder does not hold, of any codec (and in an HEVC stream one after a picture that did not
/// decode, before the next IRAP picture), as a missing reference; a leading picture the stream's
/// random access skips as skipped; any other stream that does not decode as bad data; one the
/// driver cannot decode as unsupported; and the rest as the decoder's malfunction.
fn video_error(error: reims_vgpu_video::vaapi::Error) -> VideoError {
    use reims_vgpu_video::codec::{av1, h264, hevc, vp9};
    use reims_vgpu_video::vaapi::Error;
    match error {
        Error::Bitstream(h264::Error::MissingReference)
        | Error::HevcBitstream(hevc::Error::MissingReference | hevc::Error::Unrecovered)
        | Error::Vp9Bitstream(vp9::Error::MissingReference)
        | Error::Av1Bitstream(av1::Error::MissingReference) => {
            VideoError::MissingReference(error.to_string())
        }
        Error::HevcBitstream(hevc::Error::SkippedLeadingPicture) => {
            VideoError::SkippedLeadingPicture(error.to_string())
        }
        Error::Bitstream(_)
        | Error::HevcBitstream(_)
        | Error::Vp9Bitstream(_)
        | Error::Av1Bitstream(_) => VideoError::BadData(error.to_string()),
        Error::Unsupported(why) => VideoError::Unsupported(why),
        error => VideoError::Malfunction(error.to_string()),
    }
}

/// A decoded frame, landed in its output by the driver's video processing, the runtime device's
/// GPU or the CPU.
struct VaPicture<P: Platform> {
    frame: Frame,
    imports: Arc<GuestWrites>,
    copier: SessionCopier<P>,
    /// The caches the video decodes into, where it does: the driver's video processing writes a
    /// picture decoded elsewhere into its output's cache through their memory.
    targets: Option<Arc<CacheTargets<P>>>,
}

/// A session's GPU copier, its pictures' to share, or why it has none.
type SessionCopier<P> = Result<Arc<Mutex<Box<dyn GpuCopier<P>>>>, String>;

/// `memory` laid out as `layout`, for the driver's video processing to write: each row to its
/// pitch lies in the memory, the last row of each plane too, and before the next plane. Where
/// `padding_unobserved`, no one reads what lies past a row's samples in its pitch, and a driver
/// that writes rows out to whole alignments may write it
/// ([`GuestTarget::with_padding_unobserved`]). `Err` says why the driver writes none of it, a
/// memory that ends inside a last row's padding among them.
fn lent_to_the_driver<'a>(
    layout: &SurfaceLayout,
    memory: &'a dyn DeviceMemory,
    padding_unobserved: bool,
) -> Result<GuestTarget<'a>, String> {
    let target = GuestTarget::new(layout, memory)?;
    Ok(match padding_unobserved {
        true => target.with_padding_unobserved(),
        false => target,
    })
}

impl<P: Platform> VaPicture<P> {
    /// Writes the picture by the driver's video processing into `memory`, laid out as `layout`
    /// (the VA crate's `Frame::write_to_guest_telling`), over its rows' padding too where
    /// `padding_unobserved` ([`lent_to_the_driver`]), calling `decoded` once the decode is done
    /// and the runs are issued behind it: `None` once it is there, or why it was not written,
    /// nothing written. `Err` where the decode or a run failed or ran past its deadline
    /// (`work_ended` says which): no copy may race the GPU's write, so the picture fails.
    fn write_in_place(
        &self,
        layout: &SurfaceLayout,
        memory: &dyn DeviceMemory,
        padding_unobserved: bool,
        decoded: &mut dyn FnMut(),
    ) -> Result<Option<String>, reims_vgpu_video::vaapi::Error> {
        let target = match lent_to_the_driver(layout, memory, padding_unobserved) {
            Ok(target) => target,
            Err(why) => return Ok(Some(why)),
        };
        match (self.frame).write_to_guest_telling(&target, &self.imports, decoded)? {
            DeviceWrite::Written => Ok(None),
            DeviceWrite::Declined(why) => Ok(Some(why)),
        }
    }

    /// Logs, at info once per process (`kind`), why a picture was copied by the CPU.
    fn copied_because(why: &str) {
        log::info!(kind:% = why; "hardware video: {NAME}: a picture copied by the CPU: {why}");
    }
}

/// A picture decoded for the ones that predict from it ([`HostDecoder::pass`]).
struct VaPassed(Frame);

impl PassedPicture for VaPassed {
    fn wait(self: Box<Self>) -> Result<(), BackendError> {
        Ok(self.0.sync()?)
    }
}

impl<P: Platform> HostPicture<P> for VaPicture<P> {
    fn is_decoded(&mut self) -> bool {
        self.frame.landing_begins();
        self.frame.sync().is_ok()
    }

    fn land(mut self: Box<Self>, to: &mut Landing<'_, P>) -> Result<(), BackendError> {
        // The time it waited for its landing, behind the pictures before it, is none of its work's.
        self.frame.landing_begins();
        // Decoded into its output's cache: there once its decode is done, and the device's
        // reads of the cache see it once the platform acquired what the driver wrote. A decode
        // that failed is said written all the same; one that stalled once the work the stall
        // kept is let go, the frame's target among it, which the frame keeps as it drops.
        #[cfg(unix)]
        if self.frame.is_in_target() {
            let since = KeptMark::here();
            if let Err(error) = self.frame.sync() {
                let failed = work_ended(&error, since);
                drop(self);
                return Err(to.failed_in_caches(&[to.luma], failed, error.into()));
            }
            to.luma.external_write_done()?;
            to.decoded_there();
            to.decode_done();
            return Ok(());
        }
        // Into its cache's surface over Direct3D 11 textures: drawn there from the shared
        // texture it was decoded into once its decode is done, which is told first, so that what
        // is left is the draw, which the output's readers wait for; and the platform's images see
        // it once the draw's writes are said done (`graphics::drawn`). A picture not drawn is
        // copied there by the CPU.
        #[cfg(windows)]
        let undrawn = match (&to.luma.drawn, &to.chroma.drawn) {
            (Some(luma), Some(_)) => {
                match (luma.planes).draw(&self.frame, &*luma.memory, &mut || to.decode_done()) {
                    Ok(()) => {
                        luma.memory.external_writes_done()?;
                        return Ok(());
                    }
                    Err(why) => Some(format!("not drawn into its cache's surface: {why}")),
                }
            }
            _ => None,
        };
        let bit_depth = self.frame.bit_depth();
        // Where the planes' crop is no taller than the picture's, the rows they hold below it
        // take the picture's coded rows ([`Place::coded`]); a plane taller than the picture keeps
        // the zeros past it (`video_host`'s module docs, "A short picture").
        let coded = u64::from(self.frame.height()) >= to.luma.height;
        let declined = match &self.targets {
            // In its device cache, through the cache's memory as a dma-buf, where the video
            // decodes into caches: the driver's check refused the picture's codec and format, or
            // its planes do not lie as a decode's target must. Once its decode is done, what is
            // left is the runs' GPU work into the caches, which the output's readers wait for.
            #[cfg(unix)]
            Some(targets) if to.luma.cached || to.chroma.cached => {
                // Told of before the run is issued: on i915 the decode's surface is done only
                // once the run that reads it is, and the run waits there for all the GPU work of
                // the process issued before it (`docs/video/bugs.md`, B107).
                if self.frame.sync().is_ok() {
                    to.told_decoded();
                }
                match targets.in_cache(to.luma, to.chroma, bit_depth, coded) {
                    Ok((layout, bytes)) => {
                        to.writes_only(processed(&self.frame, &layout, bit_depth))?;
                        let since = KeptMark::here();
                        // A surface's rows end with their images' texels: what lies past them
                        // in the pitch is copied to nowhere (`surface_cache::shapes`).
                        let ours = to.luma.in_surface() && to.chroma.in_surface();
                        let decoded = &mut || to.decode_done();
                        match self.write_in_place(&layout, &bytes, ours, decoded) {
                            Ok(None) => {
                                to.luma.external_write_done()?;
                                return Ok(());
                            }
                            Ok(Some(why)) => format!("in its device cache: {why}"),
                            Err(error) => {
                                let failed = work_ended(&error, since);
                                return Err(to.failed_in_caches(&[to.luma], failed, error.into()));
                            }
                        }
                    }
                    Err(why) => why,
                }
            }
            _ => match in_place(to.luma, to.chroma, bit_depth, coded) {
                Ok((layout, pages)) => {
                    to.writes_only(processed(&self.frame, &layout, bit_depth))?;
                    match self.write_in_place(&layout, &*pages.memory, false, &mut || {})? {
                        None => return Ok(()),
                        Some(why) => why,
                    }
                }
                Err(why) => why,
            },
        };
        #[cfg(windows)]
        let declined = match undrawn {
            Some(why) => format!("{why}; {declined}"),
            None => declined,
        };
        let declined = match &self.copier {
            // The GPU's copy writes the planes' buffer, which a plane in its cache's surface does
            // not lie in: the CPU's copy lands it there.
            _ if to.luma.in_surface() || to.chroma.in_surface() => {
                format!("{declined}; and no GPU copy into a cache's surface")
            }
            Ok(copier) => {
                if short_of(&self.frame, to.luma) {
                    to.writes_only([Extent::NONE; 2])?;
                }
                let copied = (copier.lock()).copy(&self.frame, &self.imports, to.luma, to.chroma);
                match copied? {
                    DeviceWrite::Written => {
                        to.copied_by_gpu();
                        return Ok(());
                    }
                    DeviceWrite::Declined(why) => format!("{declined}; and the GPU's copy: {why}"),
                }
            }
            Err(why) => format!("{declined}; and no GPU copy: {why}"),
        };
        Self::copied_because(&declined);
        let back = self.frame.read_back()?;
        let planes = to.host_for_cpu()?;
        // The copy writes the crop alone: a crop short of the planes lands over their zeros.
        if short_of(&self.frame, to.luma) {
            to.writes_only([Extent::NONE; 2])?;
        }
        // Where `coded`, each plane takes the coded rows below the crop it holds too.
        let rows = |plane: &HostPlane<P>| -> Result<PlaneRows<'_>, BackendError> {
            let len = usize::try_from(plane.len()).map_err(|_| "a plane past the address space")?;
            let rows = if coded { plane.rows_held } else { plane.rows };
            let (Ok(bytes_per_row), Ok(rows), Ok(row_bytes)) = (
                usize::try_from(plane.bytes_per_row),
                usize::try_from(rows),
                usize::try_from(plane.row_bytes),
            ) else {
                return Err("a plane past the address space".into());
            };
            // SAFETY: the plane's `len` bytes from `at` lie in its buffer's host bytes, which the
            // landing holds until it returns: the surface's pages, held by the decode, or the
            // session's staging buffer (`Landing::host`).
            let bytes = unsafe { std::slice::from_raw_parts_mut(plane.at.as_ptr::<u8>(), len) };
            Ok(PlaneRows {
                bytes,
                bytes_per_row,
                rows,
                row_bytes,
            })
        };
        let (luma, chroma) = (rows(&planes.luma)?, rows(&planes.chroma)?);
        if !coded {
            back.copy_into(luma, chroma)?;
            return Ok(());
        }
        let wrote = u64::from(back.copy_coded_into(luma, chroma)?);
        to.wrote_rows([wrote, wrote.div_ceil(2)]);
        Ok(())
    }
}

/// `encoders` with HEVC's 4:2:2 and 4:4:4 kept where `copies` makes an encode session's filler, and
/// left out, said once, where not: their frames reach the encoder repacked by the GPU into its
/// input of packed pixels alone (`fill`), and never by the CPU.
fn repacked_profiles<P: Platform>(
    encoders: Arc<[EncoderSupport]>,
    copies: &dyn GpuCopies<P>,
    at: &DisplayAt<'_>,
) -> Arc<[EncoderSupport]> {
    let repacked = |s: &EncoderSupport| !s.profile.input_format().is_420();
    if !encoders.iter().any(repacked) {
        return encoders;
    }
    let why = match copies.filler() {
        Ok(_) => return encoders,
        Err(why) => why,
    };
    log::info!(
        "hardware video: {NAME} at {at}: HEVC 4:2:2 and 4:4:4 encode not answered: their frames \
         reach the encoder repacked by the GPU alone, and {why}"
    );
    encoders.iter().filter(|s| !repacked(s)).cloned().collect()
}

/// What makes the GPU copies of a video's sessions (the module doc's second way): one copier a
/// decode session, and one filler an encode session (`encode`'s module doc).
pub(crate) trait GpuCopies<P: Platform>: Send + Sync {
    /// A session's copier; `Err` with why where the device makes none.
    fn copier(&self) -> Result<Box<dyn GpuCopier<P>>, String>;

    /// An encode session's filler; `Err` with why where the device makes none.
    fn filler(&self) -> Result<Box<dyn GpuFiller<P>>, String>;

    /// The draws of the video's pictures into a cache's planes over Direct3D 11 textures
    /// (`graphics::drawn`), where the device makes them; `None` by default.
    #[cfg(windows)]
    fn plane_draws(&self) -> Option<Arc<reims_vgpu_video::vaapi::PlaneDraw>> {
        None
    }

    /// The H.264 encoder of the GPU's driver through Media Foundation, which stands in for VA-API's
    /// (`graphics::media_foundation`), where the platform has one tried; `None` by default.
    #[cfg(windows)]
    fn encoders(&self) -> Option<&super::media_foundation::Encoders> {
        None
    }

    /// Counts the command buffers the device was given; always 0 by default.
    #[cfg(windows)]
    fn committed(&self) -> Arc<dyn Fn() -> u64 + Send + Sync> {
        Arc::new(|| 0)
    }
}

/// One encode session's GPU writes of its frames into its encoder's inputs.
pub(crate) trait GpuFiller<P: Platform>: Send {
    /// Writes the frame `encoder` codes, of its settings' size and its input's samples, from
    /// `luma` and `chroma` where they lie, into an input of `encoder`'s shape, the margin past the
    /// frame filled as the VA crate's upload fills it, and returns once the GPU wrote it;
    /// [`Filled::Declined`] with why, nothing written, where it cannot. `Err` where the write
    /// failed once on the GPU, which is done with the input.
    fn fill(
        &mut self,
        encoder: &VideoEncoder,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<Filled, BackendError>;
}

/// What came of an encode session's fill of a frame ([`GpuFiller::fill`]). On Windows no filler
/// makes one: rt imports no shared Direct3D 12 texture there (`rt_windows`).
#[cfg_attr(windows, allow(dead_code))]
pub(crate) enum Filled {
    /// The frame lies in this input of the encoder's, written and waited for.
    Written(Target),
    /// Nothing was written, for the reason given: the frame is uploaded.
    Declined(String),
}

/// One session's GPU copies of its pictures into their outputs.
pub(crate) trait GpuCopier<P: Platform>: Send {
    /// Writes `frame` into `luma` and `chroma` where they lie, its crop as the CPU's copy writes
    /// it, once its decode is done, and returns once the GPU wrote it, the driver's writes of the
    /// video's memory through `imports`; [`DeviceWrite::Declined`] with why, nothing written into
    /// the planes, where it cannot. `Err` where the decode failed, or the copy failed once on the
    /// GPU.
    fn copy(
        &mut self,
        frame: &Frame,
        imports: &GuestWrites,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<DeviceWrite, BackendError>;

    /// Writes `frame` into the two planes of a surface an arm64 guest lent, laid out as `layout`
    /// in its `length` bytes, through the buffer of the device's over its pages from its first
    /// byte that `surface` makes, asked for once nothing else declined the picture: its crop as
    /// the CPU's copy writes it (`VaGuestDecoder`), once its decode is done; and returns once the
    /// GPU wrote it, counted ([`vt::GPU_COPIED`](super::vt::GPU_COPIED)). As [`Self::copy`]
    /// otherwise: [`DeviceWrite::Declined`] with why, nothing written, where it cannot; `Err`
    /// where the decode failed, or the copy failed once on the GPU.
    #[cfg(unix)]
    fn copy_into_lent<'s>(
        &mut self,
        frame: &Frame,
        imports: &GuestWrites,
        surface_layout: (&SurfaceLayout, u64),
        surface: &dyn Fn() -> Result<&'s P::Buffer, String>,
    ) -> Result<DeviceWrite, BackendError>;
}

/// What one output plane holds of a picture: the bytes from one row to the next, and its crop,
/// the rows and the bytes of each that a picture decoded into it is to cover.
#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Room {
    pub(crate) bytes_per_row: u64,
    pub(crate) row_bytes: u64,
    pub(crate) height: u64,
}

#[cfg(unix)]
impl Room {
    /// What `plane` holds: its rows' pitch, and its crop.
    pub(crate) fn of<P: Platform>(plane: &OutputPlane<P>) -> Room {
        Room {
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.row_bytes,
            height: plane.height,
        }
    }
}

/// Whether a coded picture of `width` by `height` luma samples of `sample` bytes decodes straight
/// into planes of `planes` (each its room and the rows it holds), the luma's then the chroma's:
/// each holds the coded picture's rows, and the picture covers each one's crop, so that no texel
/// of the crop keeps what it held (`video_host`'s module docs, "A short picture"): a picture
/// short of its planes decodes elsewhere, and lands with zeros past it. `Err` says why not.
#[cfg(unix)]
fn takes_coded(
    planes: [(Room, u64); 2],
    (width, height): (u32, u32),
    sample: u64,
) -> Result<(), String> {
    let row = u64::from(width) * sample;
    let rows = [u64::from(height), u64::from(height.div_ceil(2))];
    for (n, ((room, rows_held), needed)) in planes.iter().zip(rows).enumerate() {
        if *rows_held < needed || room.bytes_per_row < row {
            return Err(format!(
                "plane {n} holds {rows_held} rows of {} bytes, not the coded {width}x{height} \
                 picture's {needed} of {row}",
                room.bytes_per_row
            ));
        }
        if needed < room.height || row < room.row_bytes {
            return Err(format!(
                "the coded {width}x{height} picture's {needed} rows of {row} bytes, short of plane \
                 {n}'s {} of {}",
                room.height, room.row_bytes
            ));
        }
    }
    Ok(())
}

/// What the driver's video processing writes of `frame`, of `bit_depth`, into planes laid out as
/// `layout` (the VA crate's `Frame::write_to_guest_telling`): from the crop's first sample, the
/// layout's width and height as far as the coded picture holds them.
fn processed(frame: &Frame, layout: &SurfaceLayout, bit_depth: u32) -> [Extent; 2] {
    let (coded_width, coded_height) = frame.coded_size();
    let (x, y) = frame.crop_origin();
    let width = layout.width.min(coded_width.saturating_sub(x));
    let height = layout.height.min(coded_height.saturating_sub(y));
    let sample = if bit_depth > 8 { 2 } else { 1 };
    Extent::of_420(u64::from(width), u64::from(height), sample)
}

/// Whether `frame`'s crop is short of the output's luma plane `luma`, of its rows or its columns:
/// the CPU's copy, and a GPU copy, write the crop alone, so the planes take zeros first
/// ([`Landing::writes_only`]).
fn short_of<P: Platform>(frame: &Frame, luma: &OutputPlane<P>) -> bool {
    u64::from(frame.width()) < luma.width || u64::from(frame.height()) < luma.height
}

/// The layout of a frame of `bit_depth` written in place in the planes `luma` and `chroma`, and
/// the memory they lie in: a buffer of the planes' formats, each plane its rows and starts in the
/// memory, its even width and height within the rows it holds, the rows it holds below its crop
/// among them where `coded` ([`Place::coded`]); `Err` with why it is not written in place.
fn in_place<P: Platform>(
    luma: &OutputPlane<P>,
    chroma: &OutputPlane<P>,
    bit_depth: u32,
    coded: bool,
) -> Result<(SurfaceLayout, PlanePages), String> {
    let (Some(luma_pages), Some(chroma_pages)) = (&luma.pages, &chroma.pages) else {
        let why = if luma.cached || chroma.cached {
            "an output in a device cache"
        } else {
            "an output in memory no device is lent"
        };
        return Err(why.to_owned());
    };
    if luma_pages.memory.identity().key() != chroma_pages.memory.identity().key() {
        return Err("an output whose planes lie in two memories".to_owned());
    }
    let place = |plane: &OutputPlane<P>, pages: &PlanePages| -> Option<Place> {
        Some(Place {
            offset: pages.buffer_offset.checked_add(plane.offset)?,
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.row_bytes,
            width: plane.width,
            height: plane.height,
            rows_held: plane.rows_held,
        })
    };
    let (Some(luma), Some(chroma)) = (place(luma, luma_pages), place(chroma, chroma_pages)) else {
        return Err("an output past 2^64 bytes".to_owned());
    };
    let (luma, chroma) = match coded {
        true => (luma.coded(), chroma.coded()),
        false => (luma, chroma),
    };
    let layout = in_place_layout(luma, chroma, bit_depth)?;
    Ok((layout, luma_pages.clone()))
}

/// Where one plane of an output lies ([`in_place`]): its first byte in its memory, its rows, its
/// size in samples (chroma's pairs counted as one), and the rows it holds.
#[derive(Clone, Copy, Debug)]
struct Place {
    offset: u64,
    bytes_per_row: u64,
    row_bytes: u64,
    width: u64,
    height: u64,
    rows_held: u64,
}

impl Place {
    /// The place as a coded picture's ([`in_place`]): its rows the rows the plane holds, which a
    /// surface laid out for the picture's coded rows holds below its crop (1088 of a 1080-row
    /// crop's), where it holds more, so that the video processing writes the coded rows there,
    /// as a Mac's decoder writes its coded picture into its surface.
    fn coded(self) -> Self {
        Place {
            height: self.height.max(self.rows_held),
            ..self
        }
    }
}

#[cfg(unix)]
impl Place {
    /// Where `plane` lies in its buffer, from the buffer's first byte: a device cache's plane as
    /// the cache's memory holds it ([`CacheTargets::in_cache`]).
    fn of<P: Platform>(plane: &OutputPlane<P>) -> Self {
        Place {
            offset: plane.offset,
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.row_bytes,
            width: plane.width,
            height: plane.height,
            rows_held: plane.rows_held,
        }
    }
}

/// The layout of a frame of `bit_depth` written in place at `luma` and `chroma` ([`in_place`]):
/// `420v` for 8 bits, `x420` for 10; the picture's width and height each rounded up to even, as
/// far as the planes hold them, since the run writes whole chroma rows and columns.
fn in_place_layout(luma: Place, chroma: Place, bit_depth: u32) -> Result<SurfaceLayout, String> {
    let (fourcc, sample) = match bit_depth {
        8 => (FourCc::new(*b"420v"), 1),
        10 => (FourCc::new(*b"x420"), 2),
        depth => return Err(format!("a {depth}-bit frame")),
    };
    let even = |n: u64| n.next_multiple_of(2);
    // Luma columns the planes hold: each luma row's bytes, and each chroma row's, a pair of
    // samples for every two columns.
    let columns = (luma.row_bytes / sample).min(chroma.row_bytes / sample);
    let width = even(luma.width).min(columns & !1);
    let height = even(luma.height)
        .min(luma.rows_held)
        .min(chroma.rows_held * 2);
    if width == 0 || height == 0 {
        return Err("an empty output".to_owned());
    }
    let u32_of = |n: u64| u32::try_from(n).map_err(|_| "an output past 4 GiB".to_owned());
    let usize_of = |n: u64| usize::try_from(n).map_err(|_| "an output past 4 GiB".to_owned());
    let plane = |p: Place, width: u64, height: u64| -> Result<PlaneLayout, String> {
        Ok(PlaneLayout {
            offset: usize_of(p.offset)?,
            bytes_per_row: usize_of(p.bytes_per_row)?,
            width: u32_of(width)?,
            height: u32_of(height)?,
        })
    };
    Ok(SurfaceLayout {
        pixel_format: fourcc,
        width: u32_of(width)?,
        height: u32_of(height)?,
        planes: vec![
            plane(luma, width, height)?,
            plane(chroma, width / 2, height / 2)?,
        ],
        bytes_per_row: 0,
    })
}

#[cfg(test)]
#[cfg(unix)]
mod tests;
#[cfg(test)]
#[cfg(windows)]
mod windows_tests;
