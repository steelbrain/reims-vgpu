//! The reims-graphics device's hardware video on an NVIDIA GPU ([`open`]): NVDEC, through the
//! NVIDIA crate's decoder of whole access units (`reims_vgpu_video::nvidia::AnnexBDecoder`), in
//! the host's video sessions (`super::video_host`), whose event the host signals once a picture
//! has landed; and NVENC, in the host's encode sessions (`encode`'s module doc).
//!
//! - **Which GPU.** The platform device's own, by its PCI address ([`NvidiaGpu`]), where the
//!   device is NVIDIA's and CUDA opens the GPU there. Anywhere else the arm declines, with one
//!   line at info, and the device's video goes to the next arm (`super::video_choice`). One video
//!   a platform device, shared by its sessions while one lives, the rt platform's: NVENC's input
//!   is handed to CUDA by the platform's release after each frame's copy (`encode::fill`).
//! - **The GPU's CUDA context is open only while a session uses it**
//!   (`reims_vgpu_video::nvidia::OnDemand`), as an idle one holds some GPUs' memory below its full
//!   clock: an RTX 2080's at 6,800 of 7,000 MHz, by which a load that fills the GPU took about 1 %
//!   longer in a guest. A light load, as a desktop's, gains nothing lasting from it: the clocks
//!   stay up for some 20 s after the open alone (docs/video/nvidia.md has the figures). The video
//!   opens it for the caps and the check of the caches below, and lets it go a
//!   minute after its last session, an encoder's or a decoder's, or after the open where none
//!   came. A session's start has it opened on a thread, and its first picture waits for that on a
//!   thread of the session's, never on one that takes the guest's command buffers
//!   (`super::video_host`, "While the hardware opens"). An open that fails fails the picture, or
//!   the encoder's make, that waited, and the next one tries again. A session a guest's app keeps open but
//!   idle, as a paused video's in a browser, keeps the context open, and the clock down.
//! - **The decode caps** are NVDEC's own answers (`cuvidGetDecoderCaps`): H.264's Baseline, Main and
//!   High where NVDEC decodes H.264 at 8 bits, and HEVC's Main where it decodes HEVC at 8 bits
//!   and Main 10 where it does at 10, each into its format (NV12, P010), at the least of their
//!   sizes. NVDEC answers no level, so the codec's top one: H.264's 6.2 and HEVC's 6.2.
//!   The DPB is the codecs' own bound, 16 references and the current picture for H.264, 15 and
//!   the current picture for HEVC. A picture references as many as H.264's lists name, 16
//!   frames; an HEVC one 8 in its current reference sets together, the most with which every
//!   picture decodes, as `CUVIDHEVCPICPARAMS` holds 8 in each of them (the `nvidia` module's
//!   "NVDEC takes 8"), which the guest's video driver checks each picture against before it
//!   schedules it.
//! - **The access unit is read in place** at any place and length (`bitstream_alignment` 1):
//!   the codec crate parses it where it lies in the guest's buffer, and NVDEC is handed the run of
//!   it that holds the picture's slices where they are one run, and copies it within
//!   `cuvidDecodePicture`; otherwise the slices are gathered first. Each session logs, at its
//!   end, how many of its pictures went each way.
//! - **A picture lands by one GPU copy**, the crop's rows alone at the plane's pitch, one
//!   `cuMemcpy2D` a plane from NVDEC's mapped picture, waited for before the session signals. So
//!   no layout is asked of the guest.
//!   - **In the output's device caches**, where the device reads right what CUDA writes into the
//!     memory it exports: checked once, before the first such cache ([`landing_check`]), as a
//!     driver may keep that memory compressed. The video then has the device's laid-out caches of two
//!     planes, the outputs' NV12 and P010, made exportable as they are made, with their planes in
//!     a surface or, where the device misreads the surface's images alone, with none
//!     ([`CacheImports`]), and a picture is copied within the GPU into the cache's memory,
//!     imported once a cache and let go of as the cache goes
//!     ([`VideoPlane::cache`](super::decode::VideoPlane::cache)). Once the copy is done, each
//!     cache it wrote is said written by another API (`Buffer::external_write_done`), for the
//!     device's later reads of it to see the picture.
//!   - **In the output's pages**, where both planes lie in pages a device reaches in place
//!     ([`PlanePages`]): their view registered with CUDA, once a mapping, and
//!     written by DMA.
//!   - **In pages of the session's own**, its staging buffer's, registered with CUDA too and
//!     written by DMA, where the output lies in device caches CUDA is not to write: the session
//!     then copies the picture into them on the device's GPU ([`Landing::staged_for_hardware`]).
//!
//!   Elsewhere, and where CUDA refuses the import or the view (logged once a process with why),
//!   the picture is read back into the decoder's staging memory and copied by the CPU.
//! - **An encode's frame** is copied by the GPU into an exportable buffer CUDA imported, which
//!   NVENC reads, where CUDA imports the device's memory (`encode`'s module doc).
//! - **A picture the GPU does not finish** by its deadline fails its landing, and every later
//!   picture of the decoder; its copy keeps the planes' mappings and CUDA's registrations of them
//!   until the GPU is done, but not the guest's buffers, so a copy that ends that late may write
//!   pages the guest has used again since.
//! - **VideoToolbox's paravirtual decoders** (`NvGuestDecoder`, `super::vt`): an arm64 guest's
//!   decode, on a decoder of whole access units of its own, lands in the IOSurface its kext lent,
//!   laid out as the kext read the surface and checked against its memory
//!   ([`GuestTarget`]): written there by the
//!   GPU, one `cuMemcpy2D` a plane into the view of its pages registered with CUDA, as into an
//!   output's pages above, else read back and copied by the CPU, each reason logged once a
//!   decoder. So every decode codec of the caps has one, and the device offers `VT_MESSAGES`
//!   where NVDEC decodes H.264 or HEVC. A session of a stream whose coded size lies outside
//!   NVDEC's caps of its codec at its chroma format and depth (`nMinWidth` by `nMinHeight` up to
//!   `nMaxWidth` by `nMaxHeight` and `nMaxMBCount`, as the decoder's make checks them) is refused
//!   at its start ([`declines`]), and the guest decodes the stream in software.
//!   - **VP9** decodes there alone, profile 0 where NVDEC decodes VP9 at 8 bits and profile 2
//!     where it does at 10 ([`vp9_entry`]), and profile 2 at 12 bits where NVDEC's caps of VP9 at
//!     12 bits say it decodes the stream at its size, as HEVC's range extensions are checked
//!     ([`declines_vp9`]). Each sample, a frame or a superframe whole, decodes and lands as H.264's
//!     and HEVC's 4:2:0 pictures do, a 12-bit one as P016 into `tv20`/`tf20`. Its caps entry,
//!     codec 3, is skipped by an x86 guest's kexts, and no device session takes it.
//!   - **HEVC's range extensions**, the codec crate's 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12
//!     bits, have a paravirtual session where NVDEC's caps say it decodes HEVC at the stream's
//!     chroma format and depth into the output the decoder makes (NV12 or P016; NV16 or P216;
//!     4:4:4's three planes, 8-bit or 16-bit), at the stream's size; elsewhere the session is
//!     refused at its start, the reason named (`GraphicsVideo::guest_declines`), and the guest
//!     decodes in software. A 4:2:0 picture lands as Main 10's does, P016 copied into
//!     `tv20`/`tf20` at 12 bits, the two laid out alike. A 4:2:2 picture lands the same way in
//!     the surface's 4:2:2 format of its depth (`422v`, `x422`, `tv22` and their full-range
//!     twins), NV16 and P216 laid out as those are, the chroma as tall as the luma. A 4:4:4
//!     picture lands in the surface's 4:4:4 format of its depth (`444v`, `x444`,
//!     `tv44` and their full-range twins), its luma as it lies and its Cb and Cr interleaved into
//!     the surface's second plane; at 8 bits by the GPU where CUDA imports the device's
//!     exportable buffers: one `cuMemcpy2D` a plane within the GPU into the decoder's scratch,
//!     an exportable buffer of the device's that CUDA imported, made at the decoder's first
//!     4:4:4 picture (and again for a larger one) as zeros, its three planes one after another
//!     at one pitch, the width rounded up to 256 bytes; then the scratch said written
//!     (`Buffer::external_write_done`), and the platform library's `videoGather444` kernel writes
//!     the surface's two planes from it, through a Shared buffer over the surface's pages
//!     (`super::gather`, counted as `video-pictures-gpu-gathered`). Where that is refused, and
//!     past 8 bits, which the kernel does not take, the picture is read back and interleaved by
//!     the CPU (counted as `video-pictures-cpu-converted`), the reason logged once a process: a
//!     scratch the device or CUDA does not make, which the decoder does not ask again, no buffer
//!     over the surface, a plane off a 32-bit word, the kernel's pipeline refused, a command of
//!     the pass or of a new scratch's zero fill that the platform refused (`gather::zero_fill`),
//!     which keeps no scratch, for the next picture to make one again. A pass that fails once
//!     submitted fails the picture, with no copy of the CPU's, and the next 4:4:4 picture takes
//!     the same scratch.
//! - **VideoToolbox's paravirtual encoders** (`encode`'s `guest`): an arm64 guest's encode, of
//!   each codec NVENC encodes a profile of, on an NVENC encoder of its own, each source frame read
//!   from the IOSurface its kext lent: copied by the GPU into memory NVENC reads, as an x86
//!   guest's frame is, else read by the CPU.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE,
    RGFX_VIDEO_ENCODE, RGFX_VIDEO_HEVC_MAIN_10, RGFX_VIDEO_VP9_PROFILE_0, RGFX_VIDEO_VP9_PROFILE_2,
    RgfxVideoCodecCaps, RgfxVideoEncodeCaps,
};
use reims_vgpu_video::codec::PictureStart;
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::device_memory::{
    DeviceImports, DeviceMemory, GuestTarget, MemoryIdentity, TargetPlane,
};
use reims_vgpu_video::core::device_wait::KeptMark;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::core::surfaces::SurfaceLayout;
use reims_vgpu_video::nvidia::{
    AnnexBCodec, AnnexBDecoder, AnnexBPicture, ChromaFormat, DecodeCapabilities, DevicePlane,
    EncodeProfileSupport, Gpu, GpuSelector, GpuSource, ImportedBuffer, MemoryPlane, NvdecCodec,
    OnDemand, ReadPlane, SurfaceFormat, Unwritten, decode_capabilities, encode_profiles,
    kept_capabilities,
};
use reims_vgpu_video::paravirt::{Decoded, Encoder, EncoderConfig, LandedBy, Stream};
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, ExportedMemory, SurfaceHandle};

use super::av1::{GuestAv1, HOST_VIDEO_CODEC_AV1};
use super::decode::{
    CacheImports, GraphicsVideo, GraphicsVideoSession, GuestDecoder, GuestEncoder, GuestOutput,
    PlanePages,
};
use super::decode_sizes::DecodeSizes;
use super::gather::{Gatherer, Planar, Ungathered, gather_pipeline, gathers};
use super::video_blit::Unblitted;
use super::video_host::{
    BackendError, CONVERTED_CODE, DecodeOutput, Extent, Failed, HostDecoder, HostEncodeSession,
    HostPicture, HostVideoSession, Landing, OutputPlane, PassedPicture, SourcePlane, h264_entry,
    hevc_entry, once_a_device, picture_error, vp9_entry,
};
use super::video_pass::{Pipeline, exportable};
use super::vt::surface_view;

mod encode;
mod landing_check;

pub(crate) use landing_check::LandingCheck;
use landing_check::landing_of;

/// The PCI vendor ID of NVIDIA's GPUs.
const NVIDIA_VENDOR: u32 = 0x10de;

/// What the log calls the arm.
const NAME: &str = "NVDEC";

/// What the log calls its encode.
const ENCODE_NAME: &str = "NVENC";

/// Why an encoder's frames and a decoder's 4:4:4 pictures take no buffer the device exports: CUDA
/// is given none of the device's memory ([`landing_check`]).
const NO_IMPORTS: &str = "CUDA imports no memory of the device's";

/// The most imports of device caches kept at once: the output pools of a page of short clips, whose
/// pictures go round more surfaces than the 64 of a few decoders. An import goes with its cache, and
/// costs nothing beside it: 1,024 imports of a buffer took no memory of the GPU's and no file
/// descriptor on Linux (**measured** on an RTX 2080 and an RTX 5080), while each one made again took
/// 0.1 ms there.
const MOST_IMPORTS: usize = 224;

/// What the rows of a VideoToolbox decoder's scratch of 4:4:4 pictures are apart: the picture's
/// width rounded up to a multiple of this, as a cache's rows are where the driver writes them.
const SCRATCH_PITCH: u64 = 256;

/// The code of a picture whose plane ran past the bytes CUDA's registration kept for its memory's
/// identity pinned (`Unwritten::past_registration`): a registration of an earlier mapping of the
/// identity, of another length, which the GPU's copy would have written past. Never written by
/// the GPU, the picture is copied by the CPU. A guard (the device's reset ends the identities of
/// the region's blocks, whose offsets the kext grants afresh): counted, its first logged
/// (docs/conventions.md, "Each degradation is logged once per boot, then counted").
pub(crate) const PAST_REGISTRATION_CODE: &str = "video-pictures-past-registration";

/// What the arm reads of a platform device's GPU ([`open`]).
#[derive(Debug, Clone)]
pub(crate) struct NvidiaGpu {
    /// The device's registry ID, which keys its one video.
    pub(crate) registry_id: u64,
    /// The GPU's PCI vendor ID.
    pub(crate) vendor_id: u32,
    /// The GPU's PCI domain, bus, device and function; `None` where the device lists none.
    pub(crate) pci: Option<(u32, u32, u32, u32)>,
    /// The GPU's Windows LUID, where the platform device answers one.
    pub(crate) luid: Option<[u8; 8]>,
    /// Its driver's version, as Vulkan's driver names it for its user.
    pub(crate) driver: String,
}

/// NVDEC's video for `device`'s sessions, whose GPU is `gpu`: the one they share, made on first
/// use, the NVIDIA crate's threads and waits `runtime`'s, every session kind's, unless a video
/// opened before handed it another; NVENC's encodes with it. `None`, with a line at info, where
/// the device is not an NVIDIA GPU CUDA opens, or NVDEC decodes and NVENC encodes neither H.264
/// nor HEVC there.
pub(crate) fn open<P: Platform>(
    device: &P::Device,
    gpu: NvidiaGpu,
    runtime: &Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<P>>> {
    let id = gpu.registry_id;
    let video = once_a_device(id, || NvidiaVideo::<P>::new(device, gpu, runtime))?;
    Some(Arc::new(Shared(video)))
}

/// A platform device's NVDEC, as the graphics device sees it.
struct Shared<P: Platform>(Arc<NvidiaVideo<P>>);

/// NVDEC on a platform device's GPU, and what it answers.
struct NvidiaVideo<P: Platform> {
    /// The GPU, its context open while a session uses it (module doc).
    gpu: OnDemand,
    /// The same GPU for NVENC's sessions, on a context of their own ([`OnDemand::apart`]): a
    /// picture NVENC never finishes stops no decode.
    encodes_on: OnDemand,
    /// Its PCI address, which NVDEC's kept caps are asked by.
    address: String,
    /// The platform device, whose queues copy staged planes into device caches.
    device: P::Device,
    /// The caps of H.264's decode; `None` where NVDEC has none.
    h264: Option<RgfxVideoCodecCaps>,
    /// The caps of HEVC's decode; `None` where NVDEC has none.
    hevc: Option<RgfxVideoCodecCaps>,
    /// What NVDEC decodes of AV1 for VideoToolbox's decoders (`super::av1`); `None` where its
    /// caps list no AV1 at 8 bits.
    av1: Option<GuestAv1>,
    /// The caps of VP9's decode, for VideoToolbox's paravirtual decoders alone; `None` where
    /// NVDEC has none.
    vp9: Option<RgfxVideoCodecCaps>,
    /// The profiles NVENC encodes, and the encode entries they give (`encode`'s module doc).
    encoders: Vec<EncodeProfileSupport>,
    encode: Vec<RgfxVideoCodecCaps>,
    /// The video crates' runtime: the threads and the clock of the NVIDIA crate's waits.
    runtime: Arc<dyn Runtime>,
    /// The device caches pictures land in, as the check of the device's reads of them has it
    /// ([`landing_check`]): made at its first ask ([`Self::lands`]), as it takes GPU memory, which
    /// a graphics device made to load a snapshot does only after the load took its guest's.
    lands: OnceLock<CacheImports>,
    /// The driver's version, for the check's line ([`NvidiaGpu::driver`]).
    driver: String,
    /// CUDA's imports of those device caches, by each cache's identity ([`Self::imports`]).
    imports: Arc<DeviceImports<ImportedBuffer>>,
    /// The kernel that writes VideoToolbox's 4:4:4 pictures into their surfaces' two planes, for
    /// the device's decoders (module doc).
    gathers: Arc<Pipeline<P>>,
    /// The kernel that writes a 4:4:4 frame into NVENC's input, for the device's encode sessions
    /// (`encode`'s module doc).
    splits: Arc<Pipeline<P>>,
}

impl<P: Platform> NvidiaVideo<P> {
    fn new(device: &P::Device, facts: NvidiaGpu, runtime: &Arc<dyn Runtime>) -> Option<Self> {
        if facts.vendor_id != NVIDIA_VENDOR {
            log::info!(
                "hardware video: not on {NAME}: the GPU ({:#06x}) is not NVIDIA's",
                facts.vendor_id
            );
            return None;
        }
        let (address, gpu) = match open_gpu(&facts, runtime) {
            Ok(opened) => opened,
            Err(why) => {
                log::info!("hardware video: not on {NAME}: {why}");
                return None;
            }
        };
        let asked = |codec, bit_depth| supported(&gpu, codec, bit_depth);
        let h264 = asked(NvdecCodec::H264, 8)
            .map(|caps| h264_entry(decode_caps(RGFX_VIDEO_CODEC_H264, &[caps]), true, true));
        let hevc = depths_caps(
            RGFX_VIDEO_CODEC_HEVC,
            asked(NvdecCodec::Hevc, 8),
            asked(NvdecCodec::Hevc, 10),
            hevc_entry,
        );
        // NVDEC decodes AV1 from its caps' smallest frame (128x128 on the RTX 3090: **measured**,
        // 2026-11-27, job 77421): a smaller stream is declined at its session's start
        // (`super::av1::declines`). A picture
        // NVDEC answers Error or Error_Concealed fails to the guest as a decode error, as every
        // codec's does on VideoToolbox's route (`NvGuestDecoder`, which copies no failed
        // picture): its superres pictures, on the RTX 3090 (`docs/video/nvidia.md`).
        let av1 = asked(NvdecCodec::Av1, 8).map(|caps| GuestAv1 {
            max_width: caps.max_width,
            max_height: caps.max_height,
            ten_bit: asked(NvdecCodec::Av1, 10).is_some(),
            min_width: caps.min_width,
            min_height: caps.min_height,
        });
        let vp9 = depths_caps(
            RGFX_VIDEO_CODEC_VP9,
            asked(NvdecCodec::Vp9, 8),
            asked(NvdecCodec::Vp9, 10),
            vp9_entry,
        );
        // On a context of its own too, gone once NVENC answered: the sessions' takes some 200 MB,
        // and is opened for the first of them.
        let asked_on = GpuSelector::PciBusId(gpu.info().pci_bus_id.clone());
        let asked_on = Gpu::open_apart(&asked_on).map(|gpu| GpuSource::from(Arc::new(gpu)));
        let listed = asked_on.and_then(|on| encode_profiles(&on).map(|encoders| (on, encoders)));
        let encoders = match listed {
            Ok((on, encoders)) => encode::checked_in_place(&on, encoders),
            Err(error) => {
                log::info!("hardware video: no {ENCODE_NAME} at {address}: {error}");
                Vec::new()
            }
        };
        let encode = encode::encode_caps_of(&encoders);
        if h264.is_none() && hevc.is_none() && encode.is_empty() {
            log::info!(
                "hardware video: not on {NAME}: it decodes and {ENCODE_NAME} encodes neither \
                 H.264 nor HEVC at {address}"
            );
            return None;
        }
        log::info!(
            "hardware video: {NAME} on {} at {address}, CUDA {}.{}: H.264 {}, HEVC {}, VP9 {}",
            gpu.info().name,
            gpu.driver_version() / 1000,
            gpu.driver_version() % 1000 / 10,
            if h264.is_some() { "yes" } else { "no" },
            match &hevc {
                Some(caps) if caps.profiles & RGFX_VIDEO_HEVC_MAIN_10 != 0 => "Main and Main 10",
                Some(_) => "Main",
                None => "no",
            },
            match vp9.map(|caps| caps.profiles) {
                Some(RGFX_VIDEO_VP9_PROFILE_0) => "profile 0",
                Some(RGFX_VIDEO_VP9_PROFILE_2) => "profile 2",
                Some(_) => "profiles 0 and 2",
                None => "no",
            },
        );
        let encodes = |codec| {
            (encode.iter()).find(|c| c.codec == codec).map_or_else(
                || "no".to_owned(),
                |c| {
                    format!(
                        "profiles {:#x} up to {}x{}",
                        c.profiles, c.max_size[0], c.max_size[1]
                    )
                },
            )
        };
        log::info!(
            "hardware video: {ENCODE_NAME} at {address}: H.264 {}, HEVC {}",
            encodes(RGFX_VIDEO_CODEC_H264),
            encodes(RGFX_VIDEO_CODEC_HEVC),
        );
        super::av1::said(NAME, &address, av1);
        let imports = DeviceImports::new(runtime, "NVDEC's device caches", MOST_IMPORTS);
        let imports = Arc::new(imports);
        let address = gpu.info().pci_bus_id.clone();
        let encodes_on = OnDemand::apart(&address, runtime);
        let kept = Arc::clone(&imports);
        let gpu = OnDemand::new(gpu, runtime, move |gpu| {
            ask_ahead(gpu);
            kept.drop_where(|_| true);
        });
        Some(Self {
            gpu,
            encodes_on,
            address,
            device: device.clone_ref(),
            h264,
            hevc,
            av1,
            vp9,
            encoders,
            encode,
            runtime: Arc::clone(runtime),
            driver: facts.driver,
            lands: OnceLock::new(),
            imports,
            gathers: gather_pipeline(device),
            splits: encode::split_pipeline(device),
        })
    }
}

impl<P: Platform> NvidiaVideo<P> {
    /// A new session's lease of the GPU, whose context opens now, on a thread of its own, where
    /// it is not open (module doc).
    fn lease(&self) -> GpuSource {
        self.gpu.lease().into()
    }

    /// A new encode session's lease of it, as [`Self::lease`], on the context of NVENC's sessions.
    fn encode_lease(&self) -> GpuSource {
        self.encodes_on.lease().into()
    }

    /// The guest uses the video: the driver's libraries it runs are kept in memory from the first
    /// such use, on a thread this does not wait for
    /// ([`reims_vgpu_vulkan::os::keep_video_code_in_memory`]).
    fn used(&self) {
        let functions = reims_vgpu_video::nvidia::loaded_functions();
        reims_vgpu_vulkan::os::keep_video_code_in_memory(&functions);
    }

    /// The open GPU, for a test: its context stays open while the test holds it.
    #[cfg(test)]
    fn open_gpu(&self) -> Arc<Gpu> {
        self.lease().gpu().expect("the GPU's context")
    }

    /// The device caches pictures land in: checked now where nothing asked yet.
    fn lands(&self) -> CacheImports {
        *self.lands.get_or_init(|| {
            // Held for the whole check, so that the idle context is not let go beside it.
            let lease = self.lease();
            let gpu = lease.gpu().map_err(|error| error.to_string());
            let checked =
                gpu.and_then(|gpu| landing_check::check::<P>(&self.device, &gpu, &self.runtime));
            drop(lease);
            landing_of(&self.driver, &checked)
        })
    }

    /// CUDA's imports of the device caches; `None` where pictures land in none, and CUDA is given
    /// no memory of the device's.
    fn imports(&self) -> Option<&Arc<DeviceImports<ImportedBuffer>>> {
        (self.lands() != CacheImports::None).then_some(&self.imports)
    }

    /// The filler of a new encode session on `gpu`, its lease, where CUDA imports the device's
    /// exportable buffers (`encode`'s module doc), or why it has none.
    fn filler(&self, gpu: &GpuSource) -> Result<encode::Filler<P>, String> {
        match self.imports() {
            Some(_) => Ok(encode::Filler::new(&self.splits, gpu, &self.runtime)),
            None => Err(NO_IMPORTS.to_owned()),
        }
    }

    /// NVDEC's caps of `codec` at `chroma` and `bits`, or why it answers none: the kept answer,
    /// which the open, [`ask_ahead`] or an earlier stream asked, with no context opened; else asked
    /// now, on a context opened for it.
    fn decode_caps(
        &self,
        codec: NvdecCodec,
        chroma: ChromaFormat,
        bits: u32,
    ) -> Result<DecodeCapabilities, String> {
        if let Some(caps) = kept_capabilities(&self.address, codec, chroma, bits) {
            return Ok(caps);
        }
        (self.lease().gpu())
            .and_then(|gpu| decode_capabilities(&gpu, codec, chroma, bits))
            .map_err(|error| error.to_string())
    }
}

/// The GPU of `facts` opened on CUDA, by its PCI address, else its LUID, with the address CUDA
/// gives it; `Err` says why it opens none. Every session kind's threads and waits in the NVIDIA
/// crate run on `runtime`, an encoder's made before any decoder's too, and the crate arms the
/// runtime's exit gate as CUDA loads, as a VA display takes its runtime as it opens.
fn open_gpu(facts: &NvidiaGpu, runtime: &Arc<dyn Runtime>) -> Result<(String, Arc<Gpu>), String> {
    let by_luid = |luid| {
        Gpu::open(&GpuSelector::Luid(luid))
            .map(|gpu| (gpu.info().pci_bus_id.clone(), Arc::new(gpu)))
    };
    match (facts.pci, facts.luid) {
        (Some((domain, bus, slot, function)), luid) => {
            let pci = format!("{domain:04x}:{bus:02x}:{slot:02x}.{function:x}");
            reims_vgpu_video::nvidia::use_runtime(runtime);
            let pci_err = match Gpu::open(&GpuSelector::PciBusId(pci.clone())) {
                Ok(gpu) => return Ok((pci, Arc::new(gpu))),
                Err(error) => error,
            };
            let Some(luid) = luid else {
                return Err(format!("CUDA opens no GPU at {pci} ({pci_err})"));
            };
            by_luid(luid).map_err(|luid_err| {
                format!("CUDA opens no GPU at {pci} ({pci_err}) or LUID {luid:02x?} ({luid_err})")
            })
        }
        (None, Some(luid)) => {
            reims_vgpu_video::nvidia::use_runtime(runtime);
            by_luid(luid)
                .map_err(|error| format!("CUDA opens no GPU for LUID {luid:02x?} ({error})"))
        }
        (None, None) => Err("the GPU lists no PCI address or LUID".to_owned()),
    }
}

/// The check of what `device`'s GPU, of `facts`, reads of CUDA's writes into the memory it exports
/// ([`landing_check`]), run now on the GPU's CUDA context, opened for it: for a bug report, beside
/// the one each device's video makes. `Err` says why it did not run.
pub(crate) fn check_landing<P: Platform>(
    device: &P::Device,
    facts: &NvidiaGpu,
    runtime: &Arc<dyn Runtime>,
) -> Result<LandingCheck, String> {
    if facts.vendor_id != NVIDIA_VENDOR {
        return Err(format!(
            "the GPU ({:#06x}) is not NVIDIA's",
            facts.vendor_id
        ));
    }
    let (_, gpu) = open_gpu(facts, runtime)?;
    landing_check::check::<P>(device, &gpu, runtime)
}

/// `buffer`'s memory imported on `gpu`; `Err` says why not.
fn import<P: Platform>(buffer: &P::Buffer, gpu: &Arc<Gpu>) -> Result<ImportedBuffer, String> {
    import_exported(buffer.export_memory()?, gpu)
}

/// The memory `exported` names imported on `gpu`; `Err` says why not.
fn import_exported(exported: ExportedMemory, gpu: &Arc<Gpu>) -> Result<ImportedBuffer, String> {
    #[cfg(unix)]
    let handle = exported.fd;
    #[cfg(windows)]
    let handle = exported.handle;
    ImportedBuffer::import(
        gpu,
        handle,
        exported.allocation_size,
        exported.offset,
        exported.length,
        exported.dedicated,
    )
    .map_err(|error| format!("CUDA's import of an exportable buffer: {error}"))
}

/// NVDEC's caps that a stream's check may ask ([`declines`], [`declines_vp9`]) and the open does
/// not: HEVC's range extensions' and VP9's at 12 bits.
const ASKED_AHEAD: [(NvdecCodec, ChromaFormat, u32); 8] = [
    (NvdecCodec::Hevc, ChromaFormat::Yuv420, 12),
    (NvdecCodec::Hevc, ChromaFormat::Yuv422, 8),
    (NvdecCodec::Hevc, ChromaFormat::Yuv422, 10),
    (NvdecCodec::Hevc, ChromaFormat::Yuv422, 12),
    (NvdecCodec::Hevc, ChromaFormat::Yuv444, 8),
    (NvdecCodec::Hevc, ChromaFormat::Yuv444, 10),
    (NvdecCodec::Hevc, ChromaFormat::Yuv444, 12),
    (NvdecCodec::Vp9, ChromaFormat::Yuv420, 12),
];

/// Has the video crate keep the caps of [`ASKED_AHEAD`], before `gpu`'s context goes: 6 to 9 ms
/// each the first time (`decode_capabilities`), so not as the video opens. One NVDEC does not
/// answer is asked again by the stream's check.
fn ask_ahead(gpu: &Gpu) {
    for (codec, chroma, bits) in ASKED_AHEAD {
        if let Err(error) = decode_capabilities(gpu, codec, chroma, bits) {
            log::debug!("{NAME}'s caps of {codec:?} {chroma:?} at {bits} bits: {error}");
        }
    }
}

/// What NVDEC answers for `codec` at 4:2:0 and `bit_depth`, where it decodes it; a refused
/// query is logged.
fn supported(gpu: &Gpu, codec: NvdecCodec, bit_depth: u32) -> Option<DecodeCapabilities> {
    match decode_capabilities(gpu, codec, ChromaFormat::Yuv420, bit_depth) {
        Ok(caps) if caps.supported => Some(caps),
        Ok(_) => None,
        Err(error) => {
            log::warn!(
                kind:% = error;
                "hardware video: {NAME}'s caps of {codec:?} at {bit_depth} bits: {error}"
            );
            None
        }
    }
}

/// What NVDEC answers of a codec at a chroma format and a depth ([`decode_capabilities`]), or
/// why it answers nothing: the arm's own caps, which a session's start is checked against.
type CapsOf<'a> = &'a dyn Fn(NvdecCodec, ChromaFormat, u32) -> Result<DecodeCapabilities, String>;

/// Why NVDEC's decoders take none of `stream`'s pictures, a stream of `codec` the codec module
/// takes, by what `caps` answers: an HEVC stream of the range extensions as
/// [`declines_range_extensions`] says; a 4:2:0 stream of H.264, or of HEVC's Main or Main 10,
/// where the caps of its codec at 4:2:0 and its depth do not say NVDEC decodes it, at its size
/// among them ([`declines_by`]); any other; `None` where they decode it.
fn declines(caps: CapsOf<'_>, codec: u32, stream: &Stream) -> Option<String> {
    if codec == RGFX_VIDEO_CODEC_HEVC && stream.range_extensions {
        return declines_range_extensions(caps, stream);
    }
    if stream.chroma_format_idc != 1 || stream.range_extensions {
        return Some(format!(
            "{NAME}'s decoders land 4:2:0 pictures, and HEVC's range extensions where NVDEC \
             decodes them, alone"
        ));
    }
    let (nvdec, what) = match codec {
        RGFX_VIDEO_CODEC_H264 => (NvdecCodec::H264, "H.264"),
        RGFX_VIDEO_CODEC_HEVC => (NvdecCodec::Hevc, "HEVC 4:2:0"),
        other => return Some(format!("{NAME} decodes no codec {other} here")),
    };
    let (chroma, bits) = (ChromaFormat::Yuv420, u32::from(stream.luma_bits));
    declines_by(caps(nvdec, chroma, bits), what, chroma, bits, stream)
}

/// Why NVDEC's decoders take none of `stream`'s pictures, an HEVC stream of the range
/// extensions: `caps` of HEVC at the stream's chroma format and depth, which are to say it
/// decodes it ([`declines_by`]); `None` where they do.
fn declines_range_extensions(caps: CapsOf<'_>, stream: &Stream) -> Option<String> {
    let bits = u32::from(stream.luma_bits);
    let (chroma, what) = match stream.chroma_format_idc {
        1 => (ChromaFormat::Yuv420, "HEVC 4:2:0"),
        2 => (ChromaFormat::Yuv422, "HEVC 4:2:2"),
        3 => (ChromaFormat::Yuv444, "HEVC 4:4:4"),
        other => {
            return Some(format!(
                "{NAME} decodes HEVC of chroma_format_idc 1 to 3, not {other}"
            ));
        }
    };
    declines_by(
        caps(NvdecCodec::Hevc, chroma, bits),
        what,
        chroma,
        bits,
        stream,
    )
}

/// Why NVDEC's decoder of `answer`, the caps of `what` at `chroma` and `bits`, decodes none of
/// `stream`'s pictures: where they do not say it decodes it, into the output the decoder makes
/// of it (4:2:0 into `SurfaceFormat::Nv12` at 8 bits and `P016` past; 4:2:2 into `Nv16` and
/// `P216`; 4:4:4 into its three planes, `Yuv444` at 8 bits and `Yuv444_16Bit` past), at the
/// stream's size (`nMinWidth` and `nMinHeight` up to `nMaxWidth`, `nMaxHeight` and
/// `nMaxMBCount`), as the decoder's make checks them; `None` where they do.
fn declines_by(
    answer: Result<DecodeCapabilities, String>,
    what: &str,
    chroma: ChromaFormat,
    bits: u32,
    stream: &Stream,
) -> Option<String> {
    let caps = match answer {
        Ok(caps) => caps,
        Err(error) => return Some(format!("{NAME}'s caps of {what} at {bits} bits: {error}")),
    };
    let output = match (chroma, bits > 8) {
        (ChromaFormat::Yuv444, false) => SurfaceFormat::Yuv444,
        (ChromaFormat::Yuv444, true) => SurfaceFormat::Yuv444_16Bit,
        (ChromaFormat::Yuv422, false) => SurfaceFormat::Nv16,
        (ChromaFormat::Yuv422, true) => SurfaceFormat::P216,
        (_, true) => SurfaceFormat::P016,
        (_, false) => SurfaceFormat::Nv12,
    };
    let sizes = DecodeSizes {
        min: (caps.min_width, caps.min_height),
        max: (caps.max_width, caps.max_height),
        max_macroblocks: Some(caps.max_macroblocks),
    };
    if !caps.supported {
        Some(format!("{NAME} does not decode {what} at {bits} bits"))
    } else if !caps.output_formats.contains(&output) {
        Some(format!(
            "{NAME} writes {what} at {bits} bits as {:?}, not {output:?}",
            caps.output_formats
        ))
    } else {
        sizes.declines(
            &format!("{NAME} decodes {what}"),
            stream.width,
            stream.height,
        )
    }
}

/// `codec`'s decode, HEVC's ([`hevc_entry`]) or VP9's ([`vp9_entry`]), as `entry` says what NVDEC
/// decodes of it: whether at 8 bits (`eight`), and at 10 (`ten`), at the least of their sizes.
fn depths_caps(
    codec: u32,
    eight: Option<DecodeCapabilities>,
    ten: Option<DecodeCapabilities>,
    entry: fn(RgfxVideoCodecCaps, bool, bool) -> RgfxVideoCodecCaps,
) -> Option<RgfxVideoCodecCaps> {
    let answered: Vec<DecodeCapabilities> = [&eight, &ten].into_iter().flatten().cloned().collect();
    if answered.is_empty() {
        return None;
    }
    let caps = decode_caps(codec, &answered);
    Some(entry(caps, eight.is_some(), ten.is_some()))
}

/// Why NVDEC's decoders take none of `stream`'s pictures, a VP9 stream: where the arm lists a VP9
/// decoder (`caps`, [`vp9_entry`], which list profile 0 and profile 2 at 10 bits, 4:2:0), a profile
/// 2 stream at 12 bits, 4:2:0, by `nvdec`, NVDEC's caps of VP9 at 12 bits, which are to say it
/// decodes it into P016 at its size ([`declines_by`]); any other by `caps`: a profile, depth or
/// chroma format they lack, as profiles 1 and 3 are, or a size outside theirs; `None` where they
/// take it.
fn declines_vp9(
    caps: Option<&RgfxVideoCodecCaps>,
    nvdec: CapsOf<'_>,
    stream: &Stream,
) -> Option<String> {
    let Some(caps) = caps else {
        return Some(format!("{NAME} does not decode VP9"));
    };
    if (stream.profile, stream.luma_bits, stream.chroma_format_idc) == (2, 12, 1) {
        let (chroma, bits) = (ChromaFormat::Yuv420, 12);
        return declines_by(
            nvdec(NvdecCodec::Vp9, chroma, bits),
            "VP9 profile 2",
            chroma,
            bits,
            stream,
        );
    }
    let profile = match (stream.profile, stream.luma_bits, stream.chroma_format_idc) {
        (0, 8, 1) => RGFX_VIDEO_VP9_PROFILE_0,
        (2, 10, 1) => RGFX_VIDEO_VP9_PROFILE_2,
        _ => 0,
    };
    let (width, height) = (stream.width, stream.height);
    let [min_width, min_height] = caps.min_size;
    let [max_width, max_height] = caps.max_size;
    if caps.profiles & profile == 0 {
        Some(format!(
            "{NAME} does not decode VP9 profile {} at {} bits, chroma_format_idc {}",
            stream.profile, stream.luma_bits, stream.chroma_format_idc
        ))
    } else if width < min_width || height < min_height || width > max_width || height > max_height {
        Some(format!(
            "{NAME} decodes VP9 from {min_width}x{min_height} up to {max_width}x{max_height}, \
             not {width}x{height}"
        ))
    } else {
        None
    }
}

/// The caps of `codec`'s decode at the least of the sizes NVDEC answers in `answered`, at least
/// one; its profiles, formats, level and DPB are the caller's.
fn decode_caps(codec: u32, answered: &[DecodeCapabilities]) -> RgfxVideoCodecCaps {
    let least = |of: fn(&DecodeCapabilities) -> u32| answered.iter().map(of).min().unwrap_or(0);
    let most = |of: fn(&DecodeCapabilities) -> u32| answered.iter().map(of).max().unwrap_or(0);
    RgfxVideoCodecCaps {
        codec,
        direction: RGFX_VIDEO_DECODE,
        min_size: [most(|c| c.min_width), most(|c| c.min_height)],
        max_size: [least(|c| c.max_width), least(|c| c.max_height)],
        bitstream_alignment: 1,
        ..RgfxVideoCodecCaps::default()
    }
}

impl<P: Platform> GraphicsVideo<P> for Shared<P> {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        let decode = (self.0.h264.into_iter())
            .chain(self.0.hevc)
            .chain(self.0.vp9);
        decode.chain(self.0.encode.iter().copied()).collect()
    }

    fn encode_caps(&self, codec: &RgfxVideoCodecCaps) -> RgfxVideoEncodeCaps {
        encode::encode_caps(codec, &self.0.encoders)
    }

    fn session(&self, codec: u32, direction: u32) -> Option<Arc<dyn GraphicsVideoSession<P>>> {
        let video = &self.0;
        video.used();
        if direction == RGFX_VIDEO_ENCODE {
            let entry = (video.encode.iter()).find(|c| c.codec == codec)?;
            let caps = encode::encode_caps(entry, &video.encoders);
            let gpu = video.encode_lease();
            let encoder = encode::NvencHostEncoder::new(
                &gpu,
                codec,
                &video.encoders,
                entry,
                &caps,
                video.filler(&gpu),
            );
            let session = HostEncodeSession::new(
                &video.device,
                Arc::clone(&video.runtime),
                codec,
                ENCODE_NAME,
                Box::new(encoder),
            )?;
            return Some(Arc::new(session));
        }
        let annex_b = match codec {
            _ if direction != RGFX_VIDEO_DECODE => return None,
            RGFX_VIDEO_CODEC_H264 if video.h264.is_some() => AnnexBCodec::H264,
            RGFX_VIDEO_CODEC_HEVC if video.hevc.is_some() => AnnexBCodec::Hevc,
            _ => return None,
        };
        let gpu = video.lease();
        let mut annex_b = AnnexBDecoder::new(&gpu, annex_b, &video.runtime);
        // A picture NVDEC failed lands as NVDEC left it, and the pictures after it decode from
        // it, as a Mac's hardware decoders hand them on, H.264's and HEVC's: rather than as zeros
        // where AppleGVA's H.264 path reports no failure (docs/video/bugs.md, D25), or as a
        // failed command buffer, which AppleGVA's HEVC path answers for the rest of the session.
        annex_b.copy_failed_pictures();
        let decoder = NvdecDecoder {
            decoder: annex_b,
            gpu,
            video: Arc::clone(video),
            declined: Arc::new(AtomicBool::new(false)),
        };
        let clock = Arc::clone(&video.runtime);
        let session = HostVideoSession::new(&video.device, clock, codec, NAME, Box::new(decoder))?;
        Some(Arc::new(session))
    }

    fn imports_device_caches(&self) -> CacheImports {
        self.0.lands()
    }

    /// For a decoder, an encoder, or CUDA's contexts, that the GPU has no memory for (the NVIDIA
    /// crate's `OnDemand::give_back_by`).
    fn gives_back_memory(&self, gives: Box<dyn Fn() -> String + Send + Sync>) {
        let gives: Arc<dyn Fn() -> String + Send + Sync> = Arc::from(gives);
        let to_encodes = Arc::clone(&gives);
        self.0.gpu.give_back_by(move || gives());
        self.0.encodes_on.give_back_by(move || to_encodes());
    }

    fn on_encodes_refused(&self, refused: Box<dyn Fn() + Send + Sync>) {
        self.0.encodes_on.on_no_more(refused);
    }

    /// NVDEC's decoders land in any memory: by the GPU, into its view registered with CUDA, or
    /// by the CPU.
    fn guest_decodes(&self) -> bool {
        true
    }

    /// One for each codec NVENC encodes a profile of (`encode::guest_encoders`).
    fn guest_encoders(&self) -> Vec<Encoder> {
        encode::guest_encoders(&self.0.encoders)
    }

    fn guest_encoder(
        &self,
        config: &EncoderConfig,
    ) -> Result<Box<dyn GuestEncoder<P>>, VideoError> {
        let video = &self.0;
        video.used();
        let gpu = video.encode_lease();
        let encoder = encode::NvGuestEncoder::new(&gpu, config, video.filler(&gpu))?;
        Ok(Box::new(encoder))
    }

    fn guest_av1(&self) -> Option<GuestAv1> {
        self.0.av1
    }

    fn guest_decoder(&self, codec: u32) -> Option<Box<dyn GuestDecoder<P>>> {
        let video = &self.0;
        video.used();
        let annex_b = match codec {
            RGFX_VIDEO_CODEC_H264 if video.h264.is_some() => AnnexBCodec::H264,
            RGFX_VIDEO_CODEC_HEVC if video.hevc.is_some() => AnnexBCodec::Hevc,
            HOST_VIDEO_CODEC_AV1 => {
                let av1 = video.av1?;
                AnnexBCodec::Av1(av1.limits())
            }
            RGFX_VIDEO_CODEC_VP9 if video.vp9.is_some() => AnnexBCodec::Vp9,
            _ => return None,
        };
        let gpu = video.lease();
        let mut decoder = AnnexBDecoder::new(&gpu, annex_b, &video.runtime);
        decoder.lands_range_extensions();
        let gathers = match video.imports() {
            Some(_) => Ok(Gathers {
                gpu,
                gatherer: Gatherer::new(Arc::clone(&video.gathers)),
                scratch: None,
                ended: None,
            }),
            None => Err(NO_IMPORTS.to_owned()),
        };
        Some(Box::new(NvGuestDecoder {
            decoder,
            gathers,
            gathered: 0,
        }))
    }

    /// 4:2:0 streams of Main and Main 10, and HEVC's range extensions where NVDEC decodes them,
    /// by NVDEC's own caps ([`declines`]); AV1's at the depths and sizes its caps list
    /// (`super::av1::declines`); and VP9's where NVDEC decodes the stream's profile at its depth
    /// and size, profile 2 at 12 bits by NVDEC's own caps too ([`declines_vp9`]).
    fn guest_declines(&self, codec: u32, stream: &Stream) -> Option<String> {
        if codec == HOST_VIDEO_CODEC_AV1 {
            return super::av1::declines(NAME, self.0.av1, stream);
        }
        let caps = |codec, chroma, bits| self.0.decode_caps(codec, chroma, bits);
        if codec == RGFX_VIDEO_CODEC_VP9 {
            return declines_vp9(self.0.vp9.as_ref(), &caps, stream);
        }
        declines(&caps, codec, stream)
    }
}

/// One session's decoder.
struct NvdecDecoder<P: Platform> {
    decoder: AnnexBDecoder,
    /// Its lease of the GPU, which its pictures share.
    gpu: GpuSource,
    /// The video it decodes on, whose imports of device caches its pictures land in.
    video: Arc<NvidiaVideo<P>>,
    /// Whether a picture of the session found its pages or its caches out of CUDA's reach, which
    /// is logged once.
    declined: Arc<AtomicBool>,
}

impl<P: Platform> NvdecDecoder<P> {
    /// The picture of the access unit `au`, its decode handed to NVDEC.
    fn picture(&mut self, au: &[u8]) -> Result<Option<AnnexBPicture>, BackendError> {
        match self.decoder.decode(au) {
            Ok(picture) => Ok(picture),
            Err(error) if error.is_picture_error() => Err(picture_error(error)),
            Err(error) => Err(error.into()),
        }
    }
}

/// A picture of an access unit decoded again, which lands nowhere. NVDEC decodes its pictures in
/// order and read the access unit within the call, so nothing waits for it: its surface goes back
/// to the decoder as it drops.
struct NvdecPassed;

impl PassedPicture for NvdecPassed {
    fn wait(self: Box<Self>) -> Result<(), BackendError> {
        Ok(())
    }
}

impl<P: Platform> HostDecoder<P> for NvdecDecoder<P> {
    fn parameter_sets(&mut self, sets: &[u8]) -> Result<(), BackendError> {
        Ok(self.decoder.parameter_sets(sets)?)
    }

    fn decode(
        &mut self,
        au: &[u8],
        _output: &DecodeOutput<P>,
    ) -> Result<Option<Box<dyn HostPicture<P>>>, BackendError> {
        Ok(self.picture(au)?.map(|picture| {
            Box::new(NvdecPicture {
                picture,
                gpu: self.gpu.clone(),
                video: Arc::clone(&self.video),
                declined: Arc::clone(&self.declined),
            }) as Box<dyn HostPicture<P>>
        }))
    }

    fn passes(&self) -> bool {
        true
    }

    /// No session on an NVIDIA GPU is saved: a VM that uses one is not suspended to disk.
    fn saves(&self) -> bool {
        false
    }

    fn pass(&mut self, au: &[u8]) -> Result<Option<Box<dyn PassedPicture>>, BackendError> {
        let picture = self.picture(au)?;
        Ok(picture.map(|_| Box::new(NvdecPassed) as Box<dyn PassedPicture>))
    }

    /// The GPU's context, opened on a thread as the session was made (module doc).
    fn opening(&self) -> Option<Box<dyn FnOnce() + Send>> {
        self.gpu.opening()
    }

    fn most_unlanded(&self) -> usize {
        AnnexBDecoder::SPARE_PICTURES
    }

    fn last_picture(&self) -> Option<PictureStart> {
        self.decoder.last_picture()
    }
}

impl<P: Platform> Drop for NvdecDecoder<P> {
    fn drop(&mut self) {
        let sent = self.decoder.bitstreams();
        log::info!(
            "hardware video: {NAME}: a session's access units: {} sent in place, {} gathered",
            sent.in_place,
            sent.gathered
        );
    }
}

/// A picture NVDEC decoded, as the session lands it.
struct NvdecPicture<P: Platform> {
    picture: AnnexBPicture,
    gpu: GpuSource,
    video: Arc<NvidiaVideo<P>>,
    declined: Arc<AtomicBool>,
}

impl<P: Platform> NvdecPicture<P> {
    /// Logs, once a session, and at info once per process (`kind`), why its pictures are copied
    /// by the CPU.
    fn decline(&self, why: &str) {
        if !self.declined.swap(true, Ordering::Relaxed) {
            log::info!(
                kind = why;
                "hardware video: {NAME}: a session's pictures are copied by the CPU: {why}"
            );
        }
    }

    /// Writes the picture into the output's planes: in their device caches, in their pages by
    /// the GPU, in the session's staging buffer by the GPU, or read back and copied by the CPU.
    /// Where the planes' crop is no taller than the picture's, the rows each plane holds below it for a coded picture
    /// ([`super::video_host::OutputPlane::rows_held`]) take the picture's coded rows there, as
    /// many as it has (H.264's 1088 of a 1080-row crop), as a Mac's decoder writes them into its
    /// surface; a plane taller than the picture keeps the zeros past it ("A short picture").
    fn land_planes(&mut self, to: &mut Landing<'_, P>) -> Result<(), BackendError> {
        let (luma, chroma) = (to.luma, to.chroma);
        let sample = u64::try_from(self.picture.bytes_per_sample()).unwrap_or(u64::MAX);
        if luma.width.checked_mul(sample) != Some(luma.row_bytes) {
            return Err(format!(
                "a picture of {sample}-byte samples for a luma plane of {} pixels in {} bytes",
                luma.width, luma.row_bytes
            )
            .into());
        }
        let (Ok(width), Ok(height)) = (u32::try_from(luma.width), u32::try_from(luma.height))
        else {
            return Err("a plane past 2^32 pixels".into());
        };
        // Each way writes the crop's `width` by `height` at most: a crop short of the planes
        // lands with zeros past it (`video_host`'s module docs, "A short picture").
        let (_, _, crop_width, crop_height) = self.picture.crop();
        to.writes_only(Extent::of_420(
            u64::from(crop_width.min(width)),
            u64::from(crop_height.min(height)),
            sample,
        ))?;
        let coded = height <= crop_height;
        let rows = |plane: &OutputPlane<P>| if coded { plane.rows_held } else { plane.height };
        let rows = (rows(luma), rows(chroma));
        let Ok(luma_rows) = u32::try_from(rows.0) else {
            return Err("a plane past 2^32 rows".into());
        };
        self.picture.take_rows(luma_rows);
        let size = (width, luma_rows);
        if self.write_in_cache(size, rows, to)? {
            return Ok(());
        }
        if self.write_in_place(size, rows, luma, chroma)? || self.write_staged(size, rows, to)? {
            return Ok(());
        }
        let read = self.picture.read_back(size)?;
        let source = |plane: &ReadPlane<'_>| SourcePlane {
            at: plane.bytes.as_ptr(),
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.bytes_per_row,
            rows: usize::try_from(plane.rows).unwrap_or(0),
        };
        let [luma, chroma] = &read.planes()[..] else {
            return Err("a 4:4:4 picture for a 4:2:0 output".into());
        };
        // SAFETY: each plane's rows lie in the decoder's staging memory, packed, which `read`
        // holds through the copy and which lies apart from the output's planes.
        unsafe { to.copy_rows(source(luma), source(chroma)) }
    }

    /// Writes the picture into `to`'s planes' device caches by a copy within the GPU, where both
    /// lie in caches CUDA imports, `rows` of the luma's and the chroma's: `Ok(true)` once there,
    /// `Ok(false)` where the caches are not to be had so.
    fn write_in_cache(
        &self,
        size: (u32, u32),
        rows: (u64, u64),
        to: &Landing<'_, P>,
    ) -> Result<bool, BackendError> {
        let (luma, chroma) = (to.luma, to.chroma);
        let Some(imports) = self.video.imports() else {
            return Ok(false);
        };
        let (Some(luma_cache), Some(chroma_cache)) = (&luma.cache, &chroma.cache) else {
            return Ok(false);
        };
        let gpu = &self.gpu.gpu()?;
        let imported = |plane: &OutputPlane<P>, cache: &MemoryIdentity| {
            imports.get_or_make(
                cache,
                0,
                || import_exported(plane.export(false)?, gpu),
                || "the device cache went".to_owned(),
            )
        };
        let luma_import = match imported(luma, luma_cache) {
            Ok(import) => import,
            Err(why) => {
                self.decline(&why);
                return Ok(false);
            }
        };
        let chroma_import = if chroma_cache.key() == luma_cache.key() {
            Arc::clone(&luma_import)
        } else {
            match imported(chroma, chroma_cache) {
                Ok(import) => import,
                Err(why) => {
                    self.decline(&why);
                    return Ok(false);
                }
            }
        };
        let (Some(luma_plane), Some(chroma_plane)) = (
            device_plane(luma, rows.0, &luma_import),
            device_plane(chroma, rows.1, &chroma_import),
        ) else {
            return Err("a plane past the host's address space".into());
        };
        let since = KeptMark::here();
        // SAFETY: the planes are the decode's output, which the guest writes no other way until
        // the command buffer that waits for the session's signal completes, and which lie apart
        // (the decode's check); the imports, which a late copy keeps, hold the caches' memory.
        let written = unsafe {
            (self.picture).write_into_device(size, luma_plane, chroma_plane, Box::new(()))
        };
        // A decode NVDEC failed, or work past its deadline, which may still write: the caches
        // are said written before the session's signal, a stall's once the work it kept, with
        // the imports, is let go.
        let written = match written {
            Ok(written) => written,
            Err(error) => {
                let failed = match &error {
                    reims_vgpu_video::nvidia::Error::Stalled(_) => Failed::Stalled(since),
                    _ => Failed::Stopped,
                };
                let planes: &[&OutputPlane<P>] = if chroma_cache.key() == luma_cache.key() {
                    &[luma]
                } else {
                    &[luma, chroma]
                };
                return Err(to.failed_in_caches(planes, failed, error.into()));
            }
        };
        match written {
            // The copies are done (the write waited for them): the device's reads of each cache,
            // or of its surface where the planes land there, see them once the platform acquired
            // what CUDA wrote, said before the session's signal lets a command buffer read the
            // picture.
            Ok(()) => {
                luma.external_write_done()?;
                if chroma_cache.key() != luma_cache.key() {
                    chroma.external_write_done()?;
                }
                Ok(true)
            }
            Err(why) => {
                self.decline(&why);
                Ok(false)
            }
        }
    }

    /// Writes the picture by the GPU into the session's staging buffer, `rows` of each plane,
    /// which lies in pages of the host's registered with CUDA, for the session to copy into the
    /// planes' device caches: `Ok(true)` once there, `Ok(false)` where a plane lies in no cache,
    /// or CUDA or the platform does not take the pages.
    fn write_staged(
        &self,
        size: (u32, u32),
        rows: (u64, u64),
        to: &mut Landing<'_, P>,
    ) -> Result<bool, BackendError> {
        let Some(staged) = to.staged_for_hardware()? else {
            return Ok(false);
        };
        let plane = |plane: &OutputPlane<P>, at: u64, rows: u64| {
            Some(MemoryPlane {
                memory: &*staged.memory,
                offset: usize::try_from(at).ok()?,
                bytes_per_row: usize::try_from(plane.bytes_per_row).ok()?,
                row_bytes: usize::try_from(plane.row_bytes).ok()?,
                rows: u32::try_from(rows).ok()?,
            })
        };
        let (Some(luma), Some(chroma)) = (
            plane(to.luma, staged.at[0], rows.0),
            plane(to.chroma, staged.at[1], rows.1),
        ) else {
            return Err("a plane past the host's address space".into());
        };
        let hold = Box::new(Arc::clone(&staged.memory));
        // SAFETY: the planes lie apart in the staging buffer (`Landing::staged_for_hardware`),
        // which the landing thread alone uses, and which it lets go of where the copy is not done
        // by its deadline; the pages stay mapped while `hold` lives.
        let written = unsafe { (self.picture).write_into(size, luma, chroma, hold) };
        match written {
            Ok(Ok(())) => {
                let luma = u64::from(self.picture.rows_at(size));
                to.wrote_rows([luma.min(rows.0), luma.div_ceil(2).min(rows.1)]);
                Ok(true)
            }
            Ok(Err(unwritten)) => {
                self.decline(&unwritten_why(unwritten));
                Ok(false)
            }
            Err(error) => {
                to.let_go_of_staging();
                Err(error.into())
            }
        }
    }

    /// Writes the picture into `luma` and `chroma`'s pages by the GPU, `rows` of each, where both
    /// lie in pages a device reaches: `Ok(true)` once there, `Ok(false)` where the pages are not
    /// to be had so.
    fn write_in_place(
        &self,
        size: (u32, u32),
        rows: (u64, u64),
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
    ) -> Result<bool, BackendError> {
        let (Some(luma_pages), Some(chroma_pages)) = (&luma.pages, &chroma.pages) else {
            return Ok(false);
        };
        let (Some(luma_plane), Some(chroma_plane)) = (
            memory_plane(luma, rows.0, luma_pages),
            memory_plane(chroma, rows.1, chroma_pages),
        ) else {
            return Err("a plane past the host's address space".into());
        };
        // Late copies keep the planes' mappings with CUDA's registrations of them.
        let hold = Box::new((luma_pages.clone(), chroma_pages.clone()));
        // SAFETY: the planes are the decode's output, which the guest writes no other way until
        // the command buffer that waits for the session's signal completes, and which lie apart
        // (the decode's check); the memories' views stay mapped while `hold` lives.
        let written = unsafe { (self.picture).write_into(size, luma_plane, chroma_plane, hold) };
        match written? {
            Ok(()) => Ok(true),
            Err(unwritten) => {
                self.decline(&unwritten_why(unwritten));
                Ok(false)
            }
        }
    }
}

/// `plane`'s first `rows` rows (its crop's, or the rows it holds), where it lies in its device
/// cache's import; `None` past the host's address space.
fn device_plane<'a, P: Platform>(
    plane: &OutputPlane<P>,
    rows: u64,
    import: &'a Arc<ImportedBuffer>,
) -> Option<DevicePlane<'a>> {
    Some(DevicePlane {
        buffer: import,
        offset: usize::try_from(plane.offset).ok()?,
        bytes_per_row: usize::try_from(plane.bytes_per_row).ok()?,
        row_bytes: usize::try_from(plane.row_bytes).ok()?,
        rows: u32::try_from(rows).ok()?,
    })
}

/// `plane`'s first `rows` rows (its crop's, or the rows it holds), where it lies in `pages`;
/// `None` past the host's address space.
fn memory_plane<'a, P: Platform>(
    plane: &OutputPlane<P>,
    rows: u64,
    pages: &'a PlanePages,
) -> Option<MemoryPlane<'a>> {
    let offset = (pages.buffer_offset.checked_add(plane.offset))
        .and_then(|offset| usize::try_from(offset).ok())?;
    Some(MemoryPlane {
        memory: &*pages.memory,
        offset,
        bytes_per_row: usize::try_from(plane.bytes_per_row).ok()?,
        row_bytes: usize::try_from(plane.row_bytes).ok()?,
        rows: u32::try_from(rows).ok()?,
    })
}

impl<P: Platform> HostPicture<P> for NvdecPicture<P> {
    fn land(mut self: Box<Self>, to: &mut Landing<'_, P>) -> Result<(), BackendError> {
        let landed = self.land_planes(to);
        if landed.is_ok()
            && let Some(status) = self.picture.copied_failed()
        {
            to.hardware_failed(format!(
                "NVDEC reports the picture's decode failed (status {status})"
            ));
        }
        landed
    }
}

/// A decoder of VideoToolbox's paravirtual path ([`GuestDecoder`]), whose pictures land in the
/// surface the guest lent (module doc): written there by the GPU where CUDA registers the view of
/// its pages, a 4:4:4 one through its scratch and the device's kernel, else read back and copied
/// by the CPU.
struct NvGuestDecoder<P: Platform> {
    decoder: AnnexBDecoder,
    /// Its GPU writes of 4:4:4 pictures, which end where its scratch is refused
    /// ([`Gathers::ended`]); `Err` says why it has none: CUDA imports no exportable buffer of the
    /// device.
    gathers: Result<Gathers<P>, String>,
    /// Its 4:4:4 pictures the GPU wrote so.
    gathered: u64,
}

/// A VideoToolbox decoder's GPU writes of its 4:4:4 pictures (module doc): its gatherer, and its
/// scratch, made at its first 4:4:4 picture and made again for a larger one.
struct Gathers<P: Platform> {
    /// The decoder's lease of the GPU.
    gpu: GpuSource,
    gatherer: Gatherer<P>,
    scratch: Option<Scratch<P>>,
    /// Why its GPU writes ended, if they did: the scratch's refusal (module doc).
    ended: Option<String>,
}

/// A decoder's scratch of 4:4:4 pictures (module doc): an exportable buffer of the device's that
/// CUDA imported, the picture's luma, Cb and Cr planes in it one after another, each `rows` rows
/// `pitch` bytes apart.
struct Scratch<P: Platform> {
    buffer: P::Buffer,
    import: Arc<ImportedBuffer>,
    pitch: u64,
    rows: u64,
}

impl<P: Platform> Scratch<P> {
    /// Where its planes lie.
    fn planar(&self) -> Planar {
        let plane = self.pitch * self.rows;
        Planar {
            planes: [0, plane, 2 * plane],
            pitch: self.pitch,
            step: 1,
            length: 3 * plane,
        }
    }
}

/// Why `unwritten` left a picture to the CPU's copy, counted as [`PAST_REGISTRATION_CODE`] where a
/// plane ran past its registration, the first such logged, the rest at debug (docs/conventions.md).
fn unwritten_why(unwritten: Unwritten) -> String {
    if unwritten.past_registration {
        reims_vgpu_vulkan::counted_warn!(
            PAST_REGISTRATION_CODE,
            "hardware video: {NAME}: a picture copied by the CPU, not by the GPU past what CUDA \
             pinned: {}",
            unwritten.why,
        );
    }
    unwritten.why
}

impl<P: Platform> Gathers<P> {
    /// Makes the decoder's scratch for a picture of `width` by `height`, where it has none as
    /// large (module doc): `Ok(Some)` says why the platform refused its zeros, none kept, for the
    /// next picture's ask to make one again; `Err` says why none is made.
    fn scratch_for(&mut self, (width, height): (u32, u32)) -> Result<Option<String>, String> {
        let (pitch, rows) = (
            u64::from(width).next_multiple_of(SCRATCH_PITCH),
            u64::from(height),
        );
        if (self.scratch.as_ref()).is_some_and(|s| s.pitch >= pitch && s.rows >= rows) {
            return Ok(None);
        }
        let (pitch, rows) = match self.scratch.take() {
            Some(kept) => (kept.pitch.max(pitch), kept.rows.max(rows)),
            None => (pitch, rows),
        };
        let length = (pitch.checked_mul(rows))
            .and_then(|plane| plane.checked_mul(3))
            .ok_or("a scratch past 2^64 bytes")?;
        let device = self.gatherer.device();
        let buffer = exportable::<P>(device, length, None, SurfaceHandle::Opaque)?;
        match self.gatherer.zero(&buffer, length) {
            Ok(()) => {}
            Err(Unblitted::Refused(why)) => return Ok(Some(format!("the scratch's {why}"))),
            Err(why) => return Err(format!("the scratch's {why}")),
        }
        let gpu = self.gpu.gpu().map_err(|error| error.to_string())?;
        let import = Arc::new(import::<P>(&buffer, &gpu)?);
        self.scratch = Some(Scratch {
            buffer,
            import,
            pitch,
            rows,
        });
        Ok(None)
    }
}

impl<P: Platform> NvGuestDecoder<P> {
    /// Logs, at info once per process (`kind`), why a picture was copied by the CPU.
    fn copied_because(why: &str) {
        log::info!(
            kind:% = why;
            "hardware video: {NAME}: a VideoToolbox picture copied by the CPU: {why}"
        );
    }
}

impl<P: Platform> GuestDecoder<P> for NvGuestDecoder<P> {
    fn forget_pictures(&mut self) {
        self.decoder.forget_pictures();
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
            (self.decoder.parameter_sets(parameter_sets)).map_err(video_error)?;
        }
        (self.decoder).make_room_for((output.layout.width, output.layout.height));
        let Some(mut picture) = self.decoder.decode(au).map_err(video_error)? else {
            return Ok(Decoded::Skipped);
        };
        if let Some([x, y, width, height]) = region {
            picture
                .crop_within(x, y, width, height)
                .map_err(VideoError::Unsupported)?;
        }
        let target = landing_target(&output.layout, output.memory)?;
        let sample = picture.bytes_per_sample();
        if target.pixel_format().bytes_per_sample() != sample {
            return Err(VideoError::Unsupported(format!(
                "a picture of {sample}-byte samples for a '{}' surface",
                output.layout.pixel_format
            )));
        }
        let four_four_four = picture.four_four_four();
        let chroma = picture.chroma();
        if target.pixel_format().chroma() != chroma {
            let chroma = chroma.name();
            return Err(VideoError::Unsupported(format!(
                "a {chroma} picture for a '{}' surface",
                output.layout.pixel_format
            )));
        }
        let size = (target.width(), target.height());
        let planes = target.planes();
        // The 4:4:4 picture by the GPU's gather, any other by CUDA's copies into the pages.
        let by = if four_four_four {
            LandedBy::Gpu
        } else {
            LandedBy::Hardware
        };
        let written = if four_four_four {
            self.gather(&picture, size, &planes, output.buffer)?
        } else {
            let [luma, chroma] = planes.map(|plane| MemoryPlane {
                memory: target.memory(),
                offset: plane.offset,
                bytes_per_row: plane.bytes_per_row,
                row_bytes: plane.row_bytes,
                rows: plane.rows,
            });
            // SAFETY: the planes are the surface's (`GuestTarget`'s check: apart, in order, each
            // inside its memory), which the guest's kext holds lent, its pages wired, until the
            // host's `rels`, sent once this returns, and which nothing of the host's writes
            // meanwhile; the registration the write keeps holds the view of its pages mapped.
            let written = unsafe { picture.write_into(size, luma, chroma, Box::new(())) };
            written.map_err(video_error)?.map_err(unwritten_why)
        };
        match written {
            Ok(()) => return Ok(Decoded::Landed(by)),
            Err(why) => Self::copied_because(&why),
        }
        let read = picture.read_back(size).map_err(video_error)?;
        let view = surface_view(output.memory)?;
        let length = output.memory.length();
        // SAFETY: the view's `size` bytes from `first` are the host's mapping of the surface's
        // pages, which `view.hold` keeps mapped until it drops after the copy, and the surface's
        // `length` bytes from `offset` lie inside them ([`surface_view`]); the guest's kext holds
        // the surface lent, its pages wired, until the host's `rels`, sent once this returns.
        let surface =
            unsafe { std::slice::from_raw_parts_mut(view.first.as_ptr().add(view.offset), length) };
        let read = read.planes();
        if four_four_four {
            interleave_planes(&read, &planes, surface, sample).map_err(VideoError::Malfunction)?;
            reims_vgpu_vulkan::answer::count_kind(CONVERTED_CODE);
        } else {
            copy_planes(&read, &planes, surface).map_err(VideoError::Malfunction)?;
        }
        drop(view);
        Ok(Decoded::Landed(LandedBy::Cpu))
    }

    /// Where CUDA imports the device's exportable buffers, and its GPU writes have not ended.
    fn lands_4_4_4_by_gpu(&self) -> bool {
        (self.gathers.as_ref()).is_ok_and(|route| route.ended.is_none())
    }

    fn decodes_regions(&self) -> bool {
        true
    }
}

impl<P: Platform> NvGuestDecoder<P> {
    /// Writes `picture`, a 4:4:4 one, into `planes` of the surface `buffer` lies over, by the GPU
    /// (module doc): `size` of its crop copied within the GPU into the decoder's scratch, then
    /// the kernel's pass from there into the surface. The outer `Err` is the picture's:
    /// `AnnexBPicture::write_4_4_4_into_device`'s, or a pass that failed once submitted. The inner
    /// says why it was not written so, for the CPU to copy it: a refusal before the pass was
    /// submitted, or the GPU writes' end.
    fn gather(
        &mut self,
        picture: &AnnexBPicture,
        size: (u32, u32),
        planes: &[TargetPlane; 2],
        buffer: Option<&P::Buffer>,
    ) -> Result<Result<(), String>, VideoError> {
        let route = match &mut self.gathers {
            Ok(route) => route,
            Err(why) => return Ok(Err(why.clone())),
        };
        if let Some(why) = &route.ended {
            return Ok(Err(format!("the GPU's writes ended: {why}")));
        }
        let Some(surface) = buffer else {
            return Ok(Err("no buffer of the device's over the surface".to_owned()));
        };
        let sample = picture.bytes_per_sample();
        if sample != 1 {
            return Ok(Err(format!("a 4:4:4 picture of {sample}-byte samples")));
        }
        // What the write takes of the crop, as its read back does.
        let (_, _, crop_width, crop_height) = picture.crop();
        let crop = (size.0.min(crop_width), size.1.min(crop_height));
        match route.scratch_for(crop) {
            Ok(None) => {}
            Ok(Some(refused)) => return Ok(Err(refused)),
            Err(why) => {
                route.ended = Some(why.clone());
                return Ok(Err(why));
            }
        }
        let Some(scratch) = &route.scratch else {
            return Ok(Err("no scratch".to_owned()));
        };
        let passes = match gathers(scratch.planar(), crop, planes, surface.length()) {
            Ok(passes) => passes,
            Err(why) => return Ok(Err(why)),
        };
        // Each plane of the scratch, its rows the crop's width.
        let plane = |at: u64| {
            Some(DevicePlane {
                buffer: &scratch.import,
                offset: usize::try_from(at).ok()?,
                bytes_per_row: usize::try_from(scratch.pitch).ok()?,
                row_bytes: usize::try_from(crop.0).ok()?,
                rows: u32::try_from(scratch.rows).ok()?,
            })
        };
        let [y, cb, cr] = scratch.planar().planes;
        let (Some(y), Some(cb), Some(cr)) = (plane(y), plane(cb), plane(cr)) else {
            return Ok(Err("a scratch past the host's address space".to_owned()));
        };
        // SAFETY: the scratch's planes lie apart, `pitch` times `rows` bytes each, in the
        // decoder's own buffer, which nothing else writes: no guest message names it, and the
        // kernel's last pass that read it was waited for; the import, which a late copy keeps,
        // holds its memory.
        let written = unsafe { picture.write_4_4_4_into_device(size, [y, cb, cr], Box::new(())) }
            .map_err(video_error)?;
        if let Err(why) = written {
            return Ok(Err(why));
        }
        if let Err(why) = scratch.buffer.external_write_done() {
            return Ok(Err(format!("the scratch's acquire: {why}")));
        }
        let source = scratch.buffer.clone_ref();
        match route.gatherer.gather(&source, surface, &passes) {
            Ok(()) => {}
            Err(Ungathered::Declined(why)) => return Ok(Err(why)),
            Err(Ungathered::Failed(why)) => {
                return Err(VideoError::Malfunction(format!(
                    "the GPU's write of a 4:4:4 picture into its surface: {why}"
                )));
            }
        }
        self.gathered += 1;
        Ok(Ok(()))
    }
}

impl<P: Platform> Drop for NvGuestDecoder<P> {
    fn drop(&mut self) {
        let sent = self.decoder.bitstreams();
        log::info!(
            "hardware video: {NAME}: a VideoToolbox session's access units: {} sent in place, {} \
             gathered",
            sent.in_place,
            sent.gathered
        );
        if self.gathered != 0 {
            log::info!(
                "hardware video: {NAME}: a VideoToolbox session's 4:4:4 pictures written by the \
                 GPU into their surfaces' two planes: {}",
                self.gathered
            );
        }
    }
}

/// The target a picture lands in: `layout` over `memory`, each plane bounded by its last row's
/// samples ([`GuestTarget::of_copies`]), as every way the arm lands a picture writes each row's
/// samples alone: CUDA's copies (`AnnexBPicture::write_into`, bounded so again), the 4:4:4
/// gather's words ([`gathers`]) and the CPU's copy ([`copy_planes`], [`interleave_planes`]). So
/// a tile of the surface's bottom row right of its first column, whose whole last row runs past
/// the surface, lands as any picture. `Unsupported` says why not.
fn landing_target<'a>(
    layout: &SurfaceLayout,
    memory: &'a dyn DeviceMemory,
) -> Result<GuestTarget<'a>, VideoError> {
    GuestTarget::of_copies(layout, memory).map_err(VideoError::Unsupported)
}

/// Copies the rows `read` holds, luma then chroma, into `planes` of `surface`, the surface's
/// bytes from its first: each row as far as the plane's rows hold it, as many rows as both have.
/// `Err` says where a plane's rows lie past the surface, or that `read` is not two planes;
/// nothing is written then.
fn copy_planes(
    read: &[ReadPlane<'_>],
    planes: &[TargetPlane; 2],
    surface: &mut [u8],
) -> Result<(), String> {
    let [luma, chroma] = read else {
        return Err(format!("{} planes read back for 2", read.len()));
    };
    let spans = [
        plane_span(luma, &planes[0], surface.len())?,
        plane_span(chroma, &planes[1], surface.len())?,
    ];
    for ((read, plane), (rows, row_bytes)) in [luma, chroma].into_iter().zip(planes).zip(spans) {
        copy_rows(read, plane, surface, rows, row_bytes);
    }
    Ok(())
}

/// Copies the rows a 4:4:4 picture's `read` holds, luma, Cb and Cr, into `planes` of `surface`
/// as [`copy_planes`] does: the luma as it lies, and Cb and Cr interleaved into the chroma plane,
/// a Cb and a Cr sample of `sample` bytes for each luma sample, Cb first, as the surface's 4:4:4
/// formats lay it ('444v', '444f'). `Err` says where a plane's rows lie past the surface or past
/// what was read back, or that `read` is not three planes; nothing is written then.
fn interleave_planes(
    read: &[ReadPlane<'_>],
    planes: &[TargetPlane; 2],
    surface: &mut [u8],
    sample: usize,
) -> Result<(), String> {
    let [luma, cb, cr] = read else {
        return Err(format!("{} planes read back for 3", read.len()));
    };
    let (pair, chroma) = (2 * sample.max(1), &planes[1]);
    let luma_span = plane_span(luma, &planes[0], surface.len())?;
    let samples = cb.bytes_per_row.min(cr.bytes_per_row) / sample.max(1);
    let (rows, row_bytes) = span(
        cb.rows.min(cr.rows),
        samples.saturating_mul(pair),
        chroma,
        surface.len(),
    )?;
    if !holds(cb, rows) || !holds(cr, rows) {
        return Err(format!("{rows} rows of Cb and Cr past what was read back"));
    }
    copy_rows(luma, &planes[0], surface, luma_span.0, luma_span.1);
    let pairs = row_bytes / pair;
    for row in 0..rows {
        let to = &mut surface[chroma.offset + row * chroma.bytes_per_row..][..pairs * pair];
        let cb = cb.bytes[row * cb.bytes_per_row..].chunks_exact(pair / 2);
        let cr = cr.bytes[row * cr.bytes_per_row..].chunks_exact(pair / 2);
        for ((to, cb), cr) in to.chunks_exact_mut(pair).zip(cb).zip(cr) {
            let (to_cb, to_cr) = to.split_at_mut(pair / 2);
            to_cb.copy_from_slice(cb);
            to_cr.copy_from_slice(cr);
        }
    }
    Ok(())
}

/// The rows and each one's bytes that a copy of `read` writes into `plane` ([`span`]), where
/// `read` holds them; `Err` where they lie past the surface's `surface` bytes.
fn plane_span(
    read: &ReadPlane<'_>,
    plane: &TargetPlane,
    surface: usize,
) -> Result<(usize, usize), String> {
    let (rows, row_bytes) = span(read.rows, read.bytes_per_row, plane, surface)?;
    if !holds(read, rows) {
        return Err(format!(
            "a plane at {} of {rows} rows {} bytes apart past the surface's {surface} bytes",
            plane.offset, plane.bytes_per_row
        ));
    }
    Ok((rows, row_bytes))
}

/// The rows of `plane`, of a surface of `surface` bytes, that a copy of `rows` rows of
/// `row_bytes` each writes, as many as both have, and each one's bytes, as far as the plane's
/// rows hold it; `Err` where they lie past the surface.
fn span(
    rows: u32,
    row_bytes: usize,
    plane: &TargetPlane,
    surface: usize,
) -> Result<(usize, usize), String> {
    let rows = usize::try_from(rows.min(plane.rows)).unwrap_or(usize::MAX);
    let row_bytes = row_bytes.min(plane.row_bytes);
    let end = match rows.checked_sub(1) {
        None => Some(plane.offset),
        Some(past) => (past.checked_mul(plane.bytes_per_row))
            .and_then(|bytes| bytes.checked_add(plane.offset))
            .and_then(|bytes| bytes.checked_add(row_bytes)),
    };
    match end {
        Some(end) if end <= surface => Ok((rows, row_bytes)),
        _ => Err(format!(
            "a plane at {} of {rows} rows {} bytes apart past the surface's {surface} bytes",
            plane.offset, plane.bytes_per_row
        )),
    }
}

/// Whether `read`'s bytes hold `rows` of its rows.
fn holds(read: &ReadPlane<'_>, rows: usize) -> bool {
    (rows.checked_mul(read.bytes_per_row)).is_some_and(|bytes| bytes <= read.bytes.len())
}

/// Copies `rows` of `read`'s rows, `row_bytes` of each, into `plane` of `surface`, a span
/// [`plane_span`] answered.
fn copy_rows(
    read: &ReadPlane<'_>,
    plane: &TargetPlane,
    surface: &mut [u8],
    rows: usize,
    row_bytes: usize,
) {
    for row in 0..rows {
        let from = &read.bytes[row * read.bytes_per_row..][..row_bytes];
        surface[plane.offset + row * plane.bytes_per_row..][..row_bytes].copy_from_slice(from);
    }
}

/// What a VideoToolbox decoder sees of `error`: a picture that predicts from a reference the
/// decoder does not hold as a missing reference; a stream that does not decode, or whose picture
/// NVDEC failed, as bad data; one NVDEC cannot decode as unsupported; a leading picture the
/// stream's random access skips as skipped; and the rest as the decoder's malfunction, a
/// picture smaller than NVDEC decodes among them, as Apple's decoders answer a size they do not
/// decode.
fn video_error(error: reims_vgpu_video::nvidia::Error) -> VideoError {
    use reims_vgpu_video::nvidia::Error;
    match error {
        Error::MissingReference(_) => VideoError::MissingReference(error.to_string()),
        Error::Bitstream(_) | Error::Picture(_) | Error::DecodeFailed(_) => {
            VideoError::BadData(error.to_string())
        }
        Error::Unsupported(why) => VideoError::Unsupported(why),
        Error::SkippedLeadingPicture(why) => VideoError::SkippedLeadingPicture(why),
        error => VideoError::Malfunction(error.to_string()),
    }
}

#[cfg(test)]
mod tests;
