//! VideoToolbox's hardware decoders as a Mac host's video arm ([`open`]): the decoders of an
//! arm64 guest's paravirtual VideoToolbox sessions (`super::vt`), on the host's own VideoToolbox
//! (`reims_vgpu_video::videotoolbox`).
//!
//! - **What it offers** is what the host answers: each profile, depth and chroma format whose
//!   session that requires the hardware decoder VideoToolbox makes
//!   ([`reims_vgpu_video::videotoolbox::hardware_offers`]), listed to the guest by profile
//!   ([`VtVideo::guest_decoder_list`]) at its codec's top level, as the arms list VP9's, the
//!   host answering no level. A stream of any other profile, depth or chroma format is declined
//!   at its session's start ([`VtVideo::guest_declines`]), and so is a VP9 or AV1 stream of a
//!   size the hardware makes no session of ([`vt::hardware_takes`]). The device's video caps hold a
//!   decode entry of each codec of whose profiles the caps name the host answers one
//!   ([`caps_of`]): an arm64 guest's kext serves its paravirtual decoders only where the caps list
//!   a decoder of H.264 or HEVC (`rgfxVtServesDecoders`, `guest/kext/src/RgfxVtRoutes.hpp`), and
//!   no x86-64 guest, whose video driver reads the rest of an entry, runs on a Mac host.
//! - **A picture lands by one GPU copy.** VideoToolbox decodes into IOSurfaces of its own pool,
//!   laid out as the guest's buffer attributes ask (`Dpba`: its format, rows aligned to 64 bytes
//!   and planes to 256), so each plane's rows lie at the guest surface's pitch. The device's GPU
//!   copies each plane from a buffer over the IOSurface's pages, the platform's import of them
//!   ([`Imports`]), into the Shared buffer over the guest surface's pages that the session hands
//!   over ([`GuestDecoder::lands_by_gpu`]): one copy a plane where the two pitches agree, else
//!   one a row. A real Mac's decoder writes the guest's surface itself, so this is a copy a
//!   picture more than a Mac makes: its bytes, the planes' rows, 3.1 MB a 1080p 8-bit picture
//!   and 6.2 MB a 10-bit one. Each picture so copied is counted ([`GPU_COPIED`]), with the KiB
//!   of its planes' rows ([`GPU_COPIED_KIB`]), and so is each import of an IOSurface it asks for,
//!   as made or kept from an earlier picture ([`IMPORTS_MADE`], [`IMPORTS_REUSED`]), which shows
//!   whether [`IMPORTS_KEPT`] holds the surfaces VideoToolbox's pool lends. On the M3 Max it does
//!   (measured, macOS 27.0.1, boots 85063 and 85159): each session's pool lent one
//!   IOSurface for all its pictures, each boot's 13 sessions making 13 imports and keeping them
//!   for its other 5044 and 5042 pictures.
//! - **Its output buffers** are asked in the pictures' own alignments, rows of 64 bytes and
//!   planes of 256 (`Dpba` and `TDsr`; `paravirt::OutputAlignment::PICTURES_OWN`), not in those
//!   the host's drivers write a picture in place at, which the VA-API and NVDEC arms ask: its
//!   pictures reach the lent pages by its own copy, at any pitch. With the drivers' rows, 2048
//!   bytes for a 1080p 8-bit picture, rt refused 92 of the guest's textures over the lent pages
//!   in place for their pitch (`rt-shape-in-place-refused-pitch`) and made 22 in place in a boot
//!   (**measured** on the M3 Max, macOS 27.0.1, job 85387), where with 64 the same boot's
//!   streams made 118 in place and none was refused for its pitch (job 85316).
//! - **The CPU's copy is the fallback**, through the host's view of the guest's pages, where the
//!   session hands no buffer or the platform takes no import: counted ([`CPU_COPIED`], logged once
//!   a reason), so that a run that takes it shows. It follows only a GPU copy refused before
//!   anything was committed: a copy that fails once committed fails the picture
//!   ([`Unblitted::Failed`]).

use std::sync::Arc;

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE,
    RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010, RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH,
    RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN, RGFX_VIDEO_HEVC_MAIN_10, RGFX_VIDEO_VP9_PROFILE_0,
    RGFX_VIDEO_VP9_PROFILE_2, RgfxVideoCodecCaps,
};
use reims_vgpu_video::codec::av1::obu::sequence_header_of;
use reims_vgpu_video::codec::encode::nal::split_annex_b;
use reims_vgpu_video::codec::vp9;
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::paravirt::{self, Decoded, EncoderConfig, LandedBy, Stream};
use reims_vgpu_video::videotoolbox::{
    self as vt, Codec, Decoder, Destination, EncoderOffer, Offer,
};
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::{Handle as _, HostRange, Platform};

use super::av1::{AV1_TOP_LEVEL, HOST_VIDEO_CODEC_AV1};
use super::decode::{GraphicsVideo, GraphicsVideoSession, GuestDecoder, GuestEncoder, GuestOutput};
use super::video_blit::{Unblitted, encode_blits};
use super::video_host::{H264_TOP_LEVEL, HEVC_TOP_LEVEL, begin, ended, queue_in};
use super::vt::surface_view;
use super::vt_encode::encoders_of;

mod encode;

use encode::VtGuestEncoder;

/// The counts' codes of a picture the GPU copied into the guest's surface, of the KiB of its
/// planes' rows, and of a picture the CPU copied there instead (module doc), the paravirtual
/// path's on every host (`super::vt`).
pub(crate) use super::vt::{CPU_COPIED, GPU_COPIED, GPU_COPIED_KIB};

/// The counts' code of an import of an IOSurface's memory made for a picture's copy (module doc).
pub(crate) const IMPORTS_MADE: &str = "video-vt-surface-imports-made";

/// The counts' code of an import of an IOSurface's memory kept from an earlier picture and used
/// for a picture's copy (module doc).
pub(crate) const IMPORTS_REUSED: &str = "video-vt-surface-imports-reused";

/// The label of a decoder's queue of its pictures' copies, and an encoder's of its frames'.
const QUEUE: &str = "reims-vgpu.graphics-video-vt-copy";

/// The page an import of an IOSurface's memory is made in multiples of: Apple silicon's 16 KiB.
const PAGE: usize = 16 * 1024;

/// The guest's buffer attributes' row and plane alignments (`paravirt`'s `Dpba`).
const BYTES_PER_ROW_ALIGNMENT: u32 = 64;
const PLANE_ALIGNMENT: u32 = 256;

/// How many IOSurfaces' imports a decoder keeps: VideoToolbox's pool lends a few again and again.
const IMPORTS_KEPT: usize = 8;

/// The host's VideoToolbox as its video arm, for `device`'s GPU copies, its encoders' waits on
/// `runtime`'s clock.
pub(crate) struct VtVideo<P: Platform> {
    offers: Vec<Offer>,
    encoders: Vec<EncoderOffer>,
    device: P::Device,
    runtime: Arc<dyn Runtime>,
}

/// The arm, where the host's VideoToolbox decodes anything the arm offers in hardware; `None`,
/// said at info, where it decodes none. What it encodes in hardware is said at info with it.
pub(crate) fn open<P: Platform>(
    device: &P::Device,
    runtime: Arc<dyn Runtime>,
) -> Option<Arc<dyn GraphicsVideo<P>>> {
    let offers = vt::hardware_offers();
    if offers.is_empty() {
        log::info!("hardware video: VideoToolbox decodes no codec of ours in hardware here");
        return None;
    }
    let encoders = vt::encoder_offers(&runtime);
    log::info!(
        "hardware video: VideoToolbox decodes in hardware: {offers:?}; encodes in hardware: \
         {encoders:?}"
    );
    Some(Arc::new(VtVideo::<P> {
        offers,
        encoders,
        device: device.clone_ref(),
        runtime,
    }))
}

/// The codec of the device's number `codec`, where VideoToolbox decodes it here.
fn codec_of(codec: u32) -> Option<Codec> {
    match codec {
        RGFX_VIDEO_CODEC_H264 => Some(Codec::H264),
        RGFX_VIDEO_CODEC_HEVC => Some(Codec::Hevc),
        RGFX_VIDEO_CODEC_VP9 => Some(Codec::Vp9),
        HOST_VIDEO_CODEC_AV1 => Some(Codec::Av1),
        _ => None,
    }
}

/// The decoder list's entries of `offers`: one a codec, its profiles in ascending order, at the
/// codec's top level (6.2, but AV1's 6.3), the host answering none.
pub(crate) fn decoder_list(offers: &[Offer]) -> Vec<paravirt::Decoder> {
    [
        (Codec::H264, paravirt::Codec::H264, H264_TOP_LEVEL),
        (Codec::Hevc, paravirt::Codec::Hevc, HEVC_TOP_LEVEL),
        (Codec::Vp9, paravirt::Codec::Vp9, vp9::TOP_LEVEL),
        (Codec::Av1, paravirt::Codec::Av1, AV1_TOP_LEVEL),
    ]
    .into_iter()
    .filter_map(|(codec, listed, max_level)| {
        let mut profiles: Vec<u32> = (offers.iter())
            .filter(|o| o.codec == codec)
            .map(|o| u32::from(o.profile_idc))
            .collect();
        profiles.sort_unstable();
        profiles.dedup();
        (!profiles.is_empty()).then_some(paravirt::Decoder {
            codec: listed,
            profiles,
            max_level,
        })
    })
    .collect()
}

/// Why `offers` decode none of `stream`, a stream of `codec`: no offer of its codec, profile,
/// chroma format and depth, or the hardware takes none of its size, as `takes` asks it
/// ([`vt::hardware_takes`]). A session refused for it at its start is an app's refused session in
/// the guest; one taken would fail each picture.
pub(crate) fn declines(
    offers: &[Offer],
    codec: Codec,
    stream: &Stream,
    takes: impl FnOnce(&Offer, u32, u32) -> Result<(), vt::VtError>,
) -> Option<String> {
    let offer = offers.iter().find(|o| {
        o.codec == codec
            && o.profile_idc == stream.profile
            && o.chroma_format_idc == stream.chroma_format_idc
            && o.bit_depth == stream.luma_bits
            && o.bit_depth == stream.chroma_bits
    });
    let Some(offer) = offer else {
        return Some(format!(
            "the host's VideoToolbox decodes no {codec:?} stream of profile {}, chroma format {} \
             at {} and {} bits in hardware",
            stream.profile, stream.chroma_format_idc, stream.luma_bits, stream.chroma_bits
        ));
    };
    let (width, height) = (stream.width, stream.height);
    takes(offer, width, height).err().map(|error| {
        format!(
            "the host's VideoToolbox decodes no {codec:?} stream of {width}x{height} in hardware: \
             {error}"
        )
    })
}

/// A codec's row of `caps_of`'s table: the codec, its wire number, its top level, and each profile
/// the caps name as its number and its bit.
type CodecBits = (Codec, u32, u32, &'static [(u8, u32)]);

/// The device's video caps of `offers` (module doc): a decode entry of each codec of which the
/// host answers a profile the caps name (H.264's Baseline, Main and High; HEVC's Main and Main
/// 10; VP9's 0 and 2), those profiles' bits, the 4:2:0 formats the host answers (NV12 at 8 bits,
/// P010 at 10) and the codec's top level, as the decoder list gives it. VideoToolbox answers no
/// picture sizes, so an entry gives none: the paravirtual path reads an entry's sizes only for a
/// decoder that lands parts of pictures, which this arm's do not.
pub(crate) fn caps_of(offers: &[Offer]) -> Vec<RgfxVideoCodecCaps> {
    let bits: [CodecBits; 3] = [
        (
            Codec::H264,
            RGFX_VIDEO_CODEC_H264,
            H264_TOP_LEVEL,
            &[
                (66, RGFX_VIDEO_H264_BASELINE),
                (77, RGFX_VIDEO_H264_MAIN),
                (100, RGFX_VIDEO_H264_HIGH),
            ],
        ),
        (
            Codec::Hevc,
            RGFX_VIDEO_CODEC_HEVC,
            HEVC_TOP_LEVEL,
            &[(1, RGFX_VIDEO_HEVC_MAIN), (2, RGFX_VIDEO_HEVC_MAIN_10)],
        ),
        (
            Codec::Vp9,
            RGFX_VIDEO_CODEC_VP9,
            vp9::TOP_LEVEL,
            &[(0, RGFX_VIDEO_VP9_PROFILE_0), (2, RGFX_VIDEO_VP9_PROFILE_2)],
        ),
    ];
    bits.into_iter()
        .filter_map(|(codec, number, max_level, profiles)| {
            let of_codec = || offers.iter().filter(move |o| o.codec == codec);
            let profiles = (profiles.iter())
                .filter(|&&(idc, _)| of_codec().any(|o| o.profile_idc == idc))
                .fold(0, |bits, &(_, bit)| bits | bit);
            let format = |depth, bit| {
                if of_codec().any(|o| o.chroma_format_idc == 1 && o.bit_depth == depth) {
                    bit
                } else {
                    0
                }
            };
            (profiles != 0).then(|| RgfxVideoCodecCaps {
                codec: number,
                direction: RGFX_VIDEO_DECODE,
                profiles,
                max_level,
                formats: format(8, RGFX_VIDEO_FORMAT_NV12) | format(10, RGFX_VIDEO_FORMAT_P010),
                bitstream_alignment: 1,
                ..RgfxVideoCodecCaps::default()
            })
        })
        .collect()
}

impl<P: Platform> GraphicsVideo<P> for VtVideo<P> {
    /// The caps of the host's offers ([`caps_of`]).
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        caps_of(&self.offers)
    }

    fn session(&self, _codec: u32, _direction: u32) -> Option<Arc<dyn GraphicsVideoSession<P>>> {
        None
    }

    fn guest_decoder(&self, codec: u32) -> Option<Box<dyn GuestDecoder<P>>> {
        let codec = codec_of(codec)?;
        Some(Box::new(VtGuestDecoder::<P> {
            codec,
            device: self.device.clone_ref(),
            parameter_sets: Vec::new(),
            session: None,
            imports: Imports::default(),
            #[cfg(test)]
            fail_makes: 0,
        }))
    }

    fn guest_decodes(&self) -> bool {
        true
    }

    fn guest_declines(&self, codec: u32, stream: &Stream) -> Option<String> {
        match codec_of(codec) {
            Some(codec) => declines(&self.offers, codec, stream, vt::hardware_takes),
            None => Some("the host's VideoToolbox decodes no such codec here".to_owned()),
        }
    }

    fn guest_decoder_list(&self) -> Option<Vec<paravirt::Decoder>> {
        Some(decoder_list(&self.offers))
    }

    /// The pictures' own ([`paravirt::OutputAlignment::PICTURES_OWN`]; the module doc, "Its
    /// output buffers").
    fn guest_output_alignment(&self, _: u32, _: u32, _: u32) -> paravirt::OutputAlignment {
        paravirt::OutputAlignment::PICTURES_OWN
    }

    /// The pictures' own, as [`Self::guest_output_alignment`]'s.
    fn guest_tile_alignment(&self) -> paravirt::OutputAlignment {
        paravirt::OutputAlignment::PICTURES_OWN
    }

    /// One encoder a codec of which the host's hardware encodes a profile
    /// ([`vt::encoder_offers`]), with those profiles and the largest picture any of them takes.
    fn guest_encoders(&self) -> Vec<paravirt::Encoder> {
        encoders_of((self.encoders.iter()).map(|o| (o.profile, o.max_width, o.max_height, false)))
    }

    fn guest_encoder(
        &self,
        config: &EncoderConfig,
    ) -> Result<Box<dyn GuestEncoder<P>>, VideoError> {
        let offered = (self.encoders.iter()).any(|o| o.profile == config.settings.profile);
        if !offered {
            return Err(VideoError::Unsupported(format!(
                "the host's VideoToolbox encodes no {:?} stream in hardware",
                config.settings.profile
            )));
        }
        let encoder = VtGuestEncoder::<P>::new(&self.device, &self.runtime, config)?;
        Ok(Box::new(encoder))
    }
}

/// A session's VideoToolbox decoder, made for its parameter sets, which VP9 has none of and AV1
/// its sequence header as, and the surfaces it lands in.
struct Session {
    decoder: Decoder,
    parameter_sets: Vec<u8>,
    destination: Destination,
}

/// A decoder of a guest's session: its VideoToolbox session, made at the first decode and again
/// at new parameter sets or another kind of surface, and the imports of the IOSurfaces its
/// pictures land in.
struct VtGuestDecoder<P: Platform> {
    codec: Codec,
    device: P::Device,
    /// The last parameter sets the guest gave (Annex B; AV1's sequence header OBU, from the
    /// session's record or, where that has none, from its first sample with one), kept apart from
    /// the session, so that a session not made is made at the next picture from them.
    parameter_sets: Vec<u8>,
    session: Option<Session>,
    imports: Imports<P>,
    /// How many of the next makes of a session a test fails, before VideoToolbox is asked.
    #[cfg(test)]
    fail_makes: usize,
}

/// The imports of IOSurfaces' memory, by their `IOSurfaceID` and base address, the newest last,
/// and the GPU's copies through them.
struct Imports<P: Platform> {
    kept: Vec<(u32, usize, P::Buffer)>,
    /// The copies' queue, made at the first.
    queue: Option<P::CommandQueue>,
    codes: Codes,
}

/// The counts' codes of [`Imports`]: of an import made and of one kept, of a copy and of the KiB
/// of its planes' rows.
struct Codes {
    made: &'static str,
    reused: &'static str,
    copied: &'static str,
    copied_kib: &'static str,
}

impl<P: Platform> Default for Imports<P> {
    /// A decoder's.
    fn default() -> Self {
        Self::counted(Codes {
            made: IMPORTS_MADE,
            reused: IMPORTS_REUSED,
            copied: GPU_COPIED,
            copied_kib: GPU_COPIED_KIB,
        })
    }
}

impl<P: Platform> Imports<P> {
    /// None yet, counted as `codes` from then on.
    fn counted(codes: Codes) -> Self {
        Self {
            kept: Vec::new(),
            queue: None,
            codes,
        }
    }

    /// Copies `copies` between `surface`, locked for it, and the guest's surface that `guest` lies
    /// over, into the guest's where `into_guest`, else out of it: by the GPU, on `device`, where
    /// the session has that buffer and the copy is not declined, else by `by_cpu`, told why
    /// (module doc).
    fn copy(
        &mut self,
        device: &P::Device,
        surface: &vt::Surface,
        guest: Option<&P::Buffer>,
        into_guest: bool,
        copies: &[PlaneCopy],
        by_cpu: impl FnOnce(&str) -> Result<(), VideoError>,
    ) -> Result<LandedBy, VideoError> {
        let length = surface.alloc_size().div_ceil(PAGE) * PAGE;
        let by_gpu = match guest {
            None => Err(Unblitted::Declined(
                "the session handed no buffer over the guest's surface".to_owned(),
            )),
            Some(guest) => (self.of(device, surface, length))
                .map_err(Unblitted::Declined)
                .and_then(|import| {
                    let queue = queue_in::<P>(&mut self.queue, device, QUEUE)
                        .map_err(|why| Unblitted::Declined(format!("the copies: {why}")))?;
                    let (from, to) = match into_guest {
                        true => (&import, guest),
                        false => (guest, &import),
                    };
                    gpu_copy::<P>(queue, from, to, copies)
                }),
        };
        match by_gpu {
            Ok(()) => {
                let bytes: usize = copies.iter().map(PlaneCopy::bytes).sum();
                reims_vgpu_vulkan::answer::count_kind(self.codes.copied);
                let kib = bytes.div_ceil(1024) as u64;
                reims_vgpu_vulkan::answer::count_measure_by(self.codes.copied_kib, kib);
                Ok(LandedBy::Gpu)
            }
            Err(Unblitted::Failed(why)) => Err(VideoError::Malfunction(why)),
            Err(why) => by_cpu(&why.to_string()).map(|()| LandedBy::Cpu),
        }
    }
}

/// The error of a session's make, to the arm: a session VideoToolbox will not make (-12906,
/// -12910, -12911) a stream it does not take, `kVTVideoDecoderBadDataErr` (-12909) bad data,
/// anything else its malfunction.
fn make_error(error: vt::VtError) -> VideoError {
    match error.status {
        -12909 => VideoError::BadData(error.to_string()),
        -12906 | -12910 | -12911 => VideoError::Unsupported(error.to_string()),
        _ => VideoError::Malfunction(error.to_string()),
    }
}

/// The error of a picture's decode, to the arm, as the host's VideoToolbox answered it, which the
/// guest's then answers (`super::vt`): `kVTVideoDecoderBadDataErr` (-12909) bad data,
/// `kVTVideoDecoderReferenceMissingErr` (-17694) a missing reference, which the guest is
/// answered with the frame dropped, `kVTVideoDecoderUnsupportedDataFormatErr` (-12910) a format
/// it does not take, and anything else, `kVTVideoDecoderMalfunctionErr` (-12911) among them, its
/// malfunction.
fn decode_error(error: vt::VtError) -> VideoError {
    match error.status {
        -12909 => VideoError::BadData(error.to_string()),
        -17694 => VideoError::MissingReference(error.to_string()),
        -12910 => VideoError::Unsupported(error.to_string()),
        _ => VideoError::Malfunction(error.to_string()),
    }
}

/// One plane's copy: its first byte in the source and the destination, their pitches, the bytes
/// of each row and the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneCopy {
    pub(crate) source: usize,
    pub(crate) source_pitch: usize,
    pub(crate) destination: usize,
    pub(crate) destination_pitch: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
}

impl PlaneCopy {
    /// Its copies, each (source offset, destination offset, bytes): one from its first row's
    /// first byte to its last row's last where the pitches agree, else one a row.
    pub(crate) fn runs(&self) -> Vec<(usize, usize, usize)> {
        if self.rows == 0 || self.row_bytes == 0 {
            return Vec::new();
        }
        if self.source_pitch == self.destination_pitch {
            let bytes = (self.rows - 1) * self.source_pitch + self.row_bytes;
            return vec![(self.source, self.destination, bytes)];
        }
        (0..self.rows)
            .map(|row| {
                (
                    self.source + row * self.source_pitch,
                    self.destination + row * self.destination_pitch,
                    self.row_bytes,
                )
            })
            .collect()
    }

    /// The bytes it copies: its rows'.
    pub(crate) fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// The end of its bytes in the source and in the destination.
    fn ends(&self) -> (usize, usize) {
        let span = |pitch: usize| (self.rows.saturating_sub(1)) * pitch + self.row_bytes;
        (
            self.source + span(self.source_pitch),
            self.destination + span(self.destination_pitch),
        )
    }
}

/// The copies of a picture whose planes lie as `source` (VideoToolbox's IOSurface's: offset,
/// pitch, width in elements, rows and bytes an element) into a guest surface laid out as
/// `destination`, inside `source_length` and `destination_length` bytes; `Err` says why not.
pub(crate) fn plane_copies(
    source: &[vt::SurfacePlane],
    destination: &[reims_vgpu_video::core::surfaces::PlaneLayout],
    source_length: usize,
    destination_length: usize,
) -> Result<Vec<PlaneCopy>, String> {
    if source.len() != destination.len() || source.is_empty() {
        return Err(format!(
            "a picture of {} planes for a surface of {}",
            source.len(),
            destination.len()
        ));
    }
    source
        .iter()
        .zip(destination)
        .map(|(s, d)| {
            let row_bytes = s.width * s.bytes_per_element;
            let copy = PlaneCopy {
                source: s.offset,
                source_pitch: s.bytes_per_row,
                destination: d.offset,
                destination_pitch: d.bytes_per_row,
                row_bytes,
                rows: s.height.min(d.height as usize),
            };
            let (source_end, destination_end) = copy.ends();
            if row_bytes > s.bytes_per_row || row_bytes > d.bytes_per_row {
                return Err(format!("rows of {row_bytes} bytes pass a plane's pitch"));
            }
            if source_end > source_length || destination_end > destination_length {
                return Err("a plane passes its memory".to_owned());
            }
            Ok(copy)
        })
        .collect()
}

impl<P: Platform> GuestDecoder<P> for VtGuestDecoder<P> {
    /// The next picture's decode makes a session of its own, from the sets kept apart from it.
    fn forget_pictures(&mut self) {
        self.session = None;
    }

    fn decode(
        &mut self,
        parameter_sets: &[u8],
        au: &[u8],
        output: &GuestOutput<'_, P>,
        region: Option<[u32; 4]>,
    ) -> Result<Decoded, VideoError> {
        if region.is_some() {
            return Err(VideoError::Unsupported(
                "the arm lands no part of a picture".to_owned(),
            ));
        }
        let destination = Destination {
            pixel_format: output.layout.pixel_format,
            width: output.layout.width,
            height: output.layout.height,
            bytes_per_row_alignment: BYTES_PER_ROW_ALIGNMENT,
            plane_alignment: PLANE_ALIGNMENT,
        };
        let codec = self.codec;
        let session = match codec {
            Codec::H264 | Codec::Hevc | Codec::Vp9 => self.session(parameter_sets, destination),
            Codec::Av1 => {
                let first = self.parameter_sets.is_empty();
                let sequence = sequence_header_of(parameter_sets)
                    .or_else(|| sequence_header_of(au).filter(|_| first));
                self.session(&sequence.unwrap_or_default(), destination)
            }
        }?;
        let units = units_of(codec, au);
        let Some(picture) = session.decoder.decode(&units).map_err(decode_error)? else {
            return Ok(Decoded::Skipped);
        };
        if picture.pixel_format() != output.layout.pixel_format {
            return Err(VideoError::Unsupported(format!(
                "a '{}' picture for a '{}' surface",
                picture.pixel_format(),
                output.layout.pixel_format
            )));
        }
        let surface = (picture.surface())
            .ok_or_else(|| VideoError::Malfunction("a picture in no IOSurface".to_owned()))?;
        let planes = (surface.planes())
            .ok_or_else(|| VideoError::Malfunction("an IOSurface's planes".to_owned()))?;
        let copies = plane_copies(
            &planes,
            &output.layout.planes,
            surface.alloc_size(),
            output.memory.length(),
        )
        .map_err(VideoError::Unsupported)?;
        let _lock = surface.lock_read().map_err(decode_error)?;
        let guest = output.buffer;
        let landed = self
            .imports
            .copy(&self.device, &surface, guest, true, &copies, |why| {
                copied_by_cpu(why);
                cpu_copy(&surface, output, &copies)
            })?;
        Ok(Decoded::Landed(landed))
    }

    /// Every picture, by the GPU's copy into the guest's pages (module doc).
    fn lands_by_gpu(&self) -> bool {
        true
    }
}

impl<P: Platform> VtGuestDecoder<P> {
    /// The session for `parameter_sets` (Annex B; empty: the last the guest gave) landing in
    /// `destination`: the one made, or a new one, made from the sets kept apart from it.
    fn session(
        &mut self,
        parameter_sets: &[u8],
        destination: Destination,
    ) -> Result<&mut Session, VideoError> {
        if !parameter_sets.is_empty() && parameter_sets != self.parameter_sets {
            self.parameter_sets = parameter_sets.to_vec();
        }
        if self.parameter_sets.is_empty() && self.codec != Codec::Vp9 {
            return Err(VideoError::BadData("no parameter sets yet".to_owned()));
        }
        let same = (self.session.as_ref()).is_some_and(|s| {
            s.destination == destination && s.parameter_sets == self.parameter_sets
        });
        if !same {
            self.session = None;
            #[cfg(test)]
            if self.fail_makes > 0 {
                self.fail_makes -= 1;
                return Err(VideoError::Malfunction("a test failed the make".to_owned()));
            }
            let sets = units_of(self.codec, &self.parameter_sets);
            let decoder =
                Decoder::new(self.codec, &sets, &destination, true).map_err(make_error)?;
            self.session = Some(Session {
                decoder,
                parameter_sets: self.parameter_sets.clone(),
                destination,
            });
        }
        self.session
            .as_mut()
            .ok_or_else(|| VideoError::Malfunction("no session".to_owned()))
    }
}

/// The units a decoder of `codec` takes `sample` as: its NAL units, which come in Annex B, or a
/// VP9 or AV1 sample, which comes as it is, whole.
fn units_of(codec: Codec, sample: &[u8]) -> Vec<&[u8]> {
    match codec {
        Codec::H264 | Codec::Hevc => split_annex_b(sample),
        Codec::Vp9 | Codec::Av1 => vec![sample],
    }
}

/// Notes `why` a picture was copied by the CPU: counted ([`CPU_COPIED`]), the first of each kind
/// of `why` logged, whatever decoder copied it, the rest at debug (docs/conventions.md).
fn copied_by_cpu(why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        CPU_COPIED, kind: why,
        "hardware video: a VideoToolbox picture copied by the CPU: {why}"
    );
}

impl<P: Platform> Imports<P> {
    /// The import of `surface`'s `length` bytes from its base address, made now or kept from an
    /// earlier picture in it; `Err` says why there is none.
    fn of(
        &mut self,
        device: &P::Device,
        surface: &vt::Surface,
        length: usize,
    ) -> Result<P::Buffer, String> {
        let base = (surface.base_address()).ok_or("an IOSurface with no base address")?;
        let key = (surface.id(), base.as_ptr() as usize);
        self.kept_or_made(key, || {
            let hold = (surface.retain()).ok_or("an IOSurface that would not be retained")?;
            // SAFETY: the surface's memory is mapped from its base address for its allocation,
            // rounded up to the page, while the surface lives, which the deallocator holds until
            // the platform runs it, once the buffer has gone.
            let bytes = unsafe { HostRange::new(HostPtr::from_ptr(base.as_ptr()), length as u64) };
            let made =
                device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(move || drop(hold))));
            match made {
                Some(buffer) => Ok(buffer),
                None => Err("the platform refused an import of the IOSurface".to_owned()),
            }
        })
    }

    /// The import kept for `key`, an IOSurface's ID and base address, used again, or the one
    /// `make` makes, kept as the newest, the oldest let go past [`IMPORTS_KEPT`]: each counted
    /// (a decoder's [`IMPORTS_REUSED`] and [`IMPORTS_MADE`]).
    fn kept_or_made(
        &mut self,
        key: (u32, usize),
        make: impl FnOnce() -> Result<P::Buffer, String>,
    ) -> Result<P::Buffer, String> {
        if let Some(at) = (self.kept.iter()).position(|&(id, at, _)| (id, at) == key) {
            let kept = self.kept.remove(at);
            let buffer = kept.2.clone_ref();
            self.kept.push(kept);
            reims_vgpu_vulkan::answer::count_measure(self.codes.reused);
            return Ok(buffer);
        }
        let buffer = make()?;
        reims_vgpu_vulkan::answer::count_measure(self.codes.made);
        if self.kept.len() == IMPORTS_KEPT {
            self.kept.remove(0);
        }
        self.kept.push((key.0, key.1, buffer.clone_ref()));
        Ok(buffer)
    }
}

/// Copies `copies` from `source` into `destination` on `queue`, and waits for the copy: a test's
/// slow device holds it done until its delay has passed since the commit
/// ([`Point::WriteWait`](reims_vgpu_video::video_delay::Point::WriteWait)), none in any other
/// build. Where it failed once committed ([`Unblitted::Failed`]), the GPU may write the guest's
/// surface still: the picture fails, with no copy of the CPU's.
fn gpu_copy<P: Platform>(
    queue: &P::CommandQueue,
    source: &P::Buffer,
    destination: &P::Buffer,
    copies: &[PlaneCopy],
) -> Result<(), Unblitted> {
    const WHAT: &str = "the picture's copy";
    let declined = |why: String| Unblitted::Declined(format!("{WHAT}: {why}"));
    let cb = begin::<P>(queue).map_err(declined)?;
    encode_blits::<P>(&cb, WHAT, |blits| {
        for (from, to, size) in copies.iter().flat_map(PlaneCopy::runs) {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(source),
                source_offset: from as u64,
                destination_buffer: Some(destination),
                destination_offset: to as u64,
                size: size as u64,
            };
            blits.one("a copy", copy)?;
        }
        Ok(())
    })?;
    (cb.commit()).map_err(|raise| declined(format!("its commit: {raise}")))?;
    let delay = reims_vgpu_video::video_delay::at(reims_vgpu_video::video_delay::Point::WriteWait);
    let done = ended::<P>(&cb, WHAT);
    delay.wait();
    done.map_err(Unblitted::Failed)
}

/// Copies `copies` from `surface`, locked for reading, into `output`'s pages by the CPU, through
/// the host's view of them.
fn cpu_copy<P: Platform>(
    surface: &vt::Surface,
    output: &GuestOutput<'_, P>,
    copies: &[PlaneCopy],
) -> Result<(), VideoError> {
    let base = (surface.base_address())
        .ok_or_else(|| VideoError::Malfunction("an IOSurface with no base address".to_owned()))?;
    let view = surface_view(output.memory)?;
    for copy in copies {
        for (from, to, size) in copy.runs() {
            // SAFETY: `from..from + size` lies inside the surface's allocation and `to..to +
            // size` inside the guest surface's `length` bytes (`plane_copies`' checks), which
            // lie inside the view ([`surface_view`]), which `view.hold` keeps mapped; the surface
            // is locked for reading, and the guest's kext holds its surface lent, its pages
            // wired, until the host's `rels`, sent once this returns.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    base.as_ptr().add(from),
                    view.first.as_ptr().add(view.offset + to),
                    size,
                );
            }
        }
    }
    drop(view);
    Ok(())
}

#[cfg(test)]
mod tests;
