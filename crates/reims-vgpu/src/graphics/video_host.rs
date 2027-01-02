//! The host's own video sessions on the reims-graphics device ([`HostVideoSession`]): hardware
//! video on a host API whose work no runtime queue carries (NVDEC, VA-API), whose pictures the
//! host lands in the decodes' output surfaces, and whose session event the host signals. A
//! backend gives the decoder ([`HostDecoder`]) and the way each of its pictures is written
//! ([`HostPicture`]); the rest, here, is the same for every backend:
//!
//! - **A decode** ([`GraphicsVideoSession::decode`]) hands the decoder its access unit, after the
//!   op's parameter sets ([`GraphicsVideoSession::parameter_sets`]), one call each, on the thread
//!   that takes the command buffer. The sets are handed over whatever becomes of the picture they
//!   came with, as the guest sends each once. The decoder starts the hardware's work and returns.
//!   A refusal of either faults the command buffer and spends no value of the event. The access
//!   unit is read in place, in the host bytes of the guest's bitstream buffer. The decode holds
//!   that buffer, and the output's, until its value is signalled, and the guest writes neither
//!   again before the command buffer that waits for the value completes. So a decoder may hand
//!   the hardware the access unit's bytes in place, to be read after the call returns.
//! - **While the hardware opens** ([`HostDecoder::opening`]: NVIDIA's context, 0.1 to 0.5 s), a
//!   session's decodes are not handed over on the thread that takes the command buffer: each
//!   spends its value, and its command buffer is committed as one whose picture lands. A thread of
//!   the session's (`reims-vgpu.graphics-video-open`, [`hand_on`]) waits for the hardware with no
//!   lock held, then hands the decoder each decode and its parameter sets in order, until none
//!   waits. The guest names the latest command buffer of each other queue of its process with each
//!   commit, and the host commits it after those (`super::decode`'s `commit_order`), so a wait on
//!   the thread that takes a decode would hold up every frame its process draws meanwhile, where
//!   the app decodes in its own process, as WebKit's GPU process does a page's H.264 video
//!   (docs/graphics-kext/design.md, item 16). A decode refused then fails its picture's landing, so
//!   its command buffer completes failed as one the session refused at once does; one that answers
//!   no picture completes as any, a new output's planes cleared.
//! - **Landing.** The picture the decoder answers goes to the session's landing thread
//!   (`reims-vgpu.graphics-video-land`). It lands the pictures in decode order, each in its own
//!   decode's output, and signals each decode's value once its picture is there. A decode that
//!   answers no picture (one the stream's random access skips, or one of the stream's pictures
//!   that does not decode: below) is signalled in its turn, and its output keeps its bytes. Each
//!   plane of an output lies in one of two places:
//!   - **The surface's pages**, the host bytes of the plane's buffer ([`OutputPlane::host`]).
//!     The backend's hardware writes them, or the CPU does ([`Landing::copy_rows`]).
//!   - **The surface's device cache** ([`VideoPlane::cached`]), the runtime's buffer in the GPU's
//!     own memory. The backend writes it on the GPU where it reaches the buffer (a copy on a
//!     runtime queue, or an import of the buffer's memory). Otherwise it writes host bytes the
//!     session stages the plane in ([`Landing::host`]), as it writes pages, and the session then
//!     copies them into the cache on a runtime queue of its own, waiting for the copy before the
//!     signal.
//!
//!   A picture that fails to land is logged and counted, and its value is signalled all the
//!   same: the command buffer goes on with its output as the landing left it, as a GPU decode's
//!   error leaves one. Where the hardware wrote the output's device caches, the caches are said
//!   written before the signal (`Landing::failed_in_caches`), so the device reads what it left
//!   there. Where its work ran past its deadline and may still write (a stall), the landing
//!   first waits up to `STALL_HOLD` for the work the backend kept to be let go, its device done
//!   with it, and the process dies past it: no read of the caches comes before their acquire,
//!   and none waits for them unbounded. Work the backend kept that writes nothing the landing
//!   lent it (`Unfinished::writes_lent`: NVDEC's decode that ran past its deadline before its
//!   copies were made, a read back's copies into the backend's staging, a stalled VA-API pool's
//!   own surfaces) is not waited for, up to `UNHELD_MOST` kept at once: the picture fails at
//!   once, as one whose work stopped, and the process lives. A picture the hardware answered
//!   failed that the backend lands all the same, as the hardware left it
//!   ([`Landing::hardware_failed`]), is logged and counted apart, and lands as any other: a
//!   Mac's hardware H.264 decoder hands such a picture on with no error (`super::nvidia`). A
//!   copy into the caches that the platform makes no blit encoder for, or whose staging copy it
//!   refuses, fails the picture's landing, counted as a failure to land of its own class: the
//!   caches never held the picture, so a reader would get their earlier bytes as one
//!   (`Stage::copy_with_caches`).
//!
//!   **A short picture**, one whose write covers less of a plane than its crop (each plane's
//!   `width` by `height` from its first byte: a stream smaller than the guest's surfaces), lands
//!   with zeros in the rest of the crop, on every way it lands: no texel past it keeps what the
//!   plane held, another picture's or the staging buffer's earlier bytes. The CPU's copy zeros
//!   past what it copies ([`Landing::copy_rows`]); a backend whose hardware writes the picture
//!   says first what it covers ([`Landing::writes_only`]), and the session zeros the rest of each
//!   plane in host bytes by the CPU, and clears a plane in a device cache whole on its queue,
//!   before the write. The rows past the crop that a plane holds for a coded picture
//!   ([`OutputPlane::rows_held`]) are no texels of it: they take the picture's coded rows below
//!   its crop where the backend has them and the plane's crop is no taller than the picture's
//!   (NVDEC's, `super::nvidia`, and VA-API's, `super::vaapi`), as a Mac's decoder writes its
//!   coded picture into its surface, and keep what they held otherwise. A plane in a device
//!   cache that the CPU's copy lands in is staged with them, and its copy into the cache takes
//!   the rows the CPU wrote ([`Landing::wrote_rows`]), or those the hardware wrote there by DMA,
//!   where it writes no cache itself ([`Landing::staged_for_hardware`]). A picture that
//!   fails to land in a new output's planes, whose fill its decode took as met
//!   (`SurfaceTarget::zeros`), has them cleared whole the same way, so they read the zeros the
//!   fill would have left ([`land_pictures`]).
//!
//!   **No picture's landing waits for the copy of the one before it.** A picture whose landing
//!   tells of its decode done ([`Landing::told_decoded`]) has nothing left but the GPU's work into
//!   its output's caches, issued by then or right after. The landing thread that lands it
//!   then gives the session's turn to land ([`Turn`]) to another, which takes the next picture:
//!   its copy goes to the GPU behind the last one's, and its decode is told done as the hardware
//!   finishes it, whatever else the GPU is at. On a Mac the video hardware writes a decode's
//!   output with no GPU work, so a program that keeps the GPU busy holds up no decode. A guest's
//!   player that sees its decodes held for half a second twice decodes key frames alone from
//!   then on, and a live stream, which sends no more of them, stands for good (docs/lessons.md,
//!   "A decode that waits for the GPU"). The pictures are signalled in decode order all
//!   the same, each after the one before it ([`Order`]), and every other landing keeps the turn to
//!   its end. A picture's own copy is waited for once those before it have landed, and its
//!   deadline counts from then: many copies behind a busy GPU are no stall of the last one's.
//!
//!   **Nor does a picture into an output that an earlier one still lands in hold the decodes.**
//!   A player that is late drops pictures and hands their outputs to its decoder again at once,
//!   while a busy GPU still holds the copies of the pictures it dropped. The later picture lies in
//!   a surface of the decoder's own, so its decode is told done and the turn given on; then its
//!   landing waits for the earlier one's signal before it writes anything of the output
//!   ([`Lander::wait_for_output`]). So the output takes its pictures one after another in decode
//!   order, and whoever reads it waits for the end of its own picture's command buffer as for any
//!   picture told of before its copy (`super::decode`'s video module docs, "Completed at the
//!   decode"). A backend that can't say that a decode is done ([`HostPicture::is_decoded`]) keeps
//!   the turn over that wait.
//!
//!   **An output the guest's GPU work still uses holds no decode whose picture lands by a copy.**
//!   The guest's app gives an output it was handed back to its decoder while the GPU still reads
//!   the picture in it, and the next picture there may not come over that one
//!   ([`super::decode::output_uses`]). The decode goes on: its picture, in a surface of the
//!   decoder's own, is told of as the hardware finishes it, in decode order as every other, and
//!   its landing waits for the uses to end before it writes anything of the output. A session
//!   whose decoder writes its pictures straight into their outputs
//!   ([`HostDecoder::decodes_into_outputs`]) waits for the uses before the decode instead: a copy
//!   in the picture's place waits for its own turn on the busy GPU, and so do those of the
//!   pictures after it. On an RX 550 beside pieces of 100 ms of another program's work, 39 of a
//!   stream's first 62 pictures were copied so and took 0.32 s each to land, and its player gave
//!   up, where the waits before the decodes were 2, of 0.12 s at most, in 1260 pictures
//!   (**measured**, Mesa 26.2.6, 2026-12-25, jobs 126965 and 126173).
//!
//!   A picture holds the hardware's surface until it has landed, so the session holds no more
//!   pictures unlanded than the decoder spares ([`HostDecoder::most_unlanded`]), nor than
//!   [`UNLANDED_BYTES`] of them past two: a decode past them waits, once its picture is decoded,
//!   for the oldest to land. The landing waits only for the hardware, so the wait ends.
//! - **A picture of the stream that does not decode** is answered with no picture
//!   ([`picture_error`], which the backend answers as its error, [`NotDecoded`], and the session
//!   takes as no picture), its command buffer completing as any other: one whose bytes do not
//!   read as its standard reads them, one that predicts from a picture the decoder does not
//!   hold (as a stream's first pictures do where it starts at a P picture), and, in an HEVC
//!   stream, one after a picture that did not decode, before the decoding starts afresh at an
//!   IRAP picture: the codec crate's `is_picture_error`. The session goes on: the H.264 pictures
//!   after one that did not decode decode and land as any (the codec crate's H.264 decoder),
//!   and HEVC's from the IRAP picture. A Mac's hardware decoders answer such a picture alone and
//!   go on (measured with VideoToolbox on a UHD 630, macOS 26.7.1): H.264's with no error, and
//!   for most of them an image it conceals; HEVC's with `kVTVideoDecoderBadDataErr` or
//!   `kVTVideoDecoderReferenceMissingErr` and no image. The output's earlier bytes, which the
//!   guest's decoder hands on here, are the device's own, not Apple's concealment. What is no
//!   picture's (a stream the decoder does not take, an `avcC` or `hvcC` record's error) and
//!   the hardware's or the host API's errors fault the command buffer. A session's first such
//!   picture is logged at `warn`, so a report at the default level shows that a guest was handed
//!   an output the picture did not land in (a new output's zeros, which show green), and its end
//!   counts them all.
//! - **What each decode hands the guest** is in one of three classes, which the session knows
//!   from its own state, with no pixel read: a picture that landed in the output; one that failed
//!   to land, or whose decode was refused at its take (its command buffer faulted), the output
//!   holding what it held before or the zeros of a failed landing's clear; and one that no
//!   decode ran for (the decode answered no picture), the output holding its earlier bytes (a
//!   new output's zeros). Each is counted per session, on its end line, and per process
//!   ([`HANDED_LANDED_CODE`], [`HANDED_FAILED_CODE`], [`HANDED_UNDECODED_CODE`]), in the
//!   counts a report at the default level holds, where those that landed are counted by how
//!   too ([`Way::code`]), and those the hardware failed ([`HARDWARE_FAILED_CODE`]).
//! - **After a picture the host failed** (its decoder or its memory refused, as where the card is
//!   full for a moment), an H.264 stream's next pictures predict from one the decoder never had,
//!   up to the next IDR picture, and the guest is told of none of it: its H.264 decoder takes
//!   every picture for decoded (docs/video/bugs.md, D25), and hands on the zeros of their new
//!   outputs, which show green. So the session keeps the stream from its last IDR picture on, up
//!   to [`REPLAY_MOST`] ([`KeptStream`]), and has it decoded again before the next picture, each
//!   picture landing nowhere ([`Decoding::recover`]): that picture and those after it are right
//!   again as soon as the host takes them. It tries at the first, second, fourth, eighth decode
//!   after the failure, and so on, each try ending at the first unit the host fails. An HEVC
//!   session's guest is told of the failure and ends the session, so nothing of its stream is
//!   kept.
//! - **The event** is a shared event, as the host signals it: the runtime holds a command
//!   buffer's wait for it on the host until the value is reached.
//! - **An end** ([`Drop`]) closes the landing threads' queue and waits up to [`TEARDOWN_WAIT`]
//!   for the last value: the threads land every picture they were given first. A picture keeps
//!   alive what it lands from, so a decoder may go before its last pictures land.
//! - **A session saved** ([`GraphicsVideoSession::saved`]), of a VM that is suspended, is the part
//!   of its stream its decoder's state follows from, not the hardware's pictures: from the last
//!   picture nothing after predicts past on, with the parameter sets in force
//!   ([`KeptStream`]). A session of a VM that can be suspended keeps a copy of it as it decodes
//!   ([`KEPT_MOST`] at most, past which the save is refused until the stream's next such picture),
//!   where its decoder can decode a picture that lands nowhere ([`HostDecoder::passes`]). A session
//!   made again hands its decoder those units at its next decode, before that decode's own, and
//!   none where that one starts afresh, as after a seek: a video left paused costs a load nothing.
//!
//! The session logs at `info` ("hardware video: ...") its start, with its codec; its first
//! decode, with its output's size, the picture its access unit started
//! ([`HostDecoder::last_picture`]: the first slice's type, `frame_num` and order count) and
//! whether it decoded; the first picture of each way it lands; and its counts at its end: its
//! pictures by the way each landed, the decodes that answered none and how many of them were
//! pictures of the stream that do not decode, the outputs they landed in ([`Outputs`]: how many
//! surfaces' memory, and the most of it live at once), and the time the CPU's copies of them
//! took.

#![allow(dead_code, reason = "each of the host's video arms uses a part of it")]

use std::any::Any;
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Weak, mpsc};
use std::time::Duration;

use reims_vgpu_graphics::wire::{
    RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_FORMAT_NV12, RGFX_VIDEO_FORMAT_P010,
    RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN,
    RGFX_VIDEO_HEVC_MAIN_10, RGFX_VIDEO_VP9_PROFILE_0, RGFX_VIDEO_VP9_PROFILE_2,
    RgfxVideoCodecCaps,
};
use reims_vgpu_video::codec::kept::{KEPT_MOST, KeptCodec, KeptStream, KeptUnit};
use reims_vgpu_video::codec::{PictureStart, vp9};
use reims_vgpu_video::core::device_memory::MemoryIdentity;
use reims_vgpu_video::core::device_wait::{KeptMark, Lingering, Polled, poll_until};
use reims_vgpu_video::core::runtime::{MonoTime, Runtime};
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::device::{GpuDevice as _, Owner};
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent as _};
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::ExportedMemory;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Texture as _};
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize, NsRange};
use reims_vgpu_vulkan::core::raise::{Raise, RaiseResult};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};
use reims_vgpu_vulkan::core::work::standby;

use super::decode::SurfaceTarget;
use super::decode::output_uses::OutputUses;
use super::decode::{
    Decoded, GraphicsVideoSession, Landed, PlanePages, VideoDecode, VideoPlane, op_fault,
};
#[cfg(windows)]
use super::drawn::DrawnTarget;
use super::video_blit::{Blits, Unblitted, encode_blits, finish};

#[cfg(all(test, any(target_os = "linux", windows)))]
pub(crate) use stage_pages::REFUSE_PAGES;
pub(crate) use stage_pages::StagePages;

/// How long a session's end waits for its last picture to land: 15 s, the hardware's own
/// deadline (`reims_vgpu_video::core::device_wait::DEVICE_WAIT`, 5 s) and [`STALL_HOLD`] after
/// it, the longest a landing whose work stalled holds before the process dies, so that an end
/// waits a held landing out. Ours.
pub(crate) const TEARDOWN_WAIT: Duration = Duration::from_secs(15);

/// The most bytes of pictures a session holds unlanded past two, whatever more of them its
/// decoder spares ([`HostDecoder::most_unlanded`]): 32 pictures of 3840x2160 at 8 bits, half a
/// second of 60 a second, and 16 at 10 bits; 57 of 2880x1620. Each is a surface of the
/// hardware's, made as the GPU falls behind, which VA-API's pool lets go again once the GPU caught
/// up (`reims_vgpu_video::vaapi`'s surfaces, `KEPT_FREE`). Ours.
const UNLANDED_BYTES: u64 = 384 << 20;

/// How long a picture's landing that failed in device caches when the hardware's work ran past
/// its deadline waits for that work to be let go, before it acquires the caches
/// (`Landing::failed_in_caches`); one's that failed so in its output's pages, before its failure
/// is signalled ([`hold_stalled_landing`]), each only for kept work that may write what the
/// landing lent (`Unfinished::writes_lent`); a VideoToolbox picture's that failed so in the
/// surface the guest lent, before its decoder answers (`super::vt`); and a Windows host's draw of
/// a picture into a cache's planes over Direct3D 11 textures, or a clear of them, past the
/// deadline, for the GPU still at it (`super::drawn`): 10 s on the session's clock, twice the
/// hardware's own deadline (`reims_vgpu_video::core::device_wait::DEVICE_WAIT`), so that the
/// work has 15 s from its first wait to finish. Ours. Past it, the process dies.
pub(crate) const STALL_HOLD: Duration = Duration::from_secs(10);

/// H.264's top level, 6.2 (`level_idc`), which the arms' entries give.
pub(crate) const H264_TOP_LEVEL: u32 = 62;

/// HEVC's top level, 6.2 (`general_level_idc`, 30 times the level).
pub(crate) const HEVC_TOP_LEVEL: u32 = 186;

/// `MTLResourceStorageModeShared`: the staging buffers' storage, host bytes the GPU reads.
const STORAGE_SHARED: u64 = 0;

/// Where a plane's staged bytes start in the staging buffer: the chroma plane's start, past the
/// luma plane's bytes, rounded up to this.
const STAGING_ALIGNMENT: u64 = 256;

/// The failures to land a session logs, one line each; the rest are counted.
const FAILURES_LOGGED: u64 = 8;

/// The code of a picture that did not land after its command buffer completed at its decode
/// (`super::decode`'s video module docs, "Completed at the decode"), carried to the session's
/// next decode whose own has not, which fails in its stead, its command buffer completing as one
/// whose picture did not land, so that the guest is told of the failure a decode or more late:
/// counted as the next
/// decode takes it (docs/conventions.md, "Each degradation is logged once per boot, then
/// counted").
pub(crate) const CARRIED_CODE: &str = "video-landing-failure-carried";

/// The code of a picture that did not land after its command buffer completed at its decode, of
/// the session's last decode: the session ended with no next decode to fail in its stead, so the
/// guest, told that the picture landed, is never told otherwise (`super::decode`'s video module
/// docs, "Completed at the decode"; docs/conventions.md, "Each degradation is logged once per
/// boot, then counted").
pub(crate) const UNTOLD_CODE: &str = "video-landing-failure-untold";

/// The code of a picture that failed to land while the hardware's work, which may still write
/// its output's pages, ran past its deadline: its failure, and the session's signal of its
/// value, which the decode's command buffer waits for, held until the device is done with the
/// work, up to [`STALL_HOLD`] ([`hold_stalled_landing`]; docs/conventions.md, "Each degradation
/// is logged once per boot, then counted").
pub(crate) const STALL_HELD_CODE: &str = "video-landing-stall-held";

/// The code of a VideoToolbox decoder's picture the CPU wrote into its surface's two planes from
/// a host surface of another layout: the range extensions' packed 4:2:2 and 4:4:4 samples a
/// VA-API driver decodes into (YUY2, Y210, Y212, Y410, Y412, and XYUV where the GPU's gather does
/// not take it) split into luma and Cb/Cr pairs, and NVDEC's three 4:4:4 planes interleaved into
/// two where the GPU's gather does not take them: one CPU pass a picture that a Mac, whose
/// decoder writes the guest's format, does not make (docs/conventions.md, "Each degradation is
/// logged once per boot, then counted").
pub(crate) const CONVERTED_CODE: &str = "video-pictures-cpu-converted";

/// The code of a VA-API encode session whose driver refused the quality level its settings ask
/// for and coded at another, the nearest it takes, or at its own (the VA crate's encoder docs,
/// "The quality level"): one a session, its first said on a line of its own, as a session's
/// answer to its quality is (`vaapi::encode`'s `said_quality`). A quality is a hint of speed
/// against quality, so the guest's stream is coded as asked in every other way.
pub(crate) const QUALITY_ADJUSTED_CODE: &str = "video-encode-quality-level-adjusted";

/// The code of an encode's frame read from its source's plane images, its cache's surface's
/// ([`OutputPlane::image`]), rather than its cache's buffer: by NVENC's filler's copy, VA-API's
/// fill kernel or a staging copy for an upload, one count a frame, per process.
pub(crate) const ENCODE_FILLS_FROM_PLANE_CODE: &str = "video-encode-fills-from-plane";

/// The code of an encode's frame read from its source's pages, as the CPU wrote them last, rather
/// than its cache: each plane whose cache's fill the command buffer's begin left owed copied by
/// the host's CPU into a Shared buffer the encoder reads (the decoder's `surface_cache` module
/// doc, "Encodes from the pages"), one count a frame, per process.
pub(crate) const ENCODE_FILLS_FROM_PAGES_CODE: &str = "video-encode-fills-from-pages";

/// The bytes of one texel of a plane image of a video cache's surface, by its pixel format
/// (`MTLPixelFormatR8Unorm`, `RG8Unorm`, `R16Unorm` and `RG16Unorm`, and their `Uint` twins);
/// `None` for any other.
pub(crate) fn plane_texel_bytes(pixel_format: u64) -> Option<u64> {
    match pixel_format {
        10 | 13 => Some(1),
        20 | 23 | 30 | 33 => Some(2),
        60 | 63 => Some(4),
        _ => None,
    }
}

/// The code of a decode's picture handed to the guest that landed in its output (the module
/// docs, "What each decode hands the guest"), counted per process.
pub(crate) const HANDED_LANDED_CODE: &str = "video-pictures-handed-landed";

/// The code of a picture the hardware answered its decode failed, which landed all the same as the
/// hardware left it ([`Landing::hardware_failed`]), counted per process.
pub(crate) const HARDWARE_FAILED_CODE: &str = "video-pictures-hardware-failed";

/// The code of a decode's picture handed to the guest that failed to land, or whose decode was
/// refused at its take (the module docs, "What each decode hands the guest"), counted per
/// process.
pub(crate) const HANDED_FAILED_CODE: &str = "video-pictures-handed-failed";

/// The code of a stream decoded again after a picture the host failed, so that the pictures after
/// it are right again (the module docs, "After a picture the host failed"), counted per process.
pub(crate) const REPLAYED_CODE: &str = "video-stream-decoded-again";

/// The most bytes of a session's H.264 stream kept to be decoded again after a picture the host
/// failed: a second between IDR pictures at 128 Mbit/s. Past it, the pictures up to the next IDR
/// picture are lost as well. Ours.
const REPLAY_MOST: usize = 16 << 20;

/// The code of a decode's picture handed to the guest that no decode ran for: the decode
/// answered none, a picture of the stream that does not decode among them (the module docs,
/// "What each decode hands the guest"), counted per process.
pub(crate) const HANDED_UNDECODED_CODE: &str = "video-pictures-handed-undecoded";

/// A backend's error: what it could not do, which the session logs or faults the command buffer
/// with.
pub(crate) type BackendError = Box<dyn std::error::Error + Send + Sync>;

/// A backend's decoder of one codec's Annex-B access units, in decode order, whose session is a
/// [`HostVideoSession`].
pub(crate) trait HostDecoder<P: Platform>: Send + 'static {
    /// Takes parameter sets (H.264's SPS and PPS, HEVC's VPS, SPS and PPS), NAL units in Annex-B
    /// form, which make no picture. The bytes are the op's, gone once this returns.
    fn parameter_sets(&mut self, sets: &[u8]) -> Result<(), BackendError>;

    /// Starts the decode of the access unit `au`, NAL units in Annex-B form, after the parameter
    /// sets the session handed it, and answers its picture, which the session lands in the
    /// decode's output; `None` for a picture the stream's random access skips (a RASL picture
    /// after a CRA picture at the stream's start), and for one of the stream's pictures that does
    /// not decode, which it answers as the error [`picture_error`] makes ([`NotDecoded`]), whose
    /// output gets nothing. Any other error faults the command buffer.
    ///
    /// `au` lies in the guest's bitstream buffer, in place. Its bytes stay mapped and as they are
    /// until the picture answered has landed ([`HostPicture::land`] returned), or, where none is
    /// answered, until the session signals the decode's value: the hardware may read them there
    /// after this returns.
    ///
    /// `output` is the decode's output, where the picture lands; a decoder whose hardware writes
    /// the picture straight into it reads it here (`super::vaapi`).
    fn decode(
        &mut self,
        au: &[u8],
        output: &DecodeOutput<P>,
    ) -> Result<Option<Box<dyn HostPicture<P>>>, BackendError>;

    /// Whether it takes access units whose pictures land nowhere ([`Self::pass`]): false, the
    /// default, where its session decodes nothing again, neither in a later process nor after a
    /// picture the host failed.
    fn passes(&self) -> bool {
        false
    }

    /// Whether its session is saved with a VM that is suspended, and goes on in another process:
    /// where it [`passes`](Self::passes) access units, unless the backend says not.
    fn saves(&self) -> bool {
        self.passes()
    }

    /// Starts the decode of the access unit `au` as [`Self::decode`] does, for the pictures after
    /// it alone: its own lands nowhere. Answers what tells it done, up to which `au` stays as it
    /// is, or `None` for a picture the stream's random access skips.
    fn pass(&mut self, _au: &[u8]) -> Result<Option<Box<dyn PassedPicture>>, BackendError> {
        Err("the decoder lands every picture".into())
    }

    /// Whether its hardware writes its pictures straight into their outputs, so that a decode into
    /// an output the guest's GPU work still uses waits for that work (the module docs): false, the
    /// default, where each lands by a copy, which waits alone.
    fn decodes_into_outputs(&self) -> bool {
        false
    }

    /// The most pictures it lets its session hold unlanded, queued for the landing thread or
    /// landing, beside its references and the picture being decoded: a picture holds the
    /// hardware's surface until it has landed, and the decoder has this many to spare. A decode
    /// that would hold one more waits, once its picture is decoded, for the oldest to land. One
    /// at the least.
    fn most_unlanded(&self) -> usize;

    /// What waits until the decoder's hardware is open, where a decode handed over now would wait
    /// for that; `None`, the default, where none would. The session then hands its decodes on from
    /// a thread of their own (the module docs, "While the hardware opens").
    fn opening(&self) -> Option<Box<dyn FnOnce() + Send>> {
        None
    }

    /// The picture the access unit last handed to [`Self::decode`] started, whether it decoded
    /// or not, which the session logs of its first decode; `None` where it started none (no
    /// slice, or a first slice header that did not parse), or the decoder reads no headers.
    fn last_picture(&self) -> Option<PictureStart> {
        None
    }
}

/// A picture of [`HostDecoder::pass`]'s, which lands nowhere.
pub(crate) trait PassedPicture: Send {
    /// Returns once its decode is done.
    fn wait(self: Box<Self>) -> Result<(), BackendError>;
}

/// A decoded picture, which the session's landing thread lands in its decode's output.
pub(crate) trait HostPicture<P: Platform>: Send {
    /// Waits until its decode is done, whatever is still to land of it, ahead of a landing that
    /// waits for its output's other uses: whether it is, and the guest may be told of it
    /// ([`Landing::decode_done`]). False, the default, where the backend cannot say, or where the
    /// decode failed, which its landing then answers.
    fn is_decoded(&mut self) -> bool {
        false
    }

    /// Writes the picture into `to`'s planes, cropped to them (each plane's `width` by `height`
    /// from its first byte), once its decode is done, and returns once it is there: the session
    /// signals its value right after (or copies its staged planes first). It writes each plane
    /// where it lies: by its hardware, into the planes' buffers or their host bytes
    /// ([`Landing::host`]), or by the CPU ([`Landing::copy_rows`]). It keeps alive what it reads.
    fn land(self: Box<Self>, to: &mut Landing<'_, P>) -> Result<(), BackendError>;
}

/// One plane of a decode's output, as a picture lands in it: the op's plane
/// ([`VideoPlane`]), its buffer held until the decode's signal.
pub(crate) struct OutputPlane<P: Platform> {
    /// The buffer the plane lies in: over the surface's pages, or its device cache (`cached`).
    pub(crate) buffer: P::Buffer,
    /// The plane's first byte in the buffer.
    pub(crate) offset: u64,
    /// Bytes from one of its rows to the next.
    pub(crate) bytes_per_row: u64,
    /// The bytes of one of its rows.
    pub(crate) row_bytes: u64,
    /// Its width in pixels.
    pub(crate) width: u64,
    /// Its height in pixels: the rows of the picture's crop it holds.
    pub(crate) height: u64,
    /// The rows the surface holds from the plane's first, `bytes_per_row` apart, each
    /// `row_bytes`: `height`, or more where the op's `output_rows` says the surface holds the
    /// picture's coded rows (half as many chroma rows), and they lie in the buffer. A backend
    /// that writes whole coded rows in place may write these.
    pub(crate) rows_held: u64,
    /// Whether the buffer is the surface's device cache, in the GPU's own memory, with no host
    /// bytes.
    pub(crate) cached: bool,
    /// The host address of the plane's first byte, in the surface's pages; `None` in a device
    /// cache.
    pub(crate) host: Option<HostPtr>,
    /// The memory the buffer lies in, as a device reaches it in place ([`VideoPlane::pages`]);
    /// `None` in a device cache, and in memory of another kind.
    pub(crate) pages: Option<PlanePages>,
    /// The identity of the device cache the buffer is, where `cached` and the cache's memory was
    /// made for the host's video ([`VideoPlane::cache`]); of the cache's surface, where the plane
    /// lands there (`surface`).
    pub(crate) cache: Option<MemoryIdentity>,
    /// The plane's image in its cache's surface, where the plane is an encode's source that
    /// reads the surface's planes ([`VideoPlane::image`]): the frame there, which a fill or a
    /// staging copy reads rather than `buffer`, whose bytes then lack the guest's writes.
    pub(crate) image: Option<P::Texture>,
    /// Where the plane lands in its cache's surface ([`VideoPlane::surface`]): the plane there,
    /// which `offset`, `bytes_per_row`, `rows_held` and `cache` then say of, in the surface's
    /// memory rather than the buffer.
    pub(crate) surface: Option<SurfaceTarget<P>>,
    /// Where the plane lands in its cache's surface over Direct3D 11 textures
    /// ([`VideoPlane::drawn`]): the plane there, whose picture is drawn into the texture under it,
    /// or else copied into its image by the CPU's copy.
    #[cfg(windows)]
    pub(crate) drawn: Option<DrawnTarget<P>>,
}

impl<P: Platform> OutputPlane<P> {
    /// Says that the host's video wrote the plane's memory, its cache's buffer or its surface,
    /// and that the caller waited for those writes (`Buffer::external_write_done`); `Err` says
    /// why the device will not read them.
    pub(crate) fn external_write_done(&self) -> Result<(), String> {
        match &self.surface {
            Some(target) => target.memory.external_writes_done(),
            None => self.buffer.external_write_done(),
        }
    }

    /// The plane's memory, its cache's buffer's (`Buffer::export_memory`, `dma_buf` for
    /// `Buffer::export_dma_buf`) or its surface's (`SurfaceMemory::export`, whose handle its
    /// cache's make chose), with what an import names; `Err` says why not.
    pub(crate) fn export(&self, dma_buf: bool) -> Result<ExportedMemory, String> {
        match (&self.surface, dma_buf) {
            (Some(target), _) => target.memory.export(),
            (None, true) => self.buffer.export_dma_buf(),
            (None, false) => self.buffer.export_memory(),
        }
    }

    /// Whether the plane lands in its cache's surface (`surface`, or on Windows `drawn`).
    pub(crate) fn in_surface(&self) -> bool {
        #[cfg(unix)]
        return self.surface.is_some();
        #[cfg(windows)]
        {
            self.surface.is_some() || self.drawn.is_some()
        }
    }
}

/// One plane's host bytes, which a picture lands in ([`Landing::host`]).
pub(crate) struct HostPlane<P: Platform> {
    /// The buffer whose host bytes they are: the plane's own, over the surface's pages, or the
    /// session's staging buffer, which outlives the landing while it is not made again for a
    /// larger picture.
    pub(crate) buffer: P::Buffer,
    /// The host address of the plane's first byte.
    pub(crate) at: HostPtr,
    /// Bytes from one of its rows to the next.
    pub(crate) bytes_per_row: u64,
    /// The bytes of one of its rows.
    pub(crate) row_bytes: u64,
    /// The rows of the picture's crop.
    pub(crate) rows: u64,
    /// The rows that may be written, `rows` or more ([`OutputPlane::rows_held`]).
    pub(crate) rows_held: u64,
    /// Whether the bytes are staged for a copy into the plane's device cache.
    pub(crate) staged: bool,
}

impl<P: Platform> HostPlane<P> {
    /// The bytes from the plane's first to the end of its last row that may be written.
    pub(crate) fn len(&self) -> u64 {
        plane_end(0, self.bytes_per_row, self.rows_held, self.row_bytes).unwrap_or(0)
    }
}

/// Both planes' host bytes ([`Landing::host`]).
pub(crate) struct HostPlanes<P: Platform> {
    pub(crate) luma: HostPlane<P>,
    pub(crate) chroma: HostPlane<P>,
}

/// The rows of one plane of a picture in host memory, which [`Landing::copy_rows`] copies.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourcePlane {
    /// The plane's first byte.
    pub(crate) at: *const u8,
    /// Bytes from one of its rows to the next.
    pub(crate) bytes_per_row: usize,
    /// The bytes of one of its rows that hold the picture.
    pub(crate) row_bytes: usize,
    /// Its rows.
    pub(crate) rows: usize,
}

impl SourcePlane {
    /// The plane's rows, from its first row's first byte to its last row's last.
    pub(crate) fn bytes(&self) -> Result<&[u8], BackendError> {
        let len = (self.rows.checked_sub(1))
            .and_then(|rows| rows.checked_mul(self.bytes_per_row))
            .and_then(|before| before.checked_add(self.row_bytes))
            .ok_or("an empty source plane")?;
        // SAFETY: the plane's rows lie in host bytes the session holds until the frame's signal,
        // which nothing writes before it (`video_host::encode`'s module doc), for as long as
        // `self`, the encode thread's, lives.
        Ok(unsafe { std::slice::from_raw_parts(self.at, len) })
    }
}

/// What a picture's write covers of one plane, from its first byte ([`Landing::writes_only`]):
/// the bytes of each row from its first, and the rows from its first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Extent {
    pub(crate) row_bytes: u64,
    pub(crate) rows: u64,
}

impl Extent {
    /// Nothing of the plane: a write that covers none of it, whose plane is zeros whole.
    pub(crate) const NONE: Extent = Extent {
        row_bytes: 0,
        rows: 0,
    };

    /// What a 4:2:0 picture of `width` by `height` luma samples of `sample` bytes covers of its
    /// planes from their first byte, the luma's then the chroma's: the chroma's rows half as
    /// many, rounded up, and its rows a pair of samples for every two columns, the last one too
    /// where the width is odd.
    pub(crate) fn of_420(width: u64, height: u64, sample: u64) -> [Extent; 2] {
        [
            Extent {
                row_bytes: width.saturating_mul(sample),
                rows: height,
            },
            Extent {
                row_bytes: width.div_ceil(2).saturating_mul(sample.saturating_mul(2)),
                rows: height.div_ceil(2),
            },
        ]
    }

    /// Whether it covers a plane's crop of `rows` rows of `row_bytes` each.
    fn covers(self, row_bytes: u64, rows: u64) -> bool {
        self.row_bytes >= row_bytes && self.rows >= rows
    }
}

/// A picture's landing in its decode's output ([`HostPicture::land`]).
pub(crate) struct Landing<'a, P: Platform> {
    /// Gives the session's turn to land to the next picture ([`Lander::give_turn`]), once.
    next: &'a dyn Fn(),
    /// Waits until the session's pictures before this one have landed.
    before: &'a dyn Fn(),
    /// The output's luma plane.
    pub(crate) luma: &'a OutputPlane<P>,
    /// The output's chroma plane.
    pub(crate) chroma: &'a OutputPlane<P>,
    stage: &'a mut Stage<P>,
    /// The clock the CPU's copy is timed on: the video crates' runtime's.
    clock: &'a dyn Runtime,
    /// Where each plane in a device cache is staged in `stage`'s buffer, once asked.
    staged: Option<Staged>,
    /// What the backend's write covers of each plane, luma's then chroma's, once it said so
    /// ([`Landing::writes_only`]): the planes staged after are zeroed past it.
    only: Option<[Extent; 2]>,
    /// Whether the CPU copied the picture.
    by_cpu: bool,
    /// Whether the GPU copied the picture into the output's caches from a scratch the hardware
    /// wrote ([`Landing::copied_by_gpu`]).
    by_gpu_copy: bool,
    /// Whether the hardware decoded the picture straight into the output's planes
    /// ([`Landing::decoded_there`]).
    decoded: bool,
    /// What the hardware answered of a decode it failed whose picture lands all the same
    /// ([`Landing::hardware_failed`]).
    hardware_failed: Option<String>,
    /// When the CPU's copy of the picture started, once [`Landing::host_for_cpu`] answered.
    cpu_from: Option<MonoTime>,
    /// How long [`Landing::copy_rows`]'s copy took.
    cpu_took: Option<Duration>,
    /// Whether the picture landed, for the command buffer that waits for it, which its decode's
    /// end may complete ([`Landing::decode_done`]).
    landed: &'a Arc<Landed>,
}

/// Where the hardware writes a picture's planes in the staging buffer's pages
/// ([`Landing::staged_for_hardware`]).
pub(crate) struct StagedPages {
    /// The pages, the hardware's to register.
    pub(crate) memory: Arc<StagePages>,
    /// Each plane's first byte in them, the luma's then the chroma's: its rows lie at the plane's
    /// own pitch.
    pub(crate) at: [u64; 2],
}

/// Where the planes in a device cache are staged in the staging buffer: each one's first byte;
/// and the rows the CPU wrote of each from its first where it wrote more than the crop's
/// ([`Landing::wrote_rows`]), which the copy into its cache takes too, as many as the plane holds
/// ([`OutputPlane::rows_held`]); 0 where it wrote the crop's alone.
#[derive(Clone, Copy, Debug, Default)]
struct Staged {
    luma: Option<u64>,
    chroma: Option<u64>,
    rows: [u64; 2],
}

impl<P: Platform> Landing<'_, P> {
    /// Says that the picture's decode is done, and what is left of its landing is work into the
    /// output's device caches, issued already or by this thread next, which every reader of the
    /// output waits for: where both planes lie in caches, the command buffer that waits for the
    /// picture may post its completion now ([`Landed::decoded`]; `super::decode`'s video module
    /// docs, "Completed at the decode"), and the session's next picture lands beside the rest of
    /// this one's landing (the module docs, "Landing").
    pub(crate) fn told_decoded(&self) {
        if self.luma.cached && self.chroma.cached {
            self.landed.decoded();
            (self.next)();
        }
    }

    /// [`Self::told_decoded`], and returns once the pictures before this one have landed, whose
    /// GPU work comes first, so that a deadline from here is of this one's work alone. Said by the
    /// VA-API arm's video processing into the caches, its work issued, and its decode there, and on
    /// Windows by its draw into a cache's surface over Direct3D 11 textures (`super::vaapi`,
    /// `super::drawn`).
    pub(crate) fn decode_done(&self) {
        if self.luma.cached && self.chroma.cached {
            self.told_decoded();
            (self.before)();
        }
    }

    /// Says that the hardware decoded the picture straight into the output's planes, so that
    /// nothing was copied (`super::vaapi`).
    pub(crate) fn decoded_there(&mut self) {
        self.decoded = true;
    }

    /// Says that the GPU copied the picture into the output's device caches from a scratch the
    /// hardware wrote (`super::vaapi`'s GPU copier): it lands staged by the hardware and copied.
    pub(crate) fn copied_by_gpu(&mut self) {
        self.by_gpu_copy = true;
    }

    /// Says that the hardware answered the picture's decode failed, `why`, and that the picture
    /// lands all the same, as the hardware left it: the session counts and logs it, and signals
    /// its value as any landed picture's.
    pub(crate) fn hardware_failed(&mut self, why: String) {
        self.hardware_failed = Some(why);
    }

    /// The host bytes the picture's planes land in: each plane's own in the surface's pages, and,
    /// for a plane in a device cache, the session's staging buffer at the plane's pitch, which the
    /// session copies into the cache once the landing returns: its crop's rows, and those below it
    /// the CPU wrote too ([`Self::wrote_rows`]).
    pub(crate) fn host(&mut self) -> Result<HostPlanes<P>, BackendError> {
        let staged = match self.staged {
            Some(staged) => staged,
            None => {
                let (staged, total) = self.places()?;
                if let Some(total) = total {
                    self.stage.buffer_of(total)?;
                }
                self.staged = Some(staged);
                if let Some(only) = self.only {
                    self.zero_staged(staged, only)?;
                }
                staged
            }
        };
        let plane = |p: &OutputPlane<P>, at: Option<u64>| -> Result<HostPlane<P>, BackendError> {
            match (at, p.host) {
                (Some(at), _) => {
                    let buffer = self.stage.buffer.as_ref().ok_or("no staging buffer")?;
                    Ok(HostPlane {
                        buffer: buffer.clone_ref(),
                        at: buffer.contents().wrapping_add(at),
                        bytes_per_row: p.bytes_per_row,
                        row_bytes: p.row_bytes,
                        rows: p.height,
                        rows_held: p.rows_held,
                        staged: true,
                    })
                }
                (None, Some(host)) => Ok(HostPlane {
                    buffer: p.buffer.clone_ref(),
                    at: host,
                    bytes_per_row: p.bytes_per_row,
                    row_bytes: p.row_bytes,
                    rows: p.height,
                    rows_held: p.rows_held,
                    staged: false,
                }),
                (None, None) => Err("a plane with no host bytes".into()),
            }
        };
        Ok(HostPlanes {
            luma: plane(self.luma, staged.luma)?,
            chroma: plane(self.chroma, staged.chroma)?,
        })
    }

    /// Where the planes in device caches are staged, and the bytes that takes; `None` for none.
    fn places(&self) -> Result<(Staged, Option<u64>), BackendError> {
        let luma_stage = self.luma.cached.then(|| staged_len(self.luma));
        let chroma_stage = self.chroma.cached.then(|| staged_len(self.chroma));
        let chroma_at = luma_stage
            .unwrap_or(0)
            .checked_next_multiple_of(STAGING_ALIGNMENT)
            .ok_or("a staged plane past 2^64 bytes")?;
        let total = match chroma_stage {
            Some(len) => chroma_at.checked_add(len),
            None => luma_stage,
        };
        let staged = Staged {
            luma: luma_stage.map(|_| 0),
            chroma: chroma_stage.map(|_| chroma_at),
            rows: [0; 2],
        };
        Ok((staged, total))
    }

    /// The staging buffer's pages for hardware that writes the host's memory itself, by DMA,
    /// where both planes lie in device caches: each plane at the place and the pitch
    /// [`Self::host`] stages it at, zeroed past what the write covers ([`Self::writes_only`]),
    /// for the session to copy into the caches once the landing returns. The hardware says the
    /// rows it wrote ([`Self::wrote_rows`]). `None` where a plane lies elsewhere, or the platform
    /// makes no buffer over pages; a landing whose write then fails lands by the CPU's copy in
    /// the same buffer.
    pub(crate) fn staged_for_hardware(&mut self) -> Result<Option<StagedPages>, BackendError> {
        if !(self.luma.cached && self.chroma.cached) || self.staged.is_some() {
            return Ok(None);
        }
        let (Staged { luma, chroma, .. }, total) = self.places()?;
        let (Some(luma), Some(chroma), Some(total)) = (luma, chroma, total) else {
            return Ok(None);
        };
        let Some(memory) = self.stage.pages_of(total) else {
            return Ok(None);
        };
        self.host()?;
        Ok(Some(StagedPages {
            memory,
            at: [luma, chroma],
        }))
    }

    /// Lets the staging buffer go, which the hardware's work past its deadline may still write
    /// ([`Self::staged_for_hardware`]).
    pub(crate) fn let_go_of_staging(&mut self) {
        self.staged = None;
        self.stage.let_go_of_buffer();
    }

    /// [`Self::host`], for a backend whose CPU copies the picture into them itself: the landing is
    /// counted as the CPU's, and its copy timed from here to the landing's return.
    pub(crate) fn host_for_cpu(&mut self) -> Result<HostPlanes<P>, BackendError> {
        let planes = self.host()?;
        self.by_cpu = true;
        self.cpu_from = Some(self.clock.now());
        Ok(planes)
    }

    /// Copies the picture's planes, `luma` and `chroma`, into the planes' host bytes
    /// ([`Self::host`]) by the CPU: each plane's rows, the fewer of its source's and the rows it
    /// holds ([`HostPlane::rows_held`]: a source's coded rows below the crop land in those a
    /// plane holds past it), each the fewer of their bytes, and zeros in the rest of the plane's
    /// crop where the source is the shorter or the narrower (the module docs, "A short
    /// picture"), leaving the bytes past each row's `row_bytes`, and past its rows, as they were.
    ///
    /// # Safety
    ///
    /// Each source's `rows` rows of `row_bytes`, `bytes_per_row` apart from `at`, are readable
    /// for the call, and lie apart from the output's planes.
    pub(crate) unsafe fn copy_rows(
        &mut self,
        luma: SourcePlane,
        chroma: SourcePlane,
    ) -> Result<(), BackendError> {
        let planes = self.host()?;
        let started = self.clock.now();
        let mut wrote = [0; 2];
        for ((from, to), wrote) in [(luma, &planes.luma), (chroma, &planes.chroma)]
            .into_iter()
            .zip(&mut wrote)
        {
            let rows = u64::try_from(from.rows).map_or(to.rows_held, |rows| rows.min(to.rows_held));
            *wrote = rows;
            let bytes = u64::try_from(from.row_bytes).map_or(to.row_bytes, |b| b.min(to.row_bytes));
            let copied = Extent {
                row_bytes: bytes,
                rows,
            };
            let (Ok(rows), Ok(bytes), Ok(pitch)) = (
                usize::try_from(rows),
                usize::try_from(bytes),
                usize::try_from(to.bytes_per_row),
            ) else {
                return Err("a plane past the host's address space".into());
            };
            for row in 0..rows {
                // SAFETY: the source's rows are readable (the caller's word); the destination's
                // `rows_held` rows of `row_bytes` lie in its buffer's host bytes from `at` (the
                // output's check at the decode, or the staging buffer's make), which the landing
                // holds, and the source lies apart from them.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        from.at.add(row * from.bytes_per_row),
                        to.at.as_ptr::<u8>().add(row * pitch),
                        bytes,
                    );
                }
            }
            // SAFETY: as the copy's: the plane's crop lies in the host bytes the landing holds.
            unsafe { zero_past(to.at, to.bytes_per_row, to.row_bytes, to.rows, copied)? };
        }
        self.wrote_rows(wrote);
        self.cpu_took = Some(self.clock.elapsed_since(started));
        self.by_cpu = true;
        Ok(())
    }

    /// Says that the CPU, or the hardware, wrote `rows` rows of each plane's host bytes
    /// ([`Self::host`]) from its first, the luma's then the chroma's: where they run past a staged plane's crop, the coded
    /// rows below it, its copy into its device cache takes them too, as many as the plane holds
    /// ([`OutputPlane::rows_held`]). A plane in pages has them where the CPU wrote them.
    pub(crate) fn wrote_rows(&mut self, rows: [u64; 2]) {
        if let Some(staged) = self.staged.as_mut() {
            staged.rows = rows;
        }
    }
}

impl<P: Platform> Landing<'_, P> {
    /// Says that the backend's write of the picture covers `only` of the planes, the luma's then
    /// the chroma's, from each one's first byte, and no more of them, and zeros the rest of each
    /// plane's crop the write leaves, before the write (the module docs, "A short picture"): in
    /// its host bytes by the CPU (the surface's pages, or the staging buffer, now or as
    /// [`Self::host`] stages the plane), and in a device cache the hardware writes by a clear of
    /// the whole plane on the session's queue, waited for. A plane `only` covers is left as it
    /// is. Said before the write, which the clear would overwrite; a backend that writes the
    /// planes whole need not say it.
    pub(crate) fn writes_only(&mut self, only: [Extent; 2]) -> Result<(), BackendError> {
        self.only = Some(only);
        if let Some(staged) = self.staged {
            self.zero_staged(staged, only)?;
        }
        let staged = self.staged.unwrap_or_default();
        let mut clears = Vec::new();
        for (plane, at, extent) in [
            (self.luma, staged.luma, only[0]),
            (self.chroma, staged.chroma, only[1]),
        ] {
            if at.is_some() || extent.covers(plane.row_bytes, plane.height) {
                continue;
            }
            match plane.host {
                // SAFETY: the plane's crop lies in its pages' host bytes (the output's check at
                // the decode), which the decode holds through the landing.
                Some(host) => unsafe {
                    zero_past(
                        host,
                        plane.bytes_per_row,
                        plane.row_bytes,
                        plane.height,
                        extent,
                    )?
                },
                None => clears.push(plane),
            }
        }
        if clears.is_empty() {
            return Ok(());
        }
        self.stage.clear_planes(&clears, &|_| {})
    }

    /// Zeros past `only` each plane staged at `staged` ([`Self::writes_only`]).
    fn zero_staged(&self, staged: Staged, only: [Extent; 2]) -> Result<(), BackendError> {
        for (plane, at, extent) in [
            (self.luma, staged.luma, only[0]),
            (self.chroma, staged.chroma, only[1]),
        ] {
            let Some(at) = at else { continue };
            let buffer = self.stage.buffer.as_ref().ok_or("no staging buffer")?;
            // SAFETY: the staging buffer holds the plane's crop rows at the plane's pitch from
            // `at` (`staged_len`, at its make), and the landing thread alone writes it.
            unsafe {
                zero_past(
                    buffer.contents().wrapping_add(at),
                    plane.bytes_per_row,
                    plane.row_bytes,
                    plane.height,
                    extent,
                )?
            };
        }
        Ok(())
    }
}

/// Zeros the bytes of a plane's crop, `rows` rows of `row_bytes`, `bytes_per_row` apart from
/// `at`, that `extent` leaves: those past its bytes in each of its rows, and its rows past its
/// own. The bytes past each row's `row_bytes` stay as they were.
///
/// # Safety
///
/// The crop's rows lie in host bytes from `at` that nothing else reads or writes meanwhile.
unsafe fn zero_past(
    at: HostPtr,
    bytes_per_row: u64,
    row_bytes: u64,
    rows: u64,
    extent: Extent,
) -> Result<(), BackendError> {
    if extent.covers(row_bytes, rows) {
        return Ok(());
    }
    let (Ok(pitch), Ok(row_bytes), Ok(rows)) = (
        usize::try_from(bytes_per_row),
        usize::try_from(row_bytes),
        usize::try_from(rows),
    ) else {
        return Err("a plane past the host's address space".into());
    };
    let kept = usize::try_from(extent.row_bytes).map_or(row_bytes, |b| b.min(row_bytes));
    let full = usize::try_from(extent.rows).map_or(rows, |r| r.min(rows));
    for row in 0..rows {
        let from = if row < full { kept } else { 0 };
        // SAFETY: the row's `row_bytes` lie in the crop, in the host bytes the caller holds.
        unsafe {
            std::ptr::write_bytes(
                at.as_ptr::<u8>().add(row * pitch + from),
                0,
                row_bytes - from,
            );
        }
    }
    Ok(())
}

/// The bytes a plane in a device cache takes staged: the rows it holds at its pitch, its crop's
/// and those below it for a coded picture ([`OutputPlane::rows_held`]).
fn staged_len<P: Platform>(p: &OutputPlane<P>) -> u64 {
    plane_end(0, p.bytes_per_row, p.rows_held, p.row_bytes).unwrap_or(0)
}

/// The queue in `slot`, a video's or a session's for its GPU work, made on `device` at its first
/// use and labelled `label`. `Err` where the device makes none.
pub(crate) fn queue_in<'a, P: Platform>(
    slot: &'a mut Option<P::CommandQueue>,
    device: &P::Device,
    label: &str,
) -> Result<&'a P::CommandQueue, String> {
    if slot.is_none() {
        let queue = device
            .new_command_queue_for(Owner::Host)
            .ok_or("no command queue")?;
        queue.set_label(label);
        *slot = Some(queue);
    }
    (slot.as_ref()).ok_or_else(|| "no command queue".to_owned())
}

/// A command buffer of `queue`'s; `Err` says why there is none.
pub(crate) fn begin<P: Platform>(queue: &P::CommandQueue) -> Result<P::CommandBuffer, String> {
    match queue.command_buffer() {
        Some(cb) => Ok(cb),
        None => Err("no command buffer".to_owned()),
    }
}

/// Waits for `cb`, committed, `what` of the GPU's; `Err` says how it failed. Either way the GPU is
/// done with it, and what it read or wrote is the caller's again: the rt platform's wait returns
/// once the command buffer completed or ended in an error, a lost device's in one, on every thread
/// but rt's own that run its handlers, where none of the video's work runs.
pub(crate) fn ended<P: Platform>(cb: &P::CommandBuffer, what: &str) -> Result<(), String> {
    cb.wait_until_completed();
    if cb.status() == CommandBufferStatus::COMPLETED {
        return Ok(());
    }
    let error = cb.error().map(|e| format!("{e:?}")).unwrap_or_default();
    Err(format!("{what} failed {error}"))
}

/// How many pictures or frames a session's GPU copies wrote and how long each took, on
/// `runtime`'s clock (the video's runtime's), which the session says at its end.
pub(crate) struct Timed {
    runtime: Arc<dyn Runtime>,
    count: u64,
    pub(crate) total: Duration,
    longest: Duration,
}

impl Timed {
    pub(crate) fn on(runtime: Arc<dyn Runtime>) -> Self {
        Self {
            runtime,
            count: 0,
            total: Duration::ZERO,
            longest: Duration::ZERO,
        }
    }

    /// The time now, for a copy's [`Self::done`].
    pub(crate) fn now(&self) -> MonoTime {
        self.runtime.now()
    }

    /// Counts a copy that began at `start` and has just ended.
    pub(crate) fn done(&mut self, start: MonoTime) {
        let took = self.runtime.elapsed_since(start);
        self.count += 1;
        self.total += took;
        self.longest = self.longest.max(took);
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// The count, and the mean and the longest time, which `from_to` says the ends of.
    pub(crate) fn says(&self, from_to: &str) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mean = self.total / u32::try_from(self.count.max(1)).unwrap_or(u32::MAX);
        format!(
            "{}, {:.3} ms each {from_to}, {:.3} ms at most",
            self.count,
            ms(mean),
            ms(self.longest)
        )
    }
}

/// The video `T` that the sessions of the platform device of registry ID `id` share: the one made
/// for it before, while it lives, else the one `make` makes, where it makes one.
pub(crate) fn once_a_device<T: Any + Send + Sync>(
    id: u64,
    make: impl FnOnce() -> Option<T>,
) -> Option<Arc<T>> {
    /// Each video made, whatever arm's and platform's, by its device's registry ID.
    type Made = Vec<(u64, Weak<dyn Any + Send + Sync>)>;
    static MADE: LazyLock<Mutex<Made>> = LazyLock::new(|| Mutex::new(Vec::new()));
    let mut made = MADE.lock();
    made.retain(|(_, video)| video.strong_count() > 0);
    let kept = (made.iter())
        .filter(|(of, _)| *of == id)
        .find_map(|(_, video)| video.upgrade()?.downcast::<T>().ok());
    if kept.is_some() {
        return kept;
    }
    let video = Arc::new(make()?);
    let any: Arc<dyn Any + Send + Sync> = Arc::<T>::clone(&video);
    made.push((id, Arc::downgrade(&any)));
    Some(video)
}

/// `entry`, H.264's decode by an arm's hardware into NV12: Baseline, and Main (`main`) and High
/// (`high`) where it decodes them, at the codec's top level. A picture references the 16 frames
/// H.264's lists name at most, which with the picture itself the DPB holds.
pub(crate) fn h264_entry(
    mut entry: RgfxVideoCodecCaps,
    main: bool,
    high: bool,
) -> RgfxVideoCodecCaps {
    entry.profiles |= RGFX_VIDEO_H264_BASELINE;
    if main {
        entry.profiles |= RGFX_VIDEO_H264_MAIN;
    }
    if high {
        entry.profiles |= RGFX_VIDEO_H264_HIGH;
    }
    entry.formats = RGFX_VIDEO_FORMAT_NV12;
    entry.max_level = H264_TOP_LEVEL;
    entry.max_dpb_pictures = 17;
    entry.max_references = 16;
    entry
}

/// `entry`, HEVC's decode by an arm's hardware, with Main into NV12 where the hardware decodes it
/// at 8 bits (`eight`), and Main 10 into P010 where it does at 10 (`ten`), at the codec's top
/// level. A picture references the 8 its current reference sets hold together at most: one of more
/// is refused, and radeonsi decodes one wrongly.
pub(crate) fn hevc_entry(
    mut entry: RgfxVideoCodecCaps,
    eight: bool,
    ten: bool,
) -> RgfxVideoCodecCaps {
    if eight {
        entry.profiles |= RGFX_VIDEO_HEVC_MAIN;
        entry.formats |= RGFX_VIDEO_FORMAT_NV12;
    }
    if ten {
        entry.profiles |= RGFX_VIDEO_HEVC_MAIN_10;
        entry.formats |= RGFX_VIDEO_FORMAT_P010;
    }
    entry.max_level = HEVC_TOP_LEVEL;
    entry.max_dpb_pictures = 16;
    entry.max_references = 8;
    entry
}

/// `entry`, VP9's decode by an arm's hardware, for VideoToolbox's paravirtual decoders alone, with
/// profile 0 into NV12 where the hardware decodes it at 8 bits (`eight`), and profile 2 into P010
/// where it does at 10 (`ten`): up to the codec crate's bound of a side (`vp9::MAX_SIDE`) and, as
/// no driver answers a level, VP9's top one. A frame references three of the eight slots, which
/// with the frame itself the DPB holds.
pub(crate) fn vp9_entry(
    mut entry: RgfxVideoCodecCaps,
    eight: bool,
    ten: bool,
) -> RgfxVideoCodecCaps {
    if eight {
        entry.profiles |= RGFX_VIDEO_VP9_PROFILE_0;
        entry.formats |= RGFX_VIDEO_FORMAT_NV12;
    }
    if ten {
        entry.profiles |= RGFX_VIDEO_VP9_PROFILE_2;
        entry.formats |= RGFX_VIDEO_FORMAT_P010;
    }
    entry.max_size = entry.max_size.map(|side| side.min(vp9::MAX_SIDE));
    entry.max_level = vp9::TOP_LEVEL;
    entry.max_dpb_pictures = 9;
    entry.max_references = 3;
    entry
}

/// What a landing thread keeps from one picture to the next: the staging buffer and the queue
/// its copies into device caches go on, each made at the first picture that needs it.
struct Stage<P: Platform> {
    device: P::Device,
    queue: Option<P::CommandQueue>,
    buffer: Option<P::Buffer>,
    /// The pages `buffer` lies over, where it was made for the hardware to write
    /// ([`Self::pages_of`]).
    pages: Option<Arc<StagePages>>,
    /// The platform made no buffer over pages: none is asked again.
    pageless: bool,
    /// A copy of a picture into its output's caches was not made since the landing last took it
    /// ([`Self::take_unmade`]): the platform made no blit encoder for it, or refused a staging
    /// copy ([`Self::copy_with_caches`]).
    unmade: bool,
}

impl<P: Platform> Stage<P> {
    /// A stage on `device`, with nothing made.
    fn new(device: P::Device) -> Self {
        Self {
            device,
            queue: None,
            buffer: None,
            pages: None,
            pageless: false,
            unmade: false,
        }
    }

    /// The staging buffer's pages, of at least `len` bytes, for the hardware to write by its own
    /// registration of them: the last ones where the buffer lies over some and is that long, else
    /// new ones, the buffer made over them. `None` where the platform makes no such buffer, which
    /// is asked once.
    fn pages_of(&mut self, len: u64) -> Option<Arc<StagePages>> {
        let long = (self.buffer.as_ref()).is_some_and(|buffer| buffer.length() >= len);
        if let Some(pages) = self.pages.as_ref().filter(|_| long) {
            return Some(Arc::clone(pages));
        }
        if self.pageless {
            return None;
        }
        let Some((buffer, pages)) = stage_pages::over_pages::<P>(&self.device, len) else {
            self.pageless = true;
            return None;
        };
        self.buffer = Some(buffer);
        self.pages = Some(Arc::clone(&pages));
        Some(pages)
    }

    /// Lets the staging buffer go: the hardware may still write it, by work past its deadline
    /// that keeps its pages, and the next picture takes another.
    fn let_go_of_buffer(&mut self) {
        self.buffer = None;
        self.pages = None;
    }

    /// Whether a copy of a picture into its output's caches was not made since the last take: the
    /// class of a landing's failure the session counts apart ([`Counts::unmade`]).
    fn take_unmade(&mut self) -> bool {
        std::mem::take(&mut self.unmade)
    }

    /// The session's queue for its GPU work into device caches, made at its first.
    fn queue(&mut self) -> Result<&P::CommandQueue, String> {
        let label = "reims-vgpu.graphics-video-copy";
        queue_in::<P>(&mut self.queue, &self.device, label)
    }

    /// Clears each of `planes`, each in a device cache, to zeros whole, its crop's rows, on the
    /// session's queue, and waits for the clear ([`Landing::writes_only`]): a plane in its
    /// cache's surface by a render pass that clears its image (`SurfaceTarget::clear`), else
    /// by a fill of its bytes in the cache's buffer, from its first row's first byte to its last
    /// row's last. A plane drawn over Direct3D 11 textures takes no clear here: its draw clears
    /// the textures where the picture is short (`super::drawn`). `step` is told each step
    /// before its commit as it ends.
    fn clear_planes(
        &mut self,
        planes: &[&OutputPlane<P>],
        step: &dyn Fn(ClearStep),
    ) -> Result<(), BackendError> {
        const WHAT: &str = "a plane's clear";
        let cb = (self.queue())
            .and_then(begin::<P>)
            .map_err(|why| format!("{WHAT}: {why}"))?;
        step(ClearStep::Made);
        let mut fills = Vec::new();
        for plane in planes {
            if let Some(target) = &plane.surface {
                let encoder = cb
                    .render_encoder(&target.clear())
                    .ok_or("a plane's clear: no render encoder")?;
                encoder.encode(RenderCmd::EndEncoding).go_on();
                continue;
            }
            #[cfg(windows)]
            if plane.drawn.is_some() {
                return Err("a plane's clear: a plane drawn over Direct3D 11 textures".into());
            }
            if let Some(len) = plane_end(0, plane.bytes_per_row, plane.height, plane.row_bytes) {
                fills.push((&plane.buffer, NsRange::new(plane.offset, len)));
            }
        }
        if !fills.is_empty() {
            encode_blits::<P>(&cb, WHAT, |blits| {
                for (buffer, range) in fills {
                    let fill = BlitCmd::FillBuffer {
                        buffer,
                        range,
                        value: 0,
                    };
                    blits.one("a fill", fill)?;
                }
                Ok(())
            })?;
        }
        step(ClearStep::Recorded);
        Ok(finish::<P>(&cb, WHAT)?)
    }

    /// The staging buffer, of at least `len` bytes: the last one where it is that long, else a
    /// new one.
    fn buffer_of(&mut self, len: u64) -> Result<&P::Buffer, BackendError> {
        let kept = self.buffer.take().filter(|b| b.length() >= len);
        let buffer = match kept {
            Some(buffer) => buffer,
            None => {
                self.pages = None;
                (self.device)
                    .new_buffer_of_length(len, STORAGE_SHARED)
                    .filter(|b| !b.contents().is_null())
                    .ok_or_else(|| format!("no staging buffer of {len} bytes"))?
            }
        };
        Ok(self.buffer.insert(buffer))
    }

    /// Copies the planes `staged` says are staged into their device caches, on the session's
    /// queue, and waits for the copy.
    fn copy_into_caches(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        staged: Staged,
    ) -> Result<(), BackendError> {
        self.copy_with_caches(luma, chroma, staged, true)
    }

    /// Copies each plane `staged` says is staged between the staging buffer and its device
    /// cache, into the cache where `into`, else out of it, on the session's queue, and waits for
    /// the copy.
    ///
    /// **A copy the platform makes no blit encoder for** (on the rt platform, an encoder
    /// metal2vulkan-runtime refuses, which it counts under `rt-refused-<kind>`) answers an error
    /// either way. Into the caches, the picture fails to land: the caches never held it, so a
    /// reader would get their earlier bytes, a new output's zeros, as a picture; the landing's
    /// failure clears the planes owed zeros, fails the command buffer that waits for the picture
    /// and is counted as a failure to land. The process's first such copy into the caches is
    /// logged at warn, and the rest at debug, counted (docs/conventions.md, "Each degradation is
    /// logged once per boot, then counted"). Out of the caches, an encode's source, the frame
    /// fails: skipped, it would hand the encoder the staging buffer's earlier bytes, another
    /// frame's or what the buffer held when it was made.
    ///
    /// **A staging copy the platform refuses** (on the rt platform, a copy metal2vulkan-runtime
    /// refuses, counted under `rt-refused-<kind>`, which records nothing) answers the same way:
    /// the command buffer is not committed, and the picture fails to land, or the frame fails.
    /// The process's first refused copy into the caches is logged at warn, as a staging copy's.
    ///
    /// **A copy that fails once committed** answers an error too: the GPU is done with it, and the
    /// next copy stages in the same buffer.
    fn copy_with_caches(
        &mut self,
        luma: &OutputPlane<P>,
        chroma: &OutputPlane<P>,
        staged: Staged,
        into: bool,
    ) -> Result<(), BackendError> {
        let what = match into {
            true => "the copy into a device cache",
            false => "the copy out of a device cache",
        };
        let cb = (self.queue())
            .and_then(begin::<P>)
            .map_err(|why| format!("{what}: {why}"))?;
        let Some(buffer) = self.buffer.as_ref() else {
            return Err(format!("{what}: no staging buffer").into());
        };
        let copied = encode_blits::<P>(&cb, what, |blits| {
            for (plane, at, rows) in [
                (luma, staged.luma, staged.rows[0]),
                (chroma, staged.chroma, staged.rows[1]),
            ] {
                let Some(at) = at else { continue };
                stage_plane(blits, buffer, plane, (at, rows), into)?;
            }
            Ok(())
        })
        .and_then(|()| finish::<P>(&cb, what));
        if into {
            match &copied {
                Err(Unblitted::NoEncoder(_)) => {
                    self.unmade = true;
                    log::warn!(
                        "hardware video: the platform made no blit encoder for a picture's copy \
                         into its device caches: the picture does not land"
                    );
                }
                // Named as the staging copy's, so that its line tells it from a guest blit's
                // refusal (the platform's own line, which names the call alone).
                Err(Unblitted::Refused(_)) => {
                    self.unmade = true;
                    log::warn!(
                        "hardware video: the platform refused a staging copy of a picture into \
                         its device caches (its own line names the refusal): the picture does \
                         not land"
                    );
                }
                _ => {}
            }
        }
        Ok(copied?)
    }
}

/// Records the copy of `plane` between the staging buffer, `buffer`, where `rows` of it are staged
/// from its byte `at`, and its device cache: into the cache where `into`, else out of it
/// ([`Stage::copy_with_caches`]).
fn stage_plane<P: Platform>(
    blits: &Blits<'_, P>,
    buffer: &P::Buffer,
    plane: &OutputPlane<P>,
    (at, rows): (u64, u64),
    into: bool,
) -> Result<(), Unblitted> {
    // A plane that lands in its cache's surface is copied into its image, staged at the surface's
    // pitch (or for a drawn surface on Windows, at the plane's own).
    let image = plane.surface.as_ref().map(|target| &target.texture);
    #[cfg(windows)]
    let image = image.or_else(|| plane.drawn.as_ref().map(|target| &target.texture));
    if let Some(texture) = image.filter(|_| into) {
        let copy = BlitCmd::CopyBufferToTexture {
            source_buffer: Some(buffer),
            source_offset: at,
            source_bytes_per_row: plane.bytes_per_row,
            source_bytes_per_image: plane.bytes_per_row.saturating_mul(plane.height),
            source_size: MtlSize::new(plane.width, plane.height, 1),
            destination_texture: Some(texture),
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::default(),
            options: None,
        };
        return blits.one("a copy into a surface's plane", copy);
    }
    // Out of its cache, an encode's source read from its plane image is copied from the image,
    // staged at the plane's own pitch: its cache's buffer lacks the guest's writes
    // (`surface_cache::exported`'s "Encodes").
    if let Some(texture) = plane.image.as_ref().filter(|_| !into) {
        let format = texture.pixel_format();
        let texel = plane_texel_bytes(format)
            .filter(|&t| plane.row_bytes.is_multiple_of(t))
            .ok_or_else(|| blits.declined(&format!("a plane image of format {format}")))?;
        let copy = BlitCmd::CopyTextureToBuffer {
            source_texture: Some(texture),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::default(),
            source_size: MtlSize::new(plane.row_bytes / texel, plane.height, 1),
            destination_buffer: Some(buffer),
            destination_offset: at,
            destination_bytes_per_row: plane.bytes_per_row,
            destination_bytes_per_image: plane.bytes_per_row.saturating_mul(plane.height),
            options: None,
        };
        return blits.one("a copy out of a surface's plane", copy);
    }
    // Into its cache, a plane takes the rows below its crop the CPU wrote too; out of it, an
    // encode's source, its crop's alone, by one copy from its first row to its last: the bytes
    // between its rows land in the staging buffer, where nothing reads them, and a copy a row, of
    // a plane whose rows do not fill their pitch, takes the GPU milliseconds.
    let copies = if into {
        let rows = rows.min(plane.rows_held).max(plane.height);
        plane_copies(at, plane, rows)
    } else {
        let end = plane_end(0, plane.bytes_per_row, plane.height, plane.row_bytes);
        end.map(|size| (at, plane.offset, size))
            .into_iter()
            .collect()
    };
    for (staged_at, cache_at, size) in copies {
        let staged = (buffer, staged_at);
        let cached = (&plane.buffer, cache_at);
        let (from, to) = if into {
            (staged, cached)
        } else {
            (cached, staged)
        };
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(from.0),
            source_offset: from.1,
            destination_buffer: Some(to.0),
            destination_offset: to.1,
            size,
        };
        blits.one("a copy", copy)?;
    }
    Ok(())
}

/// The copies of `rows` rows of a plane staged at `at` into its cache's buffer, each (staged offset,
/// buffer offset, size): one of its rows from first to last where its rows fill its pitch, else
/// one a row, so the bytes past each row (another texture's, inside a larger plane) stay.
fn plane_copies<P: Platform>(at: u64, plane: &OutputPlane<P>, rows: u64) -> Vec<(u64, u64, u64)> {
    let (pitch, bytes) = (plane.bytes_per_row, plane.row_bytes);
    if bytes >= pitch {
        let size = plane_end(0, pitch, rows, bytes).unwrap_or(0);
        return if size == 0 {
            Vec::new()
        } else {
            vec![(at, plane.offset, size)]
        };
    }
    (0..rows)
        .map(|row| (at + row * pitch, plane.offset + row * pitch, bytes))
        .collect()
}

/// The end of a plane's bytes from `at`, its first byte: its last row's last byte, `row_bytes`
/// past that row's start, past which a texture inside a plane whose rows end at its buffer's end
/// has nothing; `None` for no rows, or past 2^64.
fn plane_end(at: u64, bytes_per_row: u64, height: u64, row_bytes: u64) -> Option<u64> {
    let before_last = bytes_per_row.checked_mul(height.checked_sub(1)?)?;
    at.checked_add(before_last)?.checked_add(row_bytes)
}

/// A decode's output: its planes.
pub(crate) struct DecodeOutput<P: Platform> {
    pub(crate) luma: OutputPlane<P>,
    pub(crate) chroma: OutputPlane<P>,
}

impl<P: Platform> DecodeOutput<P> {
    /// The output of `decode`'s planes, which it holds; a fault for a plane past its buffer, or
    /// in pages with no host bytes.
    fn of(decode: &VideoDecode<'_, P>) -> RaiseResult<Self> {
        let output_rows = u64::from(decode.output_rows);
        let luma = output_plane(&decode.luma, output_rows)?;
        let chroma = output_plane(&decode.chroma, output_rows.div_ceil(2))?;
        Ok(Self { luma, chroma })
    }
}

/// The output plane of the op's `plane`, holding `rows` rows where they lie in its buffer
/// ([`OutputPlane::rows_held`]).
fn output_plane<P: Platform>(plane: &VideoPlane<'_, P>, rows: u64) -> RaiseResult<OutputPlane<P>> {
    let length = plane.buffer.length();
    let end = |rows| plane_end(plane.offset, plane.bytes_per_row, rows, plane.row_bytes);
    if !end(plane.height).is_some_and(|end| end <= length) {
        return Err(decode_fault("an output plane past its buffer"));
    }
    let rows_held = if rows > plane.height && end(rows).is_some_and(|end| end <= length) {
        rows
    } else {
        plane.height
    };
    let host = if plane.cached {
        None
    } else {
        let contents = plane.buffer.contents();
        if contents.is_null() {
            return Err(decode_fault("an output plane in pages with no host bytes"));
        }
        Some(contents.wrapping_add(plane.offset))
    };
    // In its cache's surface, the plane lies where the surface's memory holds it, with the rows
    // of a coded picture below its own.
    if let Some(target) = &plane.surface {
        return Ok(OutputPlane {
            buffer: plane.buffer.clone_ref(),
            offset: target.offset,
            bytes_per_row: target.bytes_per_row,
            row_bytes: plane.row_bytes,
            width: plane.width,
            height: plane.height,
            rows_held: target.rows.max(plane.height),
            cached: true,
            host: None,
            pages: None,
            cache: Some(target.identity.clone()),
            image: None,
            surface: Some(target.clone_ref()),
            #[cfg(windows)]
            drawn: None,
        });
    }
    // In its cache's surface over Direct3D 11 textures, the plane lies in its image at the
    // plane's own pitch, staged for the CPU's copy where its draw is not made.
    #[cfg(windows)]
    if let Some(target) = &plane.drawn {
        return Ok(OutputPlane {
            buffer: plane.buffer.clone_ref(),
            offset: plane.offset,
            bytes_per_row: plane.bytes_per_row,
            row_bytes: plane.row_bytes,
            width: plane.width,
            height: plane.height,
            rows_held: plane.height,
            cached: true,
            host: None,
            pages: None,
            cache: Some(target.identity.clone()),
            image: None,
            surface: None,
            drawn: Some(target.clone_ref()),
        });
    }
    Ok(OutputPlane {
        buffer: plane.buffer.clone_ref(),
        offset: plane.offset,
        bytes_per_row: plane.bytes_per_row,
        row_bytes: plane.row_bytes,
        width: plane.width,
        height: plane.height,
        rows_held,
        cached: plane.cached,
        host,
        pages: plane.pages.clone(),
        cache: plane.cache.clone(),
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    })
}

/// The plane of an encode's source `plane`, its first `rows` rows of `row_bytes` each, which it
/// holds; `Err` with why where the plane holds fewer rows or narrower ones, or lies past its
/// buffer, or in pages with no host bytes.
fn output_plane_of<P: Platform>(
    plane: &VideoPlane<'_, P>,
    rows: u64,
    row_bytes: u64,
) -> Result<OutputPlane<P>, String> {
    if plane.height < rows || plane.row_bytes < row_bytes {
        return Err(format!(
            "a source plane of {} rows of {} bytes, for {rows} rows of {row_bytes}",
            plane.height, plane.row_bytes
        ));
    }
    let end = plane_end(plane.offset, plane.bytes_per_row, rows, row_bytes);
    if !end.is_some_and(|end| end <= plane.buffer.length()) {
        return Err("a source plane past its buffer".to_owned());
    }
    let host = if plane.cached {
        None
    } else {
        let contents = plane.buffer.contents();
        if contents.is_null() {
            return Err("a source plane in pages with no host bytes".to_owned());
        }
        Some(contents.wrapping_add(plane.offset))
    };
    Ok(OutputPlane {
        buffer: plane.buffer.clone_ref(),
        offset: plane.offset,
        bytes_per_row: plane.bytes_per_row,
        row_bytes,
        width: plane.width,
        height: rows,
        rows_held: rows,
        cached: plane.cached,
        host,
        pages: plane.pages.clone(),
        cache: plane.cache.clone(),
        image: plane.image.as_ref().map(|image| image.clone_ref()),
        surface: None,
        #[cfg(windows)]
        drawn: None,
    })
}

/// The access unit of `size` bytes at `offset` of `bitstream`, a decode's, in place.
fn access_unit<P: Platform>(
    bitstream: &P::Buffer,
    offset: u64,
    size: u64,
) -> Result<&[u8], &'static str> {
    let contents = bitstream.contents();
    let (Ok(start), Ok(len)) = (usize::try_from(offset), usize::try_from(size)) else {
        return Err("an access unit past the host's address space");
    };
    if contents.is_null() {
        return Err("an access unit in a buffer with no host bytes");
    }
    // SAFETY: the buffer's `length` bytes from `contents` hold `offset..offset + size` (the op's
    // check), and stay mapped while the buffer lives, which the caller borrows.
    Ok(unsafe { std::slice::from_raw_parts(contents.as_ptr::<u8>().add(start), len) })
}

/// A command-buffer fault for a decode the session could not take.
fn decode_fault(what: impl std::fmt::Display) -> Raise {
    op_fault(format_args!("a video decode: {what}"))
}

/// A backend's answer to a decode whose access unit is a picture of the stream that does not
/// decode, `error` (the module docs, "A picture of the stream that does not decode"): the error
/// [`NotDecoded`], which the session answers as no picture, faulting nothing, and logs and counts
/// ([`Lander::not_decoded`]).
pub(crate) fn picture_error(error: impl std::fmt::Display) -> BackendError {
    Box::new(NotDecoded(error.to_string()))
}

/// A picture of the stream that does not decode, as its decoder said it ([`picture_error`]).
#[derive(Debug)]
pub(crate) struct NotDecoded(String);

impl std::fmt::Display for NotDecoded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotDecoded {}

/// One decode's work for the landing thread: its picture, its output and its bitstream's buffer,
/// held until its value is signalled.
struct Job<P: Platform> {
    value: u64,
    /// The picture the decoder answered; `Err` where it refused the decode after its command buffer
    /// was committed ([`hand_on`]), which fails its landing.
    picture: Result<Option<Box<dyn HostPicture<P>>>, BackendError>,
    /// Its decoder answered after its command buffer was committed ([`hand_on`]), which took the
    /// output as one a picture lands in.
    late: bool,
    output: DecodeOutput<P>,
    /// The guest's GPU work the picture lands after ([`VideoDecode::uses`]).
    uses: Option<Arc<OutputUses<P>>>,
    bitstream: P::Buffer,
    /// Whether its picture landed, for the command buffer that waits for `value` ([`Landed`]).
    landed: Arc<Landed>,
    /// When the session took the decode, on the session's clock: its picture's time to land is
    /// counted from it to the signal of `value` ([`Counts::to_land`]).
    taken: MonoTime,
}

/// How a picture landed, which the session counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// In the surface's pages, by the backend's hardware.
    Pages,
    /// In the surface's pages, by the CPU's copy.
    PagesByCpu,
    /// In a device cache, by the backend's hardware there.
    Cache,
    /// In a device cache, decoded there by the backend's hardware, with no copy.
    Decoded,
    /// In a device cache, through the staging buffer or scratch the backend's hardware wrote,
    /// and a copy.
    Staged,
    /// In a device cache, through the staging buffer the CPU wrote, and a copy.
    StagedByCpu,
}

impl Way {
    const ALL: [Way; 6] = [
        Way::Pages,
        Way::PagesByCpu,
        Way::Cache,
        Way::Decoded,
        Way::Staged,
        Way::StagedByCpu,
    ];

    fn of(staged: bool, cached: bool, by_cpu: bool) -> Self {
        match (staged, cached, by_cpu) {
            (true, _, false) => Way::Staged,
            (true, _, true) => Way::StagedByCpu,
            (false, true, _) => Way::Cache,
            (false, false, false) => Way::Pages,
            (false, false, true) => Way::PagesByCpu,
        }
    }

    /// The code a picture landed so is counted under, per process: `surface` is whether its
    /// planes' surface lies in place, or the platform copies it into images of its own
    /// (`SurfaceMemory::in_place`); `None` where they lie in none.
    fn code(self, surface: Option<bool>) -> &'static str {
        match (self, surface) {
            (Way::Pages, _) => "video-pictures-landed-pages",
            (Way::Cache, Some(true)) => "video-pictures-landed-surface",
            (Way::Cache, Some(false)) => "video-pictures-landed-surface-copied",
            (Way::Cache, None) => "video-pictures-landed-cache-buffer",
            (Way::Decoded, _) => "video-pictures-landed-decoded-there",
            (Way::Staged, _) => "video-pictures-landed-staged",
            (Way::PagesByCpu | Way::StagedByCpu, _) => "video-pictures-landed-by-cpu",
        }
    }

    fn says(self) -> &'static str {
        match self {
            Way::Pages => "in the surface's pages, by the hardware",
            Way::PagesByCpu => "in the surface's pages, by a CPU copy",
            Way::Cache => "in a device cache, by the hardware",
            Way::Decoded => "in a device cache, decoded there by the hardware",
            Way::Staged => "in a device cache, staged by the hardware and copied",
            Way::StagedByCpu => "in a device cache, staged by a CPU copy and copied",
        }
    }
}

/// `codec`, an `RGFX_VIDEO_CODEC_*`, as the log lines name it.
fn codec_says(codec: u32) -> String {
    match codec {
        RGFX_VIDEO_CODEC_H264 => "H.264".to_owned(),
        RGFX_VIDEO_CODEC_HEVC => "HEVC".to_owned(),
        other => format!("codec {other}"),
    }
}

/// A session's counts of its pictures, logged at its end.
#[derive(Debug, Default)]
struct Counts {
    /// Pictures landed, by [`Way`] (its index in [`Way::ALL`]).
    landed: [u64; 6],
    /// Decodes that answered no picture.
    skipped: u64,
    /// Of them, pictures of the stream that do not decode ([`NotDecoded`]).
    not_decoded: u64,
    /// Pictures that failed to land.
    failed: u64,
    /// Decodes refused at their take, which faulted their command buffer (the module docs, "What
    /// each decode hands the guest").
    refused: u64,
    /// Of them, pictures whose copy into their output's device caches was not made: the platform
    /// made no blit encoder for it, or refused a staging copy ([`Stage::copy_with_caches`]).
    unmade: u64,
    /// Pictures the hardware answered failed that landed as it left them.
    landed_failed: u64,
    /// Pictures that waited for the guest's GPU work on their output before they landed
    /// ([`VideoDecode::uses`]), and the longest such wait.
    after_uses: u64,
    after_uses_most: Duration,
    /// Pictures the CPU copied ([`Landing::copy_rows`], [`Landing::host_for_cpu`]) that landed.
    cpu_copies: u64,
    /// The time their copies took, all told.
    cpu_total: Duration,
    /// The longest of them.
    cpu_most: Duration,
    /// Each decode's time from the session's take of it to the signal of its value, which the
    /// command buffer that waits for the picture waits for, all told, and the longest: the
    /// decode, any wait for the session's earlier pictures, and the landing. Of pictures and
    /// decodes that answered none alike.
    to_land: Duration,
    to_land_most: Duration,
    signalled: u64,
    /// Whether a picture of [`SLOW_PICTURE`] was logged: a session's first one is.
    told_slow: bool,
}

/// How long a picture takes, from its decode's take to its signal, to be logged with the steps it
/// stood in: a person sees the movie stop.
const SLOW_PICTURE: Duration = Duration::from_millis(250);

/// A duration in milliseconds, as a log line says it.
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// How long a clear of planes took before the GPU was handed it: to make its command buffer, and
/// then to record it. Both can wait on the driver, which allocates the memory the commands lie in.
#[derive(Clone, Copy, Debug, Default)]
struct ClearSteps {
    made: Duration,
    recorded: Duration,
}

/// A step of a clear of planes before the GPU is handed it, as it ends.
#[derive(Clone, Copy, Debug)]
enum ClearStep {
    /// Its command buffer is made.
    Made,
    /// Its commands are recorded.
    Recorded,
}

/// The steps a picture that did not land took after its landing failed, before the guest was told.
struct Unlanded {
    /// The wait for the hardware's work that could still write its output
    /// ([`hold_stalled_landing`]).
    held: Duration,
    /// The clear of its planes ([`clear_unlanded`]), and its steps before the GPU was handed it.
    cleared: Duration,
    steps: ClearSteps,
}

impl Unlanded {
    /// The steps in a slow picture's log line, of `after` from the failed landing to the guest told.
    fn says(&self, after: Duration) -> String {
        format!(
            ", and after its landing failed {:.0} ms until the hardware could no longer write its \
             output, {:.0} ms to clear it ({:.0} ms to make the clear's command buffer, {:.0} ms \
             to record it, the rest on the GPU) \
             and {:.0} ms to tell the guest",
            ms(self.held),
            ms(self.cleared),
            ms(self.steps.made),
            ms(self.steps.recorded),
            ms(after.saturating_sub(self.held + self.cleared))
        )
    }
}

/// How the landing's polls of the hardware went, for the log line of a slow picture; empty where it
/// made none, its wait another or none.
fn polls_say(polled: Polled) -> String {
    if polled.asked == 0 {
        return String::new();
    }
    format!(
        "; the hardware was asked {} times whether it was done, its longest answer took {:.0} ms \
         and the longest pause before the next question {:.0} ms",
        polled.asked,
        ms(polled.longest_answer),
        ms(polled.longest_pause)
    )
}

/// How much of the last ten seconds some task of the host waited for memory, in Linux's words
/// (`/proc/pressure/memory`), for the log line of a slow picture; empty where the host does not
/// say.
fn memory_waits() -> String {
    let pressure = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/pressure/memory").unwrap_or_default()
    } else {
        String::new()
    };
    memory_waits_of(&pressure)
}

/// [`memory_waits`] of the file's text.
fn memory_waits_of(pressure: &str) -> String {
    let some = pressure.lines().find_map(|line| line.strip_prefix("some "));
    let share = some.and_then(|some| some.split(' ').find_map(|f| f.strip_prefix("avg10=")));
    share.map_or_else(String::new, |share| {
        format!("; programs on this computer waited for memory in {share} % of the last 10 s")
    })
}

/// The outputs a session's decodes landed in, told apart by their memory: the luma plane's
/// device cache's identity ([`OutputPlane::cache`]), else the identity of the mapping its pages
/// lie in ([`OutputPlane::pages`]). An output's memory is live until its mapping goes (the
/// surface's view of its pages, its block of the region until its `BLOCK_RELEASE`, or the device
/// cache), and an identity is never another mapping's, so the outputs live at a decode are the
/// surfaces whose memory the session's decodes have landed in and that the guest still holds.
#[derive(Debug, Default)]
struct Outputs {
    /// Those whose memory lived at the last decode, by their identity's key.
    live: HashMap<u64, MemoryIdentity>,
    /// The distinct outputs the decodes landed in.
    distinct: u64,
    /// The most live at once, at a decode.
    most_live: usize,
    /// Decodes into memory of no identity: a buffer over memory of another kind.
    unknown: u64,
}

impl Outputs {
    /// Counts `output`, a decode's, and the outputs live at it.
    fn saw<P: Platform>(&mut self, output: &DecodeOutput<P>) {
        let plane = &output.luma;
        let identity = (plane.cache.clone())
            .or_else(|| plane.pages.as_ref().map(|pages| pages.memory.identity()));
        let Some(identity) = identity else {
            self.unknown += 1;
            return;
        };
        self.live.retain(|_, live| live.is_live());
        if self.live.insert(identity.key(), identity).is_none() {
            self.distinct += 1;
        }
        self.most_live = self.most_live.max(self.live.len());
    }
}

/// A video session on a host API ([`HostDecoder`]): its decodes' pictures landed by its landing
/// thread, which signals its shared event from the host.
pub(crate) struct HostVideoSession<P: Platform> {
    codec: u32,
    /// The backend's name, which the log lines say.
    name: &'static str,
    taking: Arc<Taking<P>>,
    /// Whether its pictures land by copies, which wait for their outputs' uses alone (the module
    /// docs).
    lands_after_uses: bool,
    event: P::SharedEvent,
    counts: Arc<Mutex<Counts>>,
    lander: Arc<Lander<P>>,
    /// The session's clock, which each decode's take is timed on ([`Job::taken`]).
    clock: Arc<dyn Runtime>,
}

/// What takes a session's decodes: the thread that takes their command buffers, and the one that
/// hands them on while the hardware opens ([`hand_on`]). `state` is locked before `decoding`, and
/// neither while a thread waits for the hardware to open.
struct Taking<P: Platform> {
    state: Mutex<State<P>>,
    decoding: Mutex<Decoding<P>>,
}

/// The landing threads' queue, and the last value a decode answered.
struct State<P: Platform> {
    jobs: Option<mpsc::Sender<Job<P>>>,
    value: u64,
    /// The outputs its decodes landed in, logged at its end.
    outputs: Outputs,
    /// What the decoder is still to be handed, in order, while [`hand_on`]'s thread runs; `None`
    /// where none does, and a decode is handed over on the thread that takes it.
    waiting: Option<VecDeque<Waiting<P>>>,
    /// [`hand_on`]'s last thread.
    hands_on: Option<standby::Running>,
}

/// What a session's decoder is to be handed once its hardware is open ([`hand_on`]).
enum Waiting<P: Platform> {
    /// An op's parameter sets.
    Sets(Vec<u8>),
    /// A decode, its picture still to come, and where its access unit lies in its bitstream's
    /// buffer.
    Decode {
        job: Box<Job<P>>,
        offset: u64,
        size: u64,
    },
}

/// A session's decoder, and what it was handed.
struct Decoding<P: Platform> {
    decoder: Box<dyn HostDecoder<P>>,
    /// Whether its first decode was logged.
    first_said: bool,
    /// The part of its stream the next pictures follow from: what a save writes, where one can
    /// (the module docs, "A session saved"), and what an H.264 stream is decoded again from (the
    /// module docs, "After a picture the host failed").
    kept: Option<KeptStream>,
    /// Whether `kept` is a save's too ([`GraphicsVideoSession::keep_for_save`]).
    saves: bool,
    /// Its decoder was handed none of `kept` yet, which a save in another process wrote.
    behind: bool,
    /// The host failed a picture of an H.264 stream, and the pictures after it miss it: how many
    /// decodes came since ([`Self::recover`]).
    lost: Option<u32>,
}

/// What came of a stream handed the decoder again ([`Decoding::hand_again`]).
#[derive(Default)]
struct HandedAgain {
    pictures: u64,
    /// The units that failed, and why the first did.
    failed: u64,
    first: Option<String>,
}

impl<P: Platform> Decoding<P> {
    /// Hands the decoder an op's parameter sets, or, where it was handed nothing yet of what a save
    /// kept ([`Self::behind`]), keeps them for the next decode's [`Self::catch_up`].
    fn parameter_sets(&mut self, sets: &[u8]) -> Result<(), BackendError> {
        if !self.behind {
            self.decoder.parameter_sets(sets)?;
        }
        if let Some(kept) = &mut self.kept {
            kept.took_sets(sets);
        }
        Ok(())
    }

    /// Hands the decoder the access unit `au`, after what it missed of a session saved, and answers
    /// its picture for `output`; `None` too for a picture of the stream that does not decode, which
    /// `lander`'s counts take ([`Lander::not_decoded`]). `lander` names the session in the logs.
    fn decode(
        &mut self,
        au: &[u8],
        output: &DecodeOutput<P>,
        lander: &Lander<P>,
    ) -> Result<Option<Box<dyn HostPicture<P>>>, BackendError> {
        if std::mem::take(&mut self.behind) {
            self.catch_up(au, lander.name, &*lander.clock);
        }
        self.recover(au, lander.name, &*lander.clock);
        let answer = self.decoder.decode(au, output);
        if let Err(error) = &answer
            && !error.is::<NotDecoded>()
        {
            self.lost.get_or_insert(0);
        }
        if let Some(kept) = &mut self.kept {
            kept.took(au);
        }
        if !self.first_said {
            self.first_said = true;
            let decoded = match &answer {
                Ok(Some(_)) => "decoded",
                Ok(None) => "no picture to land",
                Err(error) if error.is::<NotDecoded>() => {
                    "a picture of the stream that does not decode"
                }
                Err(_) => "an error, which fails its command buffer",
            };
            let picture = (self.decoder.last_picture())
                .map_or_else(|| "no picture started".to_owned(), |p| p.to_string());
            log::info!(
                "hardware video: {}: a session's first decode, into a {}x{} output: {picture}; \
                 {decoded}",
                lander.name,
                output.luma.width,
                output.luma.height
            );
        }
        match answer {
            Ok(picture) => Ok(picture),
            Err(error) => match error.downcast::<NotDecoded>() {
                Ok(not) => {
                    lander.not_decoded(&not);
                    Ok(None)
                }
                Err(error) => Err(error),
            },
        }
    }

    /// Hands the decoder, which was handed nothing yet, what `kept` holds, before the access unit
    /// `au`: the parameter sets alone where `au` needs nothing else, and else every unit, each
    /// picture landing nowhere. What does not decode did not in the session that kept it either,
    /// or is a failure whose pictures `au`'s decode answers for, so either is logged alone.
    fn catch_up(&mut self, au: &[u8], name: &str, clock: &dyn Runtime) {
        let Some(kept) = &self.kept else {
            return;
        };
        let began = clock.now();
        let sets = kept.starts_alone(au).then(|| kept.sets_in_force());
        let again = Self::hand_again(&mut *self.decoder, kept, sets, false);
        let ms = clock.now().saturating_duration_since(began).as_secs_f64() * 1e3;
        let first = (again.first).map_or_else(String::new, |why| format!(", the first: {why}"));
        log::info!(
            "hardware video: {name}: a session goes on where a suspended VM's was: {} pictures \
             decoded again in {ms:.1} ms, {} units failed{first}",
            again.pictures,
            again.failed
        );
    }

    /// Before the access unit `au` of an H.264 stream, after a picture of it that the host failed
    /// (the module docs, "After a picture the host failed"): hands the decoder the stream from its
    /// last IDR picture on again, so that `au` finds what it predicts from. Nothing where `au`
    /// starts afresh, or the stream kept starts at no IDR picture; and not at each decode, as the
    /// host may go on failing it.
    fn recover(&mut self, au: &[u8], name: &str, clock: &dyn Runtime) {
        let (Some(since), Some(kept)) = (self.lost, &self.kept) else {
            return;
        };
        if kept.starts_alone(au) {
            self.lost = None;
            return;
        }
        let since = since.saturating_add(1);
        self.lost = Some(since);
        let first = kept.units().find_map(|unit| match unit {
            KeptUnit::Picture(unit) => Some(unit),
            KeptUnit::Sets(_) => None,
        });
        let starts = kept.is_whole() && first.is_some_and(|unit| kept.starts_alone(unit));
        if !starts || !since.is_power_of_two() {
            return;
        }
        let began = clock.now();
        let again = Self::hand_again(&mut *self.decoder, kept, None, true);
        let ms = clock.now().saturating_duration_since(began).as_secs_f64() * 1e3;
        if let Some(why) = again.first {
            log::debug!(
                "hardware video: {name}: an H.264 stream is not decoded again yet, {since} \
                 decodes after a picture the host failed: {why}"
            );
            return;
        }
        self.lost = None;
        reims_vgpu_vulkan::answer::count_kind(REPLAYED_CODE);
        log::warn!(
            kind = REPLAYED_CODE;
            "hardware video: {name}: the host failed a picture of an H.264 stream; {since} decodes \
             later the {} pictures from its last IDR picture on were decoded again in {ms:.1} ms, \
             so the next ones are right",
            again.pictures
        );
    }

    /// Hands `decoder` the parameter sets and units `kept` holds, each picture landing nowhere, or
    /// the parameter sets `alone` where given; where `strict`, up to the first unit the host fails
    /// (a picture of the stream that does not decode is none).
    fn hand_again(
        decoder: &mut dyn HostDecoder<P>,
        kept: &KeptStream,
        alone: Option<Vec<u8>>,
        strict: bool,
    ) -> HandedAgain {
        let mut again = HandedAgain::default();
        let note = |again: &mut HandedAgain, done: Result<(), BackendError>| match done {
            Err(error) if !strict || !error.is::<NotDecoded>() => {
                again.failed += 1;
                again.first.get_or_insert_with(|| error.to_string());
            }
            _ => {}
        };
        let units_too = alone.is_none();
        let sets = alone.unwrap_or_else(|| kept.sets());
        if !sets.is_empty() {
            note(&mut again, decoder.parameter_sets(&sets));
        }
        let most = decoder.most_unlanded().max(1);
        let mut passed: VecDeque<Box<dyn PassedPicture>> = VecDeque::new();
        for unit in kept.units().take_while(|_| units_too) {
            if strict && again.failed > 0 {
                break;
            }
            match unit {
                KeptUnit::Sets(sets) => note(&mut again, decoder.parameter_sets(sets)),
                KeptUnit::Picture(unit) => {
                    if passed.len() == most
                        && let Some(oldest) = passed.pop_front()
                    {
                        note(&mut again, oldest.wait());
                    }
                    again.pictures += 1;
                    match decoder.pass(unit) {
                        Ok(picture) => passed.extend(picture),
                        Err(error) => note(&mut again, Err(error)),
                    }
                }
            }
        }
        for picture in passed {
            note(&mut again, picture.wait());
        }
        again
    }
}

/// The codec `codec` (`RGFX_VIDEO_CODEC_*`) of the streams kept, where they are.
fn kept_codec(codec: u32) -> Option<KeptCodec> {
    match codec {
        RGFX_VIDEO_CODEC_H264 => Some(KeptCodec::H264),
        RGFX_VIDEO_CODEC_HEVC => Some(KeptCodec::Hevc),
        _ => None,
    }
}

impl<P: Platform> HostVideoSession<P> {
    /// A session of `codec` (`RGFX_VIDEO_CODEC_*`) on `decoder`, the backend `name`'s, its event
    /// and its copies into device caches on `device`, the CPU's copies timed on `clock`'s clock;
    /// `None`, logged, where the device makes no shared event or no thread starts.
    pub(crate) fn new(
        device: &P::Device,
        clock: Arc<dyn Runtime>,
        codec: u32,
        name: &'static str,
        decoder: Box<dyn HostDecoder<P>>,
    ) -> Option<Self> {
        let Some(event) = device.new_shared_event() else {
            log::warn!("hardware video: {name}: no shared event for a session");
            return None;
        };
        // The queue is bounded by each decode's wait for room ([`Lander::wait_for_room`]).
        let (jobs, turn) = mpsc::channel();
        let counts = Arc::new(Mutex::new(Counts::default()));
        let lander = Arc::new(Lander {
            turn: Mutex::new(turn),
            order: Mutex::new(Order::default()),
            signalled: Condvar::new(),
            most_threads: decoder.most_unlanded().max(1),
            device: device.clone_ref(),
            clock: Arc::clone(&clock),
            event: event.clone_ref(),
            counts: Arc::clone(&counts),
            name,
        });
        if let Err(error) = lander.add_thread() {
            log::warn!("hardware video: {name}: no landing thread for a session ({error})");
            return None;
        }
        log::info!(
            "hardware video: {name}: a session started, of {}",
            codec_says(codec)
        );
        let kept = (codec == RGFX_VIDEO_CODEC_H264 && decoder.passes())
            .then(|| KeptStream::new(KeptCodec::H264, REPLAY_MOST));
        Some(Self {
            codec,
            name,
            lands_after_uses: !decoder.decodes_into_outputs(),
            taking: Arc::new(Taking {
                state: Mutex::new(State {
                    jobs: Some(jobs),
                    value: 0,
                    outputs: Outputs::default(),
                    waiting: None,
                    hands_on: None,
                }),
                decoding: Mutex::new(Decoding {
                    decoder,
                    first_said: false,
                    kept,
                    saves: false,
                    behind: false,
                    lost: None,
                }),
            }),
            event,
            counts,
            lander,
            clock,
        })
    }
}

impl<P: Platform> GraphicsVideoSession<P> for HostVideoSession<P> {
    fn lands_after_uses(&self) -> bool {
        self.lands_after_uses
    }

    fn event(&self) -> EventRef<'_, P> {
        EventRef::Shared(&self.event)
    }

    fn codec(&self) -> u32 {
        self.codec
    }

    /// The op's parameter sets, handed the decoder at once, or after the decodes still to be handed
    /// it ([`hand_on`]). Sets the decoder refuses are their picture's refusal, counted as one, or
    /// fail its landing where they were handed on.
    fn parameter_sets(&self, sets: &[u8]) -> RaiseResult<()> {
        let mut state = self.taking.state.lock();
        if self.hands_on(&mut state)
            && let Some(waiting) = &mut state.waiting
        {
            waiting.push_back(Waiting::Sets(sets.to_vec()));
            return Ok(());
        }
        let handed = self.taking.decoding.lock().parameter_sets(sets);
        handed.map_err(|error| {
            self.refused();
            decode_fault(format_args!("its parameter sets: {error}"))
        })
    }

    /// The decode (the module docs, "A decode"); one refused at its take, faulting its command
    /// buffer, is counted as a picture handed the guest that failed ("What each decode hands the
    /// guest").
    fn decode(&self, decode: &VideoDecode<'_, P>) -> RaiseResult<Decoded> {
        let decoded = self.take(decode);
        if decoded.is_err() {
            self.refused();
        }
        decoded
    }

    fn keep_for_save(&self) {
        let mut decoding = self.taking.decoding.lock();
        if decoding.decoder.saves() && !decoding.saves {
            decoding.kept = kept_codec(self.codec).map(|codec| KeptStream::new(codec, KEPT_MOST));
            decoding.saves = decoding.kept.is_some();
        }
    }

    /// False too while [`hand_on`]'s thread runs: what is still to be handed on, parameter sets with
    /// no decode after them among it, is in no part of the stream kept.
    fn is_savable(&self) -> bool {
        let state = self.taking.state.lock();
        let decoding = self.taking.decoding.lock();
        let kept = decoding.kept.as_ref().filter(|_| decoding.saves);
        state.waiting.is_none() && kept.is_some_and(KeptStream::is_whole)
    }

    fn saved(&self) -> Option<Vec<u8>> {
        let state = self.taking.state.lock();
        if state.waiting.is_some() {
            return None;
        }
        let decoding = self.taking.decoding.lock();
        let kept = decoding.kept.as_ref().filter(|_| decoding.saves);
        kept?.write()
    }

    fn restore(&self, saved: &[u8]) -> bool {
        let read =
            kept_codec(self.codec).and_then(|codec| KeptStream::read(codec, KEPT_MOST, saved));
        let mut decoding = self.taking.decoding.lock();
        if !decoding.decoder.saves() || read.is_none() {
            return false;
        }
        decoding.kept = read;
        decoding.saves = true;
        decoding.behind = true;
        true
    }
}

impl<P: Platform> HostVideoSession<P> {
    /// Counts a decode refused at its take, or its parameter sets.
    fn refused(&self) {
        self.counts.lock().refused += 1;
        reims_vgpu_vulkan::answer::count_kind(HANDED_FAILED_CODE);
    }

    /// Whether a decode, or an op's parameter sets, is to be handed on by [`hand_on`]'s thread:
    /// where it runs already, or where the decoder's hardware is still opening, for which it is
    /// started, `state.waiting` empty. Where no thread starts, the decode waits for the hardware on
    /// this one.
    fn hands_on(&self, state: &mut State<P>) -> bool {
        if state.waiting.is_some() {
            return true;
        }
        let Some(opening) = self.taking.decoding.lock().decoder.opening() else {
            return false;
        };
        let Some(jobs) = state.jobs.clone() else {
            return false;
        };
        let (taking, lander) = (Arc::clone(&self.taking), Arc::clone(&self.lander));
        let started = crate::singleton::start_waited("reims-vgpu.graphics-video-open", move || {
            hand_on(&taking, &lander, &jobs, opening);
        });
        match started {
            Ok(thread) => {
                state.hands_on = Some(thread);
                state.waiting = Some(VecDeque::new());
                true
            }
            Err(error) => {
                log::warn!(
                    "hardware video: {}: no thread to wait for the hardware's opening ({error}): \
                     a command buffer's does",
                    self.name
                );
                false
            }
        }
    }

    /// A decode's take: its picture decoded and sent to the landing thread, or none, as
    /// [`GraphicsVideoSession::decode`] answers it; or, while the hardware opens, handed on by a
    /// thread that waits for it, its command buffer told that its picture lands ([`hand_on`]).
    fn take(&self, decode: &VideoDecode<'_, P>) -> RaiseResult<Decoded> {
        let output = DecodeOutput::of(decode)?;
        let (offset, size) = (decode.offset, decode.size);
        let au = access_unit::<P>(decode.bitstream, offset, size).map_err(decode_fault)?;
        let mut state = self.taking.state.lock();
        let late = self.hands_on(&mut state);
        let (picture, most) = if late {
            (Ok(None), 0)
        } else {
            let mut decoding = self.taking.decoding.lock();
            let picture = decoding.decode(au, &output, &self.lander);
            let picture = picture.map_err(decode_fault)?;
            let spared = decoding.decoder.most_unlanded();
            (Ok(picture), most_unlanded(spared, &output))
        };
        state.outputs.saw(&output);
        let skipped = !late && matches!(picture, Ok(None));
        let value = state.value + 1;
        let landed = Arc::new(Landed::default());
        let job = Job {
            value,
            picture,
            late,
            output,
            uses: decode.uses.clone(),
            bitstream: decode.bitstream.clone_ref(),
            landed: Arc::clone(&landed),
            taken: self.clock.now(),
        };
        if let Some(waiting) = &mut state.waiting {
            let job = Box::new(job);
            waiting.push_back(Waiting::Decode { job, offset, size });
        } else {
            self.lander.wait_for_room(value, most);
            let sent = (state.jobs.as_ref()).is_some_and(|jobs| jobs.send(job).is_ok());
            if !sent {
                return Err(decode_fault("the session's landing threads are gone"));
            }
        }
        state.value = value;
        Ok(Decoded {
            value,
            skipped,
            landed: Some(landed),
        })
    }
}

/// The thread of a session whose decodes came while its hardware was still opening (the module
/// docs, "While the hardware opens"): waits for it by `opening`, then hands the decoder what waits,
/// in order, and each decode's picture to the landing threads by `jobs`, until nothing waits.
fn hand_on<P: Platform>(
    taking: &Taking<P>,
    lander: &Lander<P>,
    jobs: &mpsc::Sender<Job<P>>,
    opening: Box<dyn FnOnce() + Send>,
) {
    // Steps of the exit gate's, as a landing's.
    let step = || {
        let step = reims_vgpu_vulkan::exit_gate::step();
        step.unwrap_or_else(|| reims_vgpu_vulkan::exit_gate::stay())
    };
    let opens = step();
    opening();
    drop(opens);
    // Why the decoder refused the parameter sets of the decode after them.
    let mut refused = None;
    loop {
        let _step = step();
        let next = {
            let mut state = taking.state.lock();
            let next = state.waiting.as_mut().and_then(VecDeque::pop_front);
            if next.is_none() {
                state.waiting = None;
            }
            next
        };
        let (mut job, offset, size) = match next {
            None => return,
            Some(Waiting::Sets(sets)) => {
                let handed = taking.decoding.lock().parameter_sets(&sets);
                refused = handed.err().or(refused);
                continue;
            }
            Some(Waiting::Decode { job, offset, size }) => (job, offset, size),
        };
        let most = {
            let mut decoding = taking.decoding.lock();
            job.picture = match (
                refused.take(),
                access_unit::<P>(&job.bitstream, offset, size),
            ) {
                (Some(error), _) => Err(format!("its parameter sets: {error}").into()),
                (None, Err(why)) => Err(why.into()),
                (None, Ok(au)) => decoding.decode(au, &job.output, lander),
            };
            most_unlanded(decoding.decoder.most_unlanded(), &job.output)
        };
        lander.wait_for_room(job.value, most);
        // The landing threads take jobs until every sender is gone, this one's among them.
        if jobs.send(*job).is_err() {
            return;
        }
    }
}

impl<P: Platform> Drop for HostVideoSession<P> {
    fn drop(&mut self) {
        let (last, outputs, hands_on) = {
            let mut state = self.taking.state.lock();
            drop(state.jobs.take());
            let hands_on = state.hands_on.take();
            (state.value, std::mem::take(&mut state.outputs), hands_on)
        };
        let millis = u64::try_from(TEARDOWN_WAIT.as_millis()).unwrap_or(u64::MAX);
        let landed = last == 0 || self.event.wait_until_signaled_value(last, millis);
        let name = self.name;
        if landed {
            // Its sender goes with it, and its hold of the decoder.
            if hands_on.is_some_and(|thread| thread.join().is_err()) {
                log::error!("hardware video: {name}: a session's opening thread panicked");
            }
            self.lander.end();
        } else {
            log::error!(
                "hardware video: {name}: a session's last picture did not land within \
                 {TEARDOWN_WAIT:?}"
            );
        }
        let counts = self.counts.lock();
        let landed = (Way::ALL.iter().zip(counts.landed))
            .filter(|(_, n)| *n > 0)
            .map(|(way, n)| format!("{n} {}", way.says()))
            .collect::<Vec<_>>();
        if !landed.is_empty() {
            reims_vgpu_video::library_pages::remember_used();
        }
        let mut outputs_said = format!(
            "; its outputs lay in {} surfaces' memory, {} live at once at most",
            outputs.distinct, outputs.most_live
        );
        if outputs.unknown > 0 {
            outputs_said += &format!(", and {} in memory of no identity", outputs.unknown);
        }
        let to_land_said = if counts.signalled > 0 {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let mean = counts.to_land / u32::try_from(counts.signalled).unwrap_or(u32::MAX);
            format!(
                "; {:.3} ms each from a decode's take to its signal, {:.3} ms at most",
                ms(mean),
                ms(counts.to_land_most)
            )
        } else {
            String::new()
        };
        let after_uses_said = if counts.after_uses > 0 {
            format!(
                "; {} waited to land for GPU work on their output, {:.3} ms at most",
                counts.after_uses,
                counts.after_uses_most.as_secs_f64() * 1e3
            )
        } else {
            String::new()
        };
        let unlanded_said = {
            let order = self.lander.order.lock();
            let mut said = format!("; {} at most held unlanded", order.unlanded_most);
            if order.waited > 0 {
                said += &format!(
                    ", for which {} decodes waited, {:.3} ms at most",
                    order.waited,
                    order.waited_most.as_secs_f64() * 1e3
                );
            }
            said
        };
        let cpu_said = if counts.cpu_copies > 0 {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let mean = counts.cpu_total / u32::try_from(counts.cpu_copies).unwrap_or(u32::MAX);
            format!(
                "; the CPU copied {}, {:.3} ms each, {:.3} ms at most",
                counts.cpu_copies,
                ms(mean),
                ms(counts.cpu_most)
            )
        } else {
            String::new()
        };
        log::info!(
            "hardware video: {name}: a session ended after {last} decodes: landed {}; {} skipped \
             ({} of them pictures of the stream that do not decode), {} failed ({} of them a copy \
             into the caches not made), {} refused at their take, {} landed as the hardware \
             failed them{outputs_said}{cpu_said}{to_land_said}{after_uses_said}{unlanded_said}",
            if landed.is_empty() {
                "none".to_owned()
            } else {
                landed.join(", ")
            },
            counts.skipped,
            counts.not_decoded,
            counts.failed,
            counts.unmade,
            counts.refused,
            counts.landed_failed
        );
    }
}

/// The most pictures a session whose decoder spares `spared` of them ([`HostDecoder::most_unlanded`])
/// holds unlanded, `output` the last decode's: as many as [`UNLANDED_BYTES`] hold, two at the
/// least, and no more than the decoder spares.
fn most_unlanded<P: Platform>(spared: usize, output: &DecodeOutput<P>) -> u64 {
    let plane = |p: &OutputPlane<P>| p.bytes_per_row.saturating_mul(p.rows_held);
    unlanded_of(
        spared,
        plane(&output.luma).saturating_add(plane(&output.chroma)),
    )
}

/// [`most_unlanded`], of pictures of `bytes`.
fn unlanded_of(spared: usize, bytes: u64) -> u64 {
    let spared = u64::try_from(spared.max(1)).unwrap_or(u64::MAX);
    spared.min((UNLANDED_BYTES / bytes.max(1)).max(2))
}

/// The turn to land a session's next picture: the queue its decodes' pictures come in, held by the
/// thread that takes the next one until that picture's decode is told done with nothing left but
/// the GPU's work ([`Landing::decode_done`]), or until its landing ended.
type Turn<'a, P> = MutexGuard<'a, mpsc::Receiver<Job<P>>>;

/// What a session's landing threads share. The first is the session's own; another is added,
/// up to `most_threads`, where a turn is given with no thread idle to take it, so a session whose
/// copies end before its next pictures come has two.
struct Lander<P: Platform> {
    /// The queue, taken in turns ([`Turn`]).
    turn: Mutex<mpsc::Receiver<Job<P>>>,
    order: Mutex<Order>,
    /// Told as a picture is signalled ([`Order::signalled`]).
    signalled: Condvar,
    /// As many threads as the decoder spares pictures, each landing one.
    most_threads: usize,
    device: P::Device,
    clock: Arc<dyn Runtime>,
    event: P::SharedEvent,
    counts: Arc<Mutex<Counts>>,
    name: &'static str,
}

/// The order of a session's landings, and its threads.
#[derive(Default)]
struct Order {
    /// The value signalled last: a picture is signalled once the one before it is.
    signalled: u64,
    /// The values not signalled whose landing began, and each one's output, by its memory's
    /// identity ([`output_key`]).
    landing: Vec<(u64, Option<u64>)>,
    /// A picture did not land after its command buffer completed at its decode: the next decode
    /// not completed so fails in its stead ([`CARRIED_CODE`]), or, where the session ends first,
    /// the guest is never told ([`UNTOLD_CODE`]).
    carried: bool,
    threads: Vec<standby::Running>,
    /// The threads that wait for a turn, or are about to.
    idle: usize,
    /// The most pictures unlanded at once, and the decodes that waited for one to land as the
    /// session held as many as it may, with the longest such wait.
    unlanded_most: u64,
    waited: u64,
    waited_most: Duration,
}

impl Order {
    /// Whether a picture before `value` still lands in the output `key`, or one of the two has no
    /// identity to tell.
    fn lands_before(&self, value: u64, key: Option<u64>) -> bool {
        (self.landing.iter()).any(|&(earlier, other)| {
            earlier < value && (key.is_none() || other.is_none() || other == key)
        })
    }
}

/// The memory a picture lands in, by its identity's key; `None` where it has none.
fn output_key<P: Platform>(output: &DecodeOutput<P>) -> Option<u64> {
    output.luma.cache.as_ref().map(MemoryIdentity::key)
}

impl<P: Platform> Lander<P> {
    /// Counts `not`, a decode's picture of the stream that does not decode, which lands nothing,
    /// its output keeping its bytes; the session's first is logged at `warn` (the module docs, "A
    /// picture of the stream that does not decode"), the rest counted at its end. Answers whether
    /// it was the first, said.
    fn not_decoded(&self, not: &NotDecoded) -> bool {
        let first = {
            let mut counts = self.counts.lock();
            counts.not_decoded += 1;
            counts.not_decoded == 1
        };
        if first {
            let name = self.name;
            log::warn!(
                kind:% = not;
                "hardware video: {name}: a picture of the stream that does not decode lands \
                 nothing, its output keeping its bytes (a new output's zeros): {not}; the \
                 session's others are counted at its end"
            );
        }
        first
    }

    /// Adds a landing thread, idle.
    fn add_thread(self: &Arc<Self>) -> std::io::Result<()> {
        let mut order = self.order.lock();
        let lander = Arc::clone(self);
        let thread = crate::singleton::start_waited("reims-vgpu.graphics-video-land", move || {
            land_pictures(&lander);
        })?;
        order.threads.push(thread);
        order.idle += 1;
        Ok(())
    }

    /// Gives `turn` to an idle thread, adding one where none is, up to [`Self::most_threads`]:
    /// where none can be had, this thread takes the next turn itself once its landing ends.
    fn give_turn(self: &Arc<Self>, turn: Turn<'_, P>) {
        let add = {
            let order = self.order.lock();
            order.idle == 0 && order.threads.len() < self.most_threads
        };
        drop(turn);
        if add && let Err(error) = self.add_thread() {
            log::debug!(
                "hardware video: {}: no further landing thread for a session ({error})",
                self.name
            );
        }
    }

    /// Waits until the decode of `value` leaves at most `most` pictures unlanded, itself among
    /// them.
    fn wait_for_room(&self, value: u64, most: u64) {
        let mut order = self.order.lock();
        if value.saturating_sub(order.signalled) > most {
            let from = self.clock.now();
            while value.saturating_sub(order.signalled) > most {
                self.signalled.wait(&mut order);
            }
            order.waited += 1;
            order.waited_most = order.waited_most.max(self.clock.elapsed_since(from));
        }
        order.unlanded_most = (order.unlanded_most).max(value.saturating_sub(order.signalled));
    }

    /// Notes the landing of `value` in the output `key` begun, by the thread that holds the turn,
    /// so in decode order. It writes nothing of the output before [`Self::wait_for_output`].
    /// Answers whether the failure of the picture before it is carried to it, which it takes
    /// ([`Order::carried`]).
    fn begin(&self, value: u64, key: Option<u64>) -> bool {
        let mut order = self.order.lock();
        order.landing.push((value, key));
        order.signalled + 1 == value && std::mem::take(&mut order.carried)
    }

    /// Whether an earlier picture than `value` still lands in its output, `key`.
    fn output_lands(&self, value: u64, key: Option<u64>) -> bool {
        self.order.lock().lands_before(value, key)
    }

    /// Waits until no earlier picture than `value` still lands in its output, `key`: what is left
    /// of an earlier one's landing would come over this one's.
    fn wait_for_output(&self, value: u64, key: Option<u64>) {
        let mut order = self.order.lock();
        while order.lands_before(value, key) {
            self.signalled.wait(&mut order);
        }
    }

    /// Waits until every picture before `value` is signalled.
    fn wait_for_those_before(&self, value: u64) {
        let mut order = self.order.lock();
        while order.signalled + 1 < value {
            self.signalled.wait(&mut order);
        }
    }

    /// Waits until every picture before `value` is signalled, and answers whether a failure is
    /// carried past them ([`Order::carried`]), taking it.
    #[must_use]
    fn wait_for_earlier(&self, value: u64) -> bool {
        self.wait_for_those_before(value);
        std::mem::take(&mut self.order.lock().carried)
    }

    /// Signals `value`, its landing over, `carried` its failure or an earlier one's to carry on.
    fn signal(&self, value: u64, carried: bool) {
        self.event.set_signaled_value(value);
        let mut order = self.order.lock();
        order.signalled = value;
        order.carried = carried;
        order.landing.retain(|&(landing, _)| landing != value);
        self.signalled.notify_all();
    }

    /// The session's end, its queue closed and its last picture signalled: joins its threads.
    fn end(&self) {
        let name = self.name;
        loop {
            let Some(thread) = self.order.lock().threads.pop() else {
                break;
            };
            if thread.join().is_err() {
                log::error!("hardware video: {name}: a session's landing thread panicked");
            }
        }
        // A failure no decode took: its command buffer completed as landed.
        if self.order.lock().carried {
            reims_vgpu_vulkan::counted_warn!(
                UNTOLD_CODE,
                "hardware video: {name}: a session ended after a picture that did not land, whose \
                 command buffer completed at its decode as landed: the guest was never told",
            );
        }
    }
}

/// A landing thread: lands decodes' pictures in their outputs, taking each in the order the
/// decodes were taken, and signals each one's value after the ones before it.
fn land_pictures<P: Platform>(lander: &Arc<Lander<P>>) {
    let (name, clock) = (lander.name, &*lander.clock);
    let mut stage = Stage::new(lander.device.clone_ref());
    loop {
        let turn = lander.turn.lock();
        lander.order.lock().idle -= 1;
        let Ok(job) = turn.recv() else {
            return;
        };
        // A step of the exit gate's: the process's exit waits for the picture landing, and one
        // after the exit began parks the thread before the hardware's calls.
        let Some(_step) = reims_vgpu_vulkan::exit_gate::step() else {
            reims_vgpu_vulkan::exit_gate::stay()
        };
        let Job {
            value,
            picture,
            late,
            output,
            uses,
            bitstream,
            landed,
            taken,
        } = job;
        let begun = clock.now();
        let key = output_key(&output);
        if lander.begin(value, key) {
            // Before its landing, which then posts no completion at its decode: its command
            // buffer completes failed, at its end.
            landed.fail();
            reims_vgpu_vulkan::answer::count_kind(CARRIED_CODE);
        }
        let turn = Cell::new(Some(turn));
        let next = || {
            if let Some(turn) = turn.take() {
                lander.give_turn(turn);
            }
        };
        // The GPU makes the copies one after another, and the backend gives this one's its time
        // from here (`Frame::leave_out`): not while those before it are still to come.
        let before = || lander.wait_for_those_before(value);
        // What the landing keeps of the hardware's work that ran past its deadline, from here.
        let since = KeptMark::here();
        let mut waited = None;
        // This picture's polls of the hardware, from here.
        Polled::take();
        let answer = match picture {
            Ok(Some(picture)) => {
                let uses = uses.as_deref().map(|uses| (uses, &mut waited));
                let earlier = || lander.wait_for_output(value, key);
                let earlier = (lander.output_lands(value, key)).then_some(&earlier as &dyn Fn());
                let landing = (&landed, &next as &dyn Fn(), &before as &dyn Fn());
                Some(land(
                    picture,
                    &output,
                    OutputWaits { earlier, uses },
                    &mut stage,
                    clock,
                    landing,
                ))
            }
            refused_or_none => {
                // A new output's planes are cleared below, over nothing that still reads them.
                if let Some(uses) = uses.as_deref().filter(|_| late) {
                    uses.wait();
                }
                refused_or_none.err().map(Err)
            }
        };
        let landed_at = clock.now();
        let polled = Polled::take();
        if let Some(waited) = waited {
            let mut counts = lander.counts.lock();
            counts.after_uses += 1;
            counts.after_uses_most = counts.after_uses_most.max(waited);
        }
        // The pictures before it have landed: a failure of theirs after this one began, which
        // their command buffers did not tell, is this one's to tell where its own has not
        // completed at its decode, and the next one's otherwise.
        let mut carried = lander.wait_for_earlier(value);
        if carried {
            carried = landed.fail();
            if !carried {
                reims_vgpu_vulkan::answer::count_kind(CARRIED_CODE);
            }
        }
        let earlier_at = clock.now();
        let mut unlanded = None;
        // The guest is told before what the hardware is done with is let go, which can hold up the
        // driver's calls of the clear.
        let mut _put_off = None;
        match answer {
            None => {
                if late {
                    clear_unlanded(&output, &mut stage, clock, name);
                }
                lander.counts.lock().skipped += 1;
                reims_vgpu_vulkan::answer::count_kind(HANDED_UNDECODED_CODE);
            }
            Some(Ok((way, hardware_failed, cpu))) => {
                reims_vgpu_vulkan::answer::count_measure(HANDED_LANDED_CODE);
                let surface = output.luma.surface.as_ref().map(|s| s.memory.in_place());
                reims_vgpu_vulkan::answer::count_measure(way.code(surface));
                let mut counts = lander.counts.lock();
                if let Some(took) = cpu {
                    counts.cpu_copies += 1;
                    counts.cpu_total += took;
                    counts.cpu_most = counts.cpu_most.max(took);
                }
                if let Some(why) = hardware_failed {
                    reims_vgpu_vulkan::answer::count_kind(HARDWARE_FAILED_CODE);
                    counts.landed_failed += 1;
                    if counts.landed_failed <= FAILURES_LOGGED {
                        log::warn!(
                            kind:% = why;
                            "hardware video: {name}: a picture the hardware failed landed as it \
                             left it: {why}"
                        );
                    }
                }
                if let Some(i) = Way::ALL.iter().position(|w| *w == way) {
                    // A session's first of each way; once per process at info (`kind`).
                    if counts.landed[i] == 0 {
                        log::info!(
                            kind = way.says();
                            "hardware video: {name}: a picture landed {}", way.says()
                        );
                    }
                    counts.landed[i] += 1;
                }
            }
            Some(Err(error)) => {
                // Before the clear of its planes and the signal: the hardware may still write
                // the output.
                _put_off = Lingering::made().map(Lingering::put_off);
                hold_stalled_landing(clock, since, &error, name);
                let held_at = clock.now();
                let unmade = stage.take_unmade();
                let steps = clear_unlanded(&output, &mut stage, clock, name);
                unlanded = Some(Unlanded {
                    held: held_at.saturating_duration_since(earlier_at),
                    steps,
                    cleared: clock.elapsed_since(held_at),
                });
                // Before the signal: the command buffer waiting for it completes failed, or,
                // where it completed at the decode already, the next decode's does.
                let untold = landed.fail();
                carried |= untold;
                if untold {
                    // Once per process, at its level; the rest at debug, counted where the next
                    // decode takes it, or where the session ends before one.
                    log::warn!(
                        "hardware video: {name}: a picture did not land after its command buffer \
                         completed at its decode: the session's next decode fails in its stead \
                         ({CARRIED_CODE}), or, where the session ends before one, the guest is \
                         never told ({UNTOLD_CODE})"
                    );
                }
                reims_vgpu_vulkan::answer::count_kind(HANDED_FAILED_CODE);
                let mut counts = lander.counts.lock();
                counts.failed += 1;
                counts.unmade += u64::from(unmade);
                if counts.failed <= FAILURES_LOGGED {
                    log::error!(
                        kind:% = error;
                        "hardware video: {name}: a picture did not land: {error}"
                    );
                }
            }
        }
        // The output's holds go, and its bracket ends, before the guest may read it.
        drop((output, bitstream));
        lander.signal(value, carried);
        let took = clock.now().saturating_duration_since(taken);
        let tell = {
            let mut counts = lander.counts.lock();
            counts.to_land += took;
            counts.to_land_most = counts.to_land_most.max(took);
            counts.signalled += 1;
            // One handed over while the hardware opened waited for that.
            let slow = took >= SLOW_PICTURE && !late && !counts.told_slow;
            counts.told_slow |= slow;
            slow
        };
        if tell {
            let (queued, landing) = (
                begun.saturating_duration_since(taken),
                landed_at.saturating_duration_since(begun),
            );
            let uses = waited.unwrap_or_default();
            log::info!(
                "hardware video: {name}: a picture took {:.0} ms: {:.0} ms until its landing \
                 began, {:.0} ms for the guest's GPU work on its output, {:.0} ms for the \
                 hardware and its landing, {:.0} ms for the pictures before it{} (a session's \
                 first of over {} ms){}{}",
                ms(took),
                ms(queued),
                ms(uses),
                ms(landing.saturating_sub(uses)),
                ms(earlier_at.saturating_duration_since(landed_at)),
                unlanded.map_or_else(String::new, |unlanded| {
                    unlanded.says(took.saturating_sub(earlier_at.saturating_duration_since(taken)))
                }),
                SLOW_PICTURE.as_millis(),
                polls_say(polled),
                memory_waits()
            );
        }
        lander.order.lock().idle += 1;
    }
}

/// The planes of `output` whose fill the decode took as met (`SurfaceTarget::zeros`), as its
/// picture failed to land: cleared to zeros whole on the session's queue, as the fill would
/// have left them (the module docs, "A short picture"); a clear that fails is logged. Answers how
/// long its steps took on `clock` until the GPU was handed it.
fn clear_unlanded<P: Platform>(
    output: &DecodeOutput<P>,
    stage: &mut Stage<P>,
    clock: &dyn Runtime,
    name: &str,
) -> ClearSteps {
    let planes: Vec<&OutputPlane<P>> = [&output.luma, &output.chroma]
        .into_iter()
        .filter(|plane| (plane.surface.as_ref()).is_some_and(|target| target.zeros))
        .collect();
    if planes.is_empty() {
        return ClearSteps::default();
    }
    let from = clock.now();
    let steps = Cell::new(ClearSteps::default());
    let step = |step| {
        let (mut now, took) = (steps.get(), clock.elapsed_since(from));
        match step {
            ClearStep::Made => now.made = took,
            ClearStep::Recorded => now.recorded = took.saturating_sub(now.made),
        }
        steps.set(now);
    };
    if let Err(error) = stage.clear_planes(&planes, &step) {
        log::error!(
            kind:% = error;
            "hardware video: {name}: a new output's planes a picture did not land in were not \
             cleared: {error}"
        );
    }
    steps.get()
}

/// What a landing waits for before it writes anything of its output.
struct OutputWaits<'a, P: Platform> {
    /// The wait for the pictures before it that still land in the output, where any does.
    earlier: Option<&'a dyn Fn()>,
    /// The guest's GPU work that still uses the output, and where how long that took is said.
    uses: Option<(&'a OutputUses<P>, &'a mut Option<Duration>)>,
}

/// Lands `picture` in `output`, copying its staged planes into their device caches, and answers
/// how, what the hardware answered where it failed the decode and the picture landed all the
/// same ([`Landing::hardware_failed`]), and how long the CPU's copy took where the CPU copied it
/// (from its start to the end of [`Landing::copy_rows`], or to the picture's landing's return).
/// Where an `earlier` picture still lands in the output, or the guest's GPU work still `uses` it,
/// the decode is told done first, and the landing begins once the one landed and the other ended,
/// how long the uses took said.
/// `landed` is told where the decode is done before the landing ends ([`Landing::told_decoded`]),
/// and then `next` called, and `before` where what is left waits for the pictures before.
fn land<P: Platform>(
    mut picture: Box<dyn HostPicture<P>>,
    output: &DecodeOutput<P>,
    OutputWaits { earlier, uses }: OutputWaits<'_, P>,
    stage: &mut Stage<P>,
    clock: &dyn Runtime,
    (landed, next, before): (&Arc<Landed>, &dyn Fn(), &dyn Fn()),
) -> Result<(Way, Option<String>, Option<Duration>), BackendError> {
    let mut landing = Landing {
        next,
        before,
        luma: &output.luma,
        chroma: &output.chroma,
        stage,
        clock,
        staged: None,
        only: None,
        by_cpu: false,
        by_gpu_copy: false,
        decoded: false,
        hardware_failed: None,
        cpu_from: None,
        cpu_took: None,
        landed,
    };
    // The guest is told first: neither wait is the decode's.
    if (earlier.is_some() || uses.is_some()) && picture.is_decoded() {
        landing.told_decoded();
    }
    if let Some(earlier) = earlier {
        earlier();
    }
    if let Some((uses, waited)) = uses {
        let from = clock.now();
        let ended = uses.wait();
        *waited = Some(clock.elapsed_since(from));
        if !ended {
            return Err("a reset of the device ended its wait for its output".into());
        }
    }
    picture.land(&mut landing)?;
    let cpu = match (landing.cpu_took, landing.cpu_from) {
        (Some(took), _) => Some(took),
        (None, Some(from)) => Some(clock.elapsed_since(from)),
        (None, None) => None,
    };
    let Landing {
        staged,
        by_cpu,
        by_gpu_copy,
        decoded,
        stage,
        hardware_failed,
        ..
    } = landing;
    let is_staged = staged.is_some_and(|s| s.luma.is_some() || s.chroma.is_some());
    if let Some(staged) = staged.filter(|_| is_staged) {
        stage.copy_into_caches(&output.luma, &output.chroma, staged)?;
    }
    let cached = output.luma.cached || output.chroma.cached;
    let is_staged = is_staged || by_gpu_copy;
    if decoded && cached && !is_staged && !by_cpu {
        return Ok((Way::Decoded, hardware_failed, cpu));
    }
    Ok((Way::of(is_staged, cached, by_cpu), hardware_failed, cpu))
}

/// How the hardware's work ended where a picture failed to land in device caches
/// ([`Landing::failed_in_caches`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Failed {
    /// It has stopped: nothing it wrote is still being written.
    Stopped,
    /// It ran past its deadline (a stall), and what the landing's thread kept of it from the
    /// mark on (`reims_vgpu_video::core::device_wait::Lingering`) may still write.
    Stalled(KeptMark),
}

impl<P: Platform> Landing<'_, P> {
    /// `error`, the picture's failed landing into `planes`' device caches, which the hardware
    /// wrote: each plane is said written ([`OutputPlane::external_write_done`]), as the landing
    /// would have said it, so the device's reads of the caches see what the hardware left there,
    /// as reads of an IOSurface that a failed decode wrote do, before the session's signal of the
    /// failure. Where the work stalled, its writes may land after an acquire, so the acquire
    /// waits first for the work kept since the mark to be let go, its device done with it, up to
    /// [`STALL_HOLD`] on the session's clock ([`hold_while_kept`]); past it, the process dies. A
    /// refused acquire is logged, and the landing fails with `error` either way, logged and
    /// counted as any failure.
    pub(crate) fn failed_in_caches(
        &self,
        planes: &[&OutputPlane<P>],
        failed: Failed,
        error: BackendError,
    ) -> BackendError {
        if let Failed::Stalled(since) = failed {
            hold_while_kept(self.clock, since, STALL_HOLD, IN_CACHES, &error);
        }
        for plane in planes {
            if let Err(why) = plane.external_write_done() {
                cache_acquire_refused(&error, &why);
            }
        }
        error
    }
}

/// The planes of pictures that failed to land whose device cache's acquire the platform refused
/// ([`Landing::failed_in_caches`]): counted per plane, its line logged once a boot for each kind
/// of reason (docs/conventions.md, "Each degradation is logged once per boot, then counted").
pub(crate) const CACHE_ACQUIRE_REFUSED: &str = "video-cache-acquire-refused";

/// Counts a plane of a picture that failed to land, `error`, whose cache's acquire the platform
/// refused for `why` ([`CACHE_ACQUIRE_REFUSED`]), and logs it once a boot for each kind of
/// reason.
fn cache_acquire_refused(error: &BackendError, why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        CACHE_ACQUIRE_REFUSED, kind: why,
        "hardware video: a picture that failed to land in its device cache, {error}: the cache's \
         acquire was refused: {why}"
    );
}

/// The landing [`Landing::failed_in_caches`] holds, as its death names it.
const IN_CACHES: &str = "a picture's landing in its device caches";

/// The landing [`hold_stalled_landing`] holds, as its death names it.
const IN_PAGES: &str = "a picture's landing in its output";

/// A picture's failed landing, `error`, held while work the landing thread kept since `since`,
/// which may still write the output's pages, is held, its device not done with it
/// ([`kept_since`]): NVDEC's copies into the output's registered pages, and VA-API's video
/// processing into their import. Work kept that writes nothing the landing lent
/// (`Unfinished::writes_lent`) holds nothing: NVDEC's decode past its deadline before its
/// copies, a read back's copies into the backend's own staging, a stalled VA-API pool's own
/// surfaces; the picture fails at once. Counted ([`STALL_HELD_CODE`]) and logged once a boot
/// for each kind of `error`, it waits on `clock` up to [`STALL_HOLD`], and the process dies past it
/// ([`hold_while_kept`]), so the output's clear and the session's signal of its value, which
/// completes the decode's command buffer and lets a reset's wait for that buffer end, come only
/// once nothing of the host's writes the output. A landing that failed in device caches waited
/// for its work there (`Landing::failed_in_caches`), so nothing it kept is held any more, and
/// none is held twice.
fn hold_stalled_landing(clock: &dyn Runtime, since: KeptMark, error: &BackendError, name: &str) {
    if !kept_since(since) {
        return;
    }
    reims_vgpu_vulkan::counted_warn!(
        STALL_HELD_CODE, kind: error,
        "hardware video: {name}: a picture failed to land ({error}) while the hardware's work, \
         which may still write its output, ran past its deadline: its failure, and the signal its \
         command buffer waits for, wait until the device is done, up to {STALL_HOLD:?}, and the \
         process dies past it"
    );
    hold_while_kept(clock, since, STALL_HOLD, IN_PAGES, error);
}

/// Whether work the thread of `since` kept after the mark is held, its device not done with it
/// and the work one that may write what its keeper was lent, or kept past
/// `reims_vgpu_video::core::device_wait::UNHELD_MOST` ([`Lingering::holds_since`]).
pub(super) fn kept_since(since: KeptMark) -> bool {
    Lingering::made().is_some_and(|kept| kept.holds_since(since))
}

/// Waits on `clock` until no work the thread of `since` kept after the mark is held
/// ([`kept_since`]), asking after it as a backend asks after its device ([`poll_until`]): at once
/// where none was kept. Past `within`, the process dies with a fault of the decode, `landing`'s
/// that failed with `error`: nothing the work may still write is read, or given back to the
/// guest, before the device is done with it, and no wait for it is unbounded.
pub(super) fn hold_while_kept(
    clock: &dyn Runtime,
    since: KeptMark,
    within: Duration,
    landing: &str,
    error: &dyn std::fmt::Display,
) {
    let held = || kept_since(since);
    let let_go = poll_until(clock, clock.deadline_in(within), || (!held()).then_some(()));
    if let_go.is_none() {
        decode_fault(format_args!(
            "{landing}, {error}: the hardware's work, which may still write there, was not done \
             {within:?} past its deadline"
        ))
        .fatal()
    }
}

mod encode;
mod stage_pages;

// The arms' side of an encode session, which the VA-API and NVENC arms drive.
#[cfg(any(target_os = "linux", windows))]
pub(crate) use encode::{
    AccessUnit, EncodeChecks, EncodeFrame, EncodeSource, Encoded, FrameSource, HostEncodeSession,
    HostEncoder, Limits, MadeEncoder, encode_entry, encode_profile, frame_rate_of, rate_of,
    source_format, wire_profile,
};

#[cfg(test)]
mod tests;
