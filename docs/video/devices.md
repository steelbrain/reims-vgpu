# The graphics device's video

The reims-graphics device (PCI 1234:5247) decodes and encodes the guest's H.264 and HEVC on the
host's hardware. The guest's video driver, in our Metal bundle, is AppleGVA's vendor driver
([docs/graphics-kext/design.md](../graphics-kext/design.md), "Decided", 16); it decodes, and
encodes H.264 (`ENCODE_H264`) and HEVC Main, with Main 10 where the host has it (`ENCODE_H265`,
through the HEVC encoder plug-in's Intel route: design.md, "HEVC encode takes the plug-in's Intel
route"). This file is the
host's side: what it answers the guest, and what a decode and an encode do. The wire's records and
their fields are documented where they are defined: `crates/reims-vgpu-graphics/src/wire.rs` (the caps and
the session) and `crates/reims-vgpu-graphics/src/ops/video.rs` (the ops). [formats.md](formats.md)
lists every format the lab's cards decode or encode, by guest and host route, with what the device
gives each guest and why.

## Which hardware

On Linux, the device's video runs on the first of the host's two video arms that takes the
runtime device (reims-vgpu's `graphics/video_choice.rs`):

1. NVIDIA's, decoding on NVDEC and encoding on NVENC, where the device is an NVIDIA GPU that
   CUDA opens (`graphics/nvidia.rs`, [nvidia.md](nvidia.md)).
2. VA-API, on the device's render node, whatever its vendor (`graphics/vaapi.rs`,
   [vaapi.md](vaapi.md)).

On Windows the device also tries NVIDIA first. If that arm declines, it
uses VA-API through libva-win32 on the DXGI adapter of
the runtime device's GPU (the LUID Vulkan answers for it) and Mesa's VA-API driver on Direct3D 12,
`vaon12`, which reims-ctl's install takes from MSYS2's CLANG64 packages. Windows makes no
dma-buf: its pictures decode into shared Direct3D 12 textures, and one draw a plane writes them
into the Direct3D 11 textures under a cache's surface, which the runtime imports; where there are
none, they come back through `vaGetImage` and the CPU's copy ([vaapi.md](vaapi.md), "Loading libva"). On Intel's UHD 630 (driver 31.0.101.2145)
`vaon12` decodes H.264 Constrained Baseline, Main and High, HEVC Main and Main 10, and VP9 profile
0 and profile 2 at 10 bits, all 4:2:0 and up to 8192x4352, and encodes nothing: it lists no AV1,
no HEVC range extensions, no VP9 at 12 bits or other than 4:2:0, and no encoder entrypoint
(**measured** with libva-utils' `vainfo -a`, Mesa 26.3.1, 2026-12-02, potluck job 78560).
Beside its decoders the Windows arm encodes HEVC Main on `vaon12`'s encoder, where the GPU's
driver gives Direct3D 12 one and it passed a trial in an earlier run ("HEVC on Windows" below). The
arm encodes H.264 on the encoder the GPU's driver gives Windows through Media Foundation
(`graphics/media_foundation.rs`, "H.264 through Media Foundation" below), where that encoder does
what a guest's sessions ask.

On a Mac host the device's video is VideoToolbox's arm (`graphics/videotoolbox.rs`), and it is
an arm64 guest's alone, as no x86-64 guest runs on a Mac host: it serves the guest's paravirtual
decoders and encoders (`graphics/vt.rs`). Its video caps hold a decode entry of H.264, of HEVC
and of VP9 where the host answers a profile the caps name, with no sizes, as VideoToolbox answers
none: the arm64 kext serves its paravirtual decoders only where the caps list one of H.264 or
HEVC (`rgfxVtServesDecoders`), and no x86-64 video driver reads the rest. VideoToolbox
lists no profiles of its decoders, so the arm asks the host: for each stream it would list
(H.264 Baseline, Main and High at 8 bits and High 10; HEVC Main, Main 10 and Main 4:2:2 10; VP9
Profile 0 at 8 bits and Profile 2 at 10; AV1 Main at 8 and 10 bits), it makes a session that
requires the hardware decoder from parameter sets of its own
(`reims_vgpu_video::videotoolbox::hardware_offers`), and lists each one the host makes, by
profile, at its codec's top level, as the arms list VP9's. A stream of any other profile,
chroma format or depth is declined at its session's start. The M3 Max's hardware decoder makes
all of H.264's and HEVC's (**measured**, macOS 27.0.1, potluck job 79934), and decodes each to
ffmpeg's frames: `crates/reims-vgpu-video/tools/vt-check.sh`'s 24 streams, written with
h264-check.sh's and hevc-check.sh's encoder options, matched ffmpeg's MD5s, or x265's
reconstruction for the two CTB-16 streams ffmpeg's decode differs on (job 80028).
It makes VP9 Profile 0 at 8 bits and Profile 2 at 10, and AV1 Main at 8 and 10 bits. It refuses
VP9 Profile 2 at 12 bits (−12911) and Profiles 1 and 3 (−12910). VP9 streams of 64x64 to
3840x2160 decode on it to ffmpeg's frames, and AV1 streams with several tiles, film grain,
super-resolution and screen content to dav1d's (**measured**, macOS 27.0.1, potluck jobs 116525,
116617 and 116664). In an arm64 macOS 27.3 guest on that Mac, Safari played a VP9 WebM and an AV1
MP4 of 1920x1080 at 60 fps to their ends, each as a plain file and through Media Source
Extensions, and its hardware sessions landed all 600 pictures of each play (job 116972).
A VP9 session needs VideoToolbox's supplemental decoder registered in the process and a `vpcC`
record in its format description, or its create fails, −12906 or −8971 (job 116525): the arm
registers the decoder, and writes the record from the format the guest's pictures land in.
An AV1 session's record is written from the stream's sequence header.
Its hardware makes no session of a VP9 or AV1 stream with a side under 64, our 98x62 AV1 one
among them, nor of an 8192x8192 VP9 one, where it makes one of 8192x4352 (−12911, the M3 Max, job
116664). So the arm asks it for a VP9 or AV1 stream's own size as the guest's session starts,
and refuses the session there where it is refused (`hardware_takes` in the video crate's
`videotoolbox::probe`), as an app on the Mac is.
VideoToolbox decodes into IOSurfaces of its own pool and takes no memory of the caller's for its
pictures (`VTDecompressionSession.h` and `VTDecompressionProperties.h` of the macOS 27.0 SDK
name no such call, and the session's pixel buffer pool is read-only; **read**), so each picture
lands in the guest's lent surface by one copy on the device's GPU, from a buffer over the
IOSurface's pages into the Shared buffer over the surface's pages, at the guest's layout
(the session asks VideoToolbox for the guest's own buffer attributes): one copy a plane where
the pitches agree, else one a row. That copy is a known gap ([bugs.md](bugs.md), D29). The CPU's
copy through the host's view of the guest's pages is the fallback, where the session hands no
buffer or the platform takes no import, each picture counted as `video-vt-pictures-cpu-copied`
and its reason logged once (`graphics::videotoolbox`'s module doc).

Its encoders (`graphics/videotoolbox/encode.rs`) are one for each codec of which the host's
hardware encodes a profile the paravirtual encoders write. VideoToolbox lists the `ProfileLevel`
values of its hardware encoders (`VTCopySupportedPropertyDictionaryForEncoder`, asked at
1920x1080), and the arm offers each profile whose `AutoLevel` value is listed, at the largest of
16384x16384, 8192x8192, 8192x4320, 4096x4096, 4096x2304 and 1920x1080 at which VideoToolbox
makes a hardware session of it (`reims_vgpu_video::videotoolbox::encoder_offers`). On the M3
Max that is H.264 Constrained Baseline, Main and High up to 4096x4096, and HEVC Main, Main 10
and Main 4:2:2 10 up to 8192x8192: H.264 sessions at 7680x4320 and larger are refused (−12903),
and HEVC's at 16384x16384, and each session made at a size encoded a frame there (**measured**,
macOS 27.0.1, potluck job 85262). HEVC Main 4:4:4 and Main 4:4:4 10 go up to 8192x8192 there too
(**measured**, macOS 27.0.1, potluck job 215135), and a contributor found both on an M2 Max (macOS
27.4). A session requires the hardware encoder and is made
with the properties the guest set, its frames neither reordered nor held back:
`AllowFrameReordering` false, and `MaxFrameDelayCount` 0 where the session takes it, which the
M3 Max's sessions list as supported and refuse at every value (−12900). With one frame at a time,
a frame's sample came back in 5.4 ms at 1080p for H.264 and 5.9 ms for HEVC (p50 of 12, same job).
Up to three frames are under way at once, and each sample goes to the guest as it comes out,
whether or not the guest sends another frame; a guest that set `MaxFrameDelayCount` has no more
frames out than that as its encode is answered (`videotoolbox::encoder`'s module doc, with what
three bring at 4K60). Each frame reaches VideoToolbox by one copy on the device's GPU, from
the Shared buffer over the guest surface's pages into a pixel buffer of the session's pool, an
IOSurface, one copy a plane where the pitches agree, else one a row: a known gap
([bugs.md](bugs.md), D35). The CPU's copy is the fallback, each frame counted as
`video-vt-frames-cpu-copied` with its reason logged once. The arm's
`frames_in_the_lent_pages_encode_as_written_and_decode_back` encodes 30 frames of H.264 High and
of HEVC Main 10 from a lent surface at either pitch and by the CPU's copy: the three give the same
samples, as VideoToolbox gives the same frames from session to session but for one byte of the
first sample, and each decodes back to its frame at 50 dB or more (job 85262).

Each arm that declines says why in one line at info.
Where no arm takes the device, the host writes no video caps, and the guest is offered no
codec: the kext names AppleGVA no video driver (`publishVideoCodecs`,
`guest/kext/src/RgfxAccelerator.cpp`), so VideoToolbox answers that no codec decodes in hardware
(`VTIsHardwareDecodeSupported`), lists no hardware encoder, refuses sessions that require
hardware (`kVTCouldNotFindVideoDecoderErr`, `kVTCouldNotFindVideoEncoderErr`), and decodes and
encodes every other session in software, as on a Mac without hardware video.

An arm64 guest's hardware video takes another route: VideoToolbox's paravirtual path, over the
arm64e kext ([design.md](../graphics-kext/design.md), "Decided", 17). The arm64e kext names
AppleGVA no video driver; where the guest took `RGFX_FEATURE_VT_MESSAGES` and the caps list a
decoder, it publishes VideoToolbox's paravirtualization service, and the guest's VideoToolbox
registers each decoder and encoder the host lists, running each session as `VT_MESSAGE`s on
ring 0. The host lists a decoder for each H.264, HEVC or VP9 decode entry of the caps
(`vt_features` and the decoder list beside it in `graphics.rs`), an AV1 decoder where the arm
decodes AV1 ("AV1 on arm64 guests", below), and an encoder for each codec its arm encodes a
profile of (`guest_encoders` in `graphics/vaapi.rs`, `graphics/nvidia.rs` and
`graphics/videotoolbox.rs`). So on a Linux host an arm64 guest decodes H.264, HEVC and VP9 and
encodes H.264 and HEVC Main and Main 10, and HEVC's 4:2:2 and 4:4:4 where the GPU does
([formats.md](formats.md)), in hardware, as it does through the NVIDIA arm on a
Windows host, where the VA-API arm decodes alone for it; on a Mac host it decodes H.264, HEVC, VP9 and,
where the Mac's hardware does, AV1, and encodes H.264 and HEVC, as above. Its decoders
land 4:2:0 pictures, and HEVC's range extensions, 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits,
where the arm's own query lists a decoder of the stream at its size (`guest_declines`; "A stream
outside the host decoder's sizes" and "HEVC's range extensions on arm64 guests", below). The
x86-64 kext carries the same service, and publishes it on macOS 14 alone, on a host that decodes
AV1 ("VideoToolbox's paravirtual path on x86-64 guests", below).

With `REIMS_VGPU_TRACE` set, the paravirtual sessions write three events into the host's trace,
their fields given by `Link::trace` in `paravirt/session.rs`: a decoder's `vtdfrm` as it takes a
`dfrm`, with its sample's presentation time; its `vtdemt` as its `Demt` hands the picture back,
with how it landed; and an encoder's `vtefrm` as it takes an `efrm`, with its presentation time.
With ring 0's takes, which time each `PRESENT_SURFACE` (`r0take`), a traced play lines up the
decoder's hand-backs and the guest's presents against a recording the guest made, each of its
frames at its encoder's `vtefrm`.

A decoder session's `Dpba` asks the guest's output buffers for planes on a page and rows of the
least of 512, 1024, 2048 and 4096 bytes that makes the luma plane's rows whole pages
(`output_row_alignment` in `paravirt/decoder.rs`, which says what it costs), and a tile session's
`TDsr` for planes on a page and rows of 512. So the chroma plane lies whole rows after the luma,
and radeonsi and iHD write each picture into the buffer in place, by their video processing
([vaapi.md](vaapi.md), zero copy). A tile right of the first column in a buffer's bottom row has
a chroma plane whose whole last row runs past the buffer, though its samples end inside it: where
a driver writes whole rows into its target (VA-API's in place), a target is taken only where it
holds that row, which a device cache's buffer holds past its surface (`video_cache_length` in
`graphics/decode/surface_cache.rs`), and where our code copies the rows (the NVDEC arm, the VA-API
arm's GPU copy, the Mac's), the bound is the last row's samples (the NVDEC arm's
`GuestTarget::of_copies`, `core/device_memory.rs`). The 64-byte rows and 256-byte planes asked
before put the luma plane 512 bytes into the buffer's first page, as the guest's CoreVideo lays it
out (**measured** in an arm64 macOS 26 guest, 2026-12-03, job 84840), which iHD writes no
picture into: on the Iris Xe every picture of H.264 at 1080p and HEVC at 1080p and 4K, 8 and 10
bits, was copied by the CPU. Each arm answers the alignments it asks (`Backend::output_alignment`
and `tile_alignment`, `GraphicsVideo::guest_output_alignment` and `guest_tile_alignment`): the
VA-API and NVDEC arms ask these, and VideoToolbox's on a Mac host asks rows of 64 bytes and planes
of 256 for both (`OutputAlignment::PICTURES_OWN`), as its own GPU copy lands a picture in the lent
pages at any pitch. With the 2048-byte rows of a 1080p 8-bit picture, rt refused 92 of the guest's
textures over the lent pages in place for their pitch (`rt-shape-in-place-refused-pitch`) and made
22 in place in a boot, where the 64-byte rows' boot made 118 and refused none for its pitch
(**measured** on the M3 Max, macOS 27.0.1, jobs 85387 and 85316;
`graphics/videotoolbox.rs`, "Its output buffers"). Where a driver declines a buffer in place all
the same, as iHD does rows that are not whole 64 bytes (a 1366-wide picture's), the session's
copier lands a 4:2:0 picture on Linux: the driver's video processing writes it into a scratch of
the session's, whose rows' padding no one reads, so that iHD writes such rows there, and the GPU
copies its crop into the buffer through a buffer of the device's over its pages
(`graphics/vaapi/gpu_copy.rs`), counted as `video-vt-pictures-gpu-copied`; the CPU copies it only
where that declines too, counted as `video-vt-pictures-cpu-copied`, each reason logged once a
decoder.

VP9 reaches the host by this route alone. Its caps entry (codec 3, `RGFX_VIDEO_CODEC_VP9`) lists
profile 0, into NV12, where the arm decodes VP9 at 8 bits, and profile 2, into P010, where it
decodes VP9 at 10 (`vp9_caps` in `graphics/vaapi.rs` and `graphics/nvidia.rs`, `caps_of` in
`graphics/videotoolbox.rs`), at the arm's sizes up to 16384 a side, or on a Mac host with no
sizes, and VP9's top level as `vpcC` numbers it (62, level 6.2). An x86-64 guest's
kexts read no entry past HEVC's, and the device takes no session of codec 3 ("A decode"). The
guest's VideoToolbox lists the VP9 decoder only once a process calls
`VTRegisterSupplementalVideoDecoderIfAvailable` for `vp09`, as on a Mac, and as browsers do: before
that every VP9 session's create fails −12906 (`kVTCouldNotFindVideoDecoderErr`) in the guest and
none reaches the host; after it a session decodes on the host. arm64 macOS 26.6.2 has no VP9
decoder of its own, and the M3's macOS 27.0.1 none in software: a session that allows no hardware
fails −12906 before and after (**measured** under TCG on an RX 7900 XTX host, and on the M3,
2026-11-27, potluck jobs 77263 and 77262). So a VP9 stream the host does not decode,
or any VP9 on a host whose driver lists none, is not decoded in the guest at all. The guest's
VideoToolbox hands a stream of every profile to the host's decoder, though the caps' profiles
name 0 and 2 alone: before the host took profiles 1 and 3, an 8-bit 4:4:4 Profile 1 stream's
session reached the host, whose `dsta` refused it (−12910,
`kVTVideoDecoderUnsupportedDataFormatErr`, whether the session required hardware or allowed it),
and a session that allowed no hardware failed −12906 (**measured** on the Iris Xe host, 2026-11-27,
potluck job 77382). The host takes profiles 1 and 3, and profile 2 at 12 bits, where its
driver decodes them, and refuses the rest at `dsta` so ("VP9's profiles 1 and 3 on arm64 guests",
below). Each sample, a frame or a superframe whole, is split into its frames on the host,
which decodes them all and lands the one it shows. The guest's pictures of our two libvpx streams
equal vpxdec's, frame by frame, by the IVF route (the probe's own `vpcC`) and the MP4 route
(AVFoundation's), in sessions that require hardware: on an RX 7900 XTX (radeonsi), an Iris Xe
(iHD) and an RTX 3090 (NVDEC) under arm64 macOS 26.6.2, and on the RTX 3090 under macOS 14.6.1,
all under TCG (**measured** 2026-11-27, potluck jobs 77354, 77382, 77355
and 77373). Through this route an emulated guest decodes VP9 and AV1 at 0.87 to 1.1 of the
rate of HEVC, at 1920x1080 and at 8192x4352. Its emulated CPUs set each of those rates, not the
card, so they say nothing of how fast a card decodes (**measured** 2026-11-27 on a Radeon 780M, an
RX 7900 XTX, an Iris Xe and an RTX 3090, potluck jobs 77354, 77361, 77382,
77386 and 77410 to 77412).

Where the host lists no decoder, the kext publishes no service, and the guest's VideoToolbox
answers as above for decoders. Its encoders are then the OS's own: arm64 macOS 27.0.1 lists no
hardware encoder and refuses a session that requires one (−12908), while arm64 macOS 26 lists
Apple's AVE encoders (`com.apple.videotoolbox.videoencoder.ave.avc` and `.ave.hevc`) as
hardware, which have no encoder behind them in a VM, and fails such a session −12903, with the
kexts' video keys or without them (measured under TCG on a 780M host, 2026-11-16). The route
AppleGVA's vendor driver serves is x86-64's: with its keys an arm64 macOS 14.6.1 guest on a
VA-API host answered `VTIsHardwareDecodeSupported` true for HEVC, while a session requiring a
hardware HEVC decoder failed −17692, one requiring H.264 −12906, and no session reached the
host (measured 2026-11-16).

### VideoToolbox's paravirtual path on x86-64 guests

x86-64 macOS's VideoToolbox carries the same paravirtual support as arm64's from macOS 14
(`VideoToolboxParavirtualizationSupport`, which looks for
`AppleVideoToolboxParavirtualizationDriver`), though x86-64 macOS ships no kext of Apple's of
that class. It is the one way macOS gives an Intel Mac guest the host's AV1 decoder: AppleGVA has
none, asks a video driver for none, and VideoToolbox loads no decoder plug-in that Apple didn't
sign.

**What it is offered on.** The host lists an x86-64 guest its AV1 decoder alone, where its arm
decodes AV1 (`vt_lists` in `graphics.rs`). On a GPU without an AV1 decoder it lists nothing, so the
device offers the guest no `VT_MESSAGES`. The x86-64 kext publishes the service on macOS 14 alone
(`rgfxVtServesRelease`), and logs that it doesn't on any other release.

**What macOS 14 gets.** AV1 at 8 and 10 bits, up to the host decoder's size, in every program:
QuickTime Player, AVFoundation's players and readers, thumbnails, exports and Safari, where none
opened such a video before. A program that opens the service keeps AppleGVA's decoders and encoders
beside the paravirtual AV1 decoder, so H.264, HEVC and HEIC go the way they went. **Measured** on
macOS 14.8.10, 2026-12-26, with AV1 alone listed on an Iris Xe (job 153805) and a Radeon 780M
(153411), and without the service on an RX 7900 XTX (152961 and 153068) and an RTX 5080 (152348):
- `AVAssetReader` read 300 of 300 pictures of 1080p AV1 at 315 a second and of 3840x2160 at 152 and
  168 on the Iris Xe; without the service it failed −11833, −12906 beneath it.
- Safari played 1080p30 AV1 with no frame dropped. Its GPU process's sandbox profile allows the
  service on macOS 14 and 15 with no condition (**read** in 14.8.10's and 15.8.5's).
- Streams of H.264 (320x240, 1080p interlaced, 4K, High 10) and HEVC (Main, Main 10 at 4K, 4:2:2 and
  4:4:4), and encodes of both from six pixel formats, low latency among them, took hardware or
  software as they did without the service. Each decoded picture's checksum was the same, and so was
  the size of a HEIC `sips` wrote.

macOS 14 uses the host's H.264, HEVC and encoders over AppleGVA's where they are listed too, which
gains such a program nothing, so they are not.

**Why not macOS 15 and 26.** Two things differ from macOS 14 there.
- A program that opens the service, as its first hardware decoder or encoder is registered and
  before any codec is known, gets no hardware H.264 decoder or encoder but a paravirtual one. With
  AV1 and VP9 alone listed, H.264 fell to macOS's software, a session requiring it in hardware
  failed −12906 or −12908, and a low-latency one −12902 (**measured**, 26.7.2 on an RTX 3090 and a
  Radeon 780M, 2026-12-02, and 15.8.5 on an Iris Xe, 2026-12-26, job 153339; **read** in macOS
  27.0.1's x86-64 VideoToolbox, `vtRegisterVideoDecoderInternal`). HEVC stayed AppleGVA's.
- The host's can't stand in for it. The x86-64 VideoToolbox of macOS 15 and 26 turns the seconds it
  waits for the host's reply into nanoseconds in a 32-bit integer (`cvttsd2si r14d`), so a wait
  above 2.147 s returns at once. An encode's waits and a synchronous decode's are 10 s: each such
  frame fails −19092 as it is sent (**read** in 15.8.5, 26.7.2 and 26.7.5; **measured** on 26.7.2,
  2026-12-02, potluck jobs 77800, 77801 and 77828, and for AV1's decodes on 15.8.5, job 153339).
  Asynchronous decodes work: 60 of 60 AV1 and VP9 pictures on 26.7.2 (**measured**, job 78509), and
  `AVAssetReader`'s of AV1 on 15.8.5. macOS 14 waits 1 s, a constant (**read** in 14.8.10).

macOS 26's profile for Safari's GPU process allows the service only on a virtual device, which the
Sandbox kext reads from `kern.hv_vmm_present` (**read** in 26.7.5's). reims-ctl's VMs hide the VM
from that sysctl.

Serving Safari's GPU process alone was tried on 26.7.2, with the VM shown to the whole guest. Every
other program kept its hardware codecs, and YouTube's VP9 decoded on the host. But Safari lost more
than the 0.1 of a processor it saved: YouTube dropped 74 of 4,060 frames, against 1 of 3,828 without
the service, WebCodecs' H.264 encodes failed, and pages whose video Safari moved to a second decoder
in mid-play stood still until the next key frame, for up to 7.55 s (**measured**, an RTX 2080,
2026-12-16, job 103944). So nothing is served on 15 and 26 until an Intel release of either waits
for the reply as long as it says.

With no service, a session of AV1 fails −12906, whether it requires hardware or not. That is macOS's own
rule: the guest lists Apple's software decoder (`com.apple.videotoolbox.videodecoder.av1.sw`), but
macOS gives it only to its own programs. An M3's macOS 27.0.1 lists the same decoder, and answers
−12906 to a session that allows no hardware (**measured** 2026-12-23, in x86-64 guests of macOS
15.8.2 and 26.7.5, potluck job 116527, and on the M3). What an Intel Mac without an AV1 decoder in
its GPU answers an app's session is not measured.

### How long a guest waits for the host

A guest's VideoToolbox gives up a reply after a time of its own. macOS 14 waits 1 s for each. macOS
15 and later wait 1.1 s for most and 10 s for one that is answered once a picture is coded: a
synchronous frame's, a tile's and an encoder's frames' (**read** in 14.8.10, 15.8.5, 26.7.2 and
27.0). The version in the message that creates a session tells them apart: 3 on macOS 14, 4 on 15.8.5
and 6 on 26.7.2.

A reply that comes later does more harm than none. The process's reader takes a message it can't
place for an error, leaves the rest of its queue unread, and is woken only by a message that comes to
an empty queue. So one late reply ends all that the process hears of the host: the frames it is sent
and the buffers it is asked for go unanswered, and every video in it stands still for good
(**measured** on macOS 26.6.2, 2026-12-27, behind a decoder that took 3.3 s to go on after a load).

- The host sends no reply past 0.7 s, or 9 s where the guest waits 10 s.
- It answers a property's message as it comes, and an asynchronous frame after 0.35 s at the latest,
  whatever the session's thread is at. The frame itself comes as it is done.
- It answers an encoder's start after 0.35 s too where the encoder is not open yet, as on a busy
  GPU. Where it then does not open, each frame is answered `kVTInvalidSessionErr`, on which an app
  makes a new session.
- It sends a session nothing more once the guest has waited 0.7 s for its end (`dinv`, an encoder's
  `einv`): the guest forgets the session as it gives that up, and a message for a session it doesn't
  know stops the reader too (**read** in 14.8.10 and 26.7.2).
- The guest's kext takes back what a reader left in its queue as the reader says it is ready for
  more, and queues it again, which wakes it.

What else waits behind a slow picture is not answered, and the guest's own call fails once its wait
ends. The end of the frames asked for (`dfin`) then returns an error, and the frames still come. A
new stream's description (`dcan`) counts as not taken, and VideoToolbox makes a new session for it. A
synchronous frame fails.

### AV1 on arm64 guests

An arm64 guest's VideoToolbox gets an AV1 decoder where the arm's own capability query lists
AV1's Main profile: VA-API's `VAProfileAV1Profile0` decoder (`av1_limits` in the video crate's
`vaapi::va::av1`), NVDEC's `cudaVideoCodec_AV1` at 4:2:0 (`graphics/nvidia.rs`), or on a Mac
host VideoToolbox's hardware decoder ("Which hardware", above). VA-API's and NVDEC's arms
log it at info (`hardware video: ...: AV1 for VideoToolbox's decoders, Main at 8 and 10 bits
up to 8192x4352`, radeonsi's on the RX 7900 XTX). The
decoder list names `av01` with profile 0 at level 19, AV1's 6.3, the top level Apple's own AV1
decoder lists (`VTCopyAV1DecoderCapabilitiesDictionary` on an M3 Max, macOS 27.0.1, measured
2026-11-27: `VTMaxDecodeLevel` 19 for profiles 0, 1 and 2). The device's caps list no AV1, as
the x86-64 guest's video driver, AppleGVA, decodes none, so AV1's
number among an arm's codecs, `HOST_VIDEO_CODEC_AV1` (`graphics/av1.rs`), is the host's own
and reaches no guest: the wire, the caps and the option ROM are unchanged. An x86-64 macOS 14
guest has the same decoder ("VideoToolbox's paravirtual path on x86-64 guests", above). The route
serves arm64 macOS 14.6.1 as it does 26.6.2: on an
RTX 3090 (NVDEC) under 14.6.1, the 17 pictures of our `svt-main8` stream, decoded in a session
that requires hardware, equal its reference frame by frame (**measured** 2026-11-27, under
TCG, potluck job 77531).

A session's `av1C` record is read as H.264's and HEVC's records are
(`paravirt/decoder/av1.rs`): the stream is told by the sequence header among its `configOBUs`,
or by the record's own fields where it carries none, and lands in `420v` or `420f` at 8 bits
and in `x420` or `xf20` at 10, by its range. Each sample, a temporal unit, goes to the arm
whole, and the video crate's AV1 decoder (`codec::av1`) reads its OBUs, the sequence and frame
headers and the tile groups, keeps the eight reference slots, and hands the hardware each
frame's tile data.

Profile 0 (Main) alone is listed. High (profile 1) is 4:4:4, which neither arm's AV1 decoder
lands. Professional (profile 2) is 4:2:2 below 12 bits (the AV1 specification, 5.5.2) and
4:2:0 only at 12 bits, which the guest's output formats, two planes of 10 bits at most, would
cut by two bits; of the lab's cards only the RX 7900 XTX's radeonsi lists Professional at all.
A session of either profile is refused at its start, and so is a Main stream past the depths
or the largest frame the arm lists, or below the smallest: NVDEC's caps list one (128x128 on
the RTX 3090), and VA-API's where the driver gives the AV1 decoder's surfaces a minimum size
(16x16 on radeonsi, none on iHD; jobs 77432 and 77435) (`av1::declines`). The codec module refuses the same at a sequence header
(`codec::av1::check_supported`), which covers a record that carries none, whose stream is
known only at its first sample. The guest has nothing to fall back on: with no decoder from the
host a session that asks for AV1 fails −12906 (measured on an arm64 macOS 26.6.2 guest,
2026-11-27).

A picture the hardware reports failed fails to the guest as a decode error, as an H.264 or
HEVC picture does on this route: VideoToolbox's decoders copy no failed picture. NVDEC on the
RTX 3090 decodes a superres stream's inter frames wrongly and reports each failed, so the guest
gets the key frame and an error for each of those: of our `aom-superres`, 1 picture and 5
errors, −12909 (an arm64 macOS 26.6.2 guest, measured 2026-11-27, job 77410;
[nvidia.md](nvidia.md), "The decoders"; [bugs.md](bugs.md), U36).

Film grain is applied by the hardware, and the frame with grain is what the guest gets, as the
specification's output is: VA-API decodes into `current_frame`, which later frames predict
from, and the driver writes the frame with grain into `current_display_picture`; NVDEC decodes
into `decodePicIdx` and writes the frame with grain into `CurrPicIdx`. Each driver draws the
grain itself, and the guest gets that driver's:
- **AMD (radeonsi, the RX 7900 XTX) and NVIDIA (NVDEC, the RTX 3090)** add the grain the
  specification describes: each frame with grain equals libdav1d's.
- **Intel (iHD, the Iris Xe)** draws grain of its own: noise of the specification's strength
  and shape in a different pattern, so no frame with grain equals libdav1d's, while each frame
  before grain does, and ffmpeg's own VA-API decode on iHD gives the same frames as ours
  ([bugs.md](bugs.md), U35). The card test judges it by its statistics against the
  specification's grain ([backends.md](backends.md), "Tests").

(Measured 2026-11-27: jobs 77429, 77421 and 77438.)

### High Performance Screen Sharing on arm64 guests

macOS's High Performance Screen Sharing sends the display as HEVC through an encoder of its own
above VideoToolbox's, `VCPRealtimeEncoder`, which plans the stream itself. It cuts the display into
as many strips as the client asks for, four for Apple's, each a picture of the one stream, and the
properties of each frame give its order count, its reference picture set, the pictures it may
predict from and its QP. The encoder session codes such a stream on an encoder of the arm's for each
strip (`paravirt/encoder/strips.rs`), and places their pictures in the one stream, whose slice
headers it writes again (`codec::hevc::place`).

The sender picks each QP by the sizes, QPs and SATDs of the pictures before, and a Mac's encoder
says the SATD of each with its sample. So do we, one figure for every picture, which is enough
(`Strips::satd`). Where none is said, the QP goes down with each picture and then jumps up, and a
moving scene all but stops at the client there, again and again.

The sender asks for its stream in 4:4:4, `HEVC_Main444` at 8 bits and in HDR `HEVC_Main44410` at 10,
and where the encoder session refuses the profile it goes on in `HEVC_Main`. So the display is sent
in 4:4:4 where the arm's encoder lists those profiles ([formats.md](formats.md)), as from a Mac, and
with its colours halved each way elsewhere. **Measured** by a contributor on an arm64 macOS 27.3.1
guest, 2027-01-02, and not by us: a chart of colours that change from pixel to pixel came over Iris
Xe and RTX 4090 D hosts above 44 dB in Cb and Cr at either depth, where the best 4:2:0 picture of it
has 21 to 33, and an M2 Max's hardware decoder gave each such stream's pictures as ffmpeg does, byte
for byte; a CIX P1's VA-API driver, which encodes no 4:4:4, sent 4:2:0.

The properties that the sender sets for its plan are listed only where the arm's HEVC encoder takes a
plan (`Encoder::takes_plans`): it codes at a constant QP that may change with each picture, and
predicts each picture from the last alone, with no temporal motion vectors. VA-API's does on a Linux
host, where the driver codes each HEVC profile it lists at a constant QP (`guest_encoders` in
`graphics/vaapi/encode.rs`). NVENC does once it is asked to predict from one picture alone
(`EncoderSettings::one_reference`), where a preset above the fastest may take several. A Mac host's
VideoToolbox is not driven so. Without the properties the sender sends none of its frames, and the
client's window stays black (**measured** by a contributor between two arm64 macOS 27.3.1 guests,
2026-12-31; [known-issues.md](../known-issues.md)).

## The caps

At the device's init, the host writes an `RgfxVideoCaps` at `RGFX_VIDEO_CAPS_OFFSET`, after
the device info (`GraphicsDevice::with_platform`, in `graphics.rs`), and adds the entry of a codec
the arm finds a little later, as Media Foundation's encoder is ("H.264 through Media Foundation",
below):

- **The entries**: one `RgfxVideoCodecCaps` for each codec and direction the arm takes: its
  profiles, its highest level, its smallest and largest coded pictures, its DPB and reference
  bounds, its output formats, and the alignment at which it reads an access unit in place.
  Each answer is the arm's video API's own (the arms' docs), but for VA-API's largest H.264
  size, kept under the 65,535 macroblocks its drivers decode: radeonsi's 4096x4096 and iHD's
  8192x8192 are answered as 4096x4080 ([bugs.md](bugs.md), U28).
- **The flags**: `RGFX_VIDEO_CAPS_OUTPUT_CACHED` always, as every surface has a device cache
  (`RGFX_FEATURE_SURFACE_CACHE`, within a budget) and every arm lands its pictures in them: NVDEC by its own GPU work, where CUDA imports the device's
  exportable buffers ([nvidia.md](nvidia.md)), the device's caches of surfaces of two planes
  (the outputs' NV12 and P010, as the layout a cached block's `SURFACE_PAGES` carries gives
  them) then made exportable as their memory is made (at its first use, such as a decode that
  lands in the cache's buffer, so that a cache whose pictures all land in its surface may hold
  none), and every other cache made as
  any buffer; VA-API by the runtime device's copy
  of the decode surface, or the CPU's through the session's staging ([vaapi.md](vaapi.md)).
  The guest's video driver then asks its output surfaces cached
  (`guest/bundle/src/RgfxMetalDevice+Video.mm`), with their layout, as for any other surface.
  A cache made for a surface whose first plane starts past its
  first byte, as CoreVideo's 32 bytes into their surface, has the platform place that byte where
  its textures over the cache's memory may start in place (on the Vulkan platform a multiple of
  256 bytes), so textures over the planes lie in the cache
  rather than in the runtime's shadows (`surface_cache::aligned_byte`): from the layout
  a cached or deferred block's `SURFACE_PAGES` carries, the exportable caches NVDEC lands its pictures in among them. That
  holds where the runtime binds images in the cache's memory: on the RTX 5080 metal2vulkan makes
  each exportable buffer its own dedicated allocation and binds no image there, so the planes'
  textures over NVDEC's caches stay its shadows wherever the byte lies (measured 2026-11-11).
- **The layouts**: an `RgfxVideoOutputLayout` per entry, which says how a surface is laid out
  to take a picture's whole coded rows and columns in place. An arm that lands every picture by
  a copy of its crop answers zero, and every entry's is zero where the flag is set, since a
  picture lands in place only in a surface's pages. For an encode entry it would say how a
  source is laid out to be read in place; both arms read every source by a copy, and answer
  zero. The guest's video driver answers it in AppleGVA's GetPixelBufferInfo, which does not
  lay out the surfaces AppleGVA decodes into: their rows and plane offsets are CoreVideo's own
  (a 1080p output's rows are 1920 bytes, its first plane 32 bytes in, whatever the answer), and
  AppleGVA's HEVC decoders do not ask (measured on an x86-64 macOS 26.7.2 guest, 2026-11-21:
  `guest/bundle/src/RgfxVideoDriver.cpp`, `PixelRequirement`).
- **What an encode entry takes**: an `RgfxVideoEncodeCaps` per entry (`encode`): the rate
  controls (a bit each of CQP, CBR and VBR, as the arm's API lists them for the codec's
  profiles), the most consecutive B pictures, 0 on both arms, whose encoders make no B pictures
  of their own, and in `flags`: `RGFX_VIDEO_ENCODE_CAP_REORDERED` on both arms, which take
  frames in the order a guest's encoder codes them ("An encode", below);
  `RGFX_VIDEO_ENCODE_CAP_INTERACTIVE` on the H.264 entry of both, VA-API's where its driver
  lists a constant QP for H.264, whose sessions take frames in display order with the guest
  choosing which P pictures are references ("An encode", below); and
  `RGFX_VIDEO_ENCODE_CAP_IN_PLACE` where the arm codes a frame in
  place of the last one: always on VA-API; on NVENC where NVENC says it
  codes a frame without advancing its state (`NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE`) for every
  profile of the codec, and a session of the codec with a state buffer coded a frame, the frame
  again in its place and a frame after it at the device's start (`checked_in_place`,
  `graphics/nvidia/encode.rs`). NVENC's interface (13.0) lists no capability for restoring a
  state (`nvEncRestoreEncoderState`), only for coding without advancing it, so that session is
  the query: it adds a median of 56.9 ms to the device's start on an RTX 3090 and 61.9 ms on an
  RTX 2080 (**measured**, five checks each, jobs 77618, 77597). A driver that lacks
  the capability or refuses that session leaves the flag off, which the guest's kext reads as no
  HEVC encoder.
- **What a decode entry bounds**: an `RgfxVideoDecodeCaps` per entry (`decode`): the narrowest
  HEVC tile column the arm decodes, in luma samples, 128 on both arms
  (`reims_vgpu_video::codec::hevc::MIN_TILE_COLUMN_WIDTH`); zero, no bound, in every other
  entry. An HEVC decode entry's `max_references` is 8 on both arms: the most current
  references with which every picture decodes ([vaapi.md](vaapi.md), "What it refuses";
  [nvidia.md](nvidia.md)).
  Its `flags` say `RGFX_VIDEO_DECODE_CAP_MAIN10_EVEN_SIDE` where the host's driver decodes HEVC
  Main 10 with wrong colours at the sizes whose width and height, each rounded up to 16, are both odd
  multiples of 16, which the host then refuses, for every guest: the VA-API arm asks its driver with
  a stream of ours, once a display ([bugs.md](bugs.md), U45). It asks as the device is made, before
  the guest starts: 9.8 ms on a Radeon RX 550, 10.6 ms on a Radeon 780M and 44.2 ms on an Iris Xe
  (**measured**, one run each, 2026-12-25). An older host leaves the word 0, and an
  older guest reads nothing there, so either beside a newer one decodes as before, but that the
  newer host's decoder refuses such a stream, and its frames then fail.

The guest's video driver checks a stream against these at its context's create, where a refusal has
VideoToolbox decode it in software (`CreateContexts`, `guest/bundle/src/RgfxVideoDriver.cpp`): a
coded size outside its entry's (`sizeTaken`), and an HEVC stream whose frames come out at 10 bits, of
a size `decode`'s flags leave out (`main10SizeTaken`). It checks each HEVC picture again before it
schedules it (`hevcTaken`): a picture whose coded size is outside its entry's, whose PPS has a tile
column narrower than `decode`'s, whose first slice segment's header names more current references
than `max_references`, or that is Main 10 of a size `decode`'s flags leave out, fails its schedule,
and VideoToolbox reports `kVTVideoDecoderMalfunctionErr` for it and every picture after it. It
never turns to software then (**measured**, macOS 11.7.11 and 26.7.2: every frame lost, on 26.7.2
whichever status the first picture's schedule failed with, and black in Safari). Sent, the host would refuse it after it
took it, and the schedule would fail only once the host's verdict came back. AppleGVA's H.264
decoder delivers a picture whose schedule failed, so an H.264 decode is checked at its create alone.
What the host refuses only from a picture's parameter sets or slices still reaches the guest
undecoded ([bugs.md](bugs.md), D25).

## Sessions

`VIDEO_SESSION_CREATE` names a codec and a direction. The arm makes a session where it has an
entry for them. Elsewhere the create is refused, with a warning that names the codec and the
direction. Each session has a shared event, which the host signals.

## A decode

A decode is an op (`DECODE_H264` 0x4000, `DECODE_H265` 0x4001) in a video encoder of a
command buffer of the session's process (`graphics/decode/video.rs`). VP9 has no op: its caps
entry serves VideoToolbox's paravirtual decoders alone ("Which hardware"), and a
`VIDEO_SESSION_CREATE` of codec 3 is refused as any codec without a session.

- **The op's objects** are resolved as the command buffer is taken: the bitstream buffer, and
  the buffers the output surface's planes lie in. An op faults the command buffer where it is
  of another codec than its session's, where its parameter sets run past its end or its access
  unit past its buffer, and where it names no texture over a plane.
- **The work starts at once**, after the session's earlier work, on the host's thread that
  takes the command buffer, or, while the host's video hardware is still opening for the session
  (an NVIDIA GPU's context, [nvidia.md](nvidia.md)), on a thread that waits for that, the command
  buffer committed meanwhile; a decode refused then fails its command buffer as a picture that
  does not land does. It does not wait for the buffer's earlier encoders, since the
  guest's video driver encodes none before it. It does wait, on the CPU, for the host's own
  work on an output's device cache, its last fill and a copy of its last picture into the pages
  still in flight.
- **The picture lands after the guest's GPU work on its output** (`decode/output_uses.rs`): the
  buffers of other queues the command buffer runs after (its `SURFACE_ORDER`), another
  process's read among them, and the command buffers committed before it that used the output's
  device cache with no video op, of every queue, its own buffer's queue among them: the
  session's work runs off the queues, so the queue's order of its buffers' GPU work does not
  hold it, as it would on a Mac's GPU. Where the hardware decodes into surfaces of its own (iHD,
  NVDEC, and a codec or format radeonsi's check of decodes into targets refused), the decode
  does not wait for them: on VA-API the guest is told of the picture as the hardware finishes it,
  and its copy into the output waits. Where it decodes straight into the output, the decode waits
  on the CPU before it starts, as a copy in its place would wait for its own turn on the busy GPU.
  An encode waits so too. Each queue's latest such buffer is the cache's mark for that queue, the
  value of the queue's end event at its end; a decode's picture waits for every mark, an encode,
  which only reads its source, for the writers' alone. An output that lies in the pages and no
  device cache keeps no marks, and its picture waits for none
  ([known-issues.md](../known-issues.md), "A decoded video picture can mix with the next one in a
  rare case"). A session's end line counts the pictures whose landings waited, with the longest
  wait, and the caches' summary line the waits on the CPU, the longest, and the other queues'
  uses they found in flight. Each wait lasts as long as that takes, as a Mac's video work waits
  for the GPU's earlier work on its surface: a GPU slowed by other work slows the picture and
  fails nothing. Each ends as the platform sees its command buffer complete, failed where the
  device was lost; only a reset of the device ends the wait sooner, failing the picture's landing
  or faulting the op. A wait past 2 s is named in the log.
- **The access unit is read in place**, in the guest's buffer, where it starts and ends at the
  entry's `bitstream_alignment`; elsewhere the arm copies it. The parameter sets the op carries
  are handed to the decoder before its planes are looked at: the guest's driver sends each set
  once, so a picture refused for its output leaves them for the next one.
- **The picture lands** in the output surface's planes, cropped: in the surface's pages, or in
  its device cache where the kext keeps the surface in one. The arms' ways differ (below).
  A picture short of the planes (a stream smaller than the guest's surfaces) lands with zeros in
  the rest of each plane's crop, on every way: the CPU's copy zeros past what it copies, the
  session zeros the rest of a plane in host bytes before the hardware's write, and clears a plane
  in a device cache whole first on its queue (a render pass of the plane's image in a cache's
  surface, a fill of its bytes in a cache's buffer), and on Windows the draw into a cache's
  surface over Direct3D 11 textures clears them first. No texel past the picture keeps the
  plane's earlier bytes, another picture's or a staging buffer's. A VA-API decode straight into
  the output's cache takes only a coded picture that covers the planes; a shorter one is decoded
  elsewhere and lands as above (reims-vgpu's `graphics/video_host.rs`, "A short picture").
  A new output in a device cache takes no fill before its first decode, which so waits for
  none: its planes read zeros wherever no picture lands in them, the session clearing them
  where a picture fails to land, and the device filling the cache from its pages where the
  decode fails or answers no picture.
- **The command buffer's later work, and its completion, wait** for the session's event to
  reach the value the decode signals once its picture has landed. So a CPU lock of the output
  waits for the picture, as for any GPU write.
- **A command buffer of a decode alone into device caches completes at the decode**, where the
  VA-API arm copies the picture into the caches by its video processing on the GPU, or on Windows
  draws it into a cache's surface over Direct3D 11 textures: its `CB_COMPLETE` goes as the decode
  is done and that copy is issued, or before that draw, in its queue's order, with GPU times of 0,
  so the guest's decoder hands the picture on while the copy or the draw runs. The rest stays at
  the buffer's end, after the copy or the draw: its later work, its surface timeline and the
  caches' copy into the pages. Every reader of the output that the guest's writer slots, emptied
  at the `CB_COMPLETE`, no longer point at the decode waits for that end all the same: a command
  buffer of another queue that uses the output (a blit or copy from it among them), on the GPU,
  or on the CPU for a decode; a CPU lock's download; and a present (reims-vgpu's
  `graphics/decode/video.rs`, "Completed at the decode").
- **A picture that fails to land** still signals its value, and the command buffer completes
  failed, with Metal's internal error. The guest's video driver answers that as a decode error:
  an HEVC picture's schedule waits for its verdict and fails (`kVTVideoDecoderMalfunctionErr`,
  design.md, "A decode the driver cannot complete is a decode error"); an H.264 picture reaches
  the guest as decoded, as AppleGVA's H.264 decoder reports no failure, so the driver refuses what
  it can tell before a picture, its size, at the create ([bugs.md](bugs.md), D25). A picture
  whose copy or draw into its output's caches fails after its command buffer completed at the
  decode (above) fails the session's next decode in its stead, whose command buffer completes
  failed at its end: the guest is told of the failure one picture late, counted as a degradation
  (`video-landing-failure-carried`).
- **After an H.264 picture the host failed, the stream is decoded again**, as the guest hears of
  no failure and would show the pictures up to the next IDR picture as new outputs' zeros, which
  are green. A session keeps its H.264 stream from the last IDR picture on, up to 16 MiB
  (`REPLAY_MOST`), and before the next picture hands it to the decoder again, each picture landing
  nowhere, so that the next picture and those after it are right. Where the host still fails it,
  it tries again at the second, fourth, eighth decode, and so on. Counted as
  `video-stream-decoded-again`; the process's first is logged at warn. The failed picture itself
  stays as above, and so does a stream that did not start at an IDR picture, or whose pictures
  since it are past the 16 MiB.
- **A picture whose copy into its output's caches the runtime makes no blit encoder for**
  (metal2vulkan-runtime's refusal, which it counts under `rt-refused-<kind>`) does not land: the
  caches never held it, so the landing fails as any picture's that did not land (above), its
  command buffer completing failed, and is counted as a failure to land. The process's first is
  logged at warn. An encode whose source's copy out of its caches the runtime makes no blit
  encoder for fails its frame (`RGFX_VIDEO_ENCODE_FAILED`), since the encoder would read the
  staging buffer's earlier bytes.
- **A staging copy the runtime refuses** (a copy into or out of the caches that
  metal2vulkan-runtime records nothing of, counted under `rt-refused-<kind>`) is answered as a
  copy with no blit encoder: the picture does not land, or the frame fails. The platform's encoder
  answers whether it recorded each command (`Encoded`); the guest's own blits go on past a refused
  command, and its command buffer fails where the refusal is not Metal's. The process's first
  refused copy into the caches is logged at warn, naming itself a staging copy, beside the
  runtime's own line for the refusal.
- **A failed picture's output holds what the driver wrote** where the driver writes the output
  itself: a picture decoded into its output's cache, and one the driver's video processing
  copies there or into the pages, which on VA-API copies the decode surface whatever the decode
  answers (the VA crate's `zero_copy.rs`), the rt platform's references among them. So does a
  picture NVDEC answers failed (below). Where the runtime device's GPU or the CPU copies a
  picture, VA-API's last two ways, each waits for the decode first, and a failed picture is not
  copied: its output holds what it held before.
- **A picture NVDEC answers failed**, H.264's or HEVC's, lands as NVDEC left it, its command
  buffer completing as any, and the pictures after it decode from it, as a Mac's hardware
  decoders hand such a picture on with no error ([nvidia.md](nvidia.md), "A picture NVDEC
  failed lands as NVDEC left it").
- **A picture the stream's random access skips, or one of the stream's that does not decode,**
  lands nothing, and its command buffer completes as any other, its output keeping its bytes.
  One that does not decode is one whose bytes do not read as its standard reads them, one that
  predicts from a picture the decoder does not hold (a stream's first pictures, where it starts
  at a P picture), or, in an HEVC stream, one after a picture that did not decode, before the
  next IRAP picture, from which the session decodes again (reims-vgpu's
  `graphics/video_host.rs`, "A picture of the stream that does not decode"). An H.264 picture
  after one that did not decode decodes and lands as any, as a Mac's hardware decoder answers
  it with no error and an image, concealed, until the next IDR picture (**measured** with
  VideoToolbox on a MacBook Pro of 2019, macOS 26.7.1, potluck job 60715). A Mac's
  hardware decoders answer a picture that does not decode alone and decode on too, H.264's with
  no error and HEVC's with `kVTVideoDecoderBadDataErr` or `kVTVideoDecoderReferenceMissingErr`
  and no image (**measured** with VideoToolbox on a MacBook Pro of 2019, macOS 26.7.1,
  2026-11-20). In the guest, AppleGVA hands the device every H.264 picture, and the client gets
  each one that does not decode with no error and the output's earlier bytes; it answers an
  HEVC stream started at a P picture itself, as a Mac does, `kVTVideoDecoderBadDataErr` and no
  image for each picture until the IRAP picture, and none of them reaches the device
  (**measured** in the guest on a Radeon 780M, 2026-11-20).
  A stream the decoder does not take, an `avcC` or `hvcC` record's error, and the hardware's or
  the host API's errors still fault the command buffer. The range extensions' streams are
  streams this decoder does not take: the caps offer 4:2:0 alone, and its decoders land 4:2:0
  pictures at 8 and 10 bits alone, where VideoToolbox's paravirtual decoders on arm64 guests
  land them on hosts that decode them ([design.md](../graphics-kext/design.md), "The answers
  are the host's arms'"). With a kext that published the range extensions' profiles too (a
  scratch build, never landed), an x86-64 macOS 26.7.2 guest on the Iris Xe called the
  device's decode for every one of them, but its decoders asked for 4:2:0 destinations alone,
  `x420` for 10 and 12 bits and `420v` for 8, whatever the stream's chroma format, so no
  picture could match the guest's software decode of a 4:2:2 or 4:4:4 stream, or of a 12-bit
  one (**measured**, 2026-11-27, potluck jobs 77246 and 77257).
- **A Mac's picture of an H.264 stream started at a P picture** is a decode against a
  reference of zeros, the picture's residuals added, which shows green. On VideoToolbox on a
  MacBook Pro of 2019 (macOS 26.7.1, its hardware decoder, 2026-11-25, potluck job
  74665; **measured**), a 1080p stream of our own with IDR pictures at 0 and 30, started
  at its P picture 5, gave picture 5 a mean Y of 0.78 (min 0, max 89), Cb 3.96 and Cr 5.51,
  picture 6 Y 1.20, Cb 6.62 and Cr 8.70, and picture 29, the last before the IDR picture,
  Y 13.13 (max 253), Cb 48.05 and Cr 43.76, each with no error; the whole stream's picture 5
  has Y 120.30, Cb 130.81 and Cr 130.08. From the IDR picture on, the pictures are the whole
  stream's (picture 30: Y 122.23, Cb 132.28, Cr 129.05). Ours lands nothing in such a
  picture's output (above), so a new output reads zeros, green as well, and an output the
  client reused reads its older bytes, an earlier picture's.

## An encode

VideoToolbox's H.264 encoder with low-latency rate control
(`EnableLowLatencyRateControl`) has AppleGVA code each frame as a pair of encode commands where
the driver lists the pair: an analysis pass (sub-ID 0x40) and a final pass (0x80), whose
access unit AppleGVA reads as the final pass's schedule returns, with no status query after it
(**cited**: pull request 285, measured there on an x86-64 macOS 26.7.3 guest, 25G342). The
guest's video driver lists the pair on an x86-64
guest of Darwin 21 or later (`kern.osrelease`; macOS 12 to 26), where the host's H.264
entry lists NV12, constant QP and `RGFX_VIDEO_ENCODE_CAP_INTERACTIVE`. On a host whose entry does
not, such a session fails ([bugs.md](bugs.md), B106).

Beside the pair it lists a process function (function 2, sub-ID 0x800), without which a session
with low-latency rate control fails at its create (−12903), though AppleGVA schedules none for one.
The driver carries no processing out, so it lists that function from BGRA and `2vuy` and not from
NV12. Listed from NV12 too, VideoToolbox handed it its copies and scales from `420v` to `420v`, a
command each, which its Metal code does otherwise. Answered done with nothing written, they left an
OpenGL player's film dark green, and a `VTPixelTransferSession` with status 0 and an empty target; a
failed command left the same (**measured**, macOS 26.7.2 guest, RTX 5080, 2026-12-24). A command of
a function the driver has no work for fails its schedule and is logged once a process.
macOS 15.8.2, 14.8.9, 13.7.8 and 12.7.6 code such a session with the same two commands and a
final pass of the same layout as macOS 26's; 11.7.11 refuses the session at its create (−12902)
and asks for neither (**measured**, RTX 5080 and Radeon 780M, 2026-12-24, potluck jobs 118969 and
118978).
The analysis pass needs no host encode. The final pass is taken only where its block
holds that layout, checked at each schedule: its bitstream buffer one of the driver's,
an IOSurface source of a format and size the host encodes, a slice table, a NAL record of a
coded slice (`nal_unit_type` 1 or 5, `nal_ref_idc` 0 to 3), a QP of 0 to 51 and an SPS of that
surface's picture, of a profile the host encodes. A block that fails is logged once and left
as AppleGVA wrote it, its length too, and nothing is sent (`encodeInteractive`,
`guest/bundle/src/RgfxVideoDriver.cpp`). From a block that passes, the host takes the QP, the
profile and the PPS's entropy mode: Baseline CAVLC, Main and High CAVLC or CABAC.

`RGFX_VIDEO_ENCODE_INTERACTIVE` starts a sequence in display order with no B pictures, of
H.264 alone. Within it, `RGFX_VIDEO_ENCODE_NON_REFERENCE`, which the guest sets where
the final pass's `nal_ref_idc` is 0, codes a P picture from the last reference without
replacing it, so a receiver can decode the base layer alone. A change of that bit or of the QP
keeps the session. On VA-API, in a macOS 26.7.2 guest on a Radeon 780M, low-latency sessions
of 1024x576 to 1920x1080 coded 60 of 60 frames on the GPU, with one temporal layer and with
two, and each stream decoded to its own pictures, in software and in hardware; the 30 frames
of the base layer alone did too (**measured**, potluck job 116873). The encoder's own tests
decode the same on that GPU and on an Iris Xe (jobs 116875 and 116813).

An encode is an op (`ENCODE_H264` 0x4002, `ENCODE_H265` 0x4003) in a video encoder of a command
buffer of an encode session's process (reims-vgpu's `graphics/video_host/encode.rs`):

- **The op is checked** as the command buffer is taken: the settings it carries (a session's
  first encode carries them, and each change after), the source's size against them and the
  entry's sizes, and the buffers the access unit and its result go in. A refusal faults the
  command buffer. The settings are the session's before anything else of the op is looked at, as
  the guest sends them once: a frame refused after them leaves them to the next one.
- **A change of settings** that makes a new sequence (the size, format, profile, level,
  entropy coder, B pictures, keyframe interval, colour, `RGFX_VIDEO_ENCODE_REORDERED`
  or `RGFX_VIDEO_ENCODE_INTERACTIVE`) makes
  the arm a new encoder, whose
  first access unit is a keyframe;
  a change of the bitrates, QPs or frame rate goes to the encoder from the next frame.
  `min_qp`, `max_qp` and a change of `quality` alone are not taken.
- **A level that does not hold the stream** is not refused. Where the settings name one too low
  for the size, the frame rate, the bitrate or the references (H.264's Table A-1, HEVC's Tables
  A.8 and A.9), the stream says the lowest level that holds them, or the highest there is: on
  VA-API in the parameter sets written here, on NVENC and Media Foundation by asking the driver
  for no level (`codec::encode`'s `choose_level` and `level_holds`). A macOS 26.7.2 guest that
  mirrors its screen to an AirPlay receiver asks for 2880x1620 at H.264's 4.1. Apple's own encoders
  on an M3 Max take such a level and fail every frame, the software one with -10386 and the
  hardware one with -12902 (**measured**, macOS 27.0.1, 2026-12-24). An x86 Mac's AppleGVA checks
  the level, logs that it does not hold the stream and gives the driver the level as asked
  (**read**, macOS 26.7.2); what level the driver's stream then says is not measured. A Mac's own
  VideoToolbox, which a Mac host encodes on, is asked the level as it is.
- **The frame is encoded** on the session's encode thread (`reims-vgpu.graphics-video-encode`),
  in the order the encodes were taken, once the command buffer's waits are done. The runtime
  device's GPU copies its two planes, where they lie, in the surface's pages or its device
  caches, into the encoder's own input: on VA-API a buffer of the runtime device's, a dma-buf
  the encoder's display imports as an input surface (on Linux; on Windows VA-API's encoders are
  not answered, as the runtime imports no shared Direct3D 12 texture), or on NVENC an exportable
  buffer CUDA imported, which NVENC registers and maps for the frame. The margin past the
  picture to the coded size is written as the upload writes it. Where the arm
  declines that copy (said once a session), the planes are read as host bytes, in the surface's
  pages, or, for a plane in a device cache, in a staging buffer the GPU copies it into first, and
  the encoder's upload copies them. The encoder codes the same bytes either way.
- **Frames in coding order** (`RGFX_VIDEO_ENCODE_REORDERED` in the settings, from a guest that
  read the caps flag) come in the order the guest's encoder codes them, each at its place in
  display order, its `frame_index`, at most one frame ahead of its place. The x86-64 guest's
  driver sends a stream so where macOS's encoder codes B pictures, as its HEVC encoder does with
  frame reordering allowed, its places from the order counts the encoder gives each picture
  ([design.md](../graphics-kext/design.md), "Frames in coding order"). The arm codes each frame
  as it comes, at its place: an IDR picture at the stream's first frame, a forced keyframe, the
  keyframe interval, or a place not past its IDR picture's; a reference P picture where its place
  is past every place since its IDR picture; else a picture nothing predicts from, a B picture
  between the references before and after it where the profile codes B slices, or a P picture
  from the last reference (H.264 Baseline). Its order count is its place's (H.264's
  `pic_order_cnt_lsb` twice its distance from its IDR picture, HEVC's `PicOrderCntVal` that
  distance), and its SPS says one frame may come out of display order
  (`max_num_reorder_frames`, `sps_max_num_reorder_pics`), so a decoder puts the frames back in
  display order. The VA crate's encoder plans the pictures (`EncoderSettings::coding_order`,
  `CodingOrder` in `crates/reims-vgpu-video/src/codec/encode/gop.rs`); on NVENC the NVIDIA crate
  plans them the same way, and sets each picture's type, order count and reference flag with
  NVENC's picture type decision off (`EncodeParams::coding_order`). Without the flag the frames
  come in display order and the arms code them as before.
- **A frame coded in place** (`RGFX_VIDEO_ENCODE_IN_PLACE`, from a guest that read the caps
  flag) replaces the last frame, whose access unit the guest drops: it is coded from the
  references the last one was coded from, with its order count, at the QP the settings give
  now, so no later picture predicts from the dropped one. The x86-64 guest's HEVC driver sends
  one where macOS's encoder plug-in codes a frame again over its data rate limit
  ([design.md](../graphics-kext/design.md), "HEVC encode takes the plug-in's Intel route"). The
  VA crate's encoder holds its last picture back from its stream (`Accelerator::keep`) until the
  next frame, and codes the frame again in its place (`Encoder::encode_in_place`,
  `crates/reims-vgpu-video/src/codec/encode/encoder.rs`). NVENC codes each frame of such a
  session without advancing its state, which a state buffer keeps as it is after the frame, and
  takes that state (`nvEncRestoreEncoderState`) as the next frame comes
  (`NvencEncoder::new_in_place`). A frame that cannot be coded in place fails
  (`RGFX_VIDEO_ENCODE_FAILED`): with none to replace, with B pictures, with a hard limit the VA
  crate's own rate control holds, of another `frame_index` than the last one's, or asking a
  keyframe in place of a frame that is not one. The frame after it then does not predict from
  the dropped one: on VA-API it is an IDR picture, and on NVENC it is coded from the state
  before the dropped one.
- **The access unit is written** in Annex-B form into the bitstream buffer, a keyframe's with
  its parameter sets first, and the frame's `RgfxVideoEncodeResult` after it. One past the
  capacity is not written (`RGFX_VIDEO_ENCODE_OVERFLOW`, with the bytes it needed), and the
  next frame is made a keyframe; a frame the hardware fails gets `RGFX_VIDEO_ENCODE_FAILED`,
  and where it had coded the frame the next one does not predict from it.
  Either way the command buffer completes as any other. On the x86-64 guest, the driver writes
  an HEVC-with-alpha stream's colour layer's VPS again, as one of two layers, before macOS's
  encoder takes the access unit ([design.md](../graphics-kext/design.md), "HEVC with alpha: the
  colour layer's VPS is written as one of two layers").
- **The command buffer's later work, and its completion, wait** for the session's event to
  reach the value the encode signals once its result is written.

| arm | encoder | its access unit |
|---|---|---|
| NVENC | `NvencEncoder` ([nvidia.md](nvidia.md)); `quality` picks the preset at the high-quality tuning: P1 up to the middle, 50, then P2 to P7, and the keyframe interval is the GOP (`graphics/nvidia/encode.rs`) | Annex B as NVENC writes it, its parameter sets before each IDR picture |
| VA-API | `VideoEncoder` ([vaapi.md](vaapi.md)), on `EncSlice`, else `EncSliceLP`; `quality` maps onto the driver's quality levels (`graphics/vaapi/encode.rs`), the nearest the driver takes where it refuses the one asked ([vaapi.md](vaapi.md), "Shape") | the encoder's length-prefixed sample, written as Annex B, a keyframe's parameter sets first from its configuration record |

### HEVC on Windows

On a Windows host whose GPU is not NVIDIA's, HEVC is encoded through Mesa's VA-API driver on
Direct3D 12, `vaon12`, whose encoder is the GPU driver's own, by the same encoder of the VA crate as
on Linux (`graphics/vaapi/tried_hevc.rs`). That encoder holds the references each picture is coded
from, which is what coding a picture again in its place takes, and what Media Foundation has no call
for ([formats.md](formats.md), N1).

- **Main alone is offered**, whatever the driver lists. macOS then rates the encoder after its own
  software one, so only a session that requires hardware is coded on it, one that failed before; 10
  bits, and every session that takes either, stay in software.
- **It is offered once it is tried**, by what the driver answers and never by whose it is. A driver
  that lists no Main encoder at a constant QP is asked nothing more, and the host encodes no HEVC.
  Elsewhere the encoder codes 22 pictures of ours, at 1920x1080 and at 1366x766, and the driver's
  decoder gives them back (`crates/reims-vgpu-video/src/vaapi/va/encoder/trial.rs`): P pictures, a
  key frame asked for, a picture coded three times in its place, the first of them another image, and
  pictures sent in coding order. Each must decode as its own image, at its place and size, the key
  frames must be those asked for, the higher of two QPs must take fewer bytes, and half the pictures
  of 1920x1080 must take 75 ms at the most, the rate of 1280x720 at 30 a second.
- **It is tried once, while no one is there** (`graphics/vaapi/try_once.rs`): after every display of
  the guest has slept 3 minutes, with at most 600 command buffers committed in the last of them, and
  no other VM on the PC. A macOS 26.7.2 guest left at its desktop, its display asleep, committed 2 to
  25 in most minutes and up to 717 in one where macOS worked by itself, which puts the try off to the
  next minute (**measured** on an RX 550, one boot, 6 minutes asleep, 2026-12-25). An app that goes on
  drawing more than 10 times a second, a command buffer each, holds it off. A guest whose displays
  never sleep has it never tried. The verdict counts from the next start, as the guest's kext reads
  the video caps once, as its kernel starts. It is kept in the library's cache directory, under
  `device-checks`, for the GPU and its driver's version, Mesa's version and the trial's own number,
  `HEVC_TRIAL`; another of any of them has it tried again. The number is raised where what the
  encoder sends a driver or what the trial asks changes, so an update of the library that changes
  neither keeps the verdict.
- **A try that never finished is never repeated for that driver**, whatever Mesa's version or the
  trial. A driver asked for what it cannot do may stop the GPU, and Windows then resets it for every
  process. So a marker is on the disk before the trial's process starts, and goes once there is a
  verdict. It stays where that process crashed or was not done within a minute, where the VM's
  process or the PC went down meanwhile, and where the VM's own GPU device was lost during the try or
  in the minute after it. Nothing is tried on a PC whose last run lost its GPU device either.
- **The trial is a process of its own**, `reims-vgpu-compile`, the helper that compiles heavy
  pipelines, asked for this work instead (`os/helper_work.rs`).
- **The log says at each start** what the guest gets and why, in one line that starts
  `hardware video: HEVC encode through VA-API:`, and after a try how it went.
- **A frame's planes** are read as host bytes, a plane in a device cache through the session's
  staging, and the CPU copies them into the encoder's input through `vaDeriveImage`: the runtime
  imports no shared Direct3D 12 texture to write it through on the GPU. On an Intel UHD 630 every
  byte uploaded so was right, in NV12 and P010 at 1920x1080, 1366x766 and 3840x2160, in 0.6 to 1.5 ms
  for NV12 at 1080p and 1.9 to 4.0 ms at 4K. `vaPutImage`, the VA crate's fallback elsewhere, writes
  `vaon12`'s luma wrong in every one of them, on Microsoft's software adapter too, so on Windows a
  frame that cannot be derived fails (**measured**, Mesa 26.3.2, 2026-12-25, potluck job 131883).
- **No encoder has run it under Windows yet.** The UHD 630, the one GPU of ours there, has no HEVC
  encoder in Direct3D 12 (**measured**, 2026-12-24, potluck job 120675), and Microsoft's software
  adapter answers no video device, Windows' own and version 1.0.23 of its package alike (job 131883).

### H.264 through Media Foundation

On a Windows host whose GPU is not NVIDIA's, H.264 is encoded on the encoder the GPU's
driver gives Windows, a hardware transform of Media Foundation's: the first that `MFTEnum2` lists for the
runtime device's DXGI adapter, from NV12, whatever its vendor
(`crates/reims-vgpu-video/src/mediafoundation.rs`, the arm's half in
`graphics/media_foundation.rs`).

- **It is offered once it is tried.** No document promises that such an encoder does what
  macOS's own rate control asks of one: a QP for each picture, a keyframe where it is asked and
  nowhere else, and each access unit before the next picture. So as the video opens, a process of its
  own asks the encoder which profiles and sizes it takes, then has it code eight pictures of
  1920x1080 at eight QPs, one of them asked to be a keyframe, and reads the slices: each QP, which
  pictures are IDR pictures, that each is a reference, and the profile and the size in the SPS. A
  second encoder, of two temporal layers, is to code the first of them to the same bytes and then
  every other one as a picture no other predicts from. The encoder is offered up to the largest
  size it takes, 4096x2304 at most, or as tall; one that by the quickest of the eight would not
  code 1280x720 within a frame of 30 a second is not offered at all. Where the
  encoder passes, its entry is added to the caps already in the region (`add_video_codec` in
  `graphics.rs`: the entry first, then the count). The guest's kext reads them once, as its kernel
  starts, so a trial that ended later would leave that boot without the encoder. Nothing waits
  for the trial but a session a restored guest asks for meanwhile, for 10 s at most. The log says
  what was found, or why nothing was, and how long it took.
- **The trial's process** is `reims-vgpu-compile`, as the HEVC encoder's above, for 60 s at the
  longest: the trial shares no instance of the driver with the guest's decodes, and a driver that
  crashes or hangs in it ends that process alone ([bugs.md](bugs.md), U46). Where the program is not
  beside the host's executable there is no trial, and the log says so.
- **An encoder that passed is offered at once from the next start on**, for the same GPU, driver's
  version and trial: what it was found to do is kept in the library's cache directory, under
  `device-checks`, as the HEVC encoder's verdict is. The guest's kext reads
  the caps once, as it starts, 13 to 15 s after the video opens (**measured**, two starts of macOS
  26.7.2 on a UHD Graphics 630 on a quiet host, 2026-12-25). An encoder that is known later than that
  is missing until macOS restarts: the kext hides AppleGVA's H.264 encoder, and apps encode H.264 in
  software (**read**, `publishVideoCodecs`, `guest/kext/src/RgfxAccelerator.cpp`). How long after the
  video began to open the encoder was known, on the same GPU and a busy host, 14 starts of each kind
  (**measured**, 2026-12-27):

  | the start | from | to | the middle | past 13.2 s |
  |---|---|---|---|---|
  | the trial in the VM's process, as it was | 1.3 s | 17.2 s | 8.9 s | 5 of 14 |
  | the trial in its own, the first start | 3.4 s | 26.0 s | 7.1 s | 3 of 14 |
  | a later start, with a kept answer | 0.3 s | 10.2 s | 2.0 s | 0 of 14 |

  The trial runs at each start all the same. One
  that shows nothing, as where the encoder was too slow on a busy host, leaves an encoder that
  passed before as it is. Where the driver gives Windows no H.264 encoder any more, the entry is
  taken out of the caps again and the kept answer with it: in a guest's process that starts after
  that, the video driver refuses an H.264 encode as it is created, as on a host that never had an
  encoder, and VideoToolbox codes it in software for a client that allows it.
- **The entry** lists the profiles that passed and NV12, at a constant QP, for ordinary sessions
  and low-latency ones. A bitrate an app asks reaches the encoder as a QP a picture, which
  AppleGVA's rate control picks from the sizes that came out.
- **Its speed.** A low-latency session has the encoder's fastest setting, an ordinary one the one
  halfway to its best (`Speed` in `crates/reims-vgpu-video/src/mediafoundation/encoder.rs`).
- **Against macOS's software encoder**, which a session that names no encoder got before, an Intel
  UHD 630 gave film 0.1 to 1.6 dB more and a desktop with text 10 to 18 dB more at the
  same bitrates, at 1280x720 and 1920x1080, 0.8 to 10 Mbit/s. A drawn pattern of 3840x2160, which
  needs far less than the 30 Mbit/s asked, it coded worse: 48.5 dB in 13.4 Mbit/s for 52.5 in 10.8.
  It coded 34 to 46 pictures a second at 1920x1080 for 23 to 50 in software and 17 at 3840x2160
  for 11, at 5 ms of the guest's CPU a picture of 1920x1080 for 72 to 218. A low-latency
  session at 3840x2160 ran at 27 (**measured**, macOS 26.7.2 guest, the GPU in a slot, driver
  31.0.101.2140, 2026-12-24).
- **Frames in coding order** (`RGFX_VIDEO_ENCODE_CAP_REORDERED`), which an x86-64 guest sends no
  longer in H.264 ([design.md](../graphics-kext/design.md), "The GPU sits in a slot"), it takes too.
  Its headers know no places, so each picture's goes into its slice headers as an order count of
  ours (`codec/encode/h264_written.rs`).
- **Temporal layers.** Media Foundation takes a number of layers for a stream and no choice of
  references for each picture. With two, every other picture from a keyframe on is one no other
  predicts from, the pattern AppleGVA asks. A session starts with one layer. Where its second
  picture is to be no reference, an encoder of two codes the first picture again and goes on from
  it, as the bytes come out the same, so the guest gets no keyframe it did not ask for. The SPS of
  both says what two layers need, two reference frames and gaps in the frame numbers, and that no
  picture waits for a later one (`max_num_reorder_frames` 0), so a decoder shows each at once. A
  later such picture an encoder of one layer cannot code is refused, and the layers change at the
  next keyframe. A keyframe asked between two references starts a new encoder, as the old one made
  it a picture late. Each layer has its own QP, set with the layer selected, and the trial holds
  the pictures of both to the QPs asked. At one QP a stream of two layers takes a third more bytes
  than one of one, key frames aside, as its references lie two pictures apart: on an Intel UHD 630,
  the one GPU measured, 4.0 KB a picture for 3.0 at 1920x1080 and QP 28. A stream has them only
  where the app asks two layers (**measured**, driver 31.0.101.2140, 2026-12-24, potluck job
  120221).
- **With the host's display off, a frame can take half a second more.** The Intel UHD 630 then
  starts all work it gets now and then late, this encoder's too ([qemu.md](../qemu.md), "Windows
  hosts: timing with the display on"). Of 1,975 frames of 1920x1080 at about 16 a second, 93 took
  476 to 526 ms, and a query of ours submitted 50 ms into such a wait was done only as the wait
  ended. At 30 a second none of 395 did, nor of 790 of 1280x720 at about 35 a second, and with the
  display on none of 4,740 at any of these rates. Giving the encoder a Direct3D 11 device changed
  nothing (18 of 395, for 19 and 25 without one), nor did other work on the GPU every 16 ms (17), so
  it is left to a device of its own (**measured**, driver 31.0.101.2140, 2026-12-24, potluck jobs
  120302 and 120332).
- **A frame's planes** are read as host bytes, a plane in a device cache through the session's
  staging, and copied by the CPU into the encoder's own buffer.
- **The stream** is the encoder's own, its parameter sets too, but the guest gets them once with
  each IDR picture, and with the VUI the settings ask in place of the encoder's: the source's range
  and colours, the frame rate, and that no frame waits for a later one. A parameter set that changed
  between IDR pictures fails its frame, as the guest decodes by the last one's
  (`codec/encode/h264_written.rs`).
- **A frame that fails** lets the encoder go, and the next is an IDR picture of a new one.

## How each arm lands a picture

| arm | access unit in place | a picture lands | layout asked of the guest |
|---|---|---|---|
| NVDEC | at any place and length | by one CUDA copy a plane: into the output's device caches, through CUDA's import of their memory, where the flag is set; into the pages, where CUDA registers their view; else read back and copied by the CPU | none |
| VA-API | at any place and length | decoded into the output's device cache, where the driver's check of decodes into targets passed the codec and format and the cache's memory is a dma-buf, a picture later ones predict from too, as the check passes only a driver that reads its references elsewhere; else by the driver's video processing into the pages, or into such a cache through its memory, where the import check passed for the format and the planes meet its alignment (iHD's way into every cache: its decodes fail the check); else by the runtime device's GPU, where the open made a copier: on Linux, for planes in a device cache outside its surface, the driver's video processing writes the picture into a scratch of the session's that lies as the driver's imports must, and the GPU copies the crop from it into the cache (a cache in CoreVideo's layout, which radeonsi's imports refuse, among them); else read back and copied by the CPU. The caches are made dma-bufs where either check passed anything | granularity [2, 2], the import check's alignment |

Both run in reims-vgpu's host video session (`graphics/video_host.rs`, [backends.md](backends.md),
"The traits"): a plane in a device cache the arm does not write itself takes its picture staged
in host bytes, and the session copies it into the cache on a runtime queue. Each session counts
how its pictures landed, and logs the counts at its end ([vaapi.md](vaapi.md), "The
reims-graphics device").

An arm64 guest's VideoToolbox sessions end with such a line too, at info, from what the session
and the arm already know, with no query of the hardware: totals, statuses and causes alone.
A decoder session's (`paravirt::decoder`'s module doc, "Its counts") says its frames landed, by
what wrote each picture into the surface the guest lent (the hardware, the device's GPU's copy or
gather, or the CPU's copy, as the arm's decoder answers it: `paravirt::LandedBy`), dropped with
no picture decoded, failed by cause (no buffer lent in time, the guest's buffer refused, a sample
that does not read, no decoder opened, the decoder's failure) with their statuses, and answered
with no decoder; its emits the guest did not answer, a start it refused, its tiles, and the time
the arm's decodes took. Its form, the numbers an example's:

```
hardware video: a VideoToolbox decoder session of HEVC ended after 1200 frames: landed 1198
(1198 by the device's GPU); 0 dropped with no picture decoded; 2 failed (2 failed by the
decoder (-12911 x2)); 0 answered with no decoder; 0 emits the guest did not answer; 3.120 ms
each in the decoder, 9.400 ms at most; no buffer without its picture handed the guest
```

An encoder session's (`paravirt::encoder`'s module doc) says its frames emitted with a sample,
dropped by the encoder, failed by the encoder or at the stream's format description, refused at
their take, answered with no encoder, lost at a flush, replaced while waiting, and held by the
encoder at its end; its emits the guest did not answer, frames too long for the guest (their
sample past 64 MiB, emitted with an error), a start and property sets it refused, and
the time the arm's encodes took. How each source frame reached the encoder (the GPU's copy or the
CPU's) is counted per boot, not per session (`video-vt-frames-gpu-copied` and
`video-vt-frames-cpu-copied` on a Mac host).

## A stream outside the host decoder's sizes

A host decoder takes pictures from its least size up to its largest, as the arm's own query of it
lists them:

- **NVDEC**: its caps of the stream's codec at its chroma format and depth (`cuvidGetDecoderCaps`),
  from `nMinWidth` by `nMinHeight` up to `nMaxWidth` by `nMaxHeight` and `nMaxMBCount` blocks of
  16x16, which the decoder's make checks too: on the RTX 5080 Laptop GPU, H.264 from 48x64 and
  HEVC from 144x144 ([bugs.md](bugs.md), D14).
- **VA-API**: the driver's decoder the VA crate's decoder picks for the stream, of the first
  profile that decodes it the driver lists with its render targets (for H.264, of Constrained
  Baseline, Main and High; for HEVC, Main, Main 10 or the range extensions' profile of the
  stream's chroma format and depth), from the least size its surfaces list (none, where they list
  none) up to the least of the largest its config and its surfaces list (iHD's H.264 config lists
  8192x8192, its surfaces 4096x4096), and for H.264 at most the 65,535 blocks the VA crate's
  decoder takes.

An x86-64 guest's caps carry the decoder's sizes, and the guest's video driver refuses a session
of a coded size outside them at its create, so VideoToolbox decodes such a stream in software
(`guest/bundle/src/RgfxVideoDriver.cpp`). On an arm64 guest, a VideoToolbox session of an H.264
or HEVC stream whose coded size lies outside them is refused at its `dsta`, its warning naming the
stream and the sizes (`guest_declines` in `graphics/nvidia.rs` and `graphics/vaapi.rs`, through
`graphics/decode_sizes.rs`, as `NVDEC decodes HEVC 4:2:0 from 144x144, not 128x128`), and the
guest's VideoToolbox decodes the stream in software where its client allows it. Before, the
session was made and its pictures failed in the host's decoder. AV1's sessions are checked
against the arm's AV1 decoder the same way ("AV1 on arm64 guests", above).

Measured on an arm64 macOS 26.6.2 guest under TCG on an RTX 3090 host (potluck job 77509,
2026-11-27), each stream decoded by a session that allows a hardware decoder and requires none:
H.264 at 32x32, HEVC Main at 128x128 and Main 10 at 128x96, each under the 3090's least size (H.264
48x16, HEVC 144x144), were refused at their `dsta` with `NVDEC decodes H.264 from 48x16, not 32x32`
and `NVDEC decodes HEVC 4:2:0 from 144x144, not ...`, and the guest decoded each stream's 30
pictures in software, every one the same as a decode that allows no hardware decoder; H.264 and
HEVC Main at 640x360 decoded in hardware, every picture the same.

## A picture whose reference is missing

A picture predicts from a reference the session's decoder does not hold where a VideoToolbox
decoder session starts past its stream's random access point, as a guest's player may start a
new session in the middle of a stream it plays: each H.264 or HEVC picture before the next IDR
or IRAP picture, each VP9 or AV1 frame before the next key frame, and in HEVC each picture after
one that did not decode, before the next IRAP picture. The video crate's codec modules refuse
such a picture before any of it reaches the hardware (`Error::MissingReference`, and HEVC's
`Error::Unrecovered`), and the arms answer it as one (`BackendError::MissingReference`: on
VA-API and NVDEC for every codec; on a Mac host, where the host's VideoToolbox answers −17694
itself, which it does not of VP9).

An HEVC RASL picture that misses a reference holds back no picture after it on VA-API and NVDEC:
a player that seeks within one session onto a CRA picture of an open-GOP stream leaves the RASL
pictures behind it without the pictures before it, and they are skipped
(`Error::SkippedLeadingPicture`), as a CRA picture's at the start of a stream are, since no
picture but another RASL one may predict from one (H.265 7.4.2.2). The pictures shown after the
CRA picture decode.

On an arm64 guest, every arm answers it the same way for every codec, but for VP9 on a Mac host,
whose −12909 the guest gets as the host's VideoToolbox answers it, a failed decode
(`reims_vgpu_video::paravirt`'s `decoder`, `graphics/vt.rs`; **read**):
- the session emits the frame (`Demt`) with `kVTVideoDecoderReferenceMissingErr` (−17694),
  `kVTDecodeInfo_FrameDropped` set and no image, names the guest's buffer unused (`Dfub`), and
  answers the frame's `dfrm` noErr;
- the next decode is handed the record's parameter sets again, and from the random access point
  on each picture lands;
- each such picture is counted (`vt-decode-reference-missing`, logged at info once a boot) and
  no decode failed (`vt-decode-failed` does not move), and the session's end line counts it
  dropped with its status (`2 dropped with no picture decoded (2 with a status: -17694 x2)`).

Before, the host failed such a frame: −12909 (`kVTVideoDecoderBadDataErr`), but VP9's on VA-API
and a Mac host's −17694, which it failed −12911 (`kVTVideoDecoderMalfunctionErr`).

**A frame whose data never reached its decoder** leaves the decoder without a picture that the
next one may carry on from. The guest may lend no buffer for it within the wait, as after a pause
of the VM, or refuse one, or lend one the host can't write, or send a sample that does not read;
each such frame fails with its status (`paravirt::decoder::feed`; **read**). H.264's and HEVC's
pictures name what they predict from, so their decoders find a missing one. AV1's and VP9's do
not: their symbols are coded with probabilities that the frames before left, and a reference is a
slot, which holds an older frame where the last is missing. Of a 17-frame AV1 stream of ours, 1
of whose temporal units was left out, dav1d 1.5 gave wrong pictures from there to the end of the
stream, with "Error parsing OBU data", where a frame that others predict from was missing, and
only that frame's own picture where none was (**measured** on the CPU, 2026-12-27). So on an arm64
or x86-64 guest's VideoToolbox session, on every arm:
- a frame whose data read but whose picture had nowhere to land is handed to the decoder ahead of
  the next frame, its picture into that frame's buffer, which its own picture then overwrites: the
  frames after it are as they would have been, for every codec. The first such in a boot is
  logged at info (`vt-decoder-owed`);
- where the data can't be handed over (it did not read, or 8 MiB of frames in a row had no
  buffer), or the decoder's device failed the frame, an AV1 or VP9 decoder lets go of the frames
  it holds, and each frame before the next key frame is answered as above, with its reference
  missing.

A Mac's hardware decoders answer a picture whose reference is missing each their own way:
- H.264: no error, and an image decoded against a reference of zeros, which shows green
  (**measured**, "A Mac's picture of an H.264 stream started at a P picture", in "A decode"
  above);
- HEVC: −12909 or −17694, and no image (**measured**, "A picture the stream's random access
  skips", in "A decode" above);
- VP9: −12909 for each frame before the next key frame, and no image (**measured** on an M3 Max,
  macOS 27.0.1, potluck job 116617). It answers the same from the first frame of another size,
  key frame or not, and for each frame of our stream of three spatial layers;
- AV1: not measured. The Mac of 2019 the answers above were measured on has no AV1 decoder.

So ours differs from a Mac's for H.264, which a Mac decodes against zeros, and for HEVC where a
Mac answers −12909: an accepted difference ([bugs.md](bugs.md), D37). The x86-64 guests' route
(AppleGVA's decoders over the device's decode ops) is unchanged: such a picture lands nothing,
its command buffer completing as any ("A decode", above).

## HEVC's range extensions on arm64 guests

VideoToolbox's paravirtual decoders, an arm64 guest's alone, take HEVC's range extensions where
the arm's own query lists a decoder of the stream: VA-API's decoder of the stream's range
extensions profile with the render targets and the surfaces it needs ([vaapi.md](vaapi.md),
"Surfaces, formats and readback"), NVDEC's caps for its chroma format, depth and size
([nvidia.md](nvidia.md)). Where the query lists none, the session's `dsta` is refused, its warning
naming the stream and the arm's reason (`guest_declines` in `graphics/vaapi.rs` and
`graphics/nvidia.rs`), and the guest decodes the stream in software. Monochrome, depths past 12
bits and screen content coding are the codec's own refusals on every host.

Each picture lands in the format the guest's own software decoder gives the stream, which `Dpba`
names (`PixelFormat::of`): `420v`, `x420` and `tv20` for 4:2:0 at 8, 10 and 12 bits, `422v`,
`x422` and `tv22` for 4:2:2, `444v`, `x444` and `tv44` for 4:4:4, and their full-range forms
(`420f`, `xf20`, `tf20` and the rest). Measured on arm64 macOS 27.0.1 on an M3 Max (potluck jobs
77228 and 77231): the software decoder answers those formats, `tv20`, `tv22` and
`tv44` being two planes of 16-bit samples with the 12 bits at the top, as `x420` holds 10; the
M3's hardware decoder answers `422v` and `444v` at 8 bits and its own packed 10-bit formats,
`p420`, `p422` and `p444` (three samples in 32 bits), at 10, and refuses 12-bit streams (−12911).
CoreVideo's own descriptions of its packed formats give none the layout of VA-API's Y210, Y212,
Y410 or Y412 (**measured** on macOS 27.0.1, potluck job 77310): `v216` orders a 4:2:2
pair's 16-bit samples Cb, Y0, Cr, Y1, where Y210 and Y212 put Y0, Cb, Y1, Cr; `v410` holds a
pixel's 10-bit Cb, Y and Cr from bit 2 of its 32-bit word, Y410 from bit 0; `y416` orders A, Y,
Cb, Cr, where Y412 puts Cb, Y, Cr, A; and the M3's own 10-bit formats pack three samples in 32
bits. `yuvs` has YUY2's layout, but neither of the Mac's decoders gives it: both answer `422v`
for a 4:2:2 stream at 8 bits. So the device writes the guest's formats, and converts where the
host's surface has another layout, each picture it converts on the CPU counted
(`video-pictures-cpu-converted`):

| host | stream | host surface | guest's format | written by |
|---|---|---|---|---|
| Iris Xe, iHD 26.3.5 | 4:2:0, 12 bits | P012 | `tv20` | a copy, as Main 10's |
| | 4:2:2, 8 bits | YUY2 | `422v` | the CPU's split |
| | 4:2:2, 10 bits | Y210 | `x422` | the CPU's split |
| | 4:2:2, 12 bits | Y212 | `tv22` | the CPU's split |
| | 4:4:4, 8 bits | XYUV | `444v` | the GPU's split where the import check passed XYUV, else the CPU's |
| | 4:4:4, 10 bits | Y410 | `x444` | the CPU's split, each 10-bit field moved to the top of 16 bits |
| | 4:4:4, 12 bits | Y412 | `tv44` | the CPU's split |
| | 4:2:0, 8 bits | P012, Main 12's alone | `420v` | the CPU's narrowing, each sample's top byte |
| | 4:2:0, 10 bits | P012, Main 12's alone | `x420` | a copy, as Main 10's |
| RTX 3090, 620.70.06 | 4:2:0, 8, 10 and 12 bits | NV12, P016 | `420v`, `x420`, `tv20` | a copy, as Main and Main 10's |
| | 4:4:4, 8 bits | three planes | `444v` | the GPU's interleave where CUDA imports the device's buffers, else the CPU's |
| | 4:4:4, 10 and 12 bits | three planes of 16-bit samples | `x444`, `tv44` | the CPU's interleave |
| | 4:2:2 | none: NVDEC lists no HEVC 4:2:2 | | refused |
| RTX 5080 Laptop GPU, 615.71.09 | 4:2:2, 8 bits | NV16 | `422v` | a copy, as Main's |
| | 4:2:2, 10 and 12 bits | P216 | `x422`, `tv22` | a copy, as Main 10's |
| | 4:2:0 and 4:4:4 | as the RTX 3090's | | |
| Radeon 780M, radeonsi | any | none: no decoder listed | | refused |

The full-range forms land as the video-range ones. Our streams of the 4:2:0 range extensions
are 12-bit alone, so the 3090's 4:2:0 rows at 8 and 10 bits rest on its caps and the unit tests,
not on a boot.

Measured with VideoToolbox in arm64 macOS 26.6.2 guests under TCG, each stream one of our x265
streams at 640x360 of 10 pictures, decoded once by a session that requires hardware and once by
one that allows none (2026-11-27):
- On the Iris Xe (potluck job 77302), the hardware sessions decoded Main 10 and the
  range extensions at 4:2:0 12 bits and at 4:2:2 and 4:4:4 of 8, 10 and 12 bits, and the
  full-range forms of the 12-bit and the 4:2:2 and 4:4:4 ones past 8 bits, each into the format
  the software session gave, every picture byte for byte the same. The run counted 100
  pictures converted by the CPU and 50 split by the GPU. An arm64 macOS 14.6.1 guest there
  gave the same on the same streams: the same formats, every picture the same (job 77338).
- On the RTX 3090 (job 77315), the hardware sessions decoded Main 10, Main 12, and 4:4:4 at
  8, 10 and 12 bits, and the full-range forms of the 12-bit and the 4:4:4 ones past 8 bits, each
  into the software session's format, every picture byte for byte the same; the run counted 40
  pictures converted by the CPU and 50 interleaved by the GPU. Its sessions of 4:2:2 streams
  were refused at their start. Once the arm took 4:2:2 where NVDEC's caps list it, a boot there
  (job 77572) decoded Main 10, Main 12 and 4:4:4 at 8, 10 and 12 bits in hardware again, every
  picture byte for byte the same, and refused each 4:2:2 session, at 8, 10 and 12 bits, naming
  the caps, as `NVDEC does not decode HEVC 4:2:2 at 10 bits (HEVC general_profile_idc 4,
  chroma_format_idc 2, luma 10 bits, chroma 10 bits, 640x360)`; the guest decoded those in
  software.
- On the RTX 5080 Laptop GPU (615.71.09), no arm64 guest has run; its 4:2:2 is checked on the
  host alone. The arm's VideoToolbox decoder, its sessions taken on the card's own caps (the card
  test `an_hevc_picture_lands_in_its_guest_format_as_the_software_decode_has_it` in
  `graphics/nvidia/tests.rs`, potluck job 77563), decoded our x265 streams of 4:2:2 at 8,
  10 and 12 bits, at 640x360 and 1920x1080 and at 10 bits at 1366x766, into `422v`, `x422` and
  `tv22` surfaces laid out as a pool's IOSurface, every picture byte for byte as ffmpeg's software
  decode of the stream, with none copied or converted by the CPU; and 4:2:0 and 4:4:4 at 8, 10
  and 12 bits, every picture the same too. It decoded and landed the 1920x1080 4:2:2 pictures at
  344 to 384 a second, each landed before the next was sent (a debug build). How fast a guest
  decodes them there is not measured.
- On the Radeon 780M (job 77300), each hardware session of a range extensions stream was
  refused at its start, the warning naming the decoder radeonsi lacks, as `VA-API: the driver
  has no HEVCMain422_10 decoder (HEVC general_profile_idc 4, chroma_format_idc 2, luma 10
  bits, chroma 10 bits, 640x360)`, and the software sessions decoded them.

The conversions cost less than the guest's own decode. On the Iris Xe, the one host here that
lists the 4:2:2 decoders, and slower than the RTX 3090 at each stream both decode in the runs
above, a hardware session and a software one took turns three times on each of
our 1920x1080 streams of 30 pictures, in one arm64 macOS 26.6.2 guest under TCG (potluck job
77327, 2026-11-27; measured with the guest's CPU emulated, not on an arm64 host). The
medians of the three, in seconds for the 30 pictures:

| stream | host surface, written by | hardware | software |
|---|---|---|---|
| 4:2:0, 12 bits | P012, a copy | 0.413 | 2.218 |
| 4:2:2, 8 bits | YUY2, the CPU's split | 0.379 | 3.306 |
| 4:2:2, 10 bits | Y210, the CPU's split | 0.615 | 2.320 |
| 4:2:2, 12 bits | Y212, the CPU's split | 0.587 | 2.313 |
| 4:4:4, 8 bits | XYUV, the GPU's split | 0.375 | 1.950 |
| 4:4:4, 10 bits | Y410, the CPU's split | 0.499 | 3.415 |
| 4:4:4, 12 bits | Y412, the CPU's split | 0.593 | 3.585 |

Every hardware run was faster than every software run of its stream (hardware 0.361 to 0.660 s,
software 1.883 to 5.315 s), and the run counted 450 pictures converted by the CPU, the five CPU
rows' 90 each.

## VP9's profiles 1 and 3 on arm64 guests

VP9's profile 1 (4:2:2 and 4:4:4 at 8 bits), profile 3 (the same at 10 and 12 bits) and profile 2
at 12 bits reach the host by the paravirtual route as profiles 0 and 2 do. The caps entry still
lists profiles 0 and 2 alone, and the device's wire is unchanged: the host's `dsta` decides from
the arm's own answers (`declines_vp9` in `graphics/vaapi.rs` and `graphics/nvidia.rs`), naming
the stream and the reason in its warning where it refuses. VA-API takes a stream where the
driver's decoder of its profile (`VAProfileVP9Profile1` to `3`) makes the render targets and
lists the surfaces of its chroma format and depth, the ones HEVC's range extensions decode into:
P012 for 4:2:0 at 12 bits, YUY2, Y210 and Y212 for 4:2:2, XYUV, Y410 and Y412 for 4:4:4
([vaapi.md](vaapi.md), "The VP9 decoder"). Its pictures land as the range extensions' pictures
of the same chroma format and depth do (the table in "HEVC's range extensions on arm64 guests",
above): `tv20`, `422v`, `x422`, `tv22`, `444v`, `x444` and `tv44`. NVDEC takes profile 2 at 12
bits, 4:2:0, where its caps of VP9 at 12 bits list it at the stream's size, decoded into P016
and landed into `tv20` as HEVC's 12-bit 4:2:0 pictures are, and none of profiles 1 and 3
([nvidia.md](nvidia.md)). 4:4:0 and VP9's RGB colour space are the codec's own refusals on every
host.

| host | taken | refused |
|---|---|---|
| Iris Xe, iHD 26.3.5 | profile 1 at 4:4:4; profile 2 at 12 bits; profile 3 at 4:4:4, 10 and 12 bits | 4:2:2 at every depth: the decoders of profiles 1 and 3 make 4:2:2 render targets but list no 4:2:2 surfaces, as `VA-API's VP9Profile1 decoder writes [AYUV, XYUV], not YUY2`, and fail a 4:2:2 frame's decode into any surface (vaapi.md) |
| RX 7900 XTX and Radeon 780M, radeonsi | none | profiles 1 and 3: `VA-API: the driver has no VP9Profile1 decoder`; profile 2 at 12 bits: no YUV420_12 render targets |
| RTX 3090, NVDEC | profile 2 at 12 bits, which its caps of VP9 at 12 bits list (job 77186), into P016, every frame libvpx's in its card test (job 78301; no guest run) | profiles 1 and 3: `NVDEC does not decode VP9 profile 1 at 8 bits, chroma_format_idc 3`, and so on |
| M3 Max, a Mac host's VideoToolbox | none | all of them, which its hardware makes no session of (job 116525) |

The guest's pictures of our libvpx streams of the formats past profile 0 and profile 2 at 10 bits
(`src/codec/vp9/tests` of the video crate: 352x288, 20 frames, two superframes each) equal
vpxdec's frame by frame, by the IVF route and the MP4 route, in sessions that require hardware, on
the Iris Xe under arm64 macOS 26.6.2 and 14.6.1 under TCG: profile 1 at 4:4:4 into `444v`,
profile 2 at 12 bits into `tv20`, and profile 3 at 4:4:4 into `x444` and `tv44`. The session of
each 4:2:2 stream failed −12910 at its create, and the profile 0 and 2 streams decoded as before
(**measured** 2026-11-27, potluck jobs 77567 and 77606). A profile 1 4:4:4 stream at
1920x1080 (60 frames, profile 0's stream's frames) decodes at 85% and 87% of profile 0's rate on
the same card, its pictures split by the GPU from XYUV into `444v`'s two planes (3.4 ms a picture
on average, from the driver's write to the pass's end). Measured with the guest's CPU emulated
(TCG, 4 CPUs), in sessions that require hardware taking turns with profile 0's, in frames a
second: under macOS 26.6.2 (job 77567), 77.9 and 82.1 against profile 0's 99.5, 82.0 and
94.6, and HEVC's 92.1; under 14.6.1 (job 77606), 81.2 and 77.9 against 91.0, 93.5 and 88.8,
and HEVC's 84.9. The percentages are the means of profile 1's runs against the medians of
profile 0's.
