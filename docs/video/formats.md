# Every video format, by guest and host route

This table lists, for each format a lab card's driver decodes or encodes, what the reims-graphics
device gives each guest. The two guest routes are:
- **x86-64:** AppleGVA's vendor-driver route, over our Metal bundle's video driver.
- **arm64:** VideoToolbox's paravirtual route, over the arm64e kext.

[devices.md](devices.md), "Which hardware", describes both routes.

What each card lists comes from the drivers' own answers:
- The Radeon 780M, RX 7900 XTX, Iris Xe and RTX 3090: `vainfo -a`, and for the 3090
  `cuvidGetDecoderCaps` and NVENC's queries, run on 2026-11-27 in potluck jobs 77185 to
  77188.
- The UHD 630 on Windows: its list in devices.md, "Which hardware".
- The M3 Max on a Mac host: the sessions that require the hardware decoder VideoToolbox makes,
  of the streams the arm would list (`hardware_offers`, potluck jobs 79934 and 116617), and the
  sessions that require the hardware encoder it makes, of the profiles its encoders list
  (`encoder_offers`, job 85262).

What the device offers comes from the code:
- Each arm's caps: `caps_of` and `guest_encoders` in `graphics/vaapi.rs`, `vp9_caps`,
  `decode_caps` and `guest_encoders` in `graphics/nvidia.rs`, and `caps_of` in
  `graphics/videotoolbox.rs`.
- The x86-64 kext's keys: `guest/kext/src/RgfxVideoCodecs.hpp`.
- The paravirtual decoders and their `dsta` refusals: `graphics.rs` and `graphics/vt.rs`, and
  on a Mac host `decoder_list` and `declines` in `graphics/videotoolbox.rs`; its paravirtual
  encoders, `guest_encoders` there.

The key, for each cell:
- **offered**: the guest decodes or encodes the format on the host's GPU.
- **none listed**: the card's driver lists no decoder or encoder for the format.
- **guest's own**: the guest's frameworks never ask a GPU for the format, so whatever the guest
  does with it, it does as it would on a Mac of its architecture, and the host's card plays no
  part.
- **F*n***: a finding, a reason no route carries the format, with its evidence below.
- **N*n***: not built, with its reason below.
- **Q*n***: not studied.

Each offered cell says how it was shown:
- **a number** is the number of the job in which the guest decoded or encoded the format on that
  card. Where a column holds two cards, the card is named.
- **listed, not run**: it rests on the driver's listing and the unit tests alone.
- **card test *n***: the card's own decoder test on the host, in job *n*, with no guest run.
- **no run on file**: no doc or commit names a job of a run that showed it.

## x86-64 guests

| format | dir | 780M, XTX (radeonsi) | Iris Xe (iHD) | RTX 3090 (NVDEC, NVENC) | UHD 630, Windows (vaon12) | M3 Max, Mac host (VideoToolbox) |
|---|---|---|---|---|---|---|
| H.264 Constrained Baseline, Main, High, 4:2:0 8-bit | decode | offered (780M: 78268) | offered (78259) | offered (78258) | offered (no run on file) | N2 |
| H.264 Constrained Baseline, Main, High | encode | offered (XTX: 77530) | offered (77627) | offered (77609) | offered | N2 |
| H.264 High 10, 4:2:2, 4:4:4 | decode | none listed | none listed | none listed | none listed | N2 |
| H.264 High 4:4:4, Stereo | encode | none listed | none listed | F5 | none listed | N2 |
| HEVC Main, Main 10, Main Still Picture | decode | offered (780M: 78304, Main alone) | offered (no run on file) | offered (78305, Main alone) | offered (no run on file) | N2 |
| HEVC Main, Main 10 | encode | offered (XTX: 77475) | offered (77476) | offered where NVENC codes a frame in place (77477) | N1 | N2 |
| HEVC Main 12, 4:2:2, 4:4:4 (range extensions) | decode | none listed | F2 | F2 | none listed | N2 |
| HEVC range extensions, SCC | encode | none listed | guest's own (F10) | guest's own (F10) | none listed | N2 |
| VP9, every profile | decode | F3 | F3 | F3 | F3 | N2 |
| VP9 | encode | none listed | F5 | none listed | none listed | N2 |
| AV1 | decode | F4 | F4 | F4 | none listed | N2 |
| AV1 | encode | F5 | none listed | none listed | none listed | N2 |
| JPEG | decode, encode | guest's own (F6) | guest's own (F6) | guest's own (F6) | guest's own (F6) | N2 |
| MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1, VP8 | decode | none listed | F5 | F5 | none listed | N2 |
| ProRes | decode, encode | none listed | none listed | none listed | none listed | N2 |

The x86-64 guest's two encoders reach the device by different paths in AppleGVA. H.264 takes its
path for an AMD GPU's driver (`h264.gva`, through our bundle's video driver). HEVC takes its path
for an Intel GPU (`hevc.gva`), on the `IntelAccelerator` service the kext publishes where the host's
HEVC encoder codes a frame in place (commit 319f54dabb; [bugs.md](bugs.md), B100 and B101). HEVC
with alpha (AVAssetWriter's `AVVideoCodecTypeHEVCWithAlpha`) takes the HEVC path as two sessions of
one size, the second coding the alpha plane as its luma, and the guest's driver writes the first's
VPS again as one of two layers ([design.md](../graphics-kext/design.md), "HEVC with alpha: the
colour layer's VPS is written as one of two layers"). ProRes
has no route on either guest: no lab card's driver lists it, and the guest's own ProRes codec runs
in software.

## arm64 guests

| format | dir | 780M, XTX (radeonsi) | Iris Xe (iHD) | RTX 3090 (NVDEC, NVENC) | UHD 630, Windows (vaon12) | M3 Max, Mac host (VideoToolbox) |
|---|---|---|---|---|---|---|
| H.264 Constrained Baseline, Main, High, 4:2:0 8-bit | decode | offered (780M: 38882, 38778) | offered (no run on file) | offered (no run on file) | offered (no run on file) | offered (80121; card test 80028) |
| H.264 Constrained Baseline, Main, High | encode | offered (780M: 38882, 38778) | offered (no run on file) | offered (no run on file) | N1 | offered (85341, 85616) |
| H.264 High 10, 4:2:2 | decode | none listed | none listed | none listed | none listed | High 10 offered (card test 80028); 4:2:2 not listed by the arm |
| HEVC Main, Main 10, Main Still Picture | decode | offered (780M: 77412; XTX: 77361) | offered (77302, 77386) | offered (77315, 77410) | offered (no run on file) | Main, Main 10 offered (80121; card test 80028); Main Still Picture not listed by the arm |
| HEVC Main, Main 10 | encode | offered (780M: 38882, 38778) | offered (no run on file) | offered (no run on file) | N1 | offered (85341, 85616) |
| HEVC range extensions, 4:2:0 at 8 and 10 bits | decode | none listed | offered (79059, 79060) | offered (listed, not run) | none listed | not listed by the arm |
| HEVC Main 12 (4:2:0, 12 bits) | decode | none listed | offered (77302, 77338) | offered (77315, 77572) | none listed | not listed by the arm |
| HEVC 4:2:2 at 8, 10 and 12 bits | decode | none listed | offered (77302, 77338) | none listed | none listed | Main 4:2:2 10 offered (card test 80028); 8 and 12 bits not listed by the arm |
| HEVC 4:4:4 at 8, 10 and 12 bits | decode | none listed | offered (77302, 77338) | offered (77315, 77572) | none listed | not listed by the arm |
| HEVC Main 4:2:2 10 | encode | none listed | offered (78959, 79699, 79800), one GPU repack a frame (below) | none listed | none listed | offered (no run on file) |
| HEVC Main 4:4:4, Main 4:4:4 10 | encode | none listed | offered (card tests, 2027-01-01), one GPU repack a frame (below) | offered (an RTX 2080's and an RTX 5080's card tests, 2027-01-01), one GPU split a frame (below) | none listed | offered (an M3 Max's round trip, potluck job 215135) |
| HEVC 12 bits, SCC | encode | none listed | guest's own (F10) | guest's own (F10) | none listed | none listed |
| VP9 profile 0 (4:2:0, 8 bits) | decode | offered (XTX: 77354; 780M: 77433) | offered (77382) | offered (77355, 77373) | offered (no run on file) | offered (card test 116525) |
| VP9 profile 2 at 10 bits | decode | offered (XTX: 77354) | offered (77382) | offered (77355, 77373) | offered (no run on file) | offered (card test 116525) |
| VP9 profile 2 at 12 bits | decode | none listed | offered (77567, 77606) | offered (card test 78301) | none listed | none listed |
| VP9 profiles 1 and 3, 4:4:4 | decode | none listed | offered (77567, 77606) | none listed | none listed | none listed |
| VP9 profiles 1 and 3, 4:2:2 | decode | none listed | F8 | none listed | none listed | none listed |
| VP9 | encode | none listed | F5 | none listed | none listed | F5 |
| AV1 Main (4:2:0, 8 and 10 bits) | decode | offered (780M: 77412; XTX: 77361) | offered (77386) | offered (77410, 77531; F9) | none listed | offered (card test 116664) |
| AV1 Professional, 4:2:0 at 12 bits (the XTX) | decode | F7 | none listed | none listed | none listed | not listed by the arm |
| AV1 | encode | F5 | none listed | none listed | none listed | F5 |
| JPEG | decode, encode | guest's own (F6) | guest's own (F6) | guest's own (F6) | guest's own (F6) | guest's own (F6) |
| MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1, VP8 | decode | none listed | F5 | F5 | none listed | F5 |
| ProRes | decode, encode | none listed | none listed | none listed | none listed | N2 |

HEVC Main 4:2:2 10 encode on the Iris Xe is offered to arm64 guests. It costs one GPU copy a
frame, which repacks it. iHD's
`VAProfileHEVCMain422_10` encoder takes packed surfaces alone, YUY2 and Y210 (potluck job
78571). The guest's encoder hands over `x422` frames, a luma plane and a plane of
interleaved Cb and Cr, 16 bits a sample, as the paravirtual encoder asks and as the M3 Max's own
encoder asks for that profile (measured on the M3 Max). So the runtime device's GPU repacks each
frame from its two planes into the encoder's Y210 input (`videoEncodeFillPacked`, in
`graphics/vaapi/fill.rs`): the one copy a 4:2:0 frame takes too, as a repack. No frame of the
profile goes through the CPU, and the profile would be listed only where that copy is built, on
Linux hosts. The host's tests on the Iris Xe, which encode it from a guest's frames repacked by
the GPU and decode it back above 40 dB, ran in potluck job 78959. An arm64 guest's own
export of it on the Iris Xe, 10 frames at 640x360 from a VideoToolbox session that requires
hardware, decoded back frame for frame at 65.1 to 68.3 dB luma and 59.0 to 60.7 dB chroma
(potluck job 79800, 2026-12-02).

HEVC Main 4:4:4 and Main 4:4:4 10 encode is offered to arm64 guests likewise, and through NVENC too.
High Performance Screen Sharing sends the display in the first ([devices.md](devices.md)), and in
the second in HDR (**read** in its sender's strings). The guest's frames, `444f` and `xf44`, have a
plane of interleaved Cb and Cr, which no encoder here takes: iHD's takes a pixel's three samples in
one word, XYUV's or Y410's, and the same kernel packs them; NVENC takes Cb and Cr in a plane each,
and another splits them (`videoEncodeSplit444`, in `graphics/nvidia/encode/fill.rs`). The host's
tests encode a guest's frames so and decode them back, above 40 dB through VA-API and 35 dB through
NVENC. They passed for us on an Iris Xe, an RTX 2080 and an RTX 5080 (2027-01-01), and for a
contributor on an Iris Xe of an i7-1265U (iHD 26.3.5) and an RTX 4090 D. On our Iris Xe, Main 4:4:4
came back at 52.6 to 54.1 dB in luma and 51.0 to 52.1 in chroma, and Main 4:4:4 10 at 55.8 to 58.0
and 48.9 to 54.0. A Radeon 780M's driver encodes neither.

HEVC with alpha plays on both guests. macOS's VideoToolbox decodes such a video as two plain HEVC
streams of one size, its colour and its alpha, and puts the two together itself, so the device
decodes both and lists no format of its own for them. On a Mac host the arm says each stream's VPS
is of one layer (`of_the_layers_there`, in `videotoolbox/decoder.rs`), as the host's VideoToolbox
makes no session of one layer's sets behind a VPS of two. A 1280x720 clip read back with its colour
within 1 of 255 and its alpha exact, and AVPlayer and Safari drew it over a coloured ground within
1 of a still of the same picture: macOS 26.7.2 on a Radeon 780M (potluck job 121607) and macOS 27.3
(arm64) on the M3 Max (121925, both 2026-12-24). No run has shown one to an arm64 guest on a Linux
or Windows host.

## Findings

- **F2. HEVC's range extensions on x86-64 guests.** AppleGVA calls our driver for every range
  extensions profile, but it always hands over a 4:2:0 destination: 10 bits in two planes for
  10- and 12-bit streams, and 8 bits for 8-bit 4:2:2 and 4:4:4. A picture can't land whole in
  it, so the guest keeps its software decoder, which keeps the full picture. Evidence: boots
  77246 and 77257 (Iris Xe), and commit cf3c32173d.
- **F3. VP9 decode on x86-64 guests.** AppleGVA hands our driver whole frames but never names
  each picture's output surface: in boot 77247 (Radeon 780M), 0 of 60 outputs were named.
  It refuses profiles 1 and 3 at the session's create (−12910). Boots jobs 77225 (RTX 3090)
  and 77247. VideoToolbox's paravirtual service, which x86-64 guests are kept off, decoded
  VP9 for an asynchronous caller and failed a synchronous one ([devices.md](devices.md),
  "VideoToolbox's paravirtual path on x86-64 guests"; boot 78509, Radeon 780M).
- **F4. AV1 decode on x86-64 guests.** AppleGVA has no AV1 decoder, and macOS keeps its software
  one from apps ([devices.md](devices.md), "VideoToolbox's paravirtual path on x86-64 guests").
  VideoToolbox's paravirtual service, which x86-64 guests are kept off, decoded AV1 for an
  asynchronous caller and failed a synchronous one ([devices.md](devices.md), "VideoToolbox's
  paravirtual path on x86-64 guests"; boot 78509, Radeon 780M).
- **F5. MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1 and VP8 decode; VP9 and AV1 encode; H.264 High 4:4:4
  and Stereo encode.** On either guest, no key or codec entry in the guest's frameworks lets a GPU
  driver take these ([known-issues.md](../known-issues.md), "Some video formats don't use your
  GPU", and commit cf3c32173d).
- **F6. JPEG.**
  - **On arm64 guests**, the guest's image path looks up Apple's own JPEG and scaler services by
    name, finds neither, and decodes in software. No route an app uses sends a decode, though the
    device's JPEG decoder answers within 1 of the reference when called directly. JPEG encode is
    closed with it. Evidence: boots 77292, 77293 and 77294, and commits
    e6a0ceb632 and bd2a54f3f0.
  - **On x86-64 guests**, VideoToolbox's JPEG decoder and encoder are the same two plug-ins as on
    arm64 (`JPEGVideoDecoder` and `JPEGVideoEncoder`, built for x86_64 and arm64e). They load only
    where the registry holds `AppleJPEGNumCores`, and they need no `IOGVA` key. macOS's
    other hardware JPEG paths, ImageIO's `AppleJPEGReadPlugin` and `VPA_HWJPEG_*`, use
    `AppleJPEGDriver`. On an Intel MacBook Pro of 2019 running macOS 26.7.1, the registry has no
    `AppleJPEGDriver` service and no `IOGVA` key for JPEG, so a real Intel Mac also decodes JPEG in
    software. The only user of AppleGVA's JPEG decoder known here is a USB camera's MJPEG
    decode (`UVCFrameProcessorMJPEGDecodeGVA`), which first asks `AVFJPG_GetJPEGDecodeAvailability`.
    No route here brings a camera to a guest. Evidence: that Mac's registry,
    in potluck job 78260.
- **F7. AV1 beyond 4:2:0 at 8 and 10 bits.** The guest's AV1 decoder takes 4:2:0 at 8 and 10 bits.
  A 12-bit picture would lose two bits on its way to the guest, and macOS in a VM gives apps no
  AV1 decoder of its own ([known-issues.md](../known-issues.md)).
- **F8. VP9 4:2:2 on iHD.** iHD's profile 1 and 3 decoders make 4:2:2 render targets but list no
  4:2:2 surfaces, and they fail a 4:2:2 frame's decode into any surface ([devices.md](devices.md),
  "VP9's profiles 1 and 3 on arm64 guests").
- **F9. AV1 superres on NVDEC.** The RTX 3090's decoder fails each frame of a superres stream that
  references earlier frames ([known-issues.md](../known-issues.md)). Other AV1 streams are
  offered.
- **F10. HEVC range extensions and SCC encode.** VideoToolbox names 4:2:2's profile,
  `kVTProfileLevel_HEVC_Main42210_AutoLevel`, in the SDK's `VTCompressionProperties.h`, and 4:4:4's two
  in its encoder's list alone: `HEVC_Main444_AutoLevel` and `HEVC_Main44410_AutoLevel` (**measured** by
  a contributor on an M2 Max, macOS 27.4, 2027-01-02, and by us on an M3 Max, macOS 27.0.1). It has
  none for 12 bits or SCC, so no guest app can ask for those.
  - **On x86-64 guests**, no HEVC encoder takes 4:2:2 either. Of VideoToolbox's three HEVC
    encoders, Apple's AVE lists profiles 1 and 2, and the software encoder lists 1, 2 and 3.
    AppleGVA's encoder, the one our driver serves, names no 4:2:2 profile or pixel format in its
    strings. Evidence: the Intel Mac read in potluck job 78260, read only and not run.
  - **On arm64 guests**, VideoToolbox's paravirtualization-aware HEVC encoder lists profiles 1, 2
    and 4. That reaches 4:2:2 and 4:4:4 (above). Evidence: its `Info.plist` as macOS
    27.0.1 ships it, read on the M3 host on 2026-12-02, not in a guest.
- **F1.** H.264's other formats need no finding here, since no lab card lists them. On an x86-64
  guest, AppleGVA's session create fails for 4:2:2, 4:4:4, monochrome, lossless and interlaced
  streams, as it does on a Mac. High 10 decodes wrongly on a Mac ([bugs.md](bugs.md), D25).

## Not built

- **N1. HEVC encode on Windows hosts whose driver has no HEVC encoder in Direct3D 12**, the UHD
  630's among them (potluck job 120675), and Main 10 on any whose GPU is not NVIDIA's. Where the
  driver has one of Main, it is offered once it passed a trial ([devices.md](devices.md), "HEVC on
  Windows"), and on an NVIDIA GPU NVENC encodes both. H.264 is encoded through Media Foundation, and
  the way that takes H.264 cannot take HEVC. macOS's HEVC encoder codes
  a picture again where it came out over its data rate limit, at a higher QP, in place of the last
  and from the references that one was coded from, so the guest is offered HEVC only where the
  host's encoder takes a picture back (`RGFX_VIDEO_ENCODE_CAP_IN_PLACE`). Media Foundation has no
  call for it: a picture handed to its encoder is in the encoder's references.
- **N2. Mac hosts: x86-64 guests, and ProRes.** A Mac host's arm, VideoToolbox's, decodes H.264,
  HEVC, VP9 and AV1 and encodes H.264 and HEVC for arm64 guests ([devices.md](devices.md), "Which
  hardware"). The M3's ProRes hardware has no route. An encode cell's runs are
  an arm64 guest's encodes that required the hardware encoder, at 1080p, each decoded back in the
  guest and on the host. No x86-64 guest runs on a Mac host, so the x86-64 table's
  column has no route at all. A stream "not listed by the arm" is one the arm does not probe the
  host for (`CANDIDATES` in `reims_vgpu_video::videotoolbox`'s probe), and the guest decodes it
  in software.
