# The host's video arms

The reims-graphics device's video runs on one of the host's arms: NVDEC or VA-API on Linux and
Windows, and VideoToolbox's hardware decoders and encoders on a Mac host
([devices.md](devices.md), "Which hardware"). This file is how they are put together: the
crate, the traits between them, and how each is tested. Every point where one API writes a picture
and another reads it is in [hand-overs.md](hand-overs.md).

## The crate

`crates/reims-vgpu-video` holds the video code, in seven modules:

| module | what it is |
|---|---|
| `core` (`src/core.rs`) | What the arms share: the threads and clock the host gives them, their locks, a guest surface's memory as a device reaches it, and their bounded waits ([core.md](core.md)) |
| `codec` (`src/codec.rs`) | The codecs above the hardware, in plain Rust: H.264's and HEVC's syntax, order counts and DPB over an `Accelerator` that decodes the slice data, AV1's OBUs, headers, tile groups and reference slots over one that decodes the tile data, VP9's superframes, frame headers and reference slots over one that decodes a frame's compressed header and tiles, and the encoders' portable half: settings, GOP, parameter sets, slice headers and configuration records |
| `vaapi` (`src/vaapi.rs`, Linux and Windows) | VA-API through libva, loaded at run time: the decoders and encoders on the codec module, the import check and zero copy ([vaapi.md](vaapi.md)) |
| `nvidia` (`src/nvidia.rs`, Linux and Windows) | NVDEC and NVENC over the CUDA driver API, loaded at run time: the decoder of whole access units and the encoder ([nvidia.md](nvidia.md)) |
| `mediafoundation` (`src/mediafoundation.rs`, Windows) | The H.264 encoder a GPU's driver gives Windows through Media Foundation, loaded at run time, and the trial that finds whether it does what a guest asks ([devices.md](devices.md), "H.264 through Media Foundation") |
| `videotoolbox` (`src/videotoolbox.rs`, macOS) | VideoToolbox's hardware decoders and encoders on a Mac host, through hand-written bindings of VideoToolbox's, CoreMedia's, CoreVideo's, IOSurface's and CoreFoundation's C API: a session of an H.264, HEVC, VP9 or AV1 stream that lands its pictures in IOSurfaces of VideoToolbox's pool laid out as the guest's buffer attributes ask, and the probe of what the host's hardware decodes (`hardware_offers`); a compression session of an H.264 or HEVC stream made with the properties the guest set, fed pixel buffers of its own pool, and the probe of what the host's hardware encodes (`encoder_offers`) |
| `paravirt` (`src/paravirt.rs`) | VideoToolbox's paravirtual protocol, the host's side: the `vtpv` messages an arm64 guest's VideoToolbox sends through the device's `VT_MESSAGE` (the host lists an x86-64 guest no decoder or encoder: [devices.md](devices.md), "VideoToolbox's paravirtual path on x86-64 guests"), the decoder list and capabilities answered from the arm's decoders, the decoder sessions, each on a thread of its own over a backend that lands its pictures in the buffers the guest lends, and the encoder sessions, over a backend that encodes the source frames the guest lends (on VA-API, written by the GPU from a buffer over their pages into an input of the encoder's, memory of the runtime device's that the encoder's display imports, on NVENC into memory CUDA imported, which NVENC registers as input, on a Mac host into a pixel buffer of VideoToolbox's pool, else read through the host's view of the pages and uploaded or copied), whose samples the session emits ([design.md](../graphics-kext/design.md), "Decided", 17) |

Its subcrate `crates/reims-vgpu-video/conformance` (`reims-vgpu-video-conformance`) is the test
streams' readers and writers, which the examples use: an MP4 track's configuration record and
samples, an MP4 of what an encoder gave, and frames hashed as ffmpeg's `framemd5` does.

reims-vgpu's `graphics` module holds the arms themselves: `graphics/nvidia.rs`,
`graphics/vaapi.rs` and, on macOS, `graphics/videotoolbox.rs`, each over its module, and
`graphics/video_choice.rs`, which picks one.

## The traits

- **`GraphicsVideo`** (`graphics/decode/video.rs`) is an arm as the device sees it: its caps,
  its sessions, and how its pictures reach the device's caches: by its own GPU work through an
  import of their memory (`imports_device_caches`), or by its hardware through a dma-buf
  (`writes_into_device_caches`).
- **`GraphicsVideoSession`** is one session: its shared event, its codec, a decode op's
  parameter sets, an encode op's settings, and a decode (`VideoDecode`: the op's access unit, and
  the output's two planes, each in pages or in a device cache) or an encode (`VideoEncode`: the
  source's two planes, and the buffers its access unit and result go in), each of which answers the
  event's value it signals.
- **`HostVideoSession`** (`graphics/video_host.rs`) is both arms' session, as no runtime queue
  carries their work. The arm gives a `HostDecoder`, which starts the
  hardware's work, and a `HostPicture` for each picture, which writes it into its output. The
  session lands the pictures in decode order on threads of its own
  (`reims-vgpu.graphics-video-land`), copies a plane the arm staged in host bytes into its
  device cache on a runtime queue, and signals each decode's value once its picture is there, after
  the one before it. One thread lands at a time, but where a picture's decode is done and nothing
  is left of its landing but GPU work into its caches, another thread lands the next picture
  beside it, so that no decode waits for a busy GPU. The session holds no more pictures unlanded
  than the decoder spares (`HostDecoder::most_unlanded`), nor than 384 MiB of them past two.
- **`HostEncodeSession`** (`graphics/video_host/encode.rs`) is both arms' encode session. The
  arm gives a `HostEncoder`, which encodes a frame from the source's planes into the bitstream
  buffer, and its `EncodeChecks`, which the thread that takes the command buffer asks what the
  hardware takes of an encode's settings. A thread of the session's own
  (`reims-vgpu.graphics-video-encode`) has the encoder and encodes the frames in order. It
  stages a source plane in a device cache in host bytes where the encoder asks for them, writes
  each frame's result, and signals its encode's value.

## Picking an arm

`graphics_video` (`graphics/video_choice.rs`) asks each arm in turn for the runtime device:
NVIDIA's (NVDEC and NVENC), then VA-API. Each that declines says why in one line at info, and costs no more than
asking: a GPU that is not NVIDIA's loads no CUDA. Both are built on Linux and Windows. On Windows
the VA-API arm tries its HEVC encoder before it offers it (`graphics/vaapi/tried_hevc.rs`), and
holds Media Foundation's encoder of H.264 too (`graphics/media_foundation.rs`). On macOS
the one arm is VideoToolbox's, which declines where the host's hardware decodes none of the
streams it would list; its encoders are those its hardware encodes a profile of.

## Vulkan Video's encoders on Windows

No arm encodes through Vulkan Video. A contributor wrote an encoder of H.264 High and HEVC Main on
it and ran it on a Radeon 780M under Windows (driver 0x80018b, Vulkan 1.4.349). What follows is
**measured** by them there, December 2026, and not repeated here, where no AMD GPU runs Windows. It is
kept for whichever encoder of HEVC Windows gets next.

- **The driver lists HEVC Main and refuses Main 10**, where Mesa's driver lists both on the same
  GPU on Linux ([vaapi.md](vaapi.md), "The AMD drivers").
- **A picture is coded in slice segments, and each needs its own entry**
  (`VkVideoEncodeH265NaluSliceSegmentInfoKHR`), `maxSliceSegmentCount` of them over blocks of 64x64.
  Given one entry, the driver writes the first segment's blocks alone, and a decoder conceals the
  rest with no error.
- **The SPS has to set `sample_adaptive_offset_enabled_flag`**: the driver's slice headers carry
  the two SAO flags that it makes room for. Without it a decoder reads every field after them
  shifted.
- **`max_transform_hierarchy_depth_inter` and `_intra` have to be 1**: the driver codes a residual
  quadtree. At 0 a decoder reads a flat grey picture, with no error.
- **The parameter sets are the caller's to write**, a VPS before the SPS and PPS:
  `vkGetEncodedVideoSessionParametersKHR` answered zero bytes. A session takes its own codec's
  `pStdHeaderVersion`.
- With these, one 1920x1080 picture decoded to its source at a mean error of 0.20 and 2 at most.
- **Two slots of the decoded picture buffer** ended the process, so every picture was an IDR
  picture ([bugs.md](bugs.md), U42).

## Tests

- **Unit tests**, in each module, run on any host that builds it (`cargo nextest run -p
  reims-vgpu-video`). The `vaapi` and `nvidia` modules' tests that need their hardware or the
  vendor's headers are ignored; on their hosts,
  `cargo nextest run -p reims-vgpu-video --run-ignored only -E 'test(/^vaapi::/)'` (a VA-API
  host) and `cargo nextest run -p reims-vgpu-video --run-ignored only -E 'test(/^nvidia::/)'`
  (an NVIDIA host) run them: the bindings' layouts against the installed headers, and the
  hardware's own answers.
- **AV1's streams are committed.** `src/codec/av1/tests/streams` holds eleven small streams of
  ours (128 KiB with their references: aomenc 3.15.3, SVT-AV1 4.2.0 and rav1e 0.8.1 from ffmpeg's synthetic sources;
  tiles in several tile groups, film grain, superres, screen content, an odd size with frame ids,
  10 bits, an AVIF still's item with its reduced still picture header, and the 4:4:4 and 12-bit
  profiles the decoder refuses) and each shown frame's MD5,
  ffmpeg's `framemd5` of libdav1d's decode (NV12, P010), made once on a node and committed, so
  that no test needs those tools. The CPU tests read them through the codec module, and truncate
  and fuzz them (`codec::av1::tests`); the ignored `vaapi::va::av1::` and
  `nvidia::annex_b::av1_tests::` tests decode them on the hardware, each frame's MD5 against its
  reference, or reported failed by the hardware (NVDEC's status), which the decoder delivers as
  no frame: a wrong frame delivered as decoded fails the test, on any card. A stream with film
  grain is decoded twice (`codec::av1::tests::judge`): with the grain off, each frame against its
  reference without grain, which every card must match; and as the arm outputs it, each frame
  with the grain the driver applies. That frame is the specification's, its reference with
  grain, or the driver's own synthesis, whose residual (the frame less the frame before grain,
  in each of Y, U and V) has the statistics of the specification's own residual, which
  `tests/streams/aom-grain.grain` holds from libdav1d's decode with and without grain: its mean
  within `GRAIN_MEAN` code values, its standard deviation within `GRAIN_STD` of the
  specification's, and its 32x32 blocks' variances correlated with the specification's by
  `GRAIN_CORRELATION` at least, bounds set from what the cards measured, each with its jobs
  (`codec::av1::tests::card`). The check is shown to fail on grain of other parameters: the
  stream decoded with its grain half as strong, on luma alone, or strong where it is weak, each
  frame refused (`grain_of_other_parameters_is_refused_by_the_grain_check`). radeonsi's and
  NVDEC's grain is the specification's; iHD's is its own ([devices.md](devices.md), "AV1 on
  arm64 guests").
- **The arms' tests** are reims-vgpu's `graphics::` tests, on any host: the host sessions' on
  the fake platform (`video_host`'s tests), and the VA-API arm's on driver answers the tests
  make up (`graphics/vaapi/tests.rs`).

## The conformance suite

The decoders against software references, stream by stream, on the host's hardware:

`crates/reims-vgpu-video/tools/h264-check.sh [render node]` and
`tools/hevc-check.sh [render node]`: each stream's frames, decoded by `examples/h264-framemd5`
and `examples/hevc-framemd5` from its MP4 and its Annex B form, against ffmpeg's software
decode, MD5 by MD5, and the streams the decoder must refuse refused ([vaapi.md](vaapi.md),
"Testing"). With `RVGV_TARGETS=1` each picture is decoded into memory of the example's, as the arm
decodes it into a guest's output, and written over as soon as it is read, while the stream still
predicts from it. Beside the streams, each script writes `refused.txt`, the streams the decoder refuses
on every host, a line each with the pictures it decodes before its refusal and what the refusal
says, and hevc-check.sh `range-extensions.txt`, the range extensions' streams. The tests that
decode the streams elsewhere, `vaapi::va::d3d11`'s on the Windows host and reims-vgpu's VA-API
arm's, read them beside the streams (the conformance crate's `marks`) and hold each stream's
decode to them: a stream they name as refused must be refused as they say, and any other
refusal fails the test. The `nvidia` module has no such suite: its decoder is tested by its unit tests and its
ignored hardware tests ([nvidia.md](nvidia.md)).

`crates/reims-vgpu-video/tools/nv-streams.sh DIR` writes the HEVC streams that two of the NVIDIA
arm's card tests decode (`CARD_STREAMS` in `crates/reims-vgpu/src/graphics/nvidia/tests.rs`), with
the SHA-256 of each frame of ffmpeg's software decode. The tests read them where `RVG_NV_STREAMS`
names the directory.

`crates/reims-vgpu-video/tools/vt-check.sh [--make] [stream name]...`, on a Mac: the streams of
h264-check.sh and hevc-check.sh of each profile, chroma format and depth the VideoToolbox arm
offers, written with their encoder options, and VP9 streams of ffmpeg's libvpx, each decoded by a
session that requires the hardware decoder (`videotoolbox::decoder`'s ignored test) into the
format the guest's decoder asks for it, against ffmpeg's MD5s, or x265's reconstruction where ffmpeg's decode differs, as a set of
frames, the session landing them in decode order. `--make` writes the streams and their
references alone, in a job that holds no GPU; the decodes run in a job holding it. On the M3
Max all 28 streams matched (potluck job 116622). reims-vgpu's
`graphics::videotoolbox` ignored test then lands a stream's pictures through the arm into a lent
surface's pages, against VideoToolbox's own read back of each picture
(job 80012).

`crates/reims-vgpu-video/tools/selfcheck.sh`: the self-checking stream, for a decode or a screen
recording that no reference decode can be laid beside. Each picture carries its own frame number,
in three bands of 14 bits and their complement, and what the rest of it should look like: flat
cells whose levels change every eight frames at phases of their own, and stripes that move
(the conformance crate's `selfcheck` module). A flat cell's colour is one whose RGB lies inside
8-bit RGB under both the BT.709 and the BT.601 matrix, as a player shows the picture and a screen
recording takes it back, so that neither clips it. `selfcheck.sh make` encodes them with the
host's ffmpeg: H.264 High, HEVC Main and Main 10, VP9 and AV1, each whose encoder the host has, at
1920x1080, 30 fps and 40 s by default, each tagged BT.709 at limited range. `selfcheck.sh judge` decodes a file with ffmpeg in
software and judges each frame from its pixels: repeated, out of order, torn (its bands
disagree), wrong (its cells are not its number's picture's: a stale reference, swapped chroma),
green or partly green (a picture of zeros), unreadable, and the
runs of numbers no frame showed (dropped). A decode is judged as a file, every frame once in
order; a recording with `--recording`, the picture in its `--crop` region, where a picture held
over several frames, and the frames before and after the stream, are no fault. `selfcheck.sh
selftest`, in a job with no GPU, judges each codec's decode clean and each fault class called,
each made from the H.264 stream by an ffmpeg filter, a recording made from it (60 fps, scaled
into a larger screen, re-encoded) clean, and its decode shown in 8-bit RGB by BT.709 and by
BT.601, taken back to 4:2:0 by BT.709 and re-encoded, clean, with a stale row of cells still
called WRONG through that round trip.

The encoders have no such suite, as no software reference gives a hardware encoder's bytes:
`videotoolbox::encoder`'s ignored round trip encodes 30 frames at 1280x720 of each profile the
host's hardware encodes and decodes them back on the hardware decoder, judged on values (each
picture against its frame, no bias, a PSNR floor, a moving square where its frame put it), and
on a second session's samples, of the same sizes and, past the first, the same bytes; and
`graphics::videotoolbox`'s ignored
`frames_in_the_lent_pages_encode_as_written_and_decode_back` does the same through the arm, from
a lent surface's pages by the GPU's copy at two pitches and by the CPU's. Each runs on a Mac,
holding its GPU (job 85262).

x264, x265, kvazaar and ffmpeg are test oracles alone: they write the test streams and the
reference MD5s under `build/`, and nothing they write is committed. VP9 has no such suite: the
codec module's VP9 tests carry streams of their own, committed (`src/codec/vp9/tests`:
ffmpeg's `testsrc2` encoded by libvpx at 640x360, profile 0 and profile 2, 60 and 56 KB; and at
352x288, 20 frames in two passes, each with two superframes, profile 2 at 12 bits, profile 1 at
4:2:2 and 4:4:4, and profile 3 at 4:2:2 and 4:4:4 at 10 and 12 bits, 385 KB in all; and at
352x288, 30 frames in one pass whose inter frames change the stream's size four times, 44 KB; and
at 640x360, 20 samples of three spatial layers each, 56 KB), with
vpxdec's MD5 of each frame, which ffmpeg's own VP9 decoder matched frame for frame; each arm's
ignored VP9 tests decode them against those MD5s ([vaapi.md](vaapi.md), "The VP9 decoder";
[nvidia.md](nvidia.md), "Tests"). Each script runs in a potluck
job that holds the render node's GPU (`--gpu`).
