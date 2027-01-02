# NVDEC and NVENC

`crates/reims-vgpu-video`'s `nvidia` module: decode on NVDEC and encode on
NVENC, over the CUDA driver API, with nothing above them. The reims-graphics device's
video decodes on its decoder of whole access units on an NVIDIA GPU
(reims-vgpu's `graphics/nvidia.rs`, [devices.md](devices.md)). Its NVENC
encoder is driven by its example and by reims-vgpu's tests, which encode
the streams they decode. This doc says how the module binds the driver, what
an RTX 5080 Laptop GPU answers, how each part works, and how it is tested.
Runs are on an NVIDIA GeForce RTX 5080 Laptop GPU (driver 615.71.09, CUDA
driver 13.4, on CachyOS) unless they say otherwise.

## What is here

| what | where |
|---|---|
| Loading the driver's libraries, and the function tables | `src/dl.rs`, `src/nvidia/dl.rs` |
| The CUDA driver API: a GPU, its primary context, copies | `src/nvidia/cuda.rs`, `src/nvidia/cuda/ffi.rs` |
| The context's life: open while a session uses it | `src/nvidia/on_demand.rs` |
| NVDEC's binding: caps, decoder, pictures, mapping, status, reconfiguration | `src/nvidia/nvdec.rs`, `src/nvidia/nvdec/ffi.rs`, `src/nvidia/nvdec/ffi/vp9.rs` |
| An NVDEC decoder and its pictures: surfaces, stand-ins, the copy out | `src/nvidia/nvdec/decoder.rs` |
| Spare decoders for runs of short streams ("Spare decoders for short streams") | `src/nvidia/nvdec/decoder/reserve.rs` |
| The codec module's accelerators on NVDEC, one a codec | `src/nvidia/nvdec/h264.rs`, `hevc.rs`, and AV1's, for VideoToolbox's decoders alone ([devices.md](devices.md), "AV1 on arm64 guests"), `av1.rs` with its binding `src/nvidia/nvdec/ffi/av1.rs`, and VP9's, likewise, `vp9.rs` |
| The decoder of whole Annex B access units, which the reims-graphics device's video drives | `src/nvidia/annex_b.rs` |
| The failures NVDEC reports, which fail the pictures after them | `src/nvidia/decode.rs` |
| Zero copy: guest memory registered with CUDA ("Zero copy") | `src/nvidia/zero_copy.rs` |
| Another API's memory imported into CUDA, for a copy within the GPU | `src/nvidia/external.rs` |
| Known bytes written there as a picture is, for the memory's exporter to check ("What the exporter reads") | `src/nvidia/copy_check.rs` |
| The waits on the GPU, each bounded ("Waiting for the GPU") | `src/nvidia/wait.rs`, `src/nvidia/nvenc/locks.rs` |
| NVENC's binding, and an encoder of raw frames | `src/nvidia/nvenc.rs`, `src/nvidia/nvenc/ffi.rs`, `src/nvidia/nvenc/encoder.rs` |
| What the GPU answers, as `vainfo` would | `src/nvidia/probe.rs`, `examples/nvidia-probe.rs` |
| Raw NVENC from the command line | `examples/nvidia-encode.rs` |
| The binding checked against NVIDIA's headers | `src/nvidia/layout.rs` (an ignored test) |

## The binding

libcuda.so.1, libnvcuvid.so.1 and libnvidia-encode.so.1 are opened with
`dlopen` when a GPU is first opened, so a host with no NVIDIA driver runs
without them: opening a GPU there fails, and nothing else does. No
crate binds them; the declarations are ours, for the subset used, and no
NVIDIA parser is used: the codec module parses every stream, as for VA-API.

- **Checked against NVIDIA's headers.** `src/nvidia/layout.rs`'s test
  (`cargo test -p reims-vgpu-video nvidia::layout -- --ignored`) writes a C
  program from the binding's tables, builds it against ffnvcodec-headers
  13.1.15.0 in `/usr/include/ffnvcodec` (or the set `CPATH` names), and
  compares what C sees with what Rust declares: every struct's size and
  offsets, every bit-field, constant, GUID and function signature. It last
  passed on 2026-12-13, on the hosts of an RTX 2080 and of the RTX 5080
  Laptop GPU (potluck jobs 98848 and 98849), with
  `CUVIDRECONFIGUREDECODERINFO` and `cuvidReconfigureDecoder` among its
  checks. The C bit-fields are words in Rust, with each field's shift
  and width (`nvdec::ffi::bits`), in GCC's x86-64 order, which the test
  checks too. The header's NVENC minor version must be the one the binding
  names as checked (`CHECKED_HEADER_NVENCAPI_MINOR_VERSION`, 1), and the
  NVENC struct versions are the header's macros at the version sessions
  ask (13.0, below).
- **Its code stays in memory.** Linux drops pages of a library's file while other
  programs keep the memory and the disk busy, and a decode that needs one then
  waits for the disk. The guest's first video session makes the code of libcuda
  and libnvcuvid the process's own, on a thread nothing waits for
  (`reims-vgpu-vulkan/src/os/linux/code.rs`). That takes 25 MiB more of each
  VM's memory from then until the VM ends, since neither library is unloaded.
  Where the host refuses it, the log says so once and the pages stay the files'.
  The libraries' constants, 113 MiB, are never kept: with a decode running 14 MiB
  of them were in memory, and reading the rest would hold it up.
- **NVENC API 13.0.** Sessions ask API 13.0, and the driver's NVENC must
  answer at least that (`NvEncodeAPIGetMaxSupportedVersion`), or the
  module refuses it before a session opens. Video Codec SDK 13.0's headers
  name driver 570.0 or newer, on Linux and on Windows (ffnvcodec-headers
  13.0.19.0's README), where 13.1's name 610.0 (13.1.15.0's README). A
  user reports that a 595 driver answers 13.0 (issue 276; no driver below
  610 has run here), and the RTX 5080 Laptop GPU's 615.71.09 and an RTX
  2080's 620.85.02 answer 13.1 (`nvidia-probe`, 2026-12-13).
  Every struct the binding declares has the same size, offsets and struct
  version number in 13.0.19.0's `nvEncodeAPI.h` as in 13.1.15.0's; 13.1
  names two places 13.0 reserves, which the module leaves zero
  (`NV_ENC_PIC_PARAMS::diffPicNumHint`, 13.0's `reserved4`, and
  `NV_ENC_CONFIG_HEVC`'s `enableRefPicListModification` bit). NVENC refuses
  a wrong size or version.
- **Threads.** The decoder is made with `cudaVideoCreate_PreferCUVID` and
  no `vidLock`: each call on a decoder holds that decoder's mutex with the
  GPU's primary context pushed, so a guest's copy on one thread and its
  decodes on another do not race. Each push is popped by a guard on the
  thread that pushed it, which cannot leave that thread (`cuda::Current`).
  A copy out holds the mutex for each of its calls alone (the decode's
  status, the reconfiguration and map, the unmap), and for its copies only
  where they go into pageable memory on the call thread; while the GPU runs
  its copies the next picture's `cuvidDecodePicture` goes to NVDEC. The
  decoder has one output surface (`ulNumOutputSurfaces` 1), which a copy
  holds from its reconfiguration and map to its unmap, so no two of its
  pictures are mapped at once and it is reconfigured only while none is;
  and the picture being copied keeps its decode surface until its unmap,
  so no later decode is given it. The rule the code follows: a decode may
  go to NVDEC while another picture of the decoder is mapped, with no more
  pictures mapped at once than `ulNumOutputSurfaces` and no mapped
  picture's surface given to a later decode before its unmap (NVIDIA's
  NVDEC Video Decoder API Programming Guide, version 13.0, sections 4.2.2,
  4.2.4 and 4.4). ffnvcodec 13.1.15.0's headers say only that
  `ulNumOutputSurfaces` is the "Maximum number of output surfaces
  simultaneously mapped".
- **Handles.** Each is released once, on every path, a panic's unwinding
  included: a mapped picture is unmapped by a guard (`MappedFrame`,
  `nvdec/decoder.rs`), and an NVENC buffer's lock undone by one (`Locked`,
  `nvenc.rs`). An NVENC session keeps the buffers it makes, which their
  owner names by index (`nvenc::Buffer`), and destroys them before itself;
  every call that passes one to the driver is the session's, from the
  buffer's own handle, size and format. Its initialisation and
  configuration go after it, the configuration kept at the one address
  NVENC was given, which a reconfiguration changes in place. An NVDEC
  decode is given its
  bitstream and slice offsets by borrow, each offset checked within the
  bitstream, so that no other memory reaches the driver as either. Memory
  the driver hands over
  uninitialised is zeroed before it is read (the staging memory), or only
  written (NVENC's input buffers). Nothing of the driver's calls back into
  Rust: no parser, no NVENC events.
- **Not in the headers.** `cuMemHostRegister_v2` and `cuMemHostUnregister`,
  for zero copy, are not in ffnvcodec's `dynlink_cuda.h`, so the layout
  test does not check them; their signatures are the CUDA driver API's
  (`void *`, a size, flags; `void *`), and libcuda 615.71.09 exports both
  (`nm -D`, 2026-10-25). A driver without them is lent no guest buffer,
  and the log says so once (`src/nvidia/cuda.rs`). Nor does it check
  `cuImportExternalMemory`, `cuExternalMemoryGetMappedBuffer` and
  `cuDestroyExternalMemory`, for imports of another API's memory
  (`src/nvidia/external.rs`).

## What the RTX 5080 Laptop GPU answers

`nvidia-probe` (2026-10-24), the parts the module uses:

| codec | chroma, depth | sizes | output |
|---|---|---|---|
| H.264 | 4:2:0 8-bit | 48x64 to 8192x8192 | NV12 |
| HEVC | 4:2:0 8, 10, 12-bit | 144x144 to 8192x8192 | NV12; P016 above 8 |
| HEVC | 4:2:2 8, 10, 12-bit | 144x144 to 8192x8192 | NV16; P216 above 8, each alone |

The 4:2:2 row is `nvidia-probe`'s of 2026-11-27 (615.71.09, potluck job
77563), 262,144 macroblocks. Each has 2 decode engines. NVDEC also
lists H.264 at 10 bits and 4:2:2, and HEVC 4:4:4, which the device's caps
do not offer; HEVC's range extensions are decoded for VideoToolbox's
paravirtual decoders ([devices.md](devices.md)). A
paravirtual session of a stream outside the sizes of its codec, chroma
format and depth is refused at its start, and the guest decodes it in
software ([devices.md](devices.md), "A stream outside the host decoder's
sizes").

The RTX 3090 (620.70.06, `nvidia-probe`, 2026-11-22) answers HEVC 4:4:4 at
8 bits from 144x144 to 8192x8192, 262,144 macroblocks, into `Yuv444`
alone, and at 10 and 12 bits into `Yuv444_16Bit` alone; HEVC 4:2:0 at 8
bits into NV12 alone, and at 10 and 12 into NV12 and P016.

NVENC (`NvEncGetEncodeCaps`): H.264 Baseline, Main, High and High 10 among
others, 145x49 to 4096x4096, 7 B-frames; HEVC Main, Main 10 and the range
extensions, 129x33 to 8192x8192, 5 B-frames. Presets P1 to P7, 2 encode
engines, CBR, VBR and constant QP, lookahead (`SUPPORT_LOOKAHEAD`).

## The reims-graphics device

The reims-graphics device's video, on an NVIDIA GPU, runs on this module's
NVDEC through `AnnexBDecoder` (`src/nvidia/annex_b.rs`), in a host video session of
reims-vgpu's (`crates/reims-vgpu/src/graphics/video_host.rs`, `nvidia.rs`): the
guest's video driver hands each decode a whole Annex B access unit, one
picture, in decode order, and the planes of the output surface it lands in.
The device's arm chooses the runtime device's own GPU, by its PCI address,
where it is NVIDIA's and CUDA opens it (`graphics/video_choice.rs`).

- **The GPU's context is open only while a session uses it**
  (`nvidia::OnDemand`), and for a minute after the last one. An open context
  holds some GPUs' memory below its full clock under a load that fills the
  GPU, for as long as it is open. In guests on an RTX 2080 such a load ran at
  6,800 of 7,000 MHz two and four minutes after the open, and a command buffer
  took about 1 % longer (2.65 against 2.62 ms, in phases of 6 s; **measured**,
  job 130560). A native Vulkan load lost more, but each of its arms lasted
  about 8 s, from the open on: 3.2 % on the RTX 2080 (2.710 to 2.796 ms, job
  128168), 2.7 % for blits and 1.6 % for copies on an RTX 3090, at 9,501 of
  9,751 MHz (job 128838), and nothing on an RTX 5080 (job 128140).
  Under a load that leaves the GPU idle most of the time, as a desktop does, a
  context holds the clocks up for its first seconds alone. An RTX 5080 left P2
  17 to 19 s after the open and was at P8 after 19 to 21 s, the context still
  open in a process beside QEMU (three times, a guest's still desktop at
  3840x2160 and 120 Hz, job 163442). In guests on the RTX 2080 an app that
  drew 60 frames a second had P8, memory at 405 MHz, a GPU time of 0.02 ms and
  the same frame times one to two minutes after the start, whether QEMU held
  the context or not (**measured**, job 130560). So holding it does a desktop
  no lasting good. The native arms of about 8 s showed the first seconds
  alone: 0.166 ms a command buffer with the context and 0.42 to 0.67 ms
  without on the RTX 3090, 0.348 and 0.512 ms on the RTX 2080, 0.183 and
  0.252 ms on the RTX 5080.
  The arm opens the context as the device is made, for the caps and the trial
  import below, and lets it go when no session comes; before that it has NVDEC
  answer the caps that only a stream's check asks, so that the check opens
  nothing. A session opens it again on a thread of its own as the session is
  made: 0.09 to 0.3 s, and 479 ms on a host that ran three builds
  (**measured**). The first picture waits for that, on a thread of the
  session's (`reims-vgpu.graphics-video-open`), as an encoder's first frame
  does on its encode thread and a VideoToolbox decoder's on its session's. No
  thread that takes or commits a guest's command buffers waits, and no lock is
  held meanwhile ("While the hardware opens",
  `crates/reims-vgpu/src/graphics/video_host.rs`), so what waits in the guest is
  what waits for that picture. **What it costs**: one opening, where a
  video starts after a minute without one. On an RTX 2080 beside nothing else,
  two boots each way (**measured**, job 130560, with a linger of ten seconds),
  the first picture was then decoded 121 to 155 ms after the app began to make
  its session, against 7 to 10 ms with the context kept open, so 0.11 to 0.15 s
  later. A player's video played 0.13 s later; in one of the two boots 0.26 s,
  nearly half of it before its session was made. No picture was dropped after
  that, and a session made while the context lingered started as before.
  **What it gains** is the time above under a full load: about 1 % in a guest
  on the RTX 2080, and nothing seen on the RTX 5080. Letting it go drops the kept
  decoders, the registrations of guest memory and the imported caches, which a
  later session makes again. A session that an app keeps open but idle, as a
  paused video's in a browser, keeps the context open.
- **NVENC's sessions have a context of their own** (`OnDemand::apart`): a
  picture it never finishes stops no decode ("Waiting for the GPU"). It takes
  199 MiB of the GPU's memory and opened in 78 to 89 ms (**measured** on an RTX
  5080), so it is opened for the first session and let go a minute after the
  last. What NVENC is asked as the device is made is asked on one that goes
  at once.
- **The access unit, in place.** The codec module's decoder parses it where it
  lies, in the host bytes of the guest's bitstream buffer, and hands NVDEC each
  picture's slices, units of the access unit's own bytes. Where they lie in it
  as one run (after start codes, only zeros between them), NVDEC is handed that
  run as it is, with no copy (`nvdec::decoder::one_run`); otherwise the slices
  are gathered into one buffer. NVDEC copies the bitstream within
  `cuvidDecodePicture`, so the guest's buffer is read there alone. A session
  logs at its end how many of its pictures went each way.
- **The picture, by one GPU copy**, `cuMemcpy2D` a plane from the mapped
  surface into the plane at its pitch, its crop's rows alone, waited for
  before the session signals the decode's value. Any pitch is taken, so the
  device asks no layout of the guest.
  - **Into the output's device caches**, where the runtime's device reads
    right what CUDA writes into the memory it exports, which the arm checks
    once, before the first one ("What the exporter reads"). The device makes each
    cache of a surface of two planes (NV12, P010) exportable as it makes its
    memory (at the memory's first use), the others as any buffer, and
    the picture is copied within the GPU into the cache's
    memory, imported once a cache (`src/nvidia/external.rs`) and let go of as the
    cache goes. On a Windows host too, that import is what makes the caches
    exportable (`set_exportable_caches`, at the device's make in reims-vgpu's
    `graphics.rs`); a Windows device whose video is VA-API's, which answers
    neither that nor dma-buf writes there, makes its caches of two planes
    drawn, over Direct3D 11 textures, so no Windows cache off an NVIDIA GPU
    asks for an exported surface.
  - **Into the output's pages**, where its planes lie in pages a device
    reaches in place (the surface's view of the guest's RAM, or a copy block
    of the device's region): their view is registered with CUDA once a
    mapping, as "Zero copy" registers a guest buffer's, and written by DMA.
  - **Into pages of the session's own**, where the check found the device to
    misread its exported memory, or CUDA does not import it: the session's
    staging buffer lies over whole pages of the host's, registered with CUDA
    as a surface's are, which the GPU writes by DMA; the runtime then copies
    the picture from them into the output's caches, as it does a picture the
    CPU staged, and the CPU copies nothing
    (`video_host`'s `Landing::staged_for_hardware`).

  Elsewhere the picture is read back and copied by the CPU. The library counts
  the pictures that landed each way (`video-pictures-landed-surface`,
  `-surface-copied`, `-cache-buffer`, `-pages`, `-staged`, `-by-cpu`), and those
  NVDEC failed (`video-pictures-hardware-failed`), in the counts a report
  carries.
- **A picture that does not land is a decode error.** A picture whose planes
  the session refuses still signals the decode's value, so its command
  buffer completes, failed with Metal's internal error. Where its write into
  the device caches failed (a decode NVDEC failed, before the copies), the
  caches are acquired first (`video_host`'s `Landing::failed_in_caches`).
  Where the work ran past its deadline and may still write, the landing
  first waits for the work it kept, with the imports, to be let go, up to
  `video_host::STALL_HOLD` (10 s), and the process dies past it. A stall of
  the copies into the output's registered pages is held the same way before
  the session signals the failure (`video_host`'s `hold_stalled_landing`).
  No documented call stops the copies, so the death stays
  ([bugs.md](bugs.md), D38). A decode that ran past its deadline before its
  map and copies were made writes NVDEC's own decode surface alone, and a
  read back's copies write the decoder's own staging memory: that work is
  kept as any, writes nothing the landing lent
  (`UnfinishedPicture::writes_lent`), and holds nothing, so the picture fails
  at once and the process lives, up to `device_wait::UNHELD_MOST` (2) such
  works kept at once, past which one is held as before.
  For HEVC
  the guest's video driver's schedule of the picture waits for that verdict
  and fails
  (`kVTVideoDecoderMalfunctionErr`),
  which AppleGVA reports from that frame on, so no frame of the picture
  reaches the guest. AppleGVA's H.264 decoder reports no failure a driver can
  answer, so an H.264 picture that does not land reaches the guest as a
  decoded frame (`guest/bundle/src/RgfxVideoStatus.hpp`, bugs.md D25).
- **A picture NVDEC failed lands as NVDEC left it**, H.264's and HEVC's. The
  device's sessions have their decoders copy such a picture
  (`AnnexBDecoder::copy_failed_pictures`): it lands as any, its command
  buffer completing as any, and the pictures after it decode from it, as a
  Mac's hardware decoders hand a picture they decoded with an error on, with
  no error, and decode on until the next IDR picture (**measured**, a MacBook
  Pro of 2019 under macOS 26.7.1: on 2026-11-16, an H.264 P picture cut to
  half its slice, or with 64 bytes of it changed, and those after it came
  back with status 0, 26.5 to 29.7 dB from the undamaged stream's luma, none
  all zeros; on 2026-11-20, on the UHD 630, an HEVC P picture at 1080p whose
  last slice segment was cut to half, and those after it, came back with
  status 0 and an image each). A failed HEVC command buffer would instead
  end the guest's session: AppleGVA's HEVC path answers
  `kVTVideoDecoderMalfunctionErr` from that picture on. The session counts
  each, and logs the first ones ("a picture the hardware failed landed as it
  left it").
- **Surfaces.** A picture holds its decode surface until it lands; the decoder
  has `AnnexBDecoder::SPARE_PICTURES` (2) beyond its references and the
  picture being decoded, and the session holds no more pictures unlanded than
  that. Pictures land on the session's landing thread, in decode order, while
  the next is decoded: a copy out holds the decoder's handle only for each of
  its calls ("The binding", Threads), so NVDEC decodes the next picture
  meanwhile, while its copies run too (`nvdec::decoder`).

## The decoders

Each codec is the codec module's decoder over an accelerator of ours that
fills `CUVIDPICPARAMS` from what the codec module parsed, as the `vaapi`
module fills libva's buffers (`src/nvidia/nvdec/h264.rs`, `hevc.rs`). ffmpeg's
`nvdec_*.c` are the model for the field mapping, and NVIDIA's own parser
the judge where the two differ; every mapping was confirmed by bit-exact
runs against ffmpeg's software decode ([bugs.md](bugs.md), T16), not by
the model.

- **Output.** 8 bits decode into NV12, 10 into P016, which holds each
  sample in the high bits as P010 does. A picture is mapped
  (`cuvidMapVideoFrame64`) once its decode is done, and copied out of the
  mapped surface by the GPU ("The reims-graphics device", above), or read
  back with two `cuMemcpy2DAsync` on the decoder's own stream into the
  decoder's staging memory, page-locked by `cuMemHostAlloc` (pageable where
  CUDA gives none), for the CPU to copy.
- **A failed decode fails the pictures after it.** NVDEC's status of a
  picture's decode (`cuvidGetDecodeStatus`) is read at its copy, and a
  failed one is bad data (`Error::DecodeFailed`). NVDEC reports a slice
  cut short failed (status 9, `cuvidDecodeStatus_Error_Concealed`). The
  failure is noted (`Failures`, `src/nvidia/decode.rs`). In an HEVC stream
  the decoder's next decode sets the codec module's damaged state, so that
  each picture after it is refused until an IRAP picture; an H.264 stream's
  pictures after it decode on from it, as after any picture that does not
  decode (the codec module's H.264 decoder). A picture of a decoder that
  copies failed pictures (above) is copied instead, its status kept
  (`AnnexBPicture::copied_failed`), and noted as no failure. A
  picture whose copy is never made has its status read by no one: an HEVC
  picture with `pic_output_flag` 0, for one ([bugs.md](bugs.md), D27).
- **H.264.** Slices as Annex B, each after a three-byte start code, with
  `pSliceDataOffsets`; the scaling lists in raster order; the DPB by
  surface index with `FrameIdx` and both fields' order counts.
- **HEVC's range extensions** (the codec module's streams of theirs at
  4:2:0, 4:2:2 and 4:4:4, 8, 10 and 12 bits) decode at their chroma format
  and depth: 4:2:0 into NV12 at 8 bits and P016 deeper, as Main 10's, the 12
  bits at the top of each sample; 4:2:2 at `cudaVideoChromaFormat_422` into
  `cudaVideoSurfaceFormat_NV16` at 8 bits and `P216` deeper, laid out as
  NV12 and P016 with the chroma as tall as the luma, its rows from the
  crop's first (`Mapped::of`); 4:4:4 at `cudaVideoChromaFormat_444` into
  `cudaVideoSurfaceFormat_YUV444` at 8 bits and `YUV444_16Bit` deeper,
  three planes, luma, Cb and Cr, each the picture's size, the second after
  the luma's rows rounded up to even, as the 4:2:0 chroma lies, and the
  third as far after the second (`Mapped::of`). The range extensions'
  fields of `CUVIDHEVCPICPARAMS` take
  the SPS's and PPS's range extensions, the chroma QP offset lists'
  entries among them. A picture of three planes reads back with three
  copies (`AnnexBPicture::read_back`), and is written within the GPU into
  three planes of imported buffers by three
  (`AnnexBPicture::write_4_4_4_into_device`); a write of two planes refuses
  it. VideoToolbox's paravirtual decoders write it so into a scratch of the
  runtime device's, whose kernel then writes the guest's surface's two
  planes (reims-vgpu's `graphics::nvidia` and `graphics::gather`).
- **VP9**, for VideoToolbox's paravirtual decoders alone (`src/nvidia/nvdec/vp9.rs`):
  `CUVIDVP9PICPARAMS` from the codec module's uncompressed header and slots, as ffmpeg's
  `nvdec_vp9.c` fills it: the last, golden and altref frames by surface index (255 in an intra
  frame), their slots in `activeRefIdx` and their sign biases from `refFrameSignBias[1]`, the
  filter in libvpx's numbering, the loop filter's deltas as `int`s in its `unsigned int`s, each
  segment's features as coded with the skip feature's data 0, and `frameTagSize` and
  `offsetToDctParts` the two headers' sizes. The frame goes whole, where it lies in the sample,
  as one slice at its start; NVDEC reads its compressed header and tiles. Profile 0 decodes into
  NV12 and profile 2 at 10 and 12 bits into P016, the samples at the top of their words, on one
  decoder of the stream's format as large as the size its session gives it, or its largest frame
  so far where that is larger, each frame decoded and
  mapped at its own size (`cudaVideoCodec_VP9`, 10). NVDEC reads the segment map of the frame it
  decoded last whatever its size, where VP9 takes another size's as empty: before a frame of
  another size that reads the map, a layer of a video call's stream, the arm decodes a hidden
  intra-only frame of that size, whose map is empty (`src/nvidia/nvdec/vp9/blank.rs`): without
  it 6 of the 60 layers of a stream of 20 samples were libvpx's, and with it all 60, on an
  RTX 2080 and an RTX 3090 (potluck jobs 113046 and 113064, 2026-12-23). The
  smallest layer may also be under the smallest picture NVDEC's caps name, and such a frame is
  refused in a larger decoder too: it is told as that size in macroblocks, its own size in the VP9
  parameters. The caps' entry lists each profile where NVDEC answers VP9 at 8 or 10 bits, and a
  12-bit stream's session is taken where NVDEC's caps of VP9 at 12 bits list it at its size (reims-vgpu's
  `declines_vp9`).
- **HEVC.** The references by surface index with their order counts and
  long-term flags; `RefPicSetStCurrBefore`, `StCurrAfter` and `LtCurr` as
  indices into them, in the order 8.3.2 derives them, which the codec
  module hands on, since NVDEC builds each slice's lists itself; the
  scaling lists in coding (diagonal) order, as dynlink_cuviddec.h says
  ("scaling lists (diag order)"), 32x32's from `matrixId` 0 and 3;
  `NumDeltaPocsOfRefRpsIdx` from the slice header's own predicted set.

- **AV1**, for VideoToolbox's paravirtual decoders alone ([devices.md](devices.md), "AV1 on
  arm64 guests"): `CUVIDAV1PICPARAMS` from the codec module's sequence and frame headers
  (`src/nvidia/nvdec/av1.rs`), ffmpeg's `nvdec_av1.c` the model. A frame's tile data goes in
  one call, each tile's start and end in `pSliceDataOffsets`. The references go by surface:
  `ref_frame_map` and each `ref_frame[i].index` name the surface of the slot they name, 0xff
  for an empty one, for every frame, as ffmpeg fills them; `primary_ref_frame` names the
  surface of the primary reference's slot, not the slot's number. With the slot's number there,
  and `ref_frame[]` left zero on key frames, libnvcuvid faulted (SIGSEGV, and SIGBUS under gdb)
  inside `cuvidDecodePicture` at the first frame (**measured** on the RTX 3090, driver
  620.70.06, 2026-11-27, jobs 77319 and 77356). A frame naming a slot that holds no
  frame is refused before NVDEC sees it (`picture_parameters`). After the fix, every
  `CUVIDPICPARAMS` of our superres stream equalled ffmpeg's byte for byte but for its two
  pointers, call by call under gdb (job 77392). NVDEC decodes into `decodePicIdx`, which
  later frames predict from, and writes the frame with film grain into `CurrPicIdx`, which the
  guest gets: its grain is the specification's, each frame of our grain stream equal to
  libdav1d's (job 77377). On the RTX 3090 (Ampere, driver 620.70.06), the caps answer AV1 at
  4:2:0 from 128x128 up to 8192x8192, at 8 and 10 bits (job 77421), and NVDEC decodes a superres stream's
  inter frames wrongly: of our `aom-superres`, the key frame matched libdav1d's and each of the
  5 inter frames differed, each with status 9 (`cuvidDecodeStatus_Error_Concealed`), and
  ffmpeg's own NVDEC decode gave the same 5 wrong frames (**measured**, 2026-11-27,
  jobs 77377 and 77392; [bugs.md](bugs.md), U36). VideoToolbox's decoders copy no
  failed picture, so each such frame fails to the guest as a decode error.

### Spare decoders for short streams

A decoder a session closes is kept for the next (`nvdec::decoder`), but a page
of short clips has several open at once, and each one more waits for
`cuvidCreateDecoder` before its first picture. So the second of two like
requests for a small H.264 or HEVC decoder within a second, at most one kept
decoder being left for a third, has a worker make up to four spares
(`src/nvidia/nvdec/decoder/reserve.rs`): the first two of the size asked, the
others of a larger one asked in the last 30 s, which serves both. A spare has at
most 8 MiB of decode surfaces. It counts against the kept decoders' 512 MiB,
goes before any of them, and goes with the GPU's idle context as they do.
Four of them, of 400x272 to 960x544, took 15 to 56 MiB of an RTX 2080's memory
in all (**measured**), which had all of it back once they went.

**Measured** with 25 decoders of each kind, one after the other, with a test's
own build of the library, H.264 and HEVC at 640x368:

| | RTX 2080 | RTX 5080 Laptop GPU, its host busy |
|---|---|---|
| a decoder made, the GPU idle before it | 14 to 15 ms | 60 to 142 ms (20 to 36 at best) |
| a decoder made beside a film's decode | 14 ms | 28 to 30 ms |
| a kept one taken | 0.02 ms | 0.03 ms |
| a stream's first picture, its decoder made | 21 to 27 ms | 29 to 46 ms |
| a stream's first picture, on a kept one | 8 to 10 ms | 7 to 8 ms |

(Medians.) On the RTX 2080 a film's decode does not wait for a decoder made
beside it: its calls took 6.6 ms at 1080p and 25.0 ms at 4K beside one, against
6.5 and 24.7 ms. NVDEC makes one decoder at a time, though: one asked for 2 ms
after another was begun took 23 ms there, not 15. So a stream no kept decoder
serves can wait for one spare. On Windows, not measured by us, the change's
author had the longest decode command of a page of clips go from 33.2 ms to
1.9 ms on an RTX 5080.

### On a full GPU

CUDA and NVDEC take the GPU's own memory or answer `CUDA_ERROR_OUT_OF_MEMORY`.
The Vulkan device beside them goes on in the host's memory where the GPU's is
full, so an app in the guest can fill the GPU and run on, slower, while no
decoder can be made. One failed picture ends VideoToolbox's HEVC session in an
x86-64 guest: AppleGVA answers every later frame of it with
`kVTVideoDecoderMalfunctionErr`. So a decoder, and CUDA's context as it opens
again, are waited for (`crates/reims-vgpu-video/src/nvidia/room.rs`):

1. The kept decoders on that GPU are destroyed.
2. The graphics device gives back what it can do without: the surfaces' images
   that no texture references, and what metal2vulkan's runtime was given back
   and has yet to free (`GraphicsDecoder::gives_back_memory`). It is asked again
   before each try, 10 ms apart at first and 160 ms at most.
3. After 250 ms a decoder without its two spare surfaces is taken too. Its
   pictures are the same; a decode then waits until an earlier picture has
   landed where no surface is free. For a 4K 10-bit stream each surface is
   24 MiB.
4. After 2 s the picture fails. For the next 10 s such a request is not waited
   for: memory is given back and it is asked for once more, without the spare
   surfaces too. So a player that asks again at each picture doesn't hold up the
   guest's other work at each.

Its make is the one call that needs the wait: a decoder takes its memory as it
is made, and none as its pictures decode, are mapped and land. One of a 4K
10-bit HEVC stream, of 8 surfaces, took 263 MiB of an RTX 2080's, and the
card's free memory stayed the same through the two streams of 8 pictures it
then decoded (**measured**, with `cuMemGetInfo` on a card nothing else used).

NVENC's calls that take memory wait the same way (`nvenc/in_room.rs`): a
session's open, its configuration, its input and bitstream buffers, a
registration or a mapping of the memory the GPU copies frames into, an input
buffer's lock, a picture and new settings. Each try of a session is a whole new
one, and a late session is destroyed before the one made in its place, so that
its memory is there for it. NVENC gives the same answer,
`NV_ENC_ERR_OUT_OF_MEMORY`, where the host has as many encode sessions as the
driver allows, so a session waits for another's end too. Once the wait ran out:

- A session not made fails its frame, and the next frame asks again.
- New settings refused fail their frame, and the next frame makes a session of
  them.
- A registration or a mapping refused has the session's frames uploaded by the
  CPU from there on, none lost.
- A picture or a lock refused fails that frame.

A frame that fails has no access unit, and the guest is told so. The memory the
GPU copies frames into is the Vulkan device's own: where it, or CUDA's import of
it, is refused, the frames are uploaded by the CPU, with no wait.

Each wait is logged at `warn`, with the decoder's size, its surfaces' memory, or
the session's, the GPU's free memory (`cuMemGetInfo`) and what the runtime
holds. The tests refuse
the memory themselves (`nvidia::refused`), as no test fills a GPU.

### Concealment

A frame lost from an H.264 stream whose SPS allows no gap in
`frame_num` is stood in for, so that the frames predicting from it
decode, as on VA-API.
NVDEC's surfaces are written by a decode alone, so `NvdecH264::conceal`
gives the last reference's own surface under a picture of its own
(`Picture::stand_in`, `nvdec/decoder.rs`), held until both go. How the
DPB names it follows NVIDIA's parser, measured on 2026-10-24:
- **NVIDIA's parser**, fed a stream through `cuvidParseVideoData` by a
  scratch program that printed each `CUVIDPICPARAMS`'s DPB and decoded
  nothing, was given `crates/reims-vgpu-video/tools/h264-check.sh`'s
  drop20-ref1 and a four-reference drop20-ref4 (x264 `--ref 4`, frame 20
  of 60 left out, made by `h264-craft --drop 20`). With four references it
  named the lost frame `not_existing` 1, `PicIdx` -1, `FrameIdx` 4, beside
  the frames before it. With one, it kept the last reference's surface,
  `FrameIdx` 3, and named no lost frame.
- **One surface named twice fails.** With the stand-in beside its source
  in the DPB (drop20-ref4, frames 20 to 22), NVDEC reported each of those
  pictures failed, status 9 (`cuvidDecodeStatus_Error_Concealed`), and the
  first picture without the two (frame 23) decoded.
- **So a stand-in whose surface another entry names goes as
  `not_existing`, `PicIdx` -1** (`dpb_entries`, `nvdec/h264.rs`), and one
  whose surface no other entry names keeps it. Then drop20-ref1 decoded
  59 of 59 frames, the 50 the loss does not reach equal to the source's
  ffmpeg decode, and drop20-ref4 59 of 59 with no failure, (**measured**,
  2026-10-24). The concealed frames came to a
  luma PSNR of 21.3 to 26.3 dB against the source for drop20-ref1, which
  is a copy of the last reference as VA-API's, and 27.7 to 30.0 dB for
  drop20-ref4.

### What it refuses

- What the codec module refuses (interlaced H.264, and in HEVC's range
  extensions monochrome, depths past 12 bits and the rest of
  [vaapi.md](vaapi.md), "What it refuses"), as unsupported.
- An HEVC range extensions stream, as unsupported, where the decoder's
  caller lands Main and Main 10 pictures alone ("HEVC range extensions: its
  caller lands Main and Main 10 pictures alone"), as a host video session's
  decoders do; VideoToolbox's paravirtual decoders land them
  (`AnnexBDecoder::lands_range_extensions`).
- A stream of a chroma format and depth NVDEC's caps do not list, or not
  into the output the decoder makes of it, as unsupported, at the
  decoder's make: the RTX 3090 lists no HEVC 4:2:2 decode (`nvidia-probe`,
  2026-11-22), and a VideoToolbox session of such a stream is refused at
  its start ([devices.md](devices.md)).
- A stream past NVDEC's sizes, as unsupported, or under them, as too small
  (`Error::TooSmall`), but for a VP9 frame of a stream whose session is
  larger, which decodes. The device's caps give the guest NVDEC's own sizes
  ([bugs.md](bugs.md), D14).
- A VP9 inter frame whose references lie in an earlier decoder's surfaces,
  as a picture's error: NVDEC names references by their surfaces, and a
  frame larger on a side than the decoder makes a new one, so an inter
  frame larger than the size the session gives the stream
  (`AnnexBDecoder::make_room_for`) and every frame before it does not
  decode, nor do the frames after it until an intra frame fills the slots.
  A frame of another size within the decoder's decodes: a resize between
  key frames, and the larger spatial layers of a video call's stream, whose
  first frame is its smallest. VP9 past profile 0
  and profile 2 at 10 and 12 bits, 4:2:0 (profiles 1 and 3), as
  unsupported, at the decoder's configure, before NVDEC sees a frame; the
  arm's `dsta` refuses such a stream at its start
  ([devices.md](devices.md), "VP9's profiles 1 and 3 on arm64 guests").
- An HEVC picture with more than 8 pictures in one of its current
  reference sets, as unsupported: `CUVIDHEVCPICPARAMS` holds 8 a set
  (`current_set`, `src/nvidia/nvdec/hevc.rs`, "NVDEC takes 8"). The caps answer 8 current references
  in all, which every picture decodes with.

## The encoder

`NvencEncoder` (`src/nvidia/nvenc/encoder.rs`) is an NVENC session in NVENC's
synchronous mode, the only one on Linux: raw frames in, 4:2:0 in NV12 or P010,
and HEVC's 4:4:4, where NVENC takes it (`NV_ENC_CAPS_SUPPORT_YUV444_ENCODE`),
in a plane each of luma, Cb and Cr; H.264 or HEVC access units out, each
frame's before the next frame goes in.

- **Pictures in and out.** Each frame is copied into the session's one NVENC
  input buffer (`encode`), or read where another API's GPU wrote it, in
  memory CUDA imported (`encode_device`, a `DeviceFrame`): registered with the session
  at its pitch on its first frame (`nvEncRegisterResource`, a CUDA device
  pointer), mapped for each frame (`nvEncMapInputResource`) and unmapped
  once its output is locked, and unregistered as the session goes. The
  session holds the import, and the import the exporter's buffer
  (`ImportedBuffer::holding`), until it is destroyed: a late session's once
  NVENC is done with it, however long ago its encoder went.
  A 4:4:4 frame comes with its Cb and Cr interleaved, as macOS has them, and
  the copy, or the other API's GPU, parts them.
  Each is encoded with `frameIdx` counting from 0 in submission order, and
  its one bitstream buffer is locked, and read, before the next. Nothing
  here has NVENC hold a frame back (no B pictures of its own, no lookahead),
  so `NV_ENC_ERR_NEED_MORE_INPUT`, its answer then, is an error, and a
  session ends with no frame in flight, without an end-of-stream picture.
- **Configuration.** The preset asked (P1 to P7) and its tuning, then:
  lookahead off (below); `frameIntervalP` 1; NVENC decides each picture's
  type (`enablePTD`) by its GOP length, and an IDR picture is forced where
  the caller asks for one.
  Frames in coding order (`EncodeParams::coding_order`, each at its place,
  its `frameIdx`) turn NVENC's decision off: the session plans each picture
  as the VA crate's encoder does (`CodingOrder`, [vaapi.md](vaapi.md),
  "Shape"), and sets its type, its order count (`displayPOCSyntax`, twice
  the place for H.264) and whether it is a reference (`refPicFlag`), with
  `frameIntervalP` 2 where the profile has B slices, whose pictures are
  never references. H.264 Baseline is coded at POC type 2, whose order
  counts follow the coding order ([bugs.md](bugs.md), B103).
  NVENC writes its own parameter sets, before each IDR picture, and slice
  headers, and keeps its own references. The VBV holds the time asked at
  the peak rate; the VUI's colour and range are the caller's.
- **Its waits are bounded.** A bitstream buffer's lock, which waits for
  the picture, is made on a thread of the session's own and waited for
  until the deadline ("Waiting for the GPU"; [bugs.md](bugs.md), U19).
- **Lookahead is off.** With P6 and P7 at high quality, which turn it on,
  after `NV_ENC_SUCCESS` only the oldest pending output locked; the next
  lock gave `NV_ENC_ERR_INVALID_PARAM`, and frames were lost even after the
  end-of-stream picture ([bugs.md](bugs.md), U6 and D12).

## Zero copy

A picture is copied by the GPU straight into memory the host's device
reaches in place, and the CPU copies nothing (`src/nvidia/zero_copy.rs`). The host
lends the memory as a view of its pages, contiguous in its address space:
reims-vgpu's view of a surface over the guest's RAM. The view's whole pages
are registered with CUDA once per mapping, `cuMemHostRegister_v2` with
`CU_MEMHOSTREGISTER_PORTABLE`, which pins them for every context, and the
registration is kept by the mapping's identity in core's `DeviceImports`,
process-wide, since a range is registered once in a process whichever GPU
registered it: at most 96, the one used longest ago dropped first. It is
unregistered, with its GPU's context pushed, when the mapping goes, before
the hold that keeps the view mapped is let go.

CUDA takes any pitch, so every layout is written by the GPU, and no
dma-buf is made, so udmabuf's limits do not bear on it. What declines, the
picture then read back and copied by the CPU with the reason logged once a
session: a registration CUDA refuses, a copy that fails, or a driver
without `cuMemHostRegister_v2`.

A picture lands in the GPU's own memory through `src/nvidia/external.rs`: a Vulkan
buffer whose memory its device exported as an opaque file descriptor,
imported with `cuImportExternalMemory` on the CUDA device of the same GPU
(CUDA refuses another's) and mapped, so that the copy is within the GPU.
The mapping starts at the allocation's first byte and the buffer's address
is its offset into the mapping: CUDA maps a buffer of a dedicated
allocation's import only from offset 0 (measured on an RTX 2080 and an
RTX 3090, the module's docs), so a buffer at any offset of any allocation
maps. The import is freed as the `ImportedBuffer` drops, and the exporter's
buffer must outlive it.

### What the exporter reads

On NVIDIA's Linux driver 580 the memory a Vulkan device exports as an opaque
file descriptor is compressed: CUDA's copy from other device memory stores each
256-byte block that compresses compressed, and a linear image over the memory
reads the stored bytes as texels. CUDA reads its own bytes back, and a copy
from host memory reads right through Vulkan too (**measured** at 580.196.07 on
an RTX 4060 Laptop GPU by a user, metal2vulkan's pull request 127). A decoded
picture then shows runs of 256 bytes of green or black wherever it is smooth.
Pictures in a bug report from an RTX 5060 Laptop GPU at 580.178.04 are damaged
so (**measured** in its screenshots: the damage repeats every 256 bytes of a
tile's rows, and lies in the smooth parts); that the cause there is the same is
inferred. The drivers tried here read every byte right (**measured** on an RTX
2080 at 620.85.02 and an RTX 5080 Laptop GPU).

Nothing CUDA or Vulkan answers says whether a driver does this, so the arm asks
the memory, once a device, before the first cache the video may write is made
(`reims-vgpu`'s `graphics::nvidia::landing_check`): as the device is made, or, on
one made to load a snapshot, once the load has the guest's memory. Of a 512x512
NV12 picture, a HEIC image's tile, and the first rows of a 4K P010 one, it makes
a surface and an exportable buffer as the caches make theirs, has CUDA write
known bytes into both by the copy a picture lands by, from CUDA's own device
memory (`copy_and_read_back`), and reads them by a copy out of the surface's
images, a copy out of the buffer, and CUDA. The bytes are of four kinds: one
value, blocks of one value, a slow gradient, and noise.

| what read wrong | where pictures land |
|---|---|
| nothing | in the caches' surfaces |
| the images alone, or the device makes no surface | in the caches' buffers, which the runtime copies into the guest's textures; no cache takes a surface |
| the buffer or CUDA's own read, or the check did not run | in pages of the session's own, and from there into the caches; CUDA is given no memory of the device's, so NVENC's frames and the 4:4:4 pictures of an arm64 guest go through the CPU |

The answer is one line in the log, with the driver's version, which a VM's log
has with its logs off too (reims-ctl's `LOGS_OFF`). Where a read was wrong it is
a warning, with the first wrong word, what was expected and got there, and how
many were wrong, and counted (`video-export-image-misread`,
`video-export-buffer-misread`).

What each way costs, in ms from a picture's decode to its landing, one picture
at a time (**measured**, `time_each_way_a_picture_lands` in a release build,
December 2026: the medians of 100 pictures in two rounds, the card held alone,
the hosts at other work; the RTX 2080 is on a Thunderbolt link):

| | in the surfaces | in the buffers | through host pages | read back, by the CPU |
|---|---|---|---|---|
| RTX 2080, 1080p NV12 | 1.5 to 1.9 | 1.5 to 1.9 | 5.2 to 5.3 | 5.4 |
| RTX 2080, 4K NV12 | 4.8 to 5.6 | 4.8 to 5.0 | 16.5 | 17.7 |
| RTX 2080, 4K P010 | 5.5 to 6.5 | 5.5 | 26.0 | 28.0 |
| RTX 5080 Laptop GPU, 1080p NV12 | 1.4 to 1.5 | 1.2 to 2.1 | 5.4 to 6.6 | 6.3 to 12.7 |
| RTX 5080 Laptop GPU, 4K NV12 | 5.6 to 6.0 | 5.6 to 6.3 | 13.7 to 16.1 | 21.3 to 25.7 |
| RTX 5080 Laptop GPU, 4K P010 | 6.1 to 6.5 | 6.4 to 7.2 | 15.8 to 17.2 | 26.0 to 32.3 |

The check takes 15 to 50 ms, and 30 to 140 the first time in a process, before
the device is there for the guest.

## Waiting for the GPU

Every wait of the module's on the GPU is bounded by core's `DEVICE_WAIT`,
5 s ([core.md](core.md), "Bounded waits"), asked after every 100 µs for its
first 50 ms and every millisecond after (`src/nvidia/wait.rs`):

- a picture's decode, with `cuvidGetDecodeStatus` until it is no longer
  `cuvidDecodeStatus_InProgress`, in place of `cuvidMapVideoFrame64`'s own
  wait;
- its map and copies, with `cuStreamQuery` of the decoder's own stream, in
  place of `cuMemcpy2D`, which returns once its copy is done; copies into
  pageable staging memory, which return only once copied, are made on the
  decoder's call thread, then the stream is asked;
- an encode, with the waiting `nvEncLockBitstream` made on the session's
  call thread and its answer waited for (`src/nvidia/nvenc/locks.rs`, which says
  why `doNotWait` does not serve).

On Windows a short HEVC copy can finish before the first poll wakes.
For NV12 or P010 through the area of a padded 1080p picture, the decoder
asks CUDA to wake it after the copies with [`cuLaunchHostFunc`](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html).
The callback only signals a waiter. It makes no CUDA calls. The driver
can omit it on a context error, so the waiter allows one millisecond
within the same frame deadline, then goes on polling. The stream query
still decides completion. The decoder polls directly where the driver
lacks the entry point, the enqueue fails, or the copies are pageable.

A contributor measured it on one Windows PC with an RTX 5080: the first
sleep for 100 µs typically took 520 µs, and in eight pairs of hardware
VideoToolbox runs, the median change at 1920×1080 HEVC Main was 70% more
frames per second and 13% fewer host process cycles per frame. That test
hashes the first pass and reads back the last timed frame as well. The 4K
results varied, and a short H.264 stream used more cycles per frame, so both keep the original poll. We have no Windows PC
with an NVIDIA card, so we have not run it there ourselves: our tests call
the entry point on Linux alone, on an RTX 2080. What the wake can cost at
worst is read from the code: where it never comes, a picture waits up to a
millisecond more, and one that is not done is never handed on, as the
stream query alone says so.

Past the deadline, that picture fails as a malfunction
(`Error::Stalled`), and each later call on the decoder or encoder fails at
once the same way. NVDEC's and NVENC's handles are kept until the GPU is
done with the work, and destroyed then; a call on a call thread that has
not returned is left to return there, and nothing it holds is used,
unmapped, freed or destroyed until it has. Once the GPU is found done with
a decoder's late work, the session makes another decoder at the stream's
next picture that may start afresh: H.264's IDR picture, HEVC's IRAP
picture, VP9's key frame, AV1's shown key frame (`Accelerator::renew`,
`src/codec`), and until then each picture fails as above. An encoder's next
frame is coded by another session on another context, as an IDR picture,
whether or not NVENC is done with the late one (`NvencEncoder::renew`).

**A picture that is never finished** keeps more than its own session. In a
user's report (an RTX 4090, driver 595.112, a 3840x2160 encode, U49) no session's
first picture was ever done, and minutes later a free of device memory and the
end of an import stood on the same context, and then every decode (**read**
from its log). So past an encode's deadline its CUDA context counts as stuck
until the lock returns (`cuda.rs`, `Late`):

- no call of the module's enters it any more (`Gpu::push` fails): what was to
  be freed on it is left there, with what owns it, and another session on it is
  destroyed once the lock returned, if it does (`nvenc.rs`, `Beside`);
- the next use of its `OnDemand` opens another context beside it, and each
  session on the stuck one is made again there at its next frame;
- with a second context stuck too none is opened, and each later encode fails
  at once, so that what a hung encoder keeps of the GPU's memory is bounded.
  The guest's video caps then list no encoder (`drop_encodes`,
  `crates/reims-vgpu/src/graphics.rs`), and macOS encodes in software in each
  process that reads them from then on, until the VM restarts;
- the process's exit does not wait for the call (`Calls::answer_by`, the exit
  gate's `Waiver`), and the host ends it beside no destructor.

Above the module, an encode session whose thread is at one frame for 11 s is
lost, whatever it waits for (`ENCODE_WAIT` and `AWAKE`,
`crates/reims-vgpu/src/graphics/video_host/encode.rs`): its frames fail, and
nothing waits for the thread.

## Tests

- **Unit tests**, on any host (`cargo nextest run -p
  reims-vgpu-video -E 'test(/^nvidia::/)'`), with no driver: the binding's bit-fields and
  statuses, the slices' runs and the copies' rows, the failures, the waits
  and their call threads, NVENC's configuration and its buffers' locks, and
  HEVC's current sets.
- **On the NVIDIA host**, the ignored tests (`cargo nextest run -p
  reims-vgpu-video --run-ignored only -E 'test(/^nvidia::/)'`):
  - `capabilities_are_asked_once_a_codec_chroma_format_and_bit_depth`
    (`src/nvidia/nvdec.rs`): NVDEC's capabilities kept from the first ask,
    which the device's arm makes as it opens, for its sessions' decoders;
  - `layouts_match_nvidia_headers` (`src/nvidia/layout.rs`): the binding against
    ffnvcodec-headers 13.1.15.0 in `/usr/include/ffnvcodec`, or in the
    directory `CPATH` names, built with the host's C compiler ("The binding");
  - `access_units_decode_in_place_and_land_by_the_gpu_as_they_read_back`
    (`src/nvidia/annex_b/tests.rs`): whole access units decoded in place, each
    picture written by the GPU equal to its read back;
  - `a_decode_reaches_nvdec_while_the_picture_before_it_is_copied` and
    `a_decoder_maps_one_picture_at_a_time` (`src/nvidia/annex_b/tests.rs`): a
    picture's decode returns while the picture before it is mapped and its
    copies run, into another surface, and no more than one picture of a
    decoder is mapped at once ("The binding", Threads);
  - `a_burst_of_leased_decoders_takes_spares_with_identical_pixels`
    (`src/nvidia/annex_b/tests.rs`): two like streams have spares made, and the
    next one takes one and decodes to the same pictures;
  - `libvpx_streams_decode_to_libvpx_frames` and
    `a_stream_that_starts_after_its_key_frame_decodes_from_the_key_frame`
    (`src/nvidia/annex_b/vp9_tests.rs`): the codec module's two libvpx
    streams, every frame equal to vpxdec's MD5, each frame sent in place,
    the hidden ones too (an RTX 3090, potluck job 77353, 2026-11-27);
    `a_12_bit_profile_2_stream_decodes_to_libvpx_frames`, its stream of
    profile 2 at 12 bits likewise, into P016; and
    `a_stream_whose_inter_frames_change_size_decodes_to_libvpx_frames`, its
    stream whose inter frames change its size, every frame at its own size
    (an RTX 3090, potluck job 79818, 2026-12-02);
    `a_stream_of_spatial_layers_decodes_to_libvpx_frames`, its stream of
    three spatial layers, each sample's largest;
  - `what_each_lock_returns` and
    `a_lock_past_its_deadline_stalls_the_session_until_nvenc_is_done`
    (`src/nvidia/nvenc/encoder.rs`): NVENC's locks ([bugs.md](bugs.md), U19);
    `a_late_frames_device_memory_is_held_until_nvenc_is_done`, the memory a
    late frame is read from;
    `a_4k_session_that_codes_in_place_finishes_every_frame`, which only a GPU
    with several encoders can fail ([bugs.md](bugs.md), U49).
- **reims-vgpu's NVDEC arm**, on the NVIDIA host
  (`crates/reims-vgpu/src/graphics/nvidia/tests.rs`, ignored):
  `a_picture_lands_in_an_imported_rt_cache_as_it_reads_back`, a picture
  copied within the GPU into a device cache CUDA imported, read through the
  runtime as NVDEC's own read back of it;
  `each_way_a_picture_lands_reads_as_nvdecs_read_back` (`tests/landing.rs`),
  the pictures of a session, H.264, HEVC at 8 and 10 bits, a HEIC tile's size
  and 4K, landed each way "What the exporter reads" has, the answer forced;
  `the_check_finds_the_tested_drivers_reads_right`; and
  `an_encode_first_processs_waits_run_on_the_arms_runtime`, an encode made
  before any decode waiting on the runtime the arm opened with, which the open
  hands the module (`use_runtime`).

The module has no conformance suite of its own: the `vaapi` module's
([backends.md](backends.md), "The conformance suite").

## Limits

- NVDEC fails valid decodes in every process while one of our VMs boots on
  its GPU, under contended atomics in imported host memory
  ([bugs.md](bugs.md), B37, U21).
- A truncated slice is found by NVDEC's status, but not in a picture whose
  copy is never made ([bugs.md](bugs.md), D27).
- NVENC runs without lookahead ([bugs.md](bugs.md), D12).
- The smallest frames are NVDEC's and NVENC's own ([bugs.md](bugs.md),
  D14).
- NVDEC and NVENC on Windows hosts are not measured on a lab card
  ([bugs.md](bugs.md), T19).
