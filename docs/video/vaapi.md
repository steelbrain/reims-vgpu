# VA-API

`crates/reims-vgpu-video`'s `vaapi` module: the host's H.264 and HEVC
decoders and encoders through libva, with no FFmpeg, GStreamer or other codec layer in
between, and the reims-graphics device's video arm over them
([devices.md](devices.md)). This doc says what the module does, what the
drivers answer, and how the decoders and encoders are tested. Every
measured fact names its run: what, how, where and when.

The AMD runs were made on one Linux host with two GPUs on radeonsi (Mesa
26.2.4 unless said), "the AMD GPUs" in the section names: an RX 7900 XTX
(Navi 31, `renderD128`) and a Radeon 780M (Phoenix, `renderD129`). The
Intel runs were made on the Iris Xe of an i9-13900H on iHD. Paths are
`crates/reims-vgpu-video`'s unless they name another.

## What is here

| what | where |
|---|---|
| H.264 syntax and the decoding process above the slice data: NAL units, `avcC`, SPS/PPS/scaling lists, slice headers, order counts, the DPB's marking, lists and bumping. Plain Rust on every host, behind an `Accelerator` trait | `src/codec/h264.rs`, `src/codec/h264/`; the bumping process HEVC shares, `src/codec/dpb.rs` |
| HEVC syntax and the decoding process above the slice data: NAL units, `hvcC`, VPS/SPS/PPS, scaling lists, short- and long-term sets, slice segment headers, order counts, the DPB, lists and bumping. Plain Rust, behind its own `Accelerator` trait | `src/codec/hevc.rs`, `src/codec/hevc/` |
| AV1 syntax and the decoding process above the tile data: OBUs, `av1C`, the sequence and frame headers, tile groups, the eight reference slots and the frames each temporal unit shows. Plain Rust, behind its own `Accelerator` trait | `src/codec/av1.rs`, `src/codec/av1/` |
| The encoders' portable half: settings, GOP, parameter sets, slice headers, configuration records and rate control | `src/codec/encode.rs`, `src/codec/encode/` ("The encoders") |
| libva's binding, written by hand for the subset used | `src/vaapi/va/ffi.rs`, and video processing's `src/vaapi/va/vpp_ffi.rs`, each checked against the headers by its test (`src/c_layout.rs`) |
| libva and libva-drm, loaded at run time, and a wrapper of each function the binding calls | `src/vaapi/va/libva.rs`, over `src/dl.rs` |
| A display on a render node, its capabilities, configs and contexts | `src/vaapi/va/display.rs`, `src/vaapi/va/caps.rs` |
| The display's call thread and gate ("The display's calls") | `src/vaapi/va/calls.rs` |
| VA buffers and a picture's begin, render and end | `src/vaapi/va/buffer.rs` |
| The H.264 accelerator and `H264Decoder` | `src/vaapi/va/h264.rs` |
| The HEVC accelerator and `HevcDecoder` | `src/vaapi/va/hevc.rs` |
| The AV1 accelerator and `Av1Decoder`, for VideoToolbox's decoders alone ([devices.md](devices.md), "AV1 on arm64 guests") | `src/vaapi/va/av1.rs`, its binding `src/vaapi/va/ffi/av1.rs` |
| NV12 and P010 surface pools, a frame on one, and the ways back into caller planes | `src/vaapi/va/surface.rs`, `src/vaapi/va/frame.rs`, `src/vaapi/va/readback.rs`, `src/vaapi/va/host_memory.rs` |
| Whether the driver decodes HEVC Main 10 right at every size, checked on it | `src/vaapi/va/main10_check.rs` |
| What the driver's video processing writes into an imported surface, tried at each display's open ("The import check") | `src/vaapi/va/import_check.rs` |
| A frame written in place into a caller's pages ("Zero copy"), and the wait for a run's writes outside the driver's lock | `src/vaapi/va/zero_copy.rs`, `src/vaapi/va/fence.rs` |
| The bounded waits ("Waiting for the GPU"), and their tests on a held GPU | `src/vaapi/va/wait.rs`, `src/vaapi/va/wait/`, `src/vaapi/va/spin.rs` |
| The encoders: `VideoEncoder` and its accelerator | `src/vaapi/va/encoder.rs`, `src/vaapi/va/encoder/`, `src/vaapi/va/ffi/encode.rs` |
| The reims-graphics device's decode on VA-API: each picture written in place by the driver's video processing, copied by the runtime device's GPU, or copied by the CPU ("The reims-graphics device") | reims-vgpu's `src/graphics/vaapi.rs`, `src/graphics/vaapi/rt_windows.rs`, `src/graphics/video_host.rs` |
| `vaapi-probe`, which stands in for `vainfo` | `examples/vaapi-probe.rs` |
| H.264's hardware check and its tools | `tools/h264-check.sh`, `examples/h264-framemd5/`, `examples/h264-info.rs`, `examples/h264-poc1.rs`, `examples/h264-craft.rs` |
| HEVC's hardware check and its tools | `tools/hevc-check.sh`, `examples/hevc-framemd5.rs`, `examples/hevc-info.rs`, `examples/hevc-cut.rs`, `examples/hevc-craft.rs` |
| The encoders' tool | `examples/vaapi-encode/` |

`src/vaapi.rs` and `src/vaapi/` are Linux's and Windows's (lib.rs picks them
with `cfg`). Every `unsafe` block of the module is there, each with its
reason. The library links no libva: it loads it when its first display
opens ("Loading libva"). Windows makes no dma-buf, so there the pieces built
on them are left out (`cfg(unix)`): a surface's export, decodes into targets
over memory of ours, the import check (`Display::import_writes` finds no
import), and the staged and mapped copies back. Its frames come back through
`vaGetImage`, and its tests that need dma-bufs are Linux's.

On Windows a pool's surfaces are Direct3D 12 textures of ours
(`src/vaapi/va/d3d12.rs`): each made on the display's adapter, NV12 or
P010, and handed to the driver as its resource
(`VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE`), so that the plane draws
(`src/vaapi/va/d3d11.rs`), which wrap the same resource, read what decodes
into it (`Frame::texture`). Direct3D 12 makes one device a process and
adapter, so the driver's, the draws' and the pools' are one. No pool texture
is shared by an NT handle: an open of one on the device that made it adds a
charge to the process's GPU memory counters that never comes down, though
available memory, the commit charge and DXGI's usage did not move with it
([bugs.md](bugs.md), U34). A display whose
driver lists no such memory type for its H.264 or HEVC decodes' surfaces is
refused at its open, as one is where libva does not load. `vaon12`'s own
surfaces cannot be read so, and their export fails (UHD 630, Mesa 26.2.7).
Where the adapter's device makes no texture or the driver takes none, the
pool's surfaces are the driver's own, and why is logged at info once a
process. The
Direct3D 12 binding is written by hand: `d3d12.dll` and `dxgi.dll` loaded
as libva is, each COM method called through its vtable.

### Loading libva

The binding's 37 functions come from `dlopen` and `dlsym`, on Windows from
`LoadLibraryExW` and `GetProcAddress` (`src/dl.rs`), as the
nvidia crate loads NVIDIA's libraries, so a QEMU built with the library
starts on a host without libva.
- Each function has a wrapper of the same name and signature, which
  `ffi` and `ffi::encode` re-export, so no call site names the loaded
  table.
- `Display::open` loads `libva.so.2` and `libva-drm.so.2` first, once for
  the process, and keeps the answer. A host without them gets
  `Error::Load` from every open, with the loader's reason: "cannot load
  libva.so.2: ...". The graphics device's VA-API arm then declines, its
  line at info saying why, and the device's video goes to the next arm
  ([devices.md](devices.md), "Which hardware").
- On Windows `Display::open_adapter` loads `libva.dll` and
  `libva_win32.dll` instead (`LoadLibraryW`, so the program's own folder
  first, then the system's and `PATH`), and opens the display with
  `vaGetDisplayWin32` on the DXGI adapter whose LUID Vulkan answers for
  the runtime device (reims-vgpu-vulkan's `rt_platform::HostGpu`).
  libva-win32 loads the driver the adapter's registry names, else
  `vaon12`, Mesa's driver on Direct3D 12, which MSYS2's libva looks for
  beside its own DLL. reims-ctl's install (`scripts/install-ctl.sh`)
  copies the three DLLs beside QEMU.
- Every other libva call needs a display that `open` made, so no wrapper
  runs before a load that succeeded. The libraries are never unloaded,
  since libva loads the driver, whose threads and state outlive a display.

### Asking the driver once

A display keeps the driver's first answer to every query a session makes:
the profiles, each one's entrypoints, every pair's config attributes and
surface attributes, and the image formats (`src/vaapi/va/caps.rs`, `Answers`).
`Display::open` asks them all on the thread that opens it
(`Display::prime`), for every pair the driver lists and for the union of
the attributes the decoders and the encoders ask (`ASKED_ATTRIBUTES`). A
session, on a thread of its own, then reads the opening thread's answers
and asks the driver nothing. A query that failed is not kept, and is asked
again where it is next needed.

That is for NVIDIA's VA-API driver, which answers some of them on the
opening thread alone ([bugs.md](bugs.md), U5). A probe on libva (not in
this repository) asked everything the crate asks on the opening thread and
on a second one, and made an H.264 session's config, surfaces and context
on the second:
- libva-nvidia-driver 0.0.18 on an RTX 5080 Laptop GPU (2026-10-24): 38
  answers differ, all of them `VAConfigAttribMaxPictureWidth` and `Height`
  (8192, 4096, 4080, 2048 and 32768x16384 on the opening thread; 0 on the
  second), on each of the 19 pairs that have them. The profiles, the
  entrypoints, the other 16 attributes, the surface attributes and the
  image formats are the same on both threads, and the session's objects
  are made on the second;
- radeonsi on both AMD GPUs (2026-10-24): no answer differs.

## The AMD drivers

Run 2026-10-24 on the AMD host (CachyOS, kernel 7.2.9-1-cachyos), with
`cargo run --example vaapi-probe -- /dev/dri/renderD128
/dev/dri/renderD129`. libva 2.24.1 (`pacman -Q`), VA-API 1.24 (the
driver's answer to `vaInitialize`).

| node | PCI | vendor string |
|---|---|---|
| `renderD128` | 1002:744c | Mesa Gallium driver 26.2.4-arch3.1 for AMD Radeon RX 7900 XTX (radeonsi, navi31, ACO, DRM 3.64, 7.2.9-1-cachyos) |
| `renderD129` | 1002:15bf | Mesa Gallium driver 26.2.4-arch3.1 for AMD Radeon 780M Graphics (radeonsi, phoenix, ACO, DRM 3.64, 7.2.9-1-cachyos) |

Both report the same for the codecs the crate drives:

| codec | decode (VLD) | encode (EncSlice) | max size |
|---|---|---|---|
| H.264 | ConstrainedBaseline, Main, High: YUV420, NV12 | the same three | 4096x4096 |
| HEVC | Main, Main10: YUV420, YUV420_10, NV12/P010 | Main, Main10 | 8192x4352 |

- Not offered: H.264 High10, 4:2:2 or 4:4:4; HEVC 4:2:2, 4:4:4, 12-bit or
  SCC.
- AV1, for an arm64 guest's VideoToolbox alone ([devices.md](devices.md), "AV1 on arm64
  guests"): the RX 7900 XTX decodes `AV1Profile0` up to 8192x4352 at 8 and 10 bits, its
  surfaces from 16x16 (HEVC Main's from 64x64), and lists `AV1Profile2` (Professional) as
  well, which is not offered (jobs 77318 and 77432, 2026-11-27). The smallest
  surface is the smallest frame offered (`graphics/vaapi.rs`). The Iris Xe's iHD decodes `AV1Profile0` up to 16384x16384 (job 77363).
- Encode attributes, the same for both encoders: rate control 0x416 (CBR,
  VBR, CQP, QVBR), 128 slices at most. H.264 takes packed headers 0x1f and
  references 0x10002 (two in list 0, one in list 1). HEVC takes references
  0x1, one in list 0 and none in list 1: no B-frames.
- Encode surfaces start at 128x128 (HEVC 130x128), decode surfaces at
  64x64.
- **Video processing**: `VAProfileNone` / `VAEntrypointVideoProc` on both,
  RT formats YUV420, 422, 444, 400, 420_10, 420_12, RGB32, RGB32_10;
  surfaces NV12, YV12, I420, P010, P016, P012, Y800, UYVY, YUY2, 422V,
  444P, RGBA, ABGR, BGRA, RGBX, BGRX, ARGB, AB30, AR30, XB30, XR30 up to
  16384x16384. `vaQueryVideoProcFilters` lists one filter: Deinterlacing.
  The module's runs (the staged copy back's, zero copy's) use the
  pipeline's own copy, no filter.
- **Image formats** (`vaQueryImageFormats`): NV12, P010, P012, P016, I420,
  YV12, YUYV, YUY2, UYVY, Y800, 444P, 422V, RGBP, BGRA, RGBA, ABGR, ARGB,
  BGRX, RGBX, AR30, AB30, XR30, XB30.
- **Surface memory types**: 0x68000001, that is VA, DRM_PRIME, DRM_PRIME_2
  and DRM_PRIME_3, for every config. **No `USER_PTR`**: radeonsi cannot
  wrap host memory as a surface directly. So a caller's pages reach the
  driver only as a dma-buf import ("Zero copy"), and are otherwise copied
  into ("The copy back").

## The import check

The three ways the crate has a driver's video processing write memory
imported as a linear surface, the staged copy back, zero copy and the
writes of a 4:4:4 frame's XYUV pixels into a buffer of them
(`PackedTarget`, "The HEVC decoder", "Surfaces, formats and readback"),
rest on what the driver does with such an import, and a driver may take
the import and its run, answer success, and write the wrong bytes or none
([bugs.md](bugs.md), U16, U26). So each display learns it as it opens, on
the opening thread, from a trial run of each of the decoders' formats,
NV12, P010 and XYUV (`src/vaapi/va/import_check.rs`, `learn`):
- a picture holding every sample value of its format, 328x64, is put
  into a surface of the decoders' kind by `vaPutImage`;
- one video-processing run copies it into memory of the check's own,
  imported as zero copy imports a caller's pages (one dma-buf of both
  planes, or of XYUV's one);
- every byte of that memory is compared: each plane's samples, and every
  byte around them, the rows' padding included, left as it was. An XYUV
  pixel's fourth byte holds nothing, and may be anything.

It tries rows and plane starts 64, 128 and 256 bytes apart, in turn. Each
pitch is an odd multiple of its alignment and each plane starts an odd
multiple of it into its page, so a driver that takes only a larger
alignment refuses the import or misplaces the picture. Where a run
answers success and writes the picture wrongly, a second run at that
alignment tries rows of whole alignments, the luma plane (XYUV's one) at
the dma-buf's first byte and the chroma plane whole rows after it. The
first that passes is the format's `ImportWrite`: its alignment, and
whether it writes whole rows alone. Where none passes, the driver is lent
no import of that format, and its frames come back through `vaGetImage`
("The copy back"). The graphics arm logs the three answers as its display
opens, as `in place: NV12 Ok(ImportWrite { alignment: 256, whole_rows:
false }), P010 ..., XYUV ...`. The range extensions' other surfaces, P012,
YUY2, Y210, Y212, Y410 and Y412, have no trial: no import of them is lent,
and their frames come back through `vaGetImage` alone (`ImportWrites::of`).

What the drivers answered (**measured**, libva 2.24.1, 2026-11-07):

| driver, GPU | NV12 and P010 |
|---|---|
| radeonsi (Mesa 26.2.6), Radeon 780M (Phoenix, 1002:15bf and 1002:1900) and RX 7900 XTX | 256 bytes |
| iHD 26.3.5, Iris Xe of an i9-13900H | 64 bytes, whole rows ([bugs.md](bugs.md), U26) |

XYUV's answer (**measured**, libva 2.24.1, 2026-11-23): radeonsi (Mesa
26.2.6) on the Radeon 780M has none, `no XYUV image: vaCreateImage failed:
invalid VAImageFormat (0x16)`, and lists no HEVC Main 4:4:4 decoder either,
so its 4:4:4 streams are refused before any picture lands. iHD 26.3.5 on
the Iris Xe answers XYUV as it answers NV12 and P010: 64 bytes, whole rows
(U26).

The check has not run on NVIDIA's VA-API driver, which wrote nothing
into an import and answered success (U16); its byte comparison fails
such a driver.

**What it costs**, at each open (`examples/vaapi-probe`, three runs a
GPU): on the Radeon 780M 12.6 to 18 ms at the process's first open, of an
open of 28.6 to 128.9 ms, and 10.3 to 12.7 ms at a second; on the RX 7900
XTX 17.3 to 38.4 ms; on the Iris Xe 9.9 to 36.4 ms, of opens of 11.8 to
104.4 ms.

**The sweep**, `the_check_lends_no_way_a_decoder_shape_comes_out_wrong_through`
(ignored: it needs a VA-API GPU), puts each of the decoders' shapes, at
every pitch a caller's planes may have, through each layout the check can
answer, and fails where a layout the answer lends comes out wrong. It
passed on the three radeonsi GPUs and the Iris Xe (2026-11-07).

## The copy back

Each decoded frame the device does not write in place is copied out of
the driver's surface into the caller's planes. A decode surface is in
video memory and tiled on both AMD GPUs, so the CPU cannot read it as it
is laid out, and reads it uncached over PCIe. The pool's surfaces come
back one of four ways (`src/vaapi/va/surface.rs`, `Readback`;
`src/vaapi/va/readback.rs`):

- **Staged**, the default. The pool makes a memfd of its own, sealed
  against shrinking, makes it a dma-buf with udmabuf, maps it
  (`src/vaapi/va/host_memory.rs`), and imports the dma-buf as a linear VA
  surface of the pool's format (`VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2`,
  one object, rows rounded up to 256 bytes, each plane at a 4096 boundary
  that is also whole rows of the luma's pitch from the first byte,
  `HostFormat`'s layout), with a video-processing context (`VAProfileNone`,
  `VAEntrypointVideoProc`) on it. Each frame: the decode surface's sync
  (the *wait*), one processing run into the import, a `poll` on the
  dma-buf for its writes and its sync (the *transfer*: the GPU writes
  system memory; "The driver's lock", "Waiting for the GPU"), then a copy
  of the cropped rectangle out of cached memory into the caller's planes
  (the *copy*). A driver copies back so only where the import check passed
  on it at its display's open ("The import check", `Display::writes_imports`
  in `src/vaapi/va/display.rs`), since a driver says nothing of what it gets
  wrong here: NVIDIA's VA-API driver (libva-nvidia-driver 0.0.18 on the
  RTX 5080, 2026-10-25) took the import and the run, answered success,
  and every frame that came back was wrong ([bugs.md](bugs.md), U16).
  Where the check passed on neither of a driver's formats, its frames come
  back through `vaGetImage`, with a line in the log saying why. The
  planes' layout serves both ways the check passes, planes at an alignment
  or in whole rows, so iHD, which writes whole rows alone, copies back so
  too.
- **`vaGetImage`** into one image per pool, mapped, then the same copy:
  the fallback where the import or the context cannot be made, with a
  line in the log saying why, as with no `/dev/udmabuf` the process may
  open (on the AMD host it is `root:kvm`, mode 660, and the user is in
  `kvm`) or a frame past udmabuf's `size_limit_mb`: at Linux 7.2's default
  of 64 MiB, an 8192x4352 P010 frame (107 MB staged) is past it, and an
  8-bit one (53 MB) or a 4K P010 one (25 MB) is not; from 7.3 the default
  is `INT_MAX` MiB, no limit, and every frame fits. A staged run that
  fails later logs a warning and moves the pool to it.
- **`vaDeriveImage`**, where the driver makes no image.

**Read back, then copied.** Each way runs in two steps (`Frame::read_back`,
then `ReadBack`'s copies): every driver call first, the wait, the
processing run and its sync, or `vaGetImage` and the map; then the CPU's
copy of the rectangle alone, with the pool's way back held locked between
the two; then the unmap or the derived image's destroy as the read back
drops. So no VA call runs inside the caller's copy.

H.264's concealment copy (`Surface::copy_to`) has an image of its own,
whatever the readback. The framemd5 examples print each part's mean, as
`readback a frame: wait X ms, transfer Y ms, copy Z ms`.

**What the ways gave** (a probe on libva, not in this repository: a
surface of the decoders' kind filled through `vaPutImage`, each way checked
byte for byte; both AMD GPUs, Mesa 26.2.4, 2026-10-24):
- `vaDeriveImage` gave wrong bytes on both GPUs: its mapping is the tiled
  surface. Unmapping it wrote the mapping back into the surface, which then
  read wrong every other way too, so the probe fills the surface again
  before each way.
- The export is not linear: modifier `0x200000028a01f04` on Navi 31,
  `0x200000010401b04` on Phoenix.
- Mesa has no `vaCopy`: it answers `VA_STATUS_ERROR_UNIMPLEMENTED` (20).
- `vaGetImage` with its copy out on 2, 4 or 8 threads gained nothing.
- An import's rows must be a multiple of 256 bytes: 1920 bytes was
  refused with `VA_STATUS_ERROR_ALLOCATION_FAILED` on both GPUs, 1280 and
  3840 were taken (a 1080p, 720p and 4K NV12 import whose rows are the
  frame's).
- A processing run into an import laid out as the destination costs the
  GPU what the staged one does, and leaves no copy for the CPU: 4K NV12,
  2.69 against 2.63 ms on Navi 31, 1.71 against 1.70 on Phoenix.

**Per frame** (the framemd5 examples, in display order, 150 frames each,
2026-10-24):

| stream, GPU | `vaGetImage`: transfer, copy | staged: transfer, copy |
|---|---|---|
| 4K HEVC Main, Navi 31 | 14.08, 1.39 ms | 2.89, 1.58 ms |
| 4K HEVC Main 10, Navi 31 | 14.81, 2.96 ms | 5.41, 3.20 ms |
| 1080p H.264 High, Navi 31 | 2.01, 0.10 ms | 1.06, 0.18 ms |
| 4K HEVC Main, Phoenix | 9.49, 1.32 ms | 1.99, 1.53 ms |
| 4K HEVC Main 10, Phoenix | 8.91, 2.80 ms | 3.93, 3.15 ms |

The streams: 150 frames, x265 `--preset faster --bframes 3` at 20 Mbit/s
and x264 High at 8 Mbit/s, from `testsrc2` with noise. Navi 31 is on a
PCIe 4.0 x4 link (downgraded): its staged transfer of a 4K P010 frame,
24.9 MB in 5.4 ms, is about 4.6 GB/s, near that link's practical limit.

## Zero copy

Where the driver can take the caller's pages, a decoded frame is written
into them by the staged copy back's processing run, aimed at those pages
instead of ours, and the CPU copies nothing (`src/vaapi/va/zero_copy.rs`,
`Frame::write_to_guest`). The caller hands the pages as a `GuestTarget`
over core's `DeviceMemory` ([core.md](core.md), "A guest surface's
memory"). The graphics device's are its output planes' pages in the
guest's RAM (reims-vgpu's `PlanePages`), whose dma-buf reims-vgpu makes of
ranges of their bytes: a udmabuf of the memfd behind the guest's RAM, the
pages in the order the bytes lie in (reims-vgpu's
`platform/dma_buf.rs`, over
`crates/reims-vgpu-vulkan/src/os/linux/device_lend.rs`,
`dma_buf_of_host`).

The crate imports the pages once per mapping, frame size and format, and
place of the buffer's planes in the mapping (one mapping may hold several
buffers: the tiles of a HEIC grid image, side by side in one surface), in
strips of the frame's rows ("What udmabuf takes", below): each strip an
even number of rows, a linear VA surface over one dma-buf of its luma and
chroma rows, at the caller's own offsets and pitches (`DRM_PRIME_2`, one
object of two planes, `DRM_FORMAT_MOD_LINEAR`), as the import check
imports its memory. The import is kept by the mapping's identity until the
mapping goes (at most 96 at once, `MOST_IMPORTS`, the one used longest ago
dropped first), and runs on its frame size's video-processing context, made
on no surface with the size's first import and kept past its last while the
size is among the four imported last (`KEPT_CONTEXTS`), at most four at once
beside those imports hold: a size imported past them pushes out the one
imported longest ago, and the rest go with the arm's imports, at its teardown,
with no time bound, as the decoder cache's idle epoch is Windows' alone, where
no import is made. Four kept contexts, each run once, freed none of the
process's GPU memory as they went by radeonsi's fdinfo (Radeon 780M, Mesa
26.2.6), and 7,244 KiB of i915's `drm-total-system0`, 28 KiB of it resident,
by iHD's (Iris Xe, intel-media-driver 26.3.5), both 2026-12-03. Every import
of a size shares it, as a driver's first run on a new context costs a few
milliseconds (5.3 ms at the median on the Radeon 780M, Mesa 26.2.6,
2026-11-19, against 94 us on a shared one), and a guest's decoder makes new
buffers for each stream, as its previews make a short session of one size
after another. One import's runs are issued on it at a time.
Each frame is then one run a strip, from the decode surface's rows into
the strip, BT.709 on both sides as the staged run's, a wait for the runs'
writes ("The driver's lock", below), and their syncs. The runs are issued
right behind the frame's decode, and the decode is waited for between
their issue and their wait, for its error and its word that it is done
(`runs_behind_the_decode`), which tells the caller the decode is done
while the runs go on. That wait costs the Iris Xe 0.2 to 0.7 ms a decode,
from its take to its signal, over issuing the runs with no wait on the
decode: 5.70 and 5.06 ms against 4.99 and 4.85 ms in two 1080p60 plays
each, the guest's frame counts and presents equal (**measured**
2026-12-02, iHD 26.3.5, potluck job 78524).
Into a device cache, the reims-graphics device's arm waits for the decode
and tells the guest of it before it issues the run. On i915 the sync of a
decode's surface ends only once the runs that read it have, and a run waits
there for all the GPU work that names its target's memory. anv names all the
memory a Vulkan device holds in each submission, used or not, so that is all
of the guest's work queued before it ([bugs.md](bugs.md), B107). For the
same reason a run's end is asked there of the surface it read
(`Display::done_once_read`): its target counts as busy for the work queued
since.

**What radeonsi takes**, measured with a probe on libva (not in this
repository) on both AMD GPUs (Mesa 26.2.4, 2026-10-24), each import
checked byte for byte after a run, padding included:
- rows of a multiple of 256 bytes: 1920-byte rows were refused
  (`VA_STATUS_ERROR_ALLOCATION_FAILED`), 1280, 3840 and 7680 taken;
- planes 256 bytes apart from the dma-buf's first byte: a luma plane 64
  bytes into it was refused, and a chroma plane 256 bytes past a page
  boundary taken;
- an even size: at 641x361 every sample past the first chroma pair came
  out other than the probe expected, at 8 and 10 bits, though nothing was
  written outside the planes;
- nothing else: in every case taken, every byte of the buffer that is not
  one of the frame's samples, the rows' padding included, stayed as it
  was.

A driver is lent pages only where the import check passed on it, and only
at the layout it passed at (`Display::writes_imports`): rows and plane
starts a multiple of its alignment, and, where it writes whole rows alone
as iHD does, the luma plane at a page's first byte and the chroma plane
whole rows of the luma's pitch after it ([bugs.md](bugs.md), U26). Frames
of an odd width or height are declined on every driver. A declined frame
takes the runtime device's GPU copy, and the CPU's where that declines too
("The reims-graphics device"). The graphics device asks the guest for
planes at the check's alignment ([devices.md](devices.md), "How each arm
lands a picture"), but the frames VideoToolbox hands the guest's decoder
have CoreVideo's own layout, each plane 32 bytes into its page, which
neither driver's processing writes: in a device cache the GPU's copy
writes them from a scratch the driver wrote, and in pages the CPU's
copy.

**What udmabuf takes.** The kernel's `udmabuf` puts at most `list_limit`
runs of pages and `size_limit_mb` MiB in one dma-buf. By default
`list_limit` is 1,024 and `size_limit_mb` 64 on Linux 7.2, the oldest Linux
the device runs on; from 7.3 `size_limit_mb` is `INT_MAX`, no limit, and
`list_limit` still 1,024 (**read**, upstream `drivers/dma-buf/udmabuf.c` at
v7.2 and v7.3). Nothing here asks a host to change them. Nearly every page
of the guest's RAM is a run of its own in the memfd (measured in a guest's
boot: 3,040 runs for a 4K NV12 buffer, 6,078 for P010), so one dma-buf
holds about 4 MiB of it, `list_limit` binding long before `size_limit_mb`.
The host refuses a dma-buf past either
limit before it asks the kernel, with its count of runs and bytes and the
limits as `/sys/module/udmabuf/parameters` has them then (core's
`DmaBufError::TooLarge`, from the Vulkan platform's
`LendRefusal::TooLarge`), and the crate imports the pages in as many
strips as that count calls for: one, the whole frame, where each plane
fits in a dma-buf, else more, until every strip's planes fit, up to 64
strips (`MOST_STRIPS`) and none of fewer than two rows. At either
kernel's defaults a 720p frame and a 1080p 10-bit one take one strip, a 4K
NV12 one two or three and a 4K P010 one four or five, by the planes'
pitches. A frame past 64 strips at the host's limits, which no size the
decoders make is at either kernel's defaults, is declined and copied by
the CPU, the reason logged, on Linux 7.2: `no dma-buf of the buffer in 64
strips or fewer: N pieces of 0x… bytes do not fit udmabuf's list_limit
1024 and size_limit_mb 64`. Higher limits give fewer strips and change
nothing else.

**The driver's lock.** Mesa's VA frontend waits for a processing run in
`vaSyncSurface` with its display's lock held: it waits for the output
surface's `pipe_fence` under `drv->mutex`, where it waits for a decode's
fence under the context's lock alone (**read** in Mesa 26.2.4,
`src/gallium/frontends/va/surface.c`, `_vlVaSyncSurface`;
[bugs.md](bugs.md), U17), and `vaBeginPicture`, `vaRenderPicture` and
`vaEndPicture` each take that lock too (`picture.c`). So while a copy's
thread waited there for its run, the next decode on the display waited
behind it: a 4K frame's `decode` took 0.9 to 5.0 ms with decoding ahead,
against 0.3 to 1.0 ms one frame at a time. The crate waits for a run's
writes with no lock held first, by `poll` for writing on the dma-bufs the
run writes (`src/vaapi/va/fence.rs`): the kernel puts the run's fence on each
of them, so the poll returns once the run is done, and `vaSyncSurface`
then finds the fence signalled. Zero copy's runs and the staged copy
back's both wait so. Measured on both AMD GPUs (2026-10-25):
`vaSyncSurface` took 0.0 to 0.3 ms after the poll, and with decoding
ahead `decode` took 0.3 to 0.9 ms a 4K frame, zero copy on and off. A
driver that puts no fence on the dma-buf leaves the poll nothing to wait
for, and the sync's questions wait in its place. The poll, and the sync
after it, wait for all of one run's dma-bufs until the frame's deadline
("Waiting for the GPU").

**What it saves**, measured on both AMD GPUs (2026-10-25, udmabuf at its
stock limits, medians of three runs) through a decoding harness since
removed, which decoded 4K HEVC and AV1 at 8 and 10 bits into pages of its
own with zero copy on and off:
- the CPU's copy is gone: 1.2 to 2.3 ms of each 4K frame on Navi 31, 1.4
  to 3.1 on Phoenix, and the decoding threads used 0.4 to 1.4 ms of the
  CPU a frame on, against 1.3 to 3.4 ms off;
- one frame at a time, the device's write took less than the read back
  and the copy in six of eight streams, and 2.0 ms more in the worst;
- decoding ahead, the CPU path ran 0% to 12% faster than the device's
  writes: its copy runs on the CPU beside the GPU's next decode, and the
  device's write took the GPU 1.0 to 3.1 ms longer than the staged run.
  Both ran past 4K60;
- a strip has a cost of its own: 10-bit 4K one frame at a time went from
  50.9 to 49.4 fps (HEVC Main 10) cut into one to five strips, so the
  strips are as few as the limits allow.

## The reims-graphics device

The reims-graphics device's H.264 and HEVC decode runs on this crate
where its GPU is not one NVDEC opens: the device's video chooser
(reims-vgpu's `src/graphics/video_choice.rs`) tries NVDEC, then VA-API on
the render node of the runtime device's own GPU, whatever its vendor, or
on Windows on its DXGI adapter, by the node's numbers or the LUID Vulkan
answers for the device (`rt_platform::HostGpu`). The arm
(`src/graphics/vaapi.rs`) runs the module's `H264Decoder` and
`HevcDecoder` in a host video session of reims-vgpu's
(`src/graphics/video_host.rs`), whose event the host signals.

- **What it answers** is the driver's: the VLD profiles it lists, the
  formats its configs name, and the sizes its configs and surfaces give.
  VA has no level limit or DPB bound of its own, so the levels are each
  codec's top and the DPB its structures' bound. The access unit is copied
  into VA's slice buffers, so it is read at any place and length.
- **A decode** hands the guest's Annex B access unit to the decoder, in
  decode order. It starts the hardware's work and answers the access
  unit's picture: one, or none for parameter sets and for a picture that
  random access skips.
- **A picture lands** in the output's planes one of three ways, each
  where those before it refuse:
  1. by the driver's video processing, in place, into the planes' pages
     ("Zero copy"): where both planes lie in one memory a dma-buf is made
     of, and the import check's answer for the frame's format takes their
     layout; or into the output's device cache, through the cache's memory
     as a dma-buf, where the arm writes into caches (the driver's check of
     decodes into targets passed a codec, or the import check a format) and
     this picture was not decoded there: its codec and format failed the
     check, as HEVC Main 10 into P010 does on an RX 550's radeonsi (the
     driver decodes Main 10 of the check's size wrong, and the decoder
     refuses it: [bugs.md](bugs.md), U45), and every kind does on iHD, whose decodes
     write their render target Y-tiled ([bugs.md](bugs.md), U30), or its planes do not lie as a target's
     must. iHD's run writes a cache's surface, whose luma plane lies at its
     memory's first byte and its chroma plane whole rows after it, a
     picture whose rows are not whole 64 bytes (1080 wide) out to the next
     64, over padding that is no texel of the planes' images, and
     declines a cache's buffer, whose luma plane lies off its dma-buf's
     first byte (U26). **Measured** (an Iris Xe, a macOS 26.7.2 guest,
     48 pictures of H.264 a session, 2026-12-24): from a decode's take to
     its signal, a 1080x1920 picture took 1.9 ms written so, and 3.8 ms
     while it was copied by the CPU; a 720x1280 one 1.0 ms and 2.2 ms;
  2. by the device's GPU, into the buffer each plane lies in, at the
     plane's offset and rows, the crop alone as the CPU's copy writes it,
     where the open made a copier (reims-vgpu's `src/graphics/vaapi.rs`,
     `GpuCopies`). On Linux the copier (`src/graphics/vaapi/gpu_copy.rs`)
     takes planes in a device cache outside its surface: the driver's
     video processing writes the picture into a scratch of the session's,
     a dma-buf of the runtime's whose planes lie at its first byte and
     whole rows after it, at a pitch on 256 bytes, as the driver's imports
     must; the runtime acquires it, and the fill kernel (`fill`'s
     `videoEncodeFill`) copies each plane's crop from it into the cache,
     and nothing else of the cache, and the copy is waited for. So a cache
     whose layout the driver's import refuses, CoreVideo's 32 bytes into
     its memory or rows narrower than the driver's pitch, as radeonsi's
     (an RX 550's below 2048 bytes, a 780M's off a multiple of 256), is
     still written on the GPU, with the bytes the CPU's copy writes. A row
     that ends inside a 32-bit word, as an NV12 picture's do 2 bytes past
     one at 1366, 854, 642 and 426 wide, has that word's other bytes kept,
     by an atomic AND and OR. It declines a plane in the guest's pages, a
     crop that does not fill the planes' rows, and a plane whose first byte
     or pitch is off a word. Each picture copied so counts
     `video-pictures-gpu-copied`, and its crop's KiB
     `video-gpu-copied-kib`, and its session counts it landed `in a device
     cache, staged by the hardware and copied`. A copy that failed once
     submitted fails its picture, and the next takes its scratch and
     arguments again.
     On Windows a picture whose output is its cache's surface is drawn into
     the two Direct3D 11 textures under the surface's planes, and needs no
     copy (reims-vgpu's `src/graphics/drawn.rs`; [hand-overs.md](hand-overs.md),
     row 20). The copier there declines every picture that reaches it, each
     counted as `rt-video-gpu-copy-declined` (`src/graphics/vaapi/rt_windows.rs`):
     rt imports no image of the shared texture, so a picture that lands in a
     cache's buffer lands the third way. In Safari 26.6.2 in a macOS 26.7.2
     guest on a UHD 630 under Windows, H.264 at 1080p and at
     3840x2160 and HEVC at 3840x2160, each at 60 frames a second, dropped 1,
     1 and 0 of 1050 pictures, and the window showed 59.9 to 60.0 frames a
     second, 27 ms apart at most (**measured**, 2026-12-24, one run, the
     17.5 s of each clip after its first 2, the VM's window at 1920x1080 on a
     3840x2160 screen at 59 Hz, potluck job 118331);
  3. by the CPU: the frame read back ("The copy back") and copied into the
     planes' host bytes, or into the session's staging where a plane lies
     in a device cache.

  Its outputs lie in device caches, as every surface does: the device
  answers `RGFX_VIDEO_CAPS_OUTPUT_CACHED` on a GPU of its own memory and on
  one that shares the CPU's ([devices.md](devices.md), "The flags"), and the
  guest's decoder asks its outputs cached. The first plane of a cache the
  GPU's copy writes is on a multiple of 256 bytes of the cache's memory.

  A session logs each reason its pictures take the third way once, as
  `a picture copied by the CPU: rows of 1920 bytes: the driver imports
  rows of a multiple of 256 bytes alone; and the GPU's copy: …` (`; and
  no GPU copy: …` where the device made the session no copier), its GPU
  copies at its end, as `a decode session's pictures copied by the GPU
  into their device caches from a scratch the driver's video processing
  wrote: 303, 5.087 ms each from the driver's write to the copy's end,
  8.387 ms at most` (measured on an RX 550, radeonsi, in a cold boot's
  Safari video beside the guest's 3D work, 2026-11-21: a 1080p HEVC
  session; its 1080p H.264 session's 591 took 2.145 ms each, 30.980 ms at
  most),
  and its counts, as `a session ended after 300 decodes: landed 300 in the
  surface's pages, by the hardware; 0 skipped, 0 failed (0 of them a copy
  into the caches not made)`, the failed counting apart those whose copy
  into their output's device caches the platform did not make (no blit
  encoder, or a staging copy it refused), followed by how
  many surfaces' memory its outputs lay in and the most of it live at once
  (`video_host`'s `Outputs`), and, where the CPU copied pictures, the
  copies' mean and longest time. A picture that
  does not land fails its decode's command buffer ([devices.md](devices.md),
  "A decode"). Where it failed in its device cache, decoded there or written
  by the video processing, the cache is acquired first
  (`video_host`'s `Landing::failed_in_caches`), once the driver answered:
  the device's reads see what the hardware left, as a Mac's reads of an
  IOSurface do. A stall's work, which may still write, is waited for first:
  the landing waits for the work it kept (the frame's target, the runs
  into the cache) to be let go, up to
  `video_host::STALL_HOLD` (10 s), and the process dies past it. A picture
  whose video processing into its output's pages, where they lie, stalled
  is held the same way before the session signals its failure
  (`video_host`'s `hold_stalled_landing`), so the guest's command buffer
  completes only once nothing of the host's writes the pages. The stalled
  pool itself holds nothing: its work writes the surfaces the pool made and
  its staged copy back's, its own (`Kept::writes_lent` in `surface.rs`).
  What may write a caller's memory is kept apart, and held, by the thread
  whose wait answered the stall, a pool an earlier frame stalled included:
  the runs into an import, which go to the driver right behind the decode,
  whatever their own wait answered (`keep_runs_behind` in `zero_copy.rs`),
  and a decode into a target, which the decoder's DPB may hold past the
  landing (`keep_stalled_target`). So a picture read back whose decode
  stalled fails at once, and the process lives, up to
  `device_wait::UNHELD_MOST` (2) such works kept at once, while one whose
  runs or target decode were issued behind the stall is held as above
  ([bugs.md](bugs.md), D38).
- **Surfaces.** A picture holds its decode surface until it lands, and
  the session holds no more pictures unlanded than the decoder's spare
  frames (`SPARE_FRAMES`, 96: 1.6 s at 60 a second), nor than 384 MiB of
  them past two (32 of 4K at 8 bits). The pictures past the first wait so only while
  the GPU is busy with other work, as their copies into their caches are
  the GPU's. The decoder's pool makes a surface only for
  a picture decoded into one of its own ("Surfaces and readback"): a
  reference, or a picture given no cache target. So a session whose
  pictures land in caches holds surfaces only for its references and the
  pictures not landed yet.
- **The display** opens once per runtime device and logs its driver, the
  open's time and thread, and the import check's answers.

**Measured** in cold boots of an x86-64 macOS guest (2026-11-07):
decode_md5 decoded H.264 and HEVC at 8 and 10 bits, up to 4K, at odd
sizes and through a soak, each picture checked against its reference.

| GPU, driver | decodes right, wrong | H.264 1080p | H.264 2160p | HEVC 1080p | HEVC Main 10 1080p | HEVC 4K | HEVC Main 10 4K |
|---|---|---|---|---|---|---|---|
| Radeon 780M, radeonsi (Mesa 26.2.6) | 440, 0 | 1163.7 fps | 265.6 | 983.9 | 521.1 | 249.5 | 116.7 |
| Iris Xe, iHD 26.3.5 | 688, 0 | 331.6 | 92.7 | 383.7 | 328.4 | 106.8 | 85.5 |

An earlier boot on the same 780M, of the arm before the staged copy
back's planes moved to whole rows, decoded 843 right and none wrong, at
1172.9 fps for H.264 1080p and 985.5 for HEVC 1080p. No boot logged a
`reims-vgpu: fatal` line, and in each every picture was copied by the
CPU. The frames VideoToolbox hands the guest's decoder have CoreVideo's
own layout, each plane 32 bytes into its page and rows of the width
rounded up a little, 1376 bytes at 1366. Neither driver's video
processing writes that: radeonsi wants rows and planes 256 bytes apart,
iHD the luma plane at a page's first byte. The runtime device's GPU
copies them there instead (above).

**Measured** in cold boots of an x86-64 macOS 26.7.2 guest at 3648x2038
(2026-11-08), Safari playing 4K 60 fps HEVC clips, 8-bit then 10-bit, then
two and three at once, 20 s each, the arm with the GPU's copy and the arm
before it back to back on the same host and GPU:

| GPU, drivers | pictures copied by the CPU | by the GPU, GPU time each | presented fps, one clip | two at once | three at once (frames dropped) |
|---|---|---|---|---|---|
| Radeon 780M, radeonsi and RADV (Mesa 26.2.6), before | 9979 | none | 55.9, 55.4 | 53.0, 55.0 | 50.0, 50.3, 52.0 (10, 11, 5) |
| the same, with the GPU's copy | 0 | 10000, 1.01 ms (2.97 at most) | 56.2, 57.2 | 57.3, 53.2 | 53.2, 53.7, 52.5 (3, 2, 0) |
| Iris Xe, iHD 26.3.5 and ANV (Mesa 26.2.6), before | 9899 | none | 56.0, 54.3 | 52.5, 54.6 | 52.3, 51.7, 53.5 (71, 74, 1) |
| the same, with the GPU's copy | 0 | 10040, 0.52 ms (1.13 at most) | 56.8, 56.8 | 56.5, 56.3 | 53.8, 54.2, 56.4 (4, 3, 0) |

No boot logged a `reims-vgpu: fatal` line. The runtime's shadows of the
guest's textures over the planes are as they were either way: about 11 M
texels copied in a frame of one clip on the 780M, 0.3 M on the Iris.

**The GPU's copy against the CPU's**: the ignored test
`a_picture_copied_by_the_gpu_from_its_scratch_is_the_cpus_copy`
(reims-vgpu's `src/graphics/vaapi/gpu_copy/tests.rs`) decodes the H.264
and HEVC Annex B streams in `RVG_VA_STREAMS`'s directories, 8 and 10 bits,
copies the first pictures of each into a dma-buf device cache in
CoreVideo's layout by the session's copier (the driver's processing into
its scratch, then the kernel), and compares every byte of the cache, read
back by a blit, with the CPU's copy of the same picture, the bytes outside
the crop included. It runs on the GPU of the runtime's one device, which
`MESA_VK_DEVICE_SELECT` picks on a host of several, not on the node
`RVG_VAAPI_NODE` names. **Measured** (2026-11-21): 32 pictures of 8 streams,
H.264, HEVC and HEVC Main10 at 640x360 to 3840x2160, equal on the
Radeon RX 550 and on the Radeon 780M (radeonsi and RADV, Mesa 26.2.6);
the copier, which declined rows that end inside a word then, declined
the pictures of a 1366x768 and a 642x362 stream. **Measured** again
(2026-11-22, streams of ffmpeg's `testsrc2`): 52 pictures of 13 streams,
H.264 at 426x240 to 1920x1080 (1366x768, 854x480, 642x362 and 426x240
among them), HEVC at 854x480 to 1920x1080 and HEVC Main10 at 1280x720 to
1920x1080, equal on the same two GPUs, none declined. The copier of the
day before copied 28 of them and declined the NV12 pictures at 1366, 854,
642 and 426 wide. A 1080p NV12 picture's copy took 4.19 ms on average on
the RX 550 (3.94 before) and 2.85 ms on the 780M (3.02 before). In cold
boots the same day, Safari playing 1366x768 and 854x480 clips, every
picture landed by the hardware in its cache's exported surface, on the
RX 550 in the copy form and on the 780M in place, so the copier ran in
neither. **Measured** on the Iris Xe of an i9-13900H (iHD 26.3.5,
2026-12-03, job 85799): 297 pictures of the suite's 93 streams, 8 and
10 bits at 640x360 to 3840x2160, equal into a device cache and into a lent
surface alike, none declined, 12 pictures at 1366x766 among them, which
the scratch takes since its rows' padding is read by no one
(`GuestTarget::with_padding_unobserved`); before, the copier declined
them for their rows of 1366 bytes (job 85609). A 1366x766 NV12
picture's copy took 1.92 ms on average there, a 1080p one's 2.84 ms.

## Waiting for the GPU

Every wait of the module's on the GPU is bounded, by core's deadline,
`DEVICE_WAIT`, 5 s from a frame's first wait ([core.md](core.md), "Bounded
waits"), asked after every 100 µs for its first 50 ms and every
millisecond after (core's `device_wait`, `src/vaapi/va/wait.rs`). A frame's
waits share that one deadline (`wait::Deadline`): a decoder's call and
the read backs of the frames it gives, or an encoder's call, with every
wait among them for the display's calls ("The display's calls"), so that
a frame is answered within 5 s of its first wait, however many calls and
questions it makes.

| wait | asked with | in place of |
|---|---|---|
| a decode | `vaSyncSurface2` of its surface with a timeout of 0, until it answers other than `VA_STATUS_ERROR_TIMEDOUT` | `vaSyncSurface` |
| a processing run: the staged copy back's, zero copy's and the trial runs at open | for the copy back and zero copy, into host memory, the `poll` of the dma-bufs the run writes until the deadline ("The driver's lock"); then `vaSyncSurface2` of its target, as a decode's | the poll for a second at most, then `vaSyncSurface` |
| an encode | `vaSyncBuffer` of its coded buffer with a timeout of 0 | `vaSyncBuffer` with `VA_TIMEOUT_INFINITE` |
| a driver call that may wait for the GPU itself: `vaGetImage`, `vaMapBuffer` of a derived image, `vaSyncSurface` where the driver has no `vaSyncSurface2`, and a decoder's first `vaEndPicture` | its answer, the call made on the display's call thread ("The display's calls") | the call on the caller's thread |
| every other driver call, while one of those is in the driver | the display's gate, which the call thread holds exclusively meanwhile | the driver's own lock, which the call that waits holds as it does |

A question with a timeout of 0 returns at once while the work runs
(below), so no question waits in the driver, where radeonsi holds the
display's lock while `vaSyncSurface` waits for a processing run
([bugs.md](bugs.md), U17).

### The display's calls

Some of radeonsi's calls wait for the GPU inside the driver, and hold the
display's lock (`drv->mutex`) as they do: `vlVaGetImage` and
`vlVaMapBuffer2` map the surface for the CPU under it, which copies it on
the GPU and waits for the copy (**read** in Mesa 26.2.4, `image.c` and
`buffer.c`; [bugs.md](bugs.md), U22). While one waits, every other
thread's call on the display waits behind it in the driver, its questions
with a timeout of 0 among them. **Measured** on both GPUs (Mesa 26.2.4,
libva 2.24.1, 2026-10-26), each call timed on a thread of its own on 4K
NV12 surfaces, with the graphics ring held, or 16 compute queues, by a
compute shader of the tests' own that spins until let go
(`src/vaapi/va/spin.rs`):

| call | the graphics ring held | the compute rings held |
|---|---|---|
| `vaGetImage` | waits | waits |
| `vaMapBuffer` of a derived image of a processing run's NV12 target | waits | (its run stalls first) |
| `vaSyncSurface` of a processing run's target | returns, the run done | waits |
| a decode's or a run's `vaBeginPicture`, `vaRenderPicture`, `vaEndPicture` | return | return |
| a new decoder's first `vaEndPicture`, a buffer of the process destroyed while the ring was held | waits | not timed |
| `vaSyncSurface2` and `vaSyncBuffer` with a timeout of 0 | return | return |
| `vaPutImage`, `vaDeriveImage`, `vaMapBuffer` of an image `vaCreateImage` made, `vaExportSurfaceHandle`, creates and destroys | return | return |

A processing run and an encode were held back and waited for by their
bounded questions; a decode was not, VCN running beside both rings. Each
call that waited held the display's lock: another thread's
`vaSyncSurface2` of an idle surface, timeout 0, returned only once the
call had, 380 ms on. radeonsi makes the copies of `vaGetImage` and of a
map on a compute queue, so where one waited with the graphics ring held,
it waited on the kernel's page-table updates: a buffer of the process
destroyed while the ring was held had its unmap's update wait for the
spin, and the copy's job wait for that update (**measured** with the GPU
scheduler's tracepoints, RX 7900 XTX, 2026-10-26; [bugs.md](bugs.md),
B92, U23). A decoder's first `vaEndPicture` submits the job that begins
the decoder's session and waits for it (**read** in Mesa 26.2.4,
`si_video_dec.c`; [bugs.md](bugs.md), U24), so it waits as long as that
job does, behind a destroy's update as the copies are (B92).

So the crate makes three kinds of call (`src/vaapi/va/calls.rs`):
- **A call that may wait for the GPU** (the table's above) is made on the
  display's call thread, `reims-vgpu-video.va-calls`, with the display's
  gate held exclusively, and its caller waits for its answer until the
  frame's deadline (`Display::wait_call`). Past it the caller goes on with
  `Error::Stalled`, and the call is left to return on the thread; what it
  gives once it does goes to the caller's late hook there (a map's
  unmap). An order not begun when its caller left is never made.
- **Every other call** is made on the caller's thread with the gate held
  shared (`Display::call`), once the call thread has nothing in hand or
  queued, so that no call overtakes one ordered before it, and once the
  gate is had, both by the frame's deadline, which a call made at once
  does not start. So while a call that waits is in the driver, no other
  call of ours is, and none waits for the driver's lock behind it: each
  waits for the gate, until its own deadline, and then fails as stalled.
- **A release** (a destroy, an unmap) is made at once where the call
  thread is idle and the gate free, and otherwise ordered on the call
  thread behind what it has (`Display::release`), never waited for and
  never left out: nothing a call left there uses is destroyed before it
  returns. The display's `vaTerminate` is its last.

The thread starts with the first order and ends after `vaTerminate`.
Where it cannot start, the log says so, and orders are made on their
callers' threads with no bound.

**On Windows a device makes one video decode queue**
(`src/vaapi/va/decode_queue.rs`): vaon12 makes a Direct3D 12 video
decode queue for each decoder, one a VA context, on the process's one
device on the adapter, and Intel's Direct3D 12 video driver decodes wrong
pictures on a device's later video decode queue while an earlier one
lives ([bugs.md](bugs.md), U33). So while a display's device lives
(`d3d12::Device`), the device's `CreateCommandQueue` answers every ask
for a video decode queue with one queue, a reference added for each
asker, and makes every other queue as before; the vendor does not decide.
**Measured** on the UHD Graphics 630 (2026-11-20, potluck job
62121): with it two decoders at once decoded a lone decoder's
pictures, 3 runs of 3, and the churn test's ten short decoders the long
one's, 3 runs of 3, where with a queue each one of the two, and every
short decoder, decoded wrong pictures. 4K H.264 sessions decoding at
once, each picture waited for and not read back, kept their rate: with
one queue 25.4 to 27.4 pictures a second alone, 53.2 to 56.1 in all two
at once and 113.6 to 116.0 four at once, against 22.9 to 26.9, 49.7 to
52.2 and 101.8 to 111.9 with a queue each, 2 runs of each, alternated.

**On Windows a teardown waits for the process's other contexts**
(`Display::release_teardown`): the destroy of a context, of a config or
of a pool's surfaces, and a display's `vaTerminate`, asked for while a
context lives on any display of the process (for a context's, another
context), is held, and made once the last live context's end is asked
for, in the order asked. The displays count together because Direct3D 12
makes one device a process and adapter, so they share one instance of its
video driver. **Measured** on the UHD
Graphics 630 (vaon12 of Mesa 26.2.7 over Intel's Direct3D 12 video
driver, 2026-11-17), two threads each decoding a 4K H.264 stream of 240
pictures on one display, their decoders let go round after round or kept
(`src/vaapi/va/teardown.rs`): a decoder let go while another lived ended
the process in an access violation inside Intel's `igd12dxva64.dll` at
the other's next `vaEndPicture` (under Mesa's
`d3d12_video_decoder_end_frame`), or had that call fail, in every run of
every shape tried:
- the other decoder idle, its last picture done and read back;
- no teardown between another context's `vaBeginPicture` and its
  `vaEndPicture`'s return;
- each context's pictures submitted alone, once the other contexts'
  last pictures were done;
- every call of the display's made alone.

With the teardowns held until no context lived, and with the decoders
kept until both threads ended, every run passed, as one thread making
and letting go decoders one after another (2,880 pictures) did. QEMU's
fault as a guest's 4K H.264 session ended beside its next was in the same
call, in `D3D12Core.dll` called from `igd12dxva64.dll`.

**Measured** there again (2026-11-20) with the context's destroy alone
held: the two-thread test passed twice with the pool's surfaces destroyed
at once, and twice with the surfaces and the config (potluck job
61642), but rounds of 1, 2 and 4 decoders on one display, each
decoding the whole stream at once with each picture waited for and not
read back, failed in every run of 6 (jobs 61922, 61930 and
61939): in the round of 2 or of 4, where the decoders of a round end
apart and each but the last is let go while the others decode, a
decoder's `vaEndPicture` failed ("operation failed"). With the surfaces'
destroy held too, 2 runs of 2 passed (job 61948), as 4 runs of 4 did
with every destroy held (jobs 61878 and 61926). The full-pace test of
`src/vaapi/va/teardown.rs` runs that shape. A destroy held keeps its
memory until it is made, which the next paragraph bounds; the log says
once a process that one was held.

**One order for the process, on Windows** (`src/driver_order.rs`): the
displays also take turns, with each other and with the encoders of
sessions. A display's open and its
`vaTerminate`, the making and the ending of a context with what is its
own, a context's first picture (at which the driver makes the decoder or
the encoder), the whole check of HEVC Main 10, and the making and the
ending of an H.264 encoder through Media Foundation each hold the
process's one turn; the other pictures hold none. A context's making
also waits for the teardowns of other displays that were asked for
before it was counted. A turn is waited for 10 s at most, as a call may
hang in the driver: the log then names what holds it, a session goes on
without its turn, and the check declines the sizes it is for. That wait
is none of a frame's 5 s ("Past the deadline", below): neither on the
frame's own thread, nor where the frame's calls wait on the display's
call thread behind a teardown that waits for its turn there
(`Calls::due`). The trials
of the driver's encoders are in processes of their own and take no turn
here ([devices.md](devices.md), "H.264 through Media Foundation").
**Measured** on the UHD Graphics 630 (`igd12dxva64.dll` 31.0.101.2145,
Mesa 26.3.2, 2026-12-26): without the order, 2 processes that made
device after device ended in an access violation in that driver as a
later device's open made the context it asks the driver's filters
through, one beside other tests, the other 1 of 11 processes of 12 opens
each. None of 28 processes of one open did. With it, an open took as
long as before (a median of 388 ms for 392), an encoder's making held
the turn 143 ms at the mean and 0.9 s at most beside other jobs, and no
call waited over 0.21 s for its turn.

**A decoder's context is kept for a decoder of its shape**
(`Context::new_decoder`, `Display::context_let_go`): on Windows a
decoder's context let go while another context lives is kept, with its
config and the pool of surfaces its decoder decoded into, and the next
decoder of the same profile, config attributes, surface format, size
and DPB (H.264's `num_ref_frames`, HEVC's
`sps_max_dec_pic_buffering_minus1`) takes the three back instead of
making its own. The pool taken back holds the surfaces its last decoder
made, and makes more as pictures need them. So beside a live context a
decoder of a shape kept makes no config, pool or context, and one let
go destroys none, and what the
kept contexts hold is bounded by the most decoders of one shape that
lived at once, rather than growing with every session that ends beside a
long one. A pool kept lets go of its video-processing context first (the
one that copies a target into a lost frame's stand-in), which as a live
context would keep what is held from ever being made; a pool that has
stalled ("Waiting for the GPU") is neither kept nor taken back.
**Measured** on the same GPU (2026-11-20, job
61642, the churn test in `src/vaapi/va/teardown.rs`: 10 short 4K
H.264 decoders of 8 access units each, one after another beside a long
one): with each short decoder's context held and its surfaces and config
destroyed at once, DXGI's local count of the process grew by 34,905,201
bytes for each short decoder let go (336,875,520 to 651,022,336 bytes
over the last nine), and went back to 224,808,960 bytes once no context
lived. The process's commit charge grew by about 45 MB for each short
decoder in every way tried, the teardowns held or not, and stayed grown
after every decoder was let go. **Read from code** (Mesa 26.2.4): the VA
frontend's `vlVaCreateContext` reads no render target; its decoder is
made at the first picture, and for H.264 destroyed and made again where a
picture's `num_ref_frames` differs from the one it was made for
(`picture_h264.c`); Direct3D 12's decoder makes its heap again where a
picture's size or DPB outgrows it (`d3d12_video_dec.cpp`). A context is
taken back only for the same values, so neither happens to it. On Linux
the two-thread
test passed on the Radeon 780M (radeonsi, Mesa 26.2.6) with every
teardown made at once, so there a teardown is a release as any other and
no context is kept.

**The decoder cache.** The graphics device holds one on its display for
as long as its VA-API video lives (`Display::cache_decoders`): while it
does, the contexts kept when no context lives stay too, an idle epoch, for
the next session of their shape, so that sessions one after another, as a
guest's videos, thumbnails and probes come, make no context, config or
surfaces each. That saves memory too: vaon12 leaves the heap of every
decoder it makes until the process ends ([bugs.md](bugs.md), U31), and a
decoder taken back makes none. The whole epoch is made at once, in the
order it was let go (`src/vaapi/va/held.rs`, `lifecycle.rs`):
- once it is 10 s old, counted from the last context let go, or within a
  second of Windows saying that little memory is left
  (`LowMemoryResourceNotification`), by a thread of the cache's;
- past 320 MiB of its contexts' charge (`idle_charge`): each context's
  pool's surfaces at their format's bits a pixel, and the context's own
  allocations at 34,905,201 bytes for 3840x2160 coded pixels, the growth
  of DXGI's local count measured above for each context kept with its
  surfaces and config destroyed, scaled by its coded pixels. A 4K
  decoder of ten bits fits with 12 surfaces of its own, where a guest's
  videos had decoders of 5 to 7. The charge is an estimate of
  what the driver holds, not a bound of the GPU's memory;
- before a context of another shape is made, where it holds more than
  128 MiB of charge: beside a live context nothing may be destroyed, so
  what is kept then stays for as long as the new video plays;
- once it holds a teardown, which has no charge;
- once a display's last cache goes and a context of the display's is kept.

Making part of it would destroy a context while others are kept, which
the rule above keeps whole. The cache drops before the device's display,
so the configs and pools kept let go of the display with it. A session
that takes a context back counts it, and the cache's end logs the count.
**Measured** on the UHD Graphics 630 (2026-12-28), 100 videos in a guest's
Safari, 60 in one size and 40 each in a size of its own, half H.264 and
half HEVC Main 10, with at most 64 MiB kept beside a video of another
size, half of the bound there is now: 203 sessions made 53 decoders and
took one back 150 times.

Each context is counted live before the driver is asked to make it, and
the count is taken back where the driver fails (`src/vaapi/va/lifecycle.rs`).
Two locks of the module's order it, taken in this order: the lifecycle
gate, reentrant, held across each change to the count and the teardowns
the change makes, and the accounting's mutex, held for the change alone. A
context is counted under the lifecycle gate and the driver called with
neither held, so no context is being made while an epoch, found with none
living, is made; and the releases queued on the call thread before it are
made before `Display::call` enters `vaCreateContext`. The teardowns made
under the lifecycle gate are queued on the call thread or made inline,
neither waiting for the display's gate nor for a turn
(`Calls::release_in_turn`), and the
configs and pools they drop ask their own teardowns under the same
lifecycle gate on the same thread. The call thread may take the lifecycle
gate inside the display's gate, where a late answer it holds is the last
of a pool or a config; no holder of the lifecycle gate waits for the
display's gate while that thread runs, and where no call thread could
start no order takes the lifecycle gate inside the display's, so the two
orders never meet. A teardown made inline holds the lifecycle gate, and a
session that starts meanwhile waits for it.

**What the gate costs** is the driver's lock's: a call that waits holds
the gate as long as the driver held its lock for it, and every other call
on the display waits for the gate meanwhile. So the crate makes such a
call on radeonsi only where it cannot help it: the decoders' frames are
written into host memory of ours and read there ("The copy back"), or
into the caller's pages ("Zero copy"), and `vaGetImage` is the fallback
alone. **Measured** on the RX 7900 XTX and the Radeon 780M (2026-10-26),
a 4K H.264 decode on a display where another thread read 4K pictures
back through derived maps waited for the gate 330 to 393 times a run of
720 `decode` calls, behind as many maps of 1.1 to 8.7 ms at the mean and
1.3 to 34 ms at the 99th percentile; with those reads moved to host memory
of ours, the call thread made no call and the decode never waited.

**Past the deadline** the frame fails as the module's malfunction
(`Error::Stalled`), which the graphics device answers as a decode that did
not land ([devices.md](devices.md), "A decode"). A frame whose zero copy
runs passed it fails so too, and is not declined to the CPU's copy, which
would write the caller's pages beside the runs. What failed then fails
each later call at once, the same way: a decoder's pool, and an encoder.
What the GPU may still write is kept in core's list until the GPU is done,
asked after with the same questions ([core.md](core.md), "Bounded
waits"):
- a decoder's: its pool, every surface of it and the staged copy back's
  surface and memory, and its context once the decoder lets it go,
  destroyed first (`src/vaapi/va/surface.rs`); for zero copy, the pages' import
  and the caller's hold on them, so that the pages stay in use until each
  strip is done (`src/vaapi/va/zero_copy.rs`);
- an encoder's: its session, with the coded buffer, the context and both
  pools of surfaces, until the coded buffer is done
  (`src/vaapi/va/encoder/accelerator.rs`), and then open until a later
  session codes, as a dropped encoder's is (U27).

An answer that is an error keeps the work, and a GPU that never finishes
keeps it until the process ends. Once the GPU is found done with a stalled
pool's work, the decoder makes another context and pool at the stream's
next picture that may start afresh, as NVDEC's does ([nvidia.md](nvidia.md),
"Waiting for the GPU"), and an encoder another session at its next frame,
which is an IDR picture (`Accelerator::renew`, `src/codec/encode/encoder.rs`).

**A reset of the GPU** ends a process that decodes on radeonsi up to Mesa
26.3. From 27.0 on the driver is to answer it, by what its development branch
does (read from code on 2026-12-27, not measured): the picture whose
`vaEndPicture` meets the reset fails with `VA_STATUS_ERROR_INVALID_CONTEXT`,
and so does each later call on any context the display had. Those are lost
together, whichever session met the reset (`src/vaapi/va/losses.rs`): each
picture of theirs not yet read fails, as `vaSyncSurface2` answers success for
one the driver never decoded, and each session opens anew at its next picture
that may start afresh, or an encoder at its next frame. Where the driver makes
no new context either, that picture fails as it does on a host whose driver
makes none, and the pictures after it try again. A picture waited for between
the reset and the `vaEndPicture` that finds it can't be told from a decoded
one.

**What the waits answer**, measured on the RX 7900 XTX and the Radeon 780M
(radeonsi, Mesa 26.2.4, libva 2.24.1, 2026-10-25), the questions asked
again and again before each of ffmpeg n9.0.2's own syncs by a library of
ours preloaded into it, as ffmpeg decoded a 4K HEVC stream of 150 frames,
scaled 60 of its frames to 1080p, and encoded 60 as H.264 and as HEVC at
20 Mbit/s:
- `vaSyncSurface2` and `vaSyncBuffer` with a timeout of 0 answered
  `VA_STATUS_ERROR_TIMEDOUT` while the work ran, then success, and
  ffmpeg's own sync after them returned in 1 µs at most. ffmpeg's frames
  came out the same as without the questions.
- From ffmpeg's sync on, the first decode was done in 3.3 ms on the 7900
  XTX and 1.6 ms on the 780M, and the 147 after it at the first question,
  ffmpeg syncing each frame late; a scaling run in 0.32 and 0.69 ms
  (median), 0.48 and 2.0 ms at most; an encode's coded buffer in 5.1 to
  14.3 ms (median), 26 ms at most.

On the same day, the bounded waits cost the framemd5 examples' 4K HEVC
decode nothing measurable: 37.8 against 37.7 fps on the RX 7900 XTX and
39.5 against 39.8 on the Radeon 780M, the tree before and after, nine runs
each, every frame matching its reference. A decode's wait ends up to one
pause, 100 µs, after the decode does.

**Its tests.** On the VA-API host, ignored elsewhere, on the render node
`RVG_VAAPI_NODE` names, one test at a time. As every test here that opens
a display of its own, they take the host's only render node where the
variable is unset, and fail on a host of several, saying so
(`src/vaapi/tested_node.rs`). In `src/vaapi/va/wait/gpu.rs`, each
asked after with no time left, or 4 ms for an encode, so that the work is
still running at its deadline, on the GPU's own work: a 4K H.264 decode
fails as stalled, the frame's later wait and the decoder's next decode
fail at once, and its pool, then its context, are kept until the GPU is
done and then let go; a decoded frame's staged copy back fails the same
way, with no other way back tried; and a 4K H.264 encode fails its
picture and the next frame at once, its session kept until the coded
buffer is done. In `src/vaapi/va/wait/held.rs`, with a ring held by the spin,
each frame's wait 50 ms: the `vaGetImage` way back, the concealment copy,
a wait in `vaSyncSurface` on a driver without `vaSyncSurface2`
(`vaSyncSurface2` answered as one answers), and an encode whose upload
maps its input surface each fail by the frame's deadline while the GPU is
still held, and the next at once; a new decoder's first decode, another
decoder let go with the graphics ring held, fails so, its next decode at
once and the display's other calls each by its own deadline, and a
decoder made once the spin is let go decodes. Once the spin is let go,
what was kept is let go and the display's calls work again. All passed on
both AMD GPUs (2026-10-26).

**Not bounded** ([bugs.md](bugs.md), B78): the calls measured not to wait
on radeonsi (the table's "return" rows) are made on the caller's thread,
with no bound of their own, so on a driver whose call among them waits for
the GPU, the call holds its caller's thread.

## The H.264 decoder

### Shape

`h264::Decoder<A: Accelerator>` does everything above the slice data:
- splitting samples into NAL units, and picture boundaries (7.4.1.2.4);
- SPS activation, which reconfigures the accelerator when size, format,
  profile or DPB size change (a new session at that IDR picture);
- order counts of types 0, 1 and 2 (8.2.1), the frame number gap process
  (8.2.5.2), marking by sliding window and by every MMCO (8.2.5);
- list initialisation and modification (8.2.4), for each slice;
- output in decode order, or in display order by the bumping process
  (C.4.5.3) with the VUI's `max_num_reorder_frames`.

Every slice's lists are built and checked before anything reaches the
accelerator, so a sample with an error submits nothing.

The VA accelerator (`src/vaapi/va/h264.rs`) turns that into libva's buffers:
- one picture parameter buffer and one IQ matrix buffer;
- a slice parameter buffer and a slice data buffer per slice.

The conventions it follows:
- **Slice data** is the NAL unit from its header byte, still escaped.
  `slice_data_bit_offset` counts RBSP bits from the header byte, as va.h
  says ("relative to and includes the NAL unit byte ... after the removal
  of any emulation prevention bytes").
- **Scaling lists** go in raster order (va.h: "in raster scan order").
  The 8x8 lists are Intra Y and Inter Y.
- **Weights** that the stream infers (7.4.3.2) are filled in, as libva's
  users do: `1 << denominator`, offset 0.
- `CurrPic` is flagged short-term when it is a reference.
- `MinLumaBiPredSize8x8` is set from level 3.1 up (Table A-1).

**What radeonsi reads of the slice buffer is narrow.** In a run with
`RefPicList0`'s first two entries swapped in every slice that had two, and
another with the luma weights replaced by garbage, every frame of main-720p
and high-1080p still matched (Navi 31, 2026-10-24, with a patch of the
accelerator that is not kept). So VCN takes those from the slice header
itself. The decoder's lists and weights are checked by the unit tests, not
by radeonsi; a driver that reads them is their hardware test.

### Surfaces and readback

- Each session has a pool of surfaces at the coded size (NV12, or P010
  for HEVC Main 10). It starts with none, and the session's context is
  made with no render targets. The pool makes a surface when a picture is
  to be decoded into one of its own and none is free, and lends the one
  freed last first. So it holds as many surfaces as were in use at once:
  the DPB's references, the picture being decoded and the frames the
  caller holds. Where more than 16 are free it lets one go at each picture
  (`KEPT_FREE`), so those a busy GPU held are given back while the stream
  plays on; a steady stream, whose key frames free 16 references at most,
  makes and destroys none. On Windows a pool keeps every surface it made
  until its session ends. A session whose every picture is decoded into a
  target makes none.
- A `Frame` holds its surface until it is dropped. A caller that holds
  frames makes the pool grow, up to 114 surfaces, then `OutOfSurfaces`.
- Surfaces made after the context are decoded into fine: main-720p
  matched with the caller holding 24 frames. **Read from code** (Mesa
  26.2.4, `frontends/va/context.c`): `vlVaCreateContext` reads no render
  target.
- **Measured** (2026-11-21, `surface::lazy`'s tests on the GPU, at 1080p
  NV12 and 4K NV12 and P010): a surface's make takes 0.001 ms or less
  (median) on radeonsi (Mesa 26.2.6) on a Radeon 780M and an RX 7900 XTX,
  and 0.004 ms on iHD 26.3.5 on an Iris Xe. radeonsi makes no buffer for a
  surface until its first use: the process's GPU memory (DRM fdinfo,
  `drm-total-*`) grew by 0.0 MiB once 8 were made, and by 31, 108 and
  203 MiB on the 780M (41, 144 and 279 on the XTX) once each held an
  image. iHD makes each surface's buffer at its full size when it is made
  (`drm-total-*` +28, +96 and +192 MiB for 8) and backs none of it until
  first use (`drm-resident-*` +0.0, then +28, +96 and +192). Streams of
  each driver's own encoder decoded to the same pictures with surfaces
  made as needed as with five made up front, making two or three, and the
  first access unit took the same time either way within the runs' spread
  (H.264 1080p on the XTX 12.95 ms as needed, 13.18 up front; HEVC Main 10
  4K on the Iris 10.06, 10.01).
- Readback waits for the decode ("Waiting for the GPU"), has the GPU copy
  the frame into host memory of the pool's, and copies the cropped
  rectangle row by row into the caller's planes at the caller's strides;
  where that cannot be set up, through `vaGetImage`, then `vaDeriveImage`
  ("The copy back").

### What it refuses

Before anything reaches the GPU:
- with `h264::Error::Interlaced` ("interlaced: the SPS's
  frame_mbs_only_flag is 0"), any SPS with `frame_mbs_only_flag` 0,
  whether its pictures are fields, MBAFF frames or frames alone, x264's
  `--fake-interlaced` streams among them;
- with `Error::Bitstream(h264::Error::Unsupported(..))`, chroma other than
  4:2:0, bit depths other than 8, and lossless macroblocks;
- the same, for FMO, data partitioning, and SP and SI slices;
- with `Error::Unsupported`, a picture of more than 65,535 macroblocks
  (`H264_MAX_MACROBLOCKS`), past which iHD and radeonsi decode nothing of
  it while answering success ([bugs.md](bugs.md), U28), and a size past
  the driver's largest. The graphics device answers H.264's largest size
  under the same bound, at most 4096 wide: radeonsi's 4096x4096 and
  iHD's 8192x8192 as 4096x4080. iHD's `VAConfigAttribMaxPictureWidth` is
  8192, but its surfaces' bound is 4096x4096, and it refuses every wider
  picture, from 4112x2160 to 8192x1024.

The Extended profile's pictures that use none of its own tools decode as
Main's (VA's Main profile, else High), as Apple's AVC decoder on an x86-64
Mac decodes them in hardware (`h264::check_supported`).

Redundant pictures are dropped.

`H264Decoder::new` also checks the `avcC` record's first SPS, and the
driver's profiles and sizes, so that a session the driver cannot serve
fails when it is made. Through the graphics device, a refusal of one
picture of the stream (`Error::is_picture_error`: its data, its references,
and, in an HEVC stream, those after one that did not decode) lands nothing, its command buffer
completing as any, and every other refusal fails the decode's command
buffer ([devices.md](devices.md), "A decode").

A P or B slice is refused with `MissingReference` when it has nothing to
predict from: after starting or `reset()` at a non-I picture, or when its
list names a frame the gap process inferred where the SPS allows gaps.
Where it allows none, the gap is frames lost. Each lost frame is then a
copy of the last reference, made by `vaGetImage` and `vaPutImage` through
an image the pool keeps for it (`Accelerator::conceal`,
`Surface::copy_to`), so the frames after it decode. On Windows the copy is
the GPU's, between the two surfaces' shared textures (`CopyResource` on a
copy queue of the adapter's Direct3D 12 device), waited for by the frame's
deadline: `vaon12`'s `vaPutImage` writes the luma wrong (of a 1080p NV12
picture put and got back, 2065503 of 2073600 luma samples differed, the
chroma exact; UHD 630, Mesa 26.2.7). Where a surface is not a shared
texture, no stand-in is made, and what predicts from the lost frame is
refused with `MissingReference`, as where the driver makes no image.

After a sample that does not decode, each picture decodes and comes out
as any, predicting from what the DPB holds, a frame the failed sample lost
stood in for by the copy above: a Mac's hardware decoder answers the
pictures after a damaged one with no error and an image, concealed, until
the next IDR picture (**measured** with VideoToolbox on a MacBook Pro of
2019, macOS 26.7.1, UHD 630, 2026-11-20, potluck job 60715).

A slice cut short does not start that state: the parser stops at its
header, and radeonsi decodes what there is and reports nothing. After such
a slice, H.264's or HEVC's, `vaSyncSurface2` and `vaSyncSurface` answered
`VA_STATUS_SUCCESS`, `vaQuerySurfaceStatus` `VASurfaceReady`, and
`vaQuerySurfaceError` `VA_STATUS_ERROR_UNIMPLEMENTED`, on an RX 7900 XTX
and a Radeon 780M (Mesa 26.2.4, libva 2.24.1), 2026-10-25 ([bugs.md](bugs.md),
D27).

### Crafted streams

`examples/h264-craft.rs` (ours) rewrites an x264 Annex B stream into what no
encoder here writes, and writes it as Annex B and as an MP4 whose `avcC`
has the length size asked for:
- a smaller `max_num_ref_frames`, and gaps allowed;
- each slice's marking: the IDR long-term, or a list of MMCOs, with
  `frame_num` and the order count renumbered after operation 5;
- a gap in `frame_num` before a sample;
- damage: a sample left out, its slices cut short, or a garbage NAL unit
  after them (reserved type, a slice of noise, or one with the forbidden
  bit).

`--check` decodes the MP4 through this module's decoder over a stand-in
accelerator. For each sample it prints what would reach the GPU, the
copies made for lost frames, and any error. A damaged stream goes to a
GPU only once this shows whole pictures of valid slices alone.
`h264-check.sh` builds the crafted streams from x264's one-reference
streams, so that each P slice keeps its one reference after the
markings. It checks each against ffmpeg, or against its source for a gap,
since ffmpeg leaves frames out after one ([bugs.md](bugs.md), U8). Run
2026-10-24 on both AMD GPUs, `h264-check.sh` passed 62 of 62. That covers
the long-term and MMCO streams, CABAC and CAVLC, three gap streams, 2- and
3-byte lengths, and drop20-ref1 (frame 20 lost: 59 frames, the 50 the loss
does not reach as the source's). The MBAFF and fake-interlaced streams
were refused.

## The HEVC decoder

### Shape

`hevc::Decoder<A: Accelerator>` does everything above the slice data, as
H.264's does:
- splitting samples into NAL units and access units (7.4.2.4.4), with
  the `hvcC` record's parameter sets first and in-band ones taking their
  place, as `hev1` streams carry them;
- VPS, SPS and PPS up to their extension flags (7.3.2), with the VUI and
  its HRD read through, scaling lists with prediction and the defaults of
  Tables 7-5 and 7-6, and tiles (6.5.1);
- slice segment headers, dependent segments taking their independent
  segment's fields, short-term sets explicit and predicted (7.3.7), from
  the SPS or the header, long-term pictures with their MSB cycles, list
  modification, weight tables and entry points;
- order counts (8.3.1), the reference picture set's derivation and
  marking (8.3.2), with `MissingReference` when a set's `Curr` lists
  name a picture the DPB lacks;
- the lists (8.3.4), the output and removal of pictures (C.5.2.2) and
  bumping (C.5.2.3) with `sps_max_num_reorder_pics` and the latency
  count, in display order; or decode order;
- random access: `NoRaslOutputFlag` at the first picture, after an end of
  sequence and at every BLA or IDR, RASL pictures skipped after a CRA or
  BLA that has it, and after a CRA one of whose RASL pictures misses a
  reference (a player's jump onto it, which nothing in the stream says),
  `NoOutputOfPriorPicsFlag` (inferred 1 for a CRA so
  flagged, as C.5.2.2 says), `pic_output_flag`.

Every picture's lists are built and checked before anything reaches the
accelerator.

The VA accelerator (`src/vaapi/va/hevc.rs`) fills, per picture, one
`VAPictureParameterBufferHEVC`, a `VAIQMatrixBufferHEVC` when scaling
lists are on, and per slice segment a `VASliceParameterBufferHEVC` (the
long one) with its data. The conventions, each from va_dec_hevc.h unless
said:
- **Slice data** is the NAL unit from its two header bytes, escaped.
  `slice_data_byte_offset` is the header's length in bytes after the
  removal of emulation prevention bytes, and
  `slice_data_num_emu_prevn_bytes` the bytes removed.
- **ReferenceFrames** hold the set's pictures, at most 15, flagged
  `ST_CURR_BEFORE`, `ST_CURR_AFTER`, `LT_CURR` or none (the `Foll` ones),
  and `LONG_TERM`; unused slots are `VA_PICTURE_HEVC_INVALID`.
  `RefPicList` entries index them; 0xFF is no entry.
  `collocated_ref_idx` is 0xFF when TMVP is off.
- **Weights** go as coded deltas, with `ChromaOffsetLx` derived (7-56).
- **Scaling lists go in raster order**, each 8x8 list standing for its
  16x16 or 32x32 one, and the two 32x32 lists are `matrixId` 0 and 3.
  va_dec_hevc.h says both "raster scan order" and "corresponds to ...
  ScalingList[ i ][ MatrixID ][ j ]", which is in coding order; Mesa
  takes raster. Sent in coding order, a stream with the default lists
  decoded no picture right on radeonsi; in raster order it matched, and so
  did one of asymmetric lists, so raster is not mistaken for its
  transpose (2026-10-24, both AMD GPUs).
- `IntraPicFlag` is set when every slice is I, `NoPicReorderingFlag`
  when `sps_max_num_reorder_pics` is 0, `NoBiPredFlag` when no slice is
  B, and `RapPicFlag` for NAL types 16 to 21.

### Surfaces, formats and readback

- Main and Main Still Picture decode into NV12 surfaces
  (`VAProfileHEVCMain`), Main 10 into P010 (`VAProfileHEVCMain10`,
  `VA_RT_FORMAT_YUV420_10`): two planes of little-endian 16-bit samples,
  the 10 bits in each sample's top bits.
- Pools, holds and readback are H.264's (above), in either format:
  `Frame::bit_depth` says which, and `copy_p010_to` copies two bytes a
  sample. The conformance window crops in chroma units, so a 4:2:0 frame
  is always of even size.
- The range extensions' streams, for a caller that lands them
  (`HevcDecoder::lands_range_extensions`), decode on the driver's profile
  of the stream's chroma format and depth, into its surfaces
  (`range_extensions_decoders`, as ffmpeg's VA-API decoder maps those
  formats; at 4:2:0 and 8 or 10 bits, the first whose surfaces the driver
  lists):

  | stream | profile | render targets | surfaces |
  |---|---|---|---|
  | 4:2:0 at 8, 10, 12 bits | `HEVCMain12` | YUV420, YUV420_10, YUV420_12 | NV12, P010, P012; P012 at 8 and 10 bits where NV12 or P010 is not listed |
  | 4:2:2 at 8, 10 bits | `HEVCMain422_10` | YUV422, YUV422_10 | YUY2, Y210 |
  | 4:2:2 at 12 bits | `HEVCMain422_12` | YUV422_12 | Y212 |
  | 4:4:4 at 8, 10, 12 bits | `HEVCMain444`, `HEVCMain444_10`, `HEVCMain444_12` | YUV444, YUV444_10, YUV444_12 | XYUV, Y410, Y412 |

  P012 is P010's two planes with 12 bits at the top of each sample. The
  rest are one plane of packed pixels (va.h's FOURCCs): YUY2 bytes Y0, Cb,
  Y1 and Cr for each two pixels, Y210 and Y212 the same in little-endian
  16-bit words with the bits at the top, Y410 one little-endian 32-bit word
  a pixel with Cb in bits 0 to 9, Y in 10 to 19 and Cr in 20 to 29, Y412
  four 16-bit words a pixel, Cb, Y, Cr and alpha, and XYUV four bytes a
  pixel, Cr, Cb, Y and a byte unused, in memory order, as DRM's `XYUV8888`
  and ffmpeg's VUYX. What iHD 26.3.5 on the Iris Xe lists (`vaapi-probe`,
  2026-11-27): `HEVCMain12` with P012 and P016 surfaces, of YUV420,
  YUV420_10 and YUV420_12 render targets, and a picture's decode into NV12
  fails (`vaEndPicture`'s invalid parameter, potluck job 78771). So
  its 4:2:0 streams at 8 and 10 bits decode into P012, the stream's samples
  at the top of each 16 bits (**measured**: the conformance suite's Main
  Intra streams at 640x360 and at 1366x766 in 16x16 CTBs and its Main 10
  Intra stream at 1280x720, frame for frame as ffmpeg's NV12 and P010, or as
  x265's reconstruction for the 1366x766 one, which ffmpeg's decode differs
  from, potluck job 79060). A frame answers the stream's
  `bit_depth`; `copy_into` narrows an 8-bit one into NV12 planes, each
  sample's top byte (`Frame::copy_converts`), and copies a 10-bit one into
  P010 planes as it lies;
  `HEVCMain422_10` with YUY2 and Y210; `HEVCMain422_12` with Y212, Y216 and
  P012; `HEVCMain444` with AYUV and XYUV (XYUV is the one without alpha);
  `HEVCMain444_10` with Y410; and `HEVCMain444_12` with Y412, Y212, Y416
  and P012. `Frame::is_packed` says a frame is of a packed surface, and
  `Frame::is_xyuv` that it is XYUV. An XYUV frame lands two ways. `Frame::write_4_4_4_to` has the driver's video
  processing write its crop's even width and height, from the crop's first
  pixel, into a `PackedTarget`: one plane of XYUV pixels in a caller's
  memory, imported as zero copy imports a caller's pages, where the import
  check passed XYUV ("The import check"), and declined otherwise. The
  graphics arm writes the frame so into a scratch of its device's, whose
  GPU then splits it into the guest's surface (`graphics::vaapi::xyuv`).
  On iHD, which writes rows of whole 64 bytes alone, a picture whose row of
  pixels is not (1366 wide: 5464 bytes) is written out to the next 64
  bytes, inside the scratch's pitch, whose padding no one reads
  (`PackedTarget::with_padding_unobserved`); a guest's buffer is declined
  such rows. **Measured** on the Iris Xe (2026-12-03, job 85799): 70
  4:4:4 pictures of the suite's streams, the 1366-wide stream's among
  them, written by the GPU as the CPU splits them, none declined.
  What it saves (**measured**, the Iris Xe of an i9-13900H, iHD 26.3.5,
  2026-11-23, `xyuv`'s ignored test over 40 pictures of x265's main444-360p
  and main444-720p-fade, each byte-equal to the CPU's split): the calling
  thread's CPU time a picture, from the driver's write to the pass's end,
  0.57 ms median and 0.87 ms mean, against 12.1 ms and 10.0 ms for the read
  back and the CPU's split; its wall time 2.1 ms median against 13.2 ms.
  Else, as every other packed frame, `ReadBack::copy_packed_into` reads it
  back through `vaGetImage` (an image of the surface's own format: there is
  no staged copy back of a packed surface, which has no host surface) and
  splits it on the CPU into two planes (`split_packed`): the luma, and
  each pair's Cb then Cr, a pair for each two pixels at 4:2:2 and for each
  pixel at 4:4:4; a byte a sample at 8 bits, and a little-endian 16-bit
  word deeper, its bits at the top, as the packed words already hold them
  and Y410's 10-bit fields are moved to. These are CoreVideo's two-plane
  formats of the chroma format and depth (`422v`, `x422`, `tv22`, `444v`,
  `x444`, `tv44`, and their full-range forms) and ffmpeg's NV16, P210,
  P212, NV24, P410 and P412. A P012 frame copies as P010's, two bytes a
  sample, into `tv20` or `tf20`. A decode's target (`super::target`) and the
  two-plane in-place write into a guest's surface (`Frame::write_to_guest`)
  take NV12 and P010 alone.

### What it refuses

With `Error::HevcBitstream(hevc::Error::Unsupported(..))`, before
anything reaches the GPU:
- profiles other than Main, Main 10, Main Still Picture and the range
  extensions (`general_profile_idc` 4), unless the compatibility flags
  name one of them;
- in the Main profiles, chroma other than 4:2:0, bit depths above 10, and
  the range extensions (`sps_range_extension_flag` and the PPS's);
- in the range extensions (`check_range_extensions`), monochrome, depths
  other than 8, 10 and 12 bits, separate colour planes, an SPS whose VUI
  does not read, which hides its extensions, extended precision processing,
  which A.3.5 allows only in its 16-bit profiles, and high precision
  weighted prediction offsets past 8 bits, whose offsets the slice header's
  parse holds to 8 bits' range;
- luma and chroma of different depths, and the screen content extensions
  (`sps_scc_extension_flag` and the PPS's).

With `Error::Unsupported`, as the SPS is taken: a Main 10 stream whose width
and height, each rounded up to 16, are both odd multiples of 16, on a driver
that a check at the display's first ask found to decode such a stream wrong
(`src/vaapi/va/main10_check.rs`; radeonsi's on UVD, [bugs.md](bugs.md), U45).

The codec module decodes the range extensions' streams it takes with their tools: the
SPS's nine range extension flags and the PPS's transform skip size,
cross-component prediction, chroma QP offset lists and SAO offset scales,
each held to 7.4.3.3.2's ranges, and a slice's
`cu_chroma_qp_offset_enabled_flag`. This module's accelerator decodes them
for a caller that lands them (`HevcDecoder::lands_range_extensions`,
which VideoToolbox's paravirtual decoders call), on the driver's profile of
the stream's chroma format and depth into its surfaces (`profile_for`, and
"Surfaces, formats and readback"), and refuses them for any other caller,
before anything reaches the driver, with `Error::Unsupported("HEVC range
extensions: its caller lands Main and Main 10 pictures alone")`. A stream
of a range extensions profile that is 4:2:0 and turns none of their tools
on, as a Main or Main 10 stream also is, decodes as Main's
(`is_range_extensions`). A driver with no decoder of the stream refuses it
with its own answer, as `HEVCMain444_12: the driver has no decoder`, or
`HEVCMain12: no YUV420_12 render targets`. iHD 26.3.5 on an Iris Xe lists
the six range extensions profiles' VLD decoders up to 16384x16384
(`vaapi-probe`, 2026-11-27; their surfaces in "Surfaces, formats and
readback"); radeonsi on the Radeon 780M lists none. The picture's
parameters go as va_dec_hevc.h's
`VAPictureParameterBufferHEVCExtension`, the base structure and the range
extensions' (`VAPictureParameterBufferHEVCRext`: the SPS's and the PPS's
flags, the chroma QP offset lists, the SAO offset scales and the transform
skip size) with screen content's zeroed, and each slice's as
`VASliceParameterBufferHEVCExtension`, whose range extension part holds the
prediction weights' offsets at 16 bits and
`cu_chroma_qp_offset_enabled_flag`: the whole structures in the usual
buffer types, as ffmpeg sends them for those profiles. NVDEC decodes them too
([nvidia.md](nvidia.md), "What it refuses").

Parameter sets, slice headers and pictures past the standard's ranges
are refused with `OutOfRange`, or the variant that names what they break
(`TooManyReferences`, `OverlappingSliceSegments` and the like), as bad
data.

A PPS with a tile column narrower than `MIN_TILE_COLUMN_WIDTH`, 128 luma
samples, is refused with `OutOfRange("ColumnWidthInLumaSamples")`. Main
allows none under 256, nor rows under 64 (H.265 A.3.2 to A.3.4); the
hardware decodes columns of 128 and 192 and rows of 16 on every frame, and
radeonsi decodes a column of one CTB of 64 wrongly with no error
(kvazaar's streams on a Radeon 780M, an Iris Xe and an x86-64 Mac's Intel
and AMD GPUs, 2026-11-08; the constant's doc). Rows of any height are
taken.

A picture whose current reference sets hold more than 8 pictures together
is refused by the VA accelerator with `Error::Unsupported`, before any of
it reaches the driver: va.h says `NumPocTotalCurr` "should be equal to or
smaller than 8", and radeonsi decoded such a picture wrongly with no error,
as ffmpeg's own VA-API decode did (kvz-720p-ref15 from its tenth picture
on, on the Radeon 780M, 2026-10-24; "Testing HEVC"). Each picture after
it is refused until an IRAP picture.

x265's streams of the range extensions decode where the driver lists the
decoder of their profile, render targets and surfaces, and are refused with
the driver's answer elsewhere. `HevcDecoder::new` checks the `hvcC` record's first SPS, the driver's
profile and its largest size, so that a session the driver cannot serve
fails when it is made.

## The VP9 decoder

VP9 decodes for VideoToolbox's paravirtual decoders alone: the device has no VP9 op, and its
caps entry (codec 3) is for the arm64 guest's decoder list ([devices.md](devices.md)).

### Shape

`vp9::Decoder<A: Accelerator>` (`src/codec/vp9`) does everything above a frame's compressed
header:
- a sample's frames: a superframe split by its index (Annex B), each frame's size checked
  against the bytes before the index; a sample with no index is one frame;
- each frame's uncompressed header (6.2, 7.2): its size coded or taken from the reference it
  names, the render size, the loop filter's deltas and the segmentation's features kept from
  frame to frame and set up again at an intra or error-resilient frame
  (`setup_past_independence`), the quantizer, the tiles, and the compressed header's size, which
  must lie in the frame;
- the eight reference slots, a frame that shows a slot (`show_existing_frame`), and each
  segment's quantizer scales and filter levels (8.6.1, 8.8.1, as libvpx derives them);
- before the accelerator: an inter frame's references in their slots, of its depth and
  subsampling, one of them at least at a scale it predicts from (twice its size to a sixteenth,
  8.5.2.3), as libvpx and ffmpeg ask; a frame past 16384 a side (`MAX_SIDE`), which no lab
  driver decodes;
- the sample's picture: the last frame it shows. A sample of spatial layers, a video call's,
  holds the picture at each size, smallest first, every layer a shown frame (**read** from
  libvpx's own test stream of them), and libvpx's decoder answers the last. On Windows such a
  sample is refused, as its driver drops frames of it and does not say so ([bugs.md](bugs.md),
  U39).

A frame that does not decode leaves the slots and the kept state as they were. The
interpolation filter goes in libvpx's numbering (EIGHTTAP 0, EIGHTTAP_SMOOTH 1), which
va_dec_vp9.h and NVDEC take.

The VA accelerator (`src/vaapi/va/vp9.rs`) sends each frame whole, its uncompressed header
first, as one slice (`VA_SLICE_DATA_FLAG_ALL`), with a `VADecPictureParameterBufferVP9` (the
eight slots' surfaces, `VA_INVALID_SURFACE` for an empty one, and the two headers' sizes) and a
`VASliceParameterBufferVP9` holding each segment's reference and skip features, where
segmentation is on, and its derived scales and filter levels, as ffmpeg's `vaapi_vp9.c` fills
them. The map's prediction probabilities go as 255 where its update is not temporal.

### Surfaces and what it refuses

- A frame decodes on the VA profile of its VP9 profile (`VAProfileVP9Profile0` to `3`) into
  surfaces of its chroma format and depth, the ones HEVC's range extensions decode into
  ("Surfaces, formats and readback"): 4:2:0 into NV12, P010 and P012 at 8, 10 and 12 bits,
  4:2:2 into YUY2, Y210 and Y212, and 4:4:4 into XYUV, Y410 and Y412 (`vp9_decoder`). It does so
  where the driver's VLD config of the profile makes their render targets, lists the surfaces
  (`vaQuerySurfaceAttributes`) and takes the frame's size (`Vp9Decoder::supports`, which answers
  the guest's stream at its session's start).
- iHD 26.3.5 on the Iris Xe lists AYUV and XYUV surfaces for profile 1, P010, P012 and P016 for
  profile 2, and Y410, Y412 and Y416 for profile 3, though its profile 1 and 3 decoders make
  4:2:2 render targets. It decodes no 4:2:2 VP9: forced into YUY2, Y210, Y212, Y216, XYUV, AYUV,
  Y410, Y412 or Y416 surfaces, a 4:2:2 frame's `vaEndPicture` fails. It decodes 12-bit 4:2:0
  into P012 and P016 alike, and 4:4:4 at 12 bits into Y412 and Y416 alike (**measured**, potluck
  job 77586, 2026-11-27; the table is `src/vaapi/va/vp9.rs`'s module doc).
- One context and pool take a stream's frames of one format at every size up to the one its
  session gives the stream (`Vp9Decoder::make_room_for`), or the largest so far where that is
  larger, so that a stream of spatial layers, whose first frame is its smallest, decodes on one;
  each frame decoded at its own size into a surface of the pool; a frame larger on a side
  makes a new context, as large as both on each side, and its references stay the surfaces of
  the frames its slots hold, of the context before. With a context for each size, radeonsi
  decoded the first frame after a change of size and the frames after it wrongly, with no
  error, as ffmpeg's own VA-API decode does, frame for frame (**measured**, the resizing stream
  below on a Radeon 780M, Mesa 26.2.6, potluck jobs 79740 and 79744,
  2026-12-02).
- Refused with `Error::Vp9Bitstream(vp9::Error::Unsupported(..))`, before anything reaches the
  driver: 4:4:0, VP9's RGB colour space (a frame's `color_space` 7, or `vpcC`'s matrix
  coefficients 0 in profile 1 or 3), a chroma format the profile does not code (4:2:0 in
  profile 1 or 3, any other in profile 0 or 2), and a depth it does not (profiles 0 and 1 code
  8 bits, profiles 2 and 3 code 10 and 12). A frame that predicts from an
  empty slot, as a stream started after its key frame does, is a picture's error, until a key
  frame fills the slots.
- Malformed superframe indexes and headers are refused as bad data, with nothing taken from a
  field before it is checked against the bytes (the codec module's fuzz targets `vp9-streams`
  and `vp9-samples`).

The tree's two libvpx streams (`src/codec/vp9/tests`: 640x360, profile 0 and profile 2, three
superframes each with a hidden altref frame) decode frame by frame equal to vpxdec's MD5s
(the ignored `vaapi::va::vp9` tests): on the RX 7900 XTX's radeonsi (potluck job 77352)
and the Iris Xe's iHD (potluck job 77387), 2026-11-27. Its seven streams of the other
formats (352x288, 20 frames, two superframes each: profile 2 at 12 bits, profile 1 at 4:2:2 and
4:4:4, profile 3 at 4:2:2 and 4:4:4 at 10 and 12 bits) decode the same way where the driver
lists their decoder and surfaces: on the Iris Xe the 12-bit 4:2:0 one and the three 4:4:4 ones,
and on the RX 7900 XTX none (potluck jobs 77605 and 77604, 2026-11-27). Its
stream whose inter frames change size (352x288, 30 frames of one pass, made 176x144, 264x216,
352x288 and 320x240 between inter frames) decodes the same way, every frame at its own size, on
radeonsi (a Radeon 780M, potluck job 79777) and iHD (the Iris Xe, job 79848), 2026-12-02, and on
vaon12 of Mesa 26.3.2 (a UHD 630 under Windows, job 118332), 2026-12-24.

## The encoders

H.264 (Constrained Baseline, Main, High) and HEVC (Main, Main 10, and
Main 4:2:2 10, Main 4:4:4 and Main 4:4:4 10 where the driver lists them,
as iHD does) on `VAEntrypointEncSlice`, or on `VAEntrypointEncSliceLP`
where it has that one alone, with the parameter sets and slice headers ours,
handed to the driver as packed headers. The driver writes the slice data,
and on radeonsi the parameter sets as well (below).

The portable half is the codec module's (`src/codec/encode.rs`); the rest
is the `vaapi` module's.

| what | where |
|---|---|
| Settings, input frames, samples, profiles and rate control. Plain Rust | `src/codec/encode.rs` |
| SPS/VUI/PPS/slice headers, `avcC`, levels (Table A-1) | `src/codec/encode/h264.rs` |
| VPS/SPS/VUI/PPS/slice segment headers, `hvcC`, levels (Tables A.8, A.9) | `src/codec/encode/hevc.rs` |
| Picture types and order, references, decode times | `src/codec/encode/gop.rs` |
| The configuration record of the parameter sets the hardware writes, and samples without them (NVENC's guest encoders' too) | `src/codec/encode/record.rs` |
| Our rate control under a hard limit (below) | `src/codec/encode/limit_rate.rs` |
| The core over an `Accelerator` trait, as `h264::Decoder` is | `src/codec/encode/encoder.rs` |
| libva's encode binding, checked against the headers | `src/vaapi/va/ffi/encode.rs` |
| The driver's encoder attributes | `src/vaapi/va/encoder/caps.rs` |
| The VA accelerator: config, context, surfaces, buffers, coded buffer | `src/vaapi/va/encoder/accelerator.rs`, `params.rs`, `surfaces.rs` |
| Whose QP the driver codes an HEVC P picture at, checked on it | `src/vaapi/va/encoder/picture_qp.rs` |
| What a check of the driver answered, kept for its display | `src/vaapi/va/learned.rs` |
| `VideoEncoder` | `src/vaapi/va/encoder.rs` |
| The checks' tool | `examples/vaapi-encode/` |

The codec module's half names no libva type: the headers, the levels, the
GOP planning (`KeyFrames`, `DecodeTimes`), the configuration records
(`Record`) and the rate control are plain Rust, tested on any host.

### What the driver offers

Asked 2026-10-24 on both AMD GPUs, Mesa 26.2.4. The answers are the same on
both nodes, and for every profile but where shown. libva-utils' `vainfo -a`
prints them.

| attribute | H.264 (CB, Main, High) | HEVC (Main, Main 10) |
|---|---|---|
| RT formats | 0x1 (YUV420) | 0x101 (YUV420, YUV420_10) |
| rate control | 0x416: CBR, VBR, CQP, QVBR | the same |
| packed headers | 0x1f | 0x1f |
| references (L0, L1) | 0x10002: 2 and 1 | 0x1: 1 and 0, so no B pictures |
| slices, structure, quality range | 0x80, 0x26, 0x20 | the same |
| largest picture | 4096x4096 | 8192x4352 |
| HEVC features | | 0x10541050: AMP, SAO, strong intra smoothing, constrained intra, transform skip, cu_qp_delta, deblocking disable supported; none required |
| HEVC block sizes | | 0xcf: CTB 64, min CB 8, TB 4 to 32, transform depth 0 |

On the Iris Xe (iHD 26.3.5, potluck job 78571), HEVC Main 4:2:2 10
(`VAProfileHEVCMain422_10`) encodes on `EncSlice` alone, YUV422_10 among its
RT formats, and its surfaces are YUY2 and Y210, packed, of one plane each.
Main 4:4:4 and Main 4:4:4 10 (`VAProfileHEVCMain444`, `VAProfileHEVCMain444_10`)
encode on `EncSliceLP` alone, from packed surfaces too, XYUV and Y410 among
them. A P picture there is a B slice, with its one reference in both lists
([bugs.md](bugs.md), U48).

### Packed headers: radeonsi writes its own

The parameter sets that come out are not the ones packed. Measured
2026-10-24 on the RX 7900 XTX by writing the packed sets ahead of the
hardware's in one stream and reading both with ffmpeg's `trace_headers`
(`vaapi-encode` writes `PREFIX.packed.record` and `PREFIX.record`):

- H.264 High, 1080p: `transform_8x8_mode_flag` 1 became 0, and the VUI's
  bitstream restriction changed (`max_bytes_per_pic_denom` 2 to 0,
  `max_bits_per_mb_denom` 1 to 0, both `log2_max_mv_length` 15 to 16).
- HEVC, 1080p: `pic_height_in_luma_samples` 1080 became 1088, cropped by a
  conformance window; both `max_transform_hierarchy_depth`s 0 became 4, though
  the driver reports a depth of 0; `bitstream_restriction_flag` became 0.
- HEVC at 96x64: our 136x128 became 192x128, with a wider window.

radeonsi's UVD encoder (an RX 550, Polaris 12, Mesa 26.2.6) writes an SPS of
its own too, from the one packed: the frontend parses ours into the
sequence's description (`picture_hevc_enc.c`), and `radeon_uvd_enc_write_sps`
writes the picture's size rounded up to a width of 64 and a height of 16,
with the conformance window ours carried (**read**). So a 1080-row SPS with
no window came out as 1088 rows with none, and 1368 columns with a window of
2 as 1408 with the same 2: 1920x1088 and 1406x768 shown, where VCN (a Radeon
780M) adds the window and iHD (an Iris Xe) writes ours as it is (**measured**,
2026-12-03, jobs 85404, 85407, 85406 and 85439 to
85441). ffmpeg n9.0.2's `hevc_vaapi` showed 1920x1080 and 1366x768 on all
three: it codes at the alignment the driver states (above, "Small and odd
sizes"), as ours now does, and the window the driver keeps covers the
rounding. `the_sps_the_driver_writes_shows_the_asked_rectangle`, a card test,
reads back the SPS each driver writes.

The colour, range and timing that the VUI carries came through: ffprobe
reads them back. Whether the driver parses our packed sets or builds its
own from the parameter buffers is not measured. So the configuration
record is made from the parameter sets the hardware emits with each IDR
picture: the first sample carries the record it belongs with, and
`configuration()` before the first frame is only ours.

### Shape

- **Frames go in display order**, NV12 or P010 in host memory, with any
  stride. A 4:2:2 or 4:4:4 frame is never uploaded: its input is an import
  of packed pixels alone (below). Samples come out in decode order: length-prefixed NAL units with
  4-byte lengths, no parameter sets and no AUD, with PTS, DTS, duration,
  picture type, sync and dependency flags. The first sample after the
  parameter sets change carries the new record.
- **Pictures.** IDR at the first frame, at a forced key frame, where the
  interval in frames or in time stamp ticks runs out, and 2^30 frames
  after an IDR picture at the latest. So a picture's place in display
  order from its IDR picture is at most 2^30 - 1, and its order count,
  twice that in H.264 and that in HEVC, within the 32 bits H.264 8.2.1 and
  HEVC 8.3.1 allow (`MAX_ORDER` in `src/codec/encode/gop.rs`).
  H.264 Main and High put one B picture between references, L0 two
  references and L1 one, where frames may be reordered and held back. A
  run of B pictures is closed with a P before an IDR. HEVC and Constrained
  Baseline are I and P only.
- **Frames in coding order** (`EncoderSettings::coding_order`) come as
  an encoder above sends them, each at its own place (its PTS a whole
  number of frame durations from 0), and are planned as they come
  (`CodingOrder`), each as the kind of picture [devices.md](devices.md)
  gives for its place. Two references are held. The samples' DTSes are a
  grid of frame durations from one before the first frame's.
- **Time stamps.** Each sample's DTS is the PTS of the frame sent in its
  place: without reordering DTS equals PTS, and with it `I0 P2 B1` gets
  DTSes 0, 1 and 2 frames, so a B picture's is after its PTS. The DTSes
  increase.
- **Levels** are the lowest that fit the coded size, frame rate, peak
  bitrate and references, or the one asked for where it fits them.
- **Rate control**: CQP, CBR, VBR (average and peak) and QVBR, with an HRD
  buffer of one second at the peak. The bitrate, the frame rate and the
  key-frame interval change mid-stream from the next picture; the mode
  does not.
- **An HEVC P picture's own QP** reaches radeonsi's encoder on UVD, which codes
  each picture at the last key frame's, only where the picture is rendered as
  an I picture first (bugs.md, U44). Whether a driver needs that is checked on
  it, once a display, as its first HEVC encoder is made
  (`src/vaapi/va/encoder/picture_qp.rs`).
- **The quality level**, 1 the best of the range `VAConfigAttribEncQualityRange`
  lists where that is VA's scale of up to 7, as iHD's is (**measured**, Iris Xe,
  iHD 26.3.5, 2026-12-24), and one of radeonsi's 32, which are in no order
  (`quality_level` in `crates/reims-vgpu/src/graphics/vaapi/encode.rs`), is
  rendered alone, first, where a picture sends its misc
  buffers (IDR pictures and a rate control change). Where the driver
  refuses it, the nearest level it takes is rendered in its place, the
  better quality first at a tie, before the picture's other buffers, and
  the session keeps the level taken (`src/vaapi/va/encoder/accelerator.rs`'s
  docs, "The quality level"). iHD 26.3.5's HEVC encoder takes 1, 4 and 7
  alone and, sent the level with the picture's other buffers, answers
  success for a level it refused and codes at it (bugs.md, U37): so there
  2 codes at 1, 3 and 5 at 4, and 6 at 7. radeonsi takes every level of
  its range (a Radeon 780M took level 2, job 79256). reims-vgpu counts a
  session whose level the driver refused as
  `video-encode-quality-level-adjusted`, and logs it once a session; the
  guest's stream is coded as it asked in every other way.
- **Small and odd sizes.** Below the driver's minimum (128x128, HEVC
  130x128) the picture is padded up to it. Every size is padded to the
  coded size by repeating the last column and row, and the SPS crops back
  to the picture (frame cropping, or the conformance window). The coded
  size is a multiple of the codec's block (16 for H.264, the minimum CB
  for HEVC) and of the alignment the driver states for the config's
  surfaces (`VASurfaceAttribAlignmentSize`, which va.h calls "an add-on
  requirement to surface_width and surface_height"), the wider of the two
  in each dimension. radeonsi states 64x16 for HEVC and 16x16 for H.264 on
  an RX 550 and a Radeon 780M, and iHD none on an Iris Xe (**measured**,
  2026-12-03, jobs 85418, 85437 and 85417), so 1920x1080
  HEVC is coded at 1920x1088 there with a window of 8 rows, and 1366x766 at
  1408x768. The surfaces the encoder makes, and the inputs it imports, are
  of the coded size, and an upload or the GPU's fill repeats the last
  column and row into the margin (`surfaces.rs`; `super::fill` in
  reims-vgpu), so no undefined byte is coded. Odd widths and heights are
  refused, since 4:2:0 cannot crop by one; 4:2:2's are refused alike.
- **Upload.** The first frame tries `vaDeriveImage`, then falls back to
  `vaPutImage` through an image. radeonsi derives NV12 and P010 encode
  surfaces on both nodes. On 1080p H.264 CQP, Derive ran 231.5 fps on Navi
  31 and 191.9 on Phoenix, against 188.4 and 188.8 for PutImage (single
  runs, 2026-10-24).
- **An imported input** (Unix). Another device's dma-buf, imported on the
  encoder's display as an NV12 or P010 surface of its coded size
  (`import_input`, through DRM PRIME, as a decode's targets are), takes
  a frame that device wrote, margin included, and `encode_target` codes
  it without reading the frame's planes. An import of another shape is
  refused, and a stalled frame's import is kept until its session ends.
  Main 4:2:2 10's input is one plane of Y210 (`TargetFormat::Y210`), each
  pixel a 32-bit word of its luma sample and its pair's Cb or Cr, 16 bits
  each with the 10 at the top, since iHD lists no 4:2:2 input of two
  planes; the SPS says `chroma_format_idc` 2, and the conformance window
  crops rows one by one. Main 4:4:4's is one of XYUV and Main 4:4:4 10's
  one of Y410, a word of each pixel's three samples.
  The input is laid out as `input_layout` says: as the driver lays out its
  own inputs where it lays them out in Intel's Y tiles or Tile4, and linear
  otherwise, at rows of the coded row's bytes rounded up to 256, the
  chroma plane right after the coded rows. iHD's own inputs are in Y
  tiles, or by its sources in Tile4 on Meteor Lake and later and on the
  Arc cards, where no input of ours has run ([bugs.md](bugs.md), U32), and
  it codes a linear import's frames otherwise than their
  upload: on an Iris Xe (iHD 26.3.5), H.264's P pictures at 640x360 and
  smaller and every HEVC Main 10 picture differed, while a Y-tiled
  import laid out as iHD's own coded as the upload did, byte for byte, in
  every profile at five sizes up to 1080p, wherever two uploads coded the
  same bytes (HEVC Main at 640x360 and 1080p differs from one upload to
  the next). radeonsi's own inputs are in AMD's 64 KiB swizzle, and a
  linear import codes as the upload does there. The measurements are in
  `src/vaapi/va/encoder.rs`'s docs, "Imported inputs". The import's
  dma-buf is declared at the layout's bytes, not at a larger allocation:
  iHD read a Y210 import declared at its 393216-byte block, for a
  360448-byte layout, at 8 bytes a pixel and coded it at 9.4 dB luma, and
  coded the same input at 59.3 dB declared at 360448 (reims-vgpu's
  `graphics/vaapi/fill.rs` docs).

### API

```rust
let mut settings = EncoderSettings::new(encode::Profile::H264High, 1920, 1080);
settings.frame_rate = FrameRate::new(30, 1);
settings.timescale = 600;                                  // ticks of pts and duration
settings.rate_control = RateControl::VariableBitRate {
    average_bits_per_second: 6_000_000, peak_bits_per_second: 9_000_000 };
settings.key_frame_interval = Some(60);                    // and/or _duration in ticks
let mut encoder = VideoEncoder::new(&display, settings)?;  // Unsupported: what the driver lacks

let coded: Vec<Coded<Error>> = encoder.encode(&InputFrame {
    planes: [Plane { data: y, bytes_per_row }, Plane { data: uv, bytes_per_row }],
    pts, duration, force_key_frame: false, id })?;         // none yet, or several
// each Ok(EncodedSample), or Err(FailedSample { id, error }) for its frame alone
let rest: Vec<Coded<Error>> = encoder.flush();             // more frames may follow
encoder.configuration();                                   // avcC or hvcC in use
encoder.set_rate_control(..)?; encoder.set_frame_rate(..)?; encoder.set_key_frame_interval(..);
encoder_support(&display);                                 // the profiles the driver encodes
let layout = encoder.input_layout();                     // Unix: Y tiles or Tile4 on iHD, else linear
let input = encoder.import_input(fd, size, planes, layout.tiling, keep)?; // a dma-buf of input_shape()
encoder.encode_target(&input, &frame)?;                    // the frame another device wrote there
```

`EncoderSettings` also takes the colour, the range, the sample aspect
ratio, reordering, the maximum frame delay, the level, the entropy coder
and VA-API's quality level.

### Testing

On any host, the codec module's unit tests (`cargo nextest run -p
reims-vgpu-video -E 'test(/^codec::/)'`; `cargo xtask check` runs them with the rest) test
the portable half: headers parsed back with the module's own H.264 parsers
and bit readers, GOP planning, and the core on a fake accelerator.

On both AMD GPUs, a script not in this repository encoded ffmpeg's
synthetic sources (`testsrc2`, `mandelbrot`, `smptehdbars`, noise) through
`examples/vaapi-encode` (`VideoEncoder`). ffmpeg checked the results, and
nothing more: a decode under `-xerror` and every `-err_detect` check, of
the MP4 and the Annex B stream; PSNR and SSIM against the source; the
bitrate against the target; the GOP, time stamps and sync flags against
ffprobe's packets and frames; and the stream's profile, format and size.
H.264 was also decoded by our own decoder, and its frames' MD5s compared
with ffmpeg's.

Run 2026-10-24 on both AMD GPUs, Mesa 26.2.4, 40 cases on each node:

| GPU | result |
|---|---|
| Navi 31, `renderD128` | 40 of 40 pass |
| Phoenix, `renderD129` | 40 of 40 pass |

- **Both GPUs wrote the same bitstreams** in every case but QVBR (the same
  sizes, PSNR and SSIM); QVBR differed by 0.3% in size.
- **Decoding.** Every MP4 and Annex B stream decoded without an error. Every
  H.264 case decoded bit-exact on our decoder, the record-changing one
  included.
- **The cases.** H.264 CB, Main and High, and HEVC Main and Main 10, at
  1080p (P010 for Main 10), 720p, 480p, CIF noise, 4K (H.264 level 5.1),
  96x64 and 200x120 below the minimum, and 1366x768. Modes CQP, CBR, VBR
  and QVBR; B pictures off and 1 to 3; forced key frames; an interval in
  frames and in ticks; a mid-stream bitrate change; full range and BT.709
  colour; CAVLC; PutImage.
- **Quality.** 1080p `testsrc2` at CQP 24/26/28: PSNR 46.1 dB, SSIM
  0.997, 7.9 Mbit/s. HEVC at 26/28/30: 46.5 dB at 8.0 Mbit/s. Main 10:
  46.5 dB.
- **Bitrate**, as a share of the target over 2 to 3 s: CBR 0.92 (H.264
  4 Mbit/s), 0.93 and 0.96 (5 Mbit/s noise); VBR 0.87 to 1.06; QVBR 0.93.
  A change from 2 to 6 Mbit/s at frame 45 gave 2.0 then 5.1 Mbit/s.
  In another run that day, static bars at VBR 1 Mbit/s came to 0.02 of
  the target: VBR does not stuff.
- **Keys and sync.** ffprobe's key flags matched our sync flags in every
  case. A 30-frame interval with key frames forced at 10 and 47 gave keys
  at 0, 10, 40, 47 and 77.
- **Speed and hardware.** 1080p H.264 ran 177 to 276 fps through
  `VideoEncoder` (single runs over SSH, upload included); 4K ran 66 to 72
  fps. Every run's fdinfo showed `drm-engine-enc` time (VCN): 199 to 366
  ms for 90 frames of 1080p H.264.
- **B pictures** (Navi 31, 1080p CQP 26/28/30): none gave 7.50 Mbit/s at
  45.4 dB. One gave 6.61 at 44.4, two 6.71 at 44.0, and three 6.55 at
  43.8; B pictures are coded at QP 30. At VBR 3 Mbit/s (mandelbrot 720p),
  none gave 3.11 Mbit/s at 38.4 dB, one 2.62 at 38.1, and two 2.76 at
  38.7. So there is one: it costs one frame of
  delay, and two were not clearly better in these short runs.

### The bitrate floor

No rate under 32,000 bit/s reaches the driver (`MIN_BITS_PER_SECOND` in
`src/vaapi/va/encoder/params.rs`, ours). An average, a peak or a constant rate
under it is raised to it, and with it the HRD buffer, which is a second at
the peak, or half a second under a limit. Without it, an average of 1
would reach radeonsi as a VBR of 1 bit/s, with a buffer of 1 bit, three
quarters full at 0.

The floor is where VCN's output has stopped falling, measured with a sweep
script not in this repository on both AMD GPUs (Mesa 26.2.4, 2026-10-24).
Each run was ordinary rate control: 90 frames at 30 fps, VBR peaking at
1.5 times the average, with the buffer at one second of the peak. The
sweep halved the average from 1 Mbit/s and stopped at the first step
whose output fell by less than 2%. Both GPUs gave the same bytes in every
run. Rates are bit/s of the samples:

| profile | source | sweep's last step: asked, got | at 32,000 |
|---|---|---|---|
| H.264 High | `testsrc2` 640x480 | 31,250: 294,290 | 294,376 |
| H.264 High | `mandelbrot` 640x480 | 62,500: 336,106 | 336,938 |
| H.264 High | `testsrc2` 1280x720 | 125,000: 597,864 | 603,480 |
| H.264 High | `mandelbrot` 1280x720 | 250,000: 732,024 | 740,042 |
| H.264 High | `testsrc2` 1920x1080 | not swept | 1,047,296 |
| H.264 High | `testsrc2` 3840x2160 | not swept | 3,161,930 |
| HEVC Main | `testsrc2` 640x480 | 31,250: 95,426 | 95,426 |
| HEVC Main | `mandelbrot` 640x480 | 15,625: 68,829 | 69,429 |
| HEVC Main | `testsrc2` 1280x720 | 31,250: 169,624 | 169,624 |
| HEVC Main | `mandelbrot` 1280x720 | 31,250: 141,957 | 142,493 |
| HEVC Main | `testsrc2` 1920x1080 | not swept | 339,960 |
| HEVC Main | `testsrc2` 3840x2160 | not swept | 857,213 |

- **Where it bottoms out.** H.264's output stops at 291 to 337 kbit/s at
  640x480, and at 598 to 740 at 720p. HEVC's stops three to five times
  lower. HEVC `mandelbrot` at 640x480 is the one case still falling under
  62,500 (92,765 there, 69,258 at 31,250); every case had stopped by
  31,250.
- **At the floor.** Each source ran at 32,000 peaking at 48,000, and at
  32,000 peaking at 32,000, as an average under the floor reaches the
  driver. The second was within 0.3% of the first in every case. No run
  printed an error, and the kernel log showed no reset or ring timeout on
  either GPU. A stream under a hard limit takes no floor: our rate control
  (below) raises the QP as far as 51.
- **Not measured:** content harder than `mandelbrot` near the floor, and
  sizes under 640x480, whose output at the floor may be over what the
  encoder could make at a lower rate.

### Rate control under a hard limit

A hard limit holds a stream to a number of bytes over any window of decode
time (`EncoderSettings::hard_limit`). radeonsi's VBR and CBR pass the HRD
buffer they are given, and no parameter the driver reads holds them to it
but a minimum QP picked for the content (below; [bugs.md](bugs.md), U14),
so a stream held to a limit is not given to them. Ours (the codec module's
`src/codec/encode/limit_rate.rs`, driven by `src/codec/encode/encoder.rs`'s
`encode_planned`):

- **The driver runs a constant QP.** The config asks for `VA_RC_CQP`, and
  no rate control or HRD buffer is sent (`StreamParams::picture_qp`). Each
  picture's QP is its slice header's `slice_qp_delta` over the PPS's 26,
  which Mesa takes as the picture's QP (`picture_h264_enc.c:259` and
  `picture_hevc_enc.c:263` in Mesa 26.2.4's `src/gallium/frontends/va/`).
- **The limit is held over the pictures.** No second of decode time holds
  more than the buffer and a second at the peak; the pictures to the next
  key frame share the stream's average.
- **A picture that passes its second is coded again**, at a QP that fits
  as predicted, four tries at most, in place on the same context. Mesa
  keeps its DPB by reconstructed surface, so the try takes the same slot
  (`picture_h264_enc.c:79-126`). The VCN takes its references as DPB slots
  (`:236-254`; `src/gallium/drivers/radeonsi/mm/radeon_vcn_enc.c:546`) and
  `frame_num` from the slice (`radeon_vcn_enc_1_2.c:329`), not from the
  counters Mesa moves at each `vaEndPicture` (`va/picture.c:449-455`). A
  try moves Mesa's two-step eviction (`picture_h264_enc.c:55-77`) only of
  DPB entries the picture's `ReferenceFrames` do not list, which are ones
  we have let go.

It needs a driver with `VA_RC_CQP`. VA-API has no way to ask whether a
driver's own rate control keeps its buffer, and no driver here does.

**What radeonsi does with the rate parameters**, measured on the RX 7900
XTX (2026-10-24), each a parameter changed alone from a VBR with a buffer
the key frames pass:

- the HRD buffer's size and initial fullness changed no picture's size:
  the first IDR picture took 600 kbit of a 258 kbit buffer. Mesa sends the
  firmware the buffer and `enforce_hrd` 1 (`va/context.c:344`, `:374`;
  `radeon_vcn_enc.c:346`, `:377`, read in Mesa 26.2.4's source). A probe
  on libva written from scratch (not in this repository; [bugs.md](bugs.md),
  U14) shows it: VBR or CBR at 1 Mbit/s with a 0.5 Mbit buffer made key
  frames 2.09 to 2.44 times the buffer, on both GPUs;
- `VAEncMiscParameterTypeMaxFrameSize` was not applied to the first
  picture and loosely after it: the second IDR took 374 kbit of a 258
  kbit cap, P pictures 110 kbit of 17. In the probe, a cap at the
  buffer left the first key frame at 2.09 times it;
- `initial_qp` and `window_size` are not read (`picture_h264_enc.c:360-404`
  reads neither), and a slice's QP is not used under VBR;
- `min_qp` is applied, the first picture's too, but the floor that holds a
  stream is the content's: one that holds expensive key frames costs a
  cheap key frame the quality it could have had;
- a cap or a QP per picture, sent with the picture, made the firmware's
  rate control erratic: P pictures filled their caps and key frames went to
  QP 51; tries in place under VBR fed it their sizes;
- CBR passed the buffer as VBR did.

A try cannot run on a new context over the same surfaces, so tries run in
place: Mesa marks the surfaces `is_dpb` with the old context's DPB
buffers, and the first picture on a new context failed `vaRenderPicture`
with `VA_STATUS_ERROR_INVALID_PARAMETER`, then crashed the process in
`vaEndPicture`, with no GPU reset (measured on radeonsi, Mesa 26.2.4).

### Limits

- HEVC has no B pictures: the driver offers no list 1.
- Odd sizes are refused (4:2:0 crops by two).
- The mode of rate control is fixed for a stream.
- The slice headers that come out were not compared with the packed ones,
  as the parameter sets were.
- One slice a picture; no intra refresh, ROI or multipass, though the
  driver lists the first two.

## Testing

### On any host

The codec module's unit tests (`cargo nextest run -p
reims-vgpu-video -E 'test(/^codec::/)'`) test the portable layer. The streams for them are
written in the tests from the standard's syntax. They cover what x264 does
not write:
- order count type 1 with non-reference pictures;
- type 2 across a `frame_num` wrap;
- long-term references and MMCO 1 to 6;
- operation 5's reset and bump;
- list modification, and the gap process;
- references refused when missing.

The graphics arm's tests are reims-vgpu's `graphics::vaapi` tests, on
driver answers the tests make up (`src/graphics/vaapi/tests.rs`), and the
host session's on the fake platform (`video_host`'s tests).

### On a VA-API GPU

The module's ignored tests need a VA-API GPU and the installed headers:
the binding's layouts against libva's headers, the import check's sweep,
the bounded waits ("Waiting for the GPU", "Its tests"), two threads'
decoders let go while the other decodes, decoders let go while others
decode at full pace, and short decoders let go beside a long one, whose
pictures they are to match and, on Windows, whose memory they are to
leave flat ("On Windows a teardown waits for the display's other
contexts"; on a driver with no H.264 encoder, such as
vaon12 on the UHD Graphics 630, `RVG_VA_H264` names an Annex B stream to
decode):

```sh
cargo nextest run -p reims-vgpu-video --run-ignored only -E 'test(/^vaapi::/)'
```

The hardware checks, from the checkout's root on a Linux host with libva
and the oracles below:

```sh
crates/reims-vgpu-video/tools/h264-check.sh /dev/dri/renderD128
crates/reims-vgpu-video/tools/hevc-check.sh /dev/dri/renderD128
```

With `RVGV_TARGETS=1` each decodes the same streams into targets
(`common/framemd5.rs`'s `--targets`): each picture of a codec and format
the driver's check passes, references too, goes into memory of the
example's, is hashed there and is written over at once, and the memory
written over last takes the next picture. So a driver that read one
reference from its target would fail. A picture that went elsewhere ends
the run. Run both ways after a change to the decoders.

Streams, references and logs go to `build/h264-check/` and
`build/hevc-check/` (or `RVGV_H264_OUT` and `RVGV_HEVC_OUT`), which are
reused between runs and never committed. Each script runs in a potluck job
that holds the render node's GPU (`--gpu`).

**x264, x265, kvazaar and ffmpeg are test oracles.** x264 0.165.3222
writes the H.264 streams, from ffmpeg n9.0.2's `testsrc2` with noise.
ffmpeg decodes each in software (`-hwaccel none -pix_fmt nv12 -f
framemd5`) for the reference MD5 of every frame. None is linked into
anything. None of their output is committed, and the product never calls
them.

Each H.264 stream is decoded three times, and every frame's NV12 MD5 must
equal ffmpeg's:
- from its MP4 (the `avcC` record, length-prefixed samples), in display
  order;
- as Annex B, in display order;
- in decode order, compared as a set.

Then:
- 2- and 3-byte NAL lengths;
- destination strides padded by 192 bytes;
- a caller holding 24 frames;
- a mid-stream switch from Baseline 720p to High 1080p;
- an interlaced (MBAFF) stream and a fake-interlaced one, which must be
  refused;
- the crafted streams ("Crafted streams", above).

What each stream holds, as `h264-info` reads it:

| stream | frames | profile, POC type | slices a picture | I pictures | B, refs, MMCO | other |
|---|---|---|---|---|---|---|
| baseline-720p | 90 | 66, type 2 | 4 | 2 IDR, 1 non-IDR | none, 3 refs | CAVLC |
| baseline-720p-poc1 | 90 | 66, **type 1** | 4 | 2 IDR, 1 non-IDR | none | baseline-720p's SPS rewritten by `h264-poc1` |
| baseline-1080p | 45 | 66, type 2 | 2 | 1 IDR, 1 non-IDR | none, 2 refs | |
| main-720p | 120 | 77, type 0 | 2 | 2 IDR, 1 non-IDR | 176 B slices, B-pyramid, 4 refs, MMCO 1 x56 | CABAC, weighted P (58 tables), 216 list modifications |
| main-1080p-opengop | 90 | 77, type 0 | 3 | 1 IDR, 3 non-IDR (open GOP) | 57 B slices, MMCO 1 x15 | 765 list modifications |
| high-720p-cqm | 60 | 100, type 0 | 3 | 1 IDR, 1 non-IDR | strict B-pyramid, MMCO 1 x26 | 8x8 transform, asymmetric PPS scaling matrix |
| high-1080p | 120 | 100, type 0 | 4 | 2 IDR, 1 non-IDR | 348 B slices, MMCO 1 x52 | JVT default matrices, implicit weighted B, direct auto |
| high-1080p-deep | 60 | 100, type 0 | 1 | 1 IDR | 8 B-frames, 16 refs (DPB 16) | |
| high-1080p-fakeint | 30 | 100, type 0 | 1 | 1 IDR | 19 B slices | `frame_mbs_only_flag` 0, all frames: refused |

The results are those of "Crafted streams": 62 of 62 on both AMD GPUs
(2026-10-24), and on the Iris Xe and a third Radeon 780M (2026-11-07,
"Testing HEVC"), every frame of every stream matching in every form, and the
interlaced streams refused with "interlaced: the SPS's
frame_mbs_only_flag is 0". high-1080p holds a PPS's lists to fall back by
rule A where the SPS has no matrix (7.4.2.2): by rule B, JVT's defaults
become flat lists and none of its frames matches.

### Testing HEVC

**On any host**, the codec module's unit tests (`cargo nextest run -p
reims-vgpu-video -E 'test(/^codec::/)'`) test the HEVC layer, whose streams the tests
write from the standard's syntax (a 64x48 picture, CTB 16, cropped to
64x46). They cover what x265 does not write, the first three of which no
encoder the checks use writes (kvazaar's streams, below, reach dependent
segments and tiles on hardware, and hevc-craft's, "Crafted HEVC streams",
the first three):
- long-term pictures found by LSB and by full order count, with MSB
  cycles;
- list modification;
- a slice header's own short-term set predicted from the SPS's;
- dependent slice segments;
- order counts across the LSB wrap, `pic_output_flag` 0;
- a CRA's RASL pictures skipped and RADL ones decoded, at a stream's
  start and at a jump onto the CRA, and pictures refused after a reset
  until a random access point;
- tile sizes with uniform and explicit spacing;
- the refusals, and the `hvcC` record.

**On the hardware**, `tools/hevc-check.sh [render node]`, run as
h264-check.sh is (above), with x265 4.3 (8, 10 and 12 bits) and kvazaar
2.3.2 (8 bits) for the streams and ffmpeg n9.0.2 for the references. It
makes every stream first, then decodes them.

Each stream is decoded from its MP4 (`hvcC` and length-prefixed samples)
and as Annex B in display order, and from its MP4 in decode order as a
set, and every frame's MD5 over packed NV12 or P010 must match. Then:
- each open-GOP stream cut at its second CRA picture (`hevc-cut from`),
  as Annex B and as the MP4 from that sample (`--skip`), whose RASL
  pictures neither decoder outputs;
- the same CRA picture made a BLA one mid-stream (`hevc-cut bla`);
- 2- and 3-byte NAL lengths, strides padded 192 bytes, a caller holding
  24 frames;
- a switch from Main 720p to Main 10 1080p at an IDR picture, mid-stream;
- x265's streams of the range extensions (`rext_streams`): Main 4:4:4 at
  8 bits (main444-360p; main444-720p-fade, with weighted prediction;
  main444-1366x766-ctu16, with CTBs of 16 and transform skip), Main 12
  (main12-360p; main12-720p-fade), Main 4:2:2 10 at 8 and 10 bits
  (main422-8-360p; main422-10-720p; main422-10-1366x766-ctu16), Main 4:2:2
  12 (main422-12-720p-fade), Main 4:4:4 10 (main444-10-720p) and Main 4:4:4
  12 (main444-12-720p-fade; main444-12-1366x766-ctu16), whose MD5s over
  ffmpeg's two-plane format of their chroma format and depth (P012, NV16,
  P210, P212, NV24, P410, P412: `rext_decoder`) must match where
  `vaapi-probe` lists the decoder of their profile, render targets and
  surfaces, and which must be refused, naming the profile, where it does
  not;
- kvazaar's kvz-720p-tiles-narrow and kvz-720p-tiles-short, whose tile
  column of 192 samples and row of 16 Main does not allow (H.265 A.3.2 and
  A.3.3: 256 and 64 at least), which must match on every frame;
- kvazaar's kvz-720p-tiles-col64, whose tile columns of 64 samples the
  decoder's bound ("What it refuses") must refuse at its PPS;
- kvazaar's kvz-720p-ref15, whose tenth picture names 9 current
  references ("The HEVC decoder", "What it refuses"): its first 9 frames
  must match, and that picture must be refused before it reaches the GPU.

What x265's streams hold, as `hevc-info` reads them (every stream has
`sign_data_hiding` on, and none has long-term pictures, list
modification, tiles, dependent segments or PCM: x265 writes none):

| stream | frames | profile, size, CTB | pictures | slices, WPP | other |
|---|---|---|---|---|---|
| main-720p | 120 | 1, 1280x720, 64 | 1 IDR, 2 CRA, 8 RASL | 1, WPP | B-pyramid, 4 refs, weighted P (23 tables) |
| main-1080p-slices | 60 | 1, 1920x1080, 64 | 1 IDR | 4, WPP | x265 needs WPP with slices |
| main-720p-closed | 90 | 1, mandelbrot, 64 | 3 IDR | 1, **no WPP** | closed GOP |
| main-720p-radl | 90 | 1, 64 | 3 IDR, 4 RADL | 1, WPP | |
| main-720p-cqm-default | 60 | 1, 64 | 1 IDR | 1, WPP | scaling lists on, **the defaults** |
| main-720p-cqm-file | 60 | 1, 32 | 1 IDR | 1, WPP | **asymmetric SPS lists**, some predicted |
| main-720p-fade | 120 | 1, 64 | 1 IDR | 1, WPP | brightness and contrast change; weighted P and B (119 tables) |
| main-1366x766-ctu16 | 60 | 1, 1366x766 (coded 1368x768), **16** | 1 IDR | 1, WPP | AMP, rect; not a CTB multiple |
| main-720p-deep | 90 | 1, 64 | 1 IDR | 1, WPP | 8 B-frames, 6 refs, DPB 7 |
| main-720p-temporal | 60 | 1, 64 | 1 IDR | 1, WPP | 43 pictures above sub-layer 0 |
| main-360p-lossless | 20 | 1, 640x360, 64 | 1 IDR | 1, WPP | `transquant_bypass` |
| main-4k | 30 | 1, 3840x2160, 64 | 1 IDR | 1, WPP | level 5 |
| mainstill-1080p | 1 | **3**, 1920x1080, 64 | 1 IDR | 1, WPP | Main Still Picture |
| main10-720p | 120 | 2, 64 | 1 IDR, 2 CRA, 7 RASL | 1, WPP | as main-720p |
| main10-1080p-slices-cqm | 60 | 2, mandelbrot, 64 | 1 IDR | 3, WPP | default lists, weighted B (177 tables) |
| main10-720p-fade | 90 | 2, 64 | 1 IDR | 1, WPP | weighted P and B |
| main10-1366x766-ctu16 | 45 | 2, **16** | 1 IDR | 1, WPP | not a CTB multiple |
| main10-4k | 30 | 2, 3840x2160, 64 | 1 IDR | 1, WPP | |

kvazaar's streams, for what x265 does not write. Each is Main at 8 bits,
CTB 64, from `testsrc2` with noise unless said, at the level its options
name, with an MD5 of every picture in its SEI (`--hash md5`). Every slice
header of a picture after the IDR one codes its own short-term set: the
SPS carries none (`hevc-info`'s `st-sets 0`), so none is predicted.

| stream | frames | size, level | tiles | segments a picture | pictures, references | other |
|---|---|---|---|---|---|---|
| kvz-720p-tiles | 60 | 1280x720, 4.1 | **3x3 uniform**, one slice, 480 entry points | 1 | 1 IDR, GOP 8 | `--preset medium` |
| kvz-720p-tiles-explicit | 60 | 1280x720, 4.1 | **4x3 explicit** (columns 256, 384, 320, 320; rows 128, 384, 208) | 1 | 1 IDR, GOP 8 | |
| kvz-1080p-tiles-slices | 30 | 1920x1080, 5.1 | 2x2, **a slice each** | 4 | 1 IDR, GOP 8 | |
| kvz-1366x766-tiles | 30 | 1366x766 (coded 1368x768), 4.1 | 2x3, a slice each | 6 | 1 IDR, GOP 8 | not a CTB multiple |
| kvz-4k-tiles-slices | 20 | 3840x2160, 5.1 | 4x4, a slice each | 16 | 1 IDR, GOP 8 | `mandelbrot`, `--preset ultrafast` |
| kvz-720p-dependent | 60 | 1280x720, 4.1 | none | 12: WPP rows, **11 dependent** | 1 IDR, GOP 8 | |
| kvz-1080p-dependent-cra | 70 | 1920x1080, 5.1 | none | 17, 16 dependent | 1 IDR, **2 CRA, 30 RASL**, GOP 16, DPB 16 | cut at its second CRA picture and made BLA there, as x265's open GOPs are |
| kvz-720p-lowdelay | 60 | 1280x720, 4.1 | none | 1 | 1 IDR, low-delay B (`lp-g8d4t2`), 4 references | |
| kvz-720p-ref8 | 30 | 1280x720, 4.1 | none | 1 | 1 IDR, **8 current references**, DPB 9 | the most va.h allows |
| kvz-720p-fields | 60 fields of 30 frames | **1280x360 fields** (`field_seq_flag`), 4.1 | none | 1 | 1 IDR, low-delay B (`lp-g4d3t1`) | top field first |
| kvz-720p-tools | 30 | 1280x720, 4.1 | none | 1 | 1 IDR, GOP 8 | `fade`; sign hiding, transform skip, AMP and SMP, variance-adaptive QP, deblocking offsets -3 and 2, band SAO, access unit delimiters |

kvazaar writes no long-term picture, list modification, PCM block or
predicted short-term set: it has no option for any, and no stream it wrote
held one ([bugs.md](bugs.md), T1); hevc-craft writes the first three into
copies of its streams and x265's ("Crafted HEVC streams", below). Its
reconstruction (`--debug`) is the second reference, as x265's is, and
equalled ffmpeg's decode on every stream but the fields, for which
`--debug` writes other pictures ([bugs.md](bugs.md), U13); there ffmpeg's
check of each picture against kvazaar's MD5 SEI (`-err_detect crccheck`)
is the second, and found every picture's MD5 as kvazaar wrote it. kvazaar
took two things Main does not allow, with no warning: the tile column of
192 samples (kvz-720p-tiles-narrow) and, with `--ref 15`, pictures of up
to 15 current references (kvz-720p-ref15).

Results, 2026-10-24, on both AMD GPUs, Mesa 26.2.4, 108 checks on each
GPU: x265's 68, and kvazaar's 40, its eleven streams each three ways, the
cut and the BLA splice, and the two refusals each as MP4 and Annex B:

| GPU | result |
|---|---|
| Navi 31, `renderD128` | 108 of 108 pass |
| Phoenix, `renderD129` | 108 of 108 pass |

Both scaling-list streams fail on every frame unless the lists go in
raster order ("The HEVC decoder", "Shape"). The parameter sets' range
checks refuse no stream x265 writes, the open-GOP CRAs, the cut and the
mid-stream BLA among them (2026-10-24).

**ffmpeg's software decode is wrong on one stream.** On
main-1366x766-ctu16, ffmpeg n9.0.2's `-hwaccel none` decode differs from
frame 3 on, where x265's own reconstruction (`--recon`), our decode and
ffmpeg's `-hwaccel vaapi` decode on both GPUs all agree ([bugs.md](bugs.md),
U1). Found by narrowing, 2026-10-24, with 30-frame 1366x766 streams:
- it is the same with `-threads 1`, frame or slice threads, and
  `-cpuflags 0`, so it is ffmpeg's C code;
- x265 with `--ctu 16` makes it at 1366x766 and at 1280x720, and not
  with `--ctu 32` or 64;
- it goes away with `--no-sao`, with `--no-deblock`, or with
  `--max-tu-size 8`, and stays with `--no-tmvp`, `--no-weightp`,
  `--no-wpp` or `--min-cu-size 16`.

So the check takes x265's reconstruction as a second reference, says
when ffmpeg's differs from it, and checks against the reconstruction
then. It did so for this stream alone.

**Crafted HEVC streams.** `examples/hevc-craft.rs` (ours) rewrites an x265
or kvazaar Annex B stream with what neither writes, every picture decoding
as the source's. A slice segment header ends byte-aligned before the slice
data (7.3.6.1), so each header is written again at its new length, its
slice data after it byte for byte, entry points and all. The edits:
- `--lists`: `lists_modification_present_flag` in every PPS, and in each P
  or B header whose picture predicts from more than one picture a
  `ref_pic_lists_modification()` that leaves the lists as they were:
  `list_entry_lX[i]` is `i % NumPicTotalCurr`, since `RefPicListTempX`
  repeats its pictures to its length (8-8, 8-10). The flags turn from
  header to header: both lists, list 0 alone, list 1 alone.
- `--sets sps`: the SPS carries the short-term sets the headers use, each
  after the first predicted from the one before where a `deltaRps` gives
  it exactly (7.4.8), and the headers name them. `--sets slice`: the same
  SPS, and each header codes its own set, predicted from the nearest SPS
  set that gives it (`delta_idx_minus1`).
- `--long-term`: a reference becomes long-term from the first picture
  after which that changes no decode, to the end of its life. Long-term
  marking changes motion vector prediction (8.5.3.2.7 to 8.5.3.2.9) and is
  never undone (8.3.2), so a picture is made long-term only where it is
  in none of the lists, or is the one picture of every list with temporal
  motion vector prediction off in the SPS. It goes last in
  `RefPicListTempX` then, and a list modification puts the lists back.
  Each entry names one of the SPS's `lt_ref_pic_poc_lsb_sps`
  (`lt_idx_sps`) or codes its LSBs, every other one with its MSB cycle,
  and each where another picture before it in the coded video sequence
  shares its LSBs (7.4.7.1).

x265's and kvazaar's B-frame streams drop a picture from their sets soon
after the last list that holds it, so they give a long-term picture or
two. With one reference, no B-frames and no temporal prediction, every
reference is long-term: x265's main-720p-ref1 (`--ref 1 --bframes 0
--no-temporal-mvp`) keeps the two pictures before each P picture, its one
list the nearer, and kvazaar's kvz-1080p-ref1 (`--gop 0 --ref 1
--no-tmvp`) the one before each B picture, in both its lists.

`--check` decodes the source and the output through the codec module's
decoder over a stand-in accelerator. It fails unless every picture has the
source's order count, reference picture set (each picture's order count,
set and marking; one made long-term may move from `StCurrBefore` or
`StCurrAfter` to `LtCurr`, nothing else) and lists, as order counts, and
they come out in the source's order. `hevc-check.sh` crafts each stream
again every run, from its source as made, and after `--check` the decodes
of ffmpeg and of libde265 (dec265 1.1.3) must equal their decodes of the
source; then it is checked as every stream is, three ways, against its
source's reference. What each holds, as hevc-craft wrote it:

| stream | source | edits | what its headers hold |
|---|---|---|---|
| main-720p-lists | main-720p | `--lists` | list 0 modified in 76 headers, list 1 in 63 |
| main-720p-sets-sps | main-720p | `--sets sps` | 25 SPS sets, 22 predicted; 119 headers name one |
| main-720p-sets-slice | main-720p | `--sets slice` | the same SPS; 119 headers predict their own from it |
| main-720p-closed-all | main-720p-closed | `--lists --sets slice --long-term` | 13 SPS sets, 12 predicted; 87 headers predict their own; lists modified in 56 and 42; 1 long-term picture |
| main-1080p-slices-lists-sps | main-1080p-slices | `--lists --sets sps` | 14 SPS sets, 13 predicted; 236 headers, 4 a picture, name one; lists modified in 154 and 117 |
| main-1080p-slices-all | main-1080p-slices | `--lists --sets slice --long-term` | as above, each header predicting its own; no long-term picture |
| main10-720p-all | main10-720p | `--lists --sets slice --long-term` | 32 SPS sets, 29 predicted; 119 headers predict their own; lists modified in 75 and 64; 2 long-term pictures |
| main-720p-ref1-long-term | main-720p-ref1 | `--long-term` | 117 long-term pictures in 59, all predicted from, 58 with an MSB cycle, 16 naming the SPS's; list 0 put back in 22 |
| main-720p-ref1-all | main-720p-ref1 | `--lists --sets sps --long-term` | as above, list 0 modified in 46 headers; the SPS's one set, empty, named |
| kvz-1080p-dependent-cra-lists | kvz-1080p-dependent-cra | `--lists` | lists modified in 43 and 42 headers; open GOP, 16 dependent segments a picture |
| kvz-1080p-dependent-cra-all | kvz-1080p-dependent-cra | `--lists --sets slice --long-term` | 26 SPS sets, 25 predicted; 69 headers predict their own; 2 long-term pictures |
| kvz-720p-lowdelay-lists-sps | kvz-720p-lowdelay | `--lists --sets sps` | 27 SPS sets, 26 predicted; 59 headers name one; lists modified in 38 and 38 |
| kvz-720p-lowdelay-all | kvz-720p-lowdelay | `--lists --sets slice --long-term` | as above, each header predicting its own; no long-term picture |
| kvz-1080p-ref1-long-term | kvz-1080p-ref1 | `--long-term --sets slice` | 29 long-term pictures, each the one picture of a B picture's lists, 21 with an MSB cycle, 15 naming the SPS's |

Every MSB cycle written is 0, each stream being shorter than its
`MaxPicOrderCntLsb` of 256, and the only list put back in another order is
list 0 of P slices.

Results, 2026-10-25, on both AMD GPUs, Mesa 26.2.4: `hevc-check.sh`
passed 156 of 156 on each GPU, the 108 checks above and 48 more,
main-720p-ref1's and kvz-1080p-ref1's three each and the fourteen crafted
streams' three each. Every crafted stream's frames were its source's on
both GPUs, and so were ffmpeg n9.0.2's and libde265's decodes of it.
libde265 decodes main-1080p-slices itself otherwise than x265, ffmpeg and
both GPUs, every frame, with threads and without, so its two crafted
streams carry a NOTE line, and libde265 decodes them as it decodes their
source.

Both scripts again, 2026-11-07, on the Iris Xe (iHD) and on a Radeon
780M (an 8745H's, radeonsi): `h264-check.sh` passed 62 of 62 and
`hevc-check.sh` 156 of 156 on each, kvz-720p-ref15's 9 frames before its
refusal included.

## Limits and what is next

- Interlaced video (field pictures, MBAFF) is refused. Supporting it
  means field-pair DPB entries, field lists (8.2.4.2.2, 8.2.4.2.5) and
  field POCs, and VA's field flags.
- Long-term references, MMCO 2 to 6, operation 5 and frame number gaps,
  which x264 does not write, reach the hardware only in `h264-craft`'s
  rewrites of x264's streams ("Crafted streams").
- A sample must be one access unit. Annex B streams are split with
  `h264::nal::access_units`, which does not follow arbitrary slice order.
- Where zero copy declines a frame, readback is a copy, since radeonsi
  offers no `USER_PTR` surfaces ("The AMD drivers").
- No concealment of damage within a picture: a sample with an error
  decodes nothing, and the pictures after it decode on, a frame it lost
  stood in for by a copy of the last reference, as a frame lost to a
  `frame_num` gap is ("The H.264 decoder", "What it refuses").
- HEVC long-term pictures, list modification, a slice header's set
  predicted from the SPS's, and PCM are checked by unit tests only: neither
  x265 nor kvazaar writes them ([bugs.md](bugs.md), T1). Like H.264's
  lists and weights, they may also be what VCN reads from the slice header
  itself.
- HEVC's field signalling (`field_seq_flag`) is not looked at: each
  field is a picture of its own, and VA-API's HEVC has no field flags.
  kvazaar's kvz-720p-fields decodes so, every field matching ("Testing
  HEVC").
- The encoders are H.264's and HEVC's alone ("The encoders"): the device
  offers no other codec.
