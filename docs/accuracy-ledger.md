# Accuracy ledger

A ledger, not a journal: rows are edited in place. It lists where the Vulkan platform's answers
can differ from Metal's. The platform (`RtPlatform`, over metal2vulkan-runtime) has no switch for
its answers: no fast or exact form to choose, and no policy by device. What differs is of six kinds:
- **the device's own answers**: values the host's GPU computes (its maths, sampling, conversions,
  blends and resolves), which the contract makes the device's own (AGENTS.md, "The contract"),
  each with its bound where one was measured;
- **what the platform has not built, and what rt refuses**: answered as Metal's call answers
  where it fails, and counted;
- **memory whose GPU writes Metal drops**, which the platform makes over a copy;
- **the guest's host-memory bound**: Shared memory, and Private memory spilled out of the GPU's
  own or on a GPU that shares the host's memory all of it, past the guest's RAM or what the host
  can spare, refused where a Mac would page;
- **the loss of the device**, which rt never recovers from;
- **what a host cannot tell the device**, where the device then does what it does without the
  host's answer.

The process ends only where Metal ends it, or where the platform has no form for a raw value the
guest sends (the Vulkan crate's `answer`, `metal_reads_near_null` and `unrepresentable`).
Where the host runs out of memory, mappings, files or commit charge, the platform answers as Metal's
call answers when memory runs out; only the Vulkan crate's tests die there.

## The device's own answers

Where the device computes a value, the value is the device's. The bounds below were measured
before the platform ran on rt, on the drivers each names, against Metal's answers; none has been
measured again on rt, except a row that names its rt run.

rt records where what it makes can answer otherwise than Metal, as precision notes fixed at the
make: a pipeline state's (of its functions' operations), a sampler's, a depth-stencil state's, a
texture's and a pass's. The platform counts each note at each make that carries it, under rt's
code of the note, `metal2vulkan-degrade-<note>`, and logs each code's first
(`rt_platform::precision`, docs/conventions.md), so a boot's counts line names every note its
objects carried. rt's notes of commands (a draw's lines, depth bias and visibility counts, a blit's
mipmaps, an upload of float depth) are not counted. metal2vulkan's `docs/PRECISION-NOTES.md`
describes each code.

| The device's answer | Bound against Metal's |
|---|---|
| The device's sampler (filter, footprint, level, anisotropy, sRGB, comparisons) | linear filter 1 code, sRGB 1.83; the rest unmeasured |
| The device's conversion of a texel's codes | 1 f32 ulp (8/16-bit), 0.18 code (5/6-bit packed) |
| A texel of an ASTC texture, of 8 bits a channel or HDR, that the device has no format for (NVIDIA's and AMD's cards; of the HDR formats every device measured), or whose blocks are 4 x 2 or 8 x 4 texels, which Vulkan has no format for, in a 2D, cube or 3D texture or an array; and of an ETC2 or EAC one that the device has no format for, or a PVRTC one: rt keeps the blocks, and beside them an `RGBA8` image, or for EAC's 11-bit channels one of 16 bits a channel and for ASTC HDR one of four half floats a texel, that the GPU unpacks them into behind each copy into the texture, `rt-texture-unpacks` counting those dispatches | an sRGB texel holds Metal's code, and so does every ETC2, `EAC_RGBA8` and PVRTC one; an HDR one holds Metal's half floats exactly; an 11-bit channel holds the nearest 16-bit code, up to 1/65534 off. A linear ASTC one holds Metal's 12 bits rounded to 8, so it is up to 1/510 off, and a filtered one likewise, beside the device's own filter. A view in the sibling format (the sRGB one of a linear texture, or the reverse) reads the codes of the texture's own format, up to 1/255 off. What a copy, `getBytes` or a suspend moves are the blocks, exactly. The texture takes the memory of its blocks and 4 bytes a texel more: 5 times Metal's for blocks of 4 x 4 texels, 17 times for 8 x 8 and 37 times for 12 x 12, 9 times for ETC2's RGB blocks and 5 times for EAC's, 9 times for PVRTC of 4 bits a texel and 17 times of 2; an HDR one takes 8 bytes a texel more, 9, 33 and 73 times Metal's; a texture in a heap takes as much of it, which the host's answer for its size there holds; and the guest's `allocatedSize` answers the blocks' alone (the bounds are metal2vulkan's, in its docs/runtime, TEXTURES.md and TEXTURE-GAPS.md) |
| The device's fixed-function conversion of a normalized vertex attribute's codes (`UCharNormalized` through `Short4Normalized`, `UChar4Normalized_BGRA`, `Int1010102Normalized`, `UInt1010102Normalized`) | 1 f32 ulp at some codes on a driver whose conversion multiplies by the reciprocal; Metal's and Vulkan's rule is the correctly rounded quotient. An attribute that the function fetches itself, as of an offset or stride the device does not align, a control point's or a kernel's stage input, is that quotient, but for an unsigned 16-bit code: 1 f32 ulp low at 512 of the 65,536 |
| A `float` or `half` vertex attribute of a 32-bit integer format (`Int` to `Int4`, `UInt` to `UInt4`) | each component's integer value, rounded by the device where a float does not hold it. Apple's documentation allows the cast and does not say what it reads; Metal on an Apple M3 Max (macOS 27.0.1) makes no pipeline state of it, so there is no answer of Metal's to compare with (metal2vulkan's `docs/API.md`, section 10) |
| A vertex buffer bound at an offset that is no multiple of its attributes' component size | an M3 Max rounds the offset down for each attribute, to its own component (metal2vulkan's measurement). rt rounds it once for the buffer, to the largest component of its attributes, and since metal2vulkan ad77001edc also where the vertex function fetches them itself, as with a state made for indirect command buffers, where it read the bytes at the offset before. A buffer the function also takes as an argument, one that an indirect command binds and a patch's are not rounded there (read from its README) |
| Device maths library, division, fma | Vulkan's precision table (e.g. Atan 4096 ulp) against Metal's 4-6 |
| Device NaN bits; device min/max/clamp | NaN bits, ±0 and denormal picks; on ANV and RADV a `half` read from its bits widens by the device's conversion, every value but a NaN exact, a NaN's bits the device's (ANV quiets a signalling one) |
| Device `dot`, `mix`, `fast::sqrt` | dot (3n−1)·2^-24·Σ, mix 2^-21, sqrt 4.5 ulp |
| Device half rounding, widening and folding; a half texel's NaN | AMD and Intel (RADV, ANV) round a computed half through an f32→f16→f32 conversion pair under Vulkan's 16-bit float controls (round to nearest even, denormals and signed zeros kept), which the spec makes exact (0 mismatches outside NaN inputs over every half and every half +, −, × pair on Iris Xe, the 780M and the 7900 XTX). The RTX 5080 rounds exactly (8192 of 8192 narrowed sums are Metal's). The RTX 3090, on the same 615.71.09 driver, and lavapipe drop the rounding: a half result keeps float precision, its differences compounding across operations. A value past half's range stays finite until a half store saturates it to infinity. A `half`'s `dfdx` and `dfdy` are rounded by the same pair, which NVIDIA's driver folds, the RTX 5080's too: they keep the device's `float` difference (104 of metal2vulkan's 256 values on that card, by 0.234 at most), and `fwidth` is Metal's there; on the 780M all three are. Elsewhere 1 half ulp. NaN bits; half denormals may flush |
| The device's blend of a safe-math half output into a blended 16-bit float attachment | at the largest operand: 16-bit float 2.5 half ulps on NVIDIA (blend-colour factors), 2 on AMD, Intel and lavapipe; 32-bit float 1 ulp on NVIDIA, 2 elsewhere |
| The device's decode of a 16-bit float texel (`R16Float`, `RG16Float`, `RGBA16Float`, `RGBX16Float`) that a `half` or `float` read answers | a NaN texel reads as the decode's NaN, where Metal hands back the texel's own code; RADV's reads keep the texel's bits; every other value the texel's |
| The device's lines at width 1 in a pass of one sample a pixel, which cover the pixel the driver chooses where a line runs through a vertex two pixels' diamonds share, as Vulkan's open diamond leaves it | such a pixel, and the rest of a line that runs along such vertices, a row or a column from Metal's lower pixel: NVIDIA covers the other pixel, lavapipe leaves out a strip's first pixel where it starts on one; RADV and ANV not measured |
| Lines in a pass of more than one sample a pixel, which the device draws by its own rule for them, as Vulkan has none for Metal's | a sample here and there along a sloped line's edges and ends: of 17 lines at two and four samples, 1 to 11 samples from Metal's in a line 1 pixel wide and 6 to 19 in one 3 pixels wide, on an RTX 3090, an Iris Xe and an RX 7900 XTX; a level or an upright line on the first two has none. The lines and the counts are metal2vulkan's measurement (its runtime's README, "Known gaps of render encoders") |
| Lines at another width than 1 (`setLineWidth:`, a method Apple's headers don't declare; Chess sends it) | on a device with Vulkan's `wideLines` (`wide_lines` in the `rt capabilities:` line at its open) a line is a whole number of pixels across, at least 1 and at most the widest the device draws (8 on RADV and on Intel's Mesa driver, 64 on NVIDIA's), where Metal draws sixteenths of a pixel from 1/16 to 16, so a line of width 0.5 along a pixel's edge covers nothing on Metal and one row here; on a device without it, a Mac's (KosmicKrisp) among them, every line is 1 pixel wide. Metal's widths and the devices' are metal2vulkan's measurement (its `docs/API.md`, section 10) |
| `[[front_facing]]` in a fragment function where triangles are drawn as lines (`MTLTriangleFillModeLines`) or as points (the fill mode of raw value 2, OpenGL's `GL_POINT` polygons) | on RADV true for every triangle, so a back face reads as a front one, where Metal and Vulkan give the triangle's own facing (metal2vulkan's report, measured on RADV and read in Mesa 26.3.2's source; not measured here); a fault of the driver's |
| A restart index in a list of points, lines or triangles of a pass in OpenGL's mode (`openGLModeEnabled`), on a device without `VK_EXT_primitive_topology_list_restart` | the index is drawn as a vertex, and each primitive after it takes other vertices, where Metal restarts the list; strips restart there as on Metal |
| A blit's copy between a buffer and a multisampled colour texture of another format than `R8Uint`, `R16Uint`, `R32Uint`, `RG32Uint` and `RGBA32Uint`, made without `PixelFormatView` usage | the samples pass through one image copy of the device's, which may write another code of the same value: an `R8Snorm` -1 of code 0x80 came in as 0x81 on a Radeon RX 7900 XTX (metal2vulkan's measurement) |
| The device's `AVERAGE` resolve of a multisampled colour attachment whose format has Metal's resolve rule | at 2 and 4 samples a unorm, snorm or packed 16-bit channel within one code of Metal's and an sRGB one within two (NVIDIA at 4 samples; one elsewhere) on RADV, ANV, NVIDIA and lavapipe, each rounding an 8-bit tie down; a float channel in its last bits, unbounded; wholly at a NaN or infinite sample |
| A render pass whose `visibilityResultType` is `Accumulate` | each `Counting` mode's result is added into the low 32 bits of the word at its offset, its high 32 bits kept, and each `Boolean` one ORed into its word, as Metal on an Apple M3 Max (macOS 27.0.1) does; Metal on a Radeon Pro 5300M and a UHD Graphics 630 (macOS 26.7.1) writes each result in place of the word, as a `Reset` pass writes it (rt's measurement, its `VisibilityResultType` docs). So an x86 guest whose device presents as a discrete GPU reads the sum where that GPU's own Metal writes in place |
| A render pass whose last `setVisibilityResultMode:offset:` is `Disabled`, at a word the pass did not count | the word keeps its value. On an Apple M3 Max (macOS 27.0.1) Metal left 0 there in 27 such rows of metal2vulkan's case, over an older pass's count or the program's own bytes, in a pass of the `Reset` type that had set a mode before; in 48 others it kept the word, so no program can rely on either (metal2vulkan's measurement) |
| A fragment function's read of its own colour attachment (`[[color(n)]]`) on a device whose attachment feedback loop and coherent tile-image colour reads rt takes (`VK_EXT_shader_tile_image`; the `rt capabilities:` line at the device's open names it, `tile_image_color_read`), which reads the attachment's tile image in place, with no barrier, rt's static note `PrecisionNote::UndefinedFetchInHelpers` (`metal2vulkan-degrade-undefined-fetch-in-helpers`) | in a helper invocation the value read is undefined where the device's `shaderTileImageReadFromHelperInvocation` is false, so a derivative of a value computed from it can differ from Metal's at a primitive's edge, where Metal's helper threads read the attachment's value; elsewhere the value is Metal's. Not measured on rt. A device without the form reads through the feedback loop or its input attachments, defined in a helper, under rt's `UnorderedFetchWithinDraw` note instead (metal2vulkan's `docs/API.md`, read) |
| A fragment function's read of its own colour attachment past the device's input attachments, on a device without the attachment feedback loop that takes fewer than 8 (`[[color(7)]]` where they take 7, as Intel's Windows driver reports) | reads a copy of the attachment made before the draw, so where triangles of one draw overlap it reads what the attachment held before the draw, and Metal what the triangle under it left. A device with the loop, or with 8, has none of it (metal2vulkan's runtime README, read) |
| The device's copy of 32-bit float depth values into a `Depth32Float` texture or `Depth32Float_Stencil8`'s depth (`replaceRegion:`, a Managed texture's upload, a blit copy from a buffer), rt's static note `PrecisionNote::RestrictedDepthUpload` | within [0, 1] exact, but a device may store a denormal or -0.0 as +0.0; outside [0, 1] the device's: RADV and ANV (Mesa 26.2.6, the 780M and Iris Xe) clamp to [0, 1] and store a NaN as +0.0, NVIDIA (620.70.06, the RTX 3090) keeps every bit, and a comparison reads what was stored; Metal keeps all 16 probe values bit for bit and compares them unclamped (M3 Max, Radeon Pro 5300M, UHD 630); measured on rt by metal2vulkan at 64be1d50ae |
| The device's copy between a buffer and a 16-bit float colour texture the driver keeps compressed (a blit copy) | RADV copies an image it compresses (DCC, from a size on) as values of its format, not as bits (read in Mesa 26.3.2's source by metal2vulkan), so a signalling NaN of an `RGBA16Float` texture comes back as 0xfe00 after a copy in and a copy out, and every other value bit for bit (measured on the 780M: at 1920 x 1080 and 3840 x 2160; 500 x 301 keeps every bit, as does the RTX 2080 at 3840 x 2160); Metal's copy keeps every bit (not measured) |
| A value a kernel computes just before it leaves a loop, where Mesa's Intel driver keeps the value in scratch memory, as it does in a kernel whose values fill the registers | the thread can go on with what the scratch memory held before: on an Iris Xe (Mesa 26.1.8 to 26.3.2) two kernels written to do this gave wrong words in 1 to 7 of 262,144 threads in most runs (metal2vulkan's measurement, in its docs). A fault of the driver's compiler: rt makes and runs such a kernel, and no Vulkan query tells of it |

## What the platform has not built, and what rt refuses

The platform's pieces are built one by one. A call that reaches a piece not built yet answers as
Metal's call answers where it fails (a nil object, a failed creation with an `NSError`, zeros
from a getter, a command that encodes nothing), counted under `rt-unbuilt-<piece>`, the process's
first of each piece with a line on stderr naming the call (`crates/reims-vgpu-vulkan/src/rt_platform/unbuilt.rs`,
`Unbuilt`). A boot's degradation counts line lists every unbuilt piece it reached, with how
many times. The pieces, by code:

| Code | What is not built |
|---|---|
| `rt-unbuilt-buffer` | a buffer made with contents the device copies (`newBufferWithDescriptor:` with bytes, not no-copy), which nothing asks for: the guest's bundle writes such bytes itself: nil |
| `rt-unbuilt-iosurface-texture` | a texture over a plane of an IOSurface of a format that reads beside its plane (a two-plane YCbCr or XR10 format over a surface of two planes or more): nil. Built over plane 0, rt's texture over both planes: `RGB8_420_2P` (540), `RGB8_444_2P` (542) and `RGB10_420_2P` (543) over a surface of any OSType, `YCBCR8_420_2P` (500) over a `'420v'` or `'420f'` surface, `YCBCR8_422_2P` (502) over a `'422v'` or `'422f'` one, `YCBCR8_444_2P` (503) over a `'444v'` or `'444f'` one, `YCBCR10_420_2P` (505) over an `'x420'` or `'xf20'` one, `YCBCR10_422_2P` (506) over an `'x422'` or `'xf22'` one and `YCBCR10_444_2P` (507) over an `'x444'` or `'xf44'` one, each with no YCbCr matrix (read as BT.601) or BT.601, BT.709, SMPTE 240M (read as BT.709, as Metal reads it) or BT.2020, and their sRGB twins (520, 522, 523, 525, 526 and 527) over the same surfaces, whose texels rt decodes by the curve Metal's read does (metal2vulkan e01468efe1); a linear sample of one filters each plane where Metal filters its converted texels (rt's `PlaneSampleConversion` note), and a nearest sample, a read and a pixel fetch are Metal's texel exactly. A texture of 542 made with `RenderTarget` usage, or Metal's unknown usage, renders through an `RGBA16Float` image of rt's in its place, 8 bytes a texel, made at its first pass and freed with it, which holds the pass's values as `half`s, as Metal's tile does, each the device's rounding of the `float` written there, where Metal rounds to nearest even; a draw loads it from the planes as a pass that loads it begins and stores it back into them as a pass that stores it ends, each channel's `half` the device's conversion to its 8-bit code (rt's `DeviceColorConversion` note), where Metal rounds to nearest and stores 0.5, the one tie among the `half`s, as 128: an RTX 3090 (NVIDIA 620.70.06) stores it as 127, and a device may store a code one apart from Metal's (measured by metal2vulkan on an Apple M3 Max under macOS 27.0.1 and on the RTX 3090, recorded in its `PrecisionNote::DeviceColorConversion` at be289d6d80). These are draws and an image Metal does not make, counted `rt-ycbcr-load-draws` and `rt-ycbcr-store-draws`, with the images at their highest, `rt-ycbcr-float-images-most` and `rt-ycbcr-float-image-bytes-most` (`rt_platform/device.rs`). The pinned runtime at 3c27e3cca5 refuses a pass into a texture of 543 (its README names the gap), and refuses to make one of an odd width or height with `RenderTarget` usage or Metal's unknown usage, as Metal does. The runtime at 1d75f200c1 also renders 540, 500, 503 and 505 through a float image (`Buffer::new_ycbcr_texture`), as its code and its own tests at that commit say (`src/tests/ycbcr_render.rs` for 540, `ycbcr_converted.rs` for 500, 503 and 505); no test of this repository's renders into any of those four. Since 05b2e6808c it renders 502, 506 and 507 so too, and 527: an arm64 guest's screen recordings in `'422v'`, `'422f'`, `'x422'`, `'xf22'`, `'x444'` and `'xf44'` are drawn by such passes. A picture drawn over each of the six is in both planes, every code within one of it (`rt_platform/buffer.rs`, `a_picture_drawn_in_4_2_2_and_ten_bit_4_4_4_is_in_both_planes_on_vulkan`). It refuses, as its `YCbCrPlanes` gap, a pass into the 4:2:2 formats' sRGB twins (522 and 526), into 502 or 506 of an odd width, and into 500 or 505 of an odd width or height. Of 500, this repository's tests hold that it is made over a `'420v'` or `'420f'` surface with its range and matrix (`rt_platform/buffer.rs`, `eight_bit_4_2_0_surfaces_map_to_ycbcr8_420_2p` and, on the GPU, `ycbcr_textures_over_a_surface_s_luma_plane_on_vulkan`). For 540 a draw stores each plane. For 500, 502, 503, 505, 506 and 507 a dispatch stores both planes, requiring storage on each plane. On a device whose linear tiling of a plane's format lacks the storage that store asks of it, a texture made with `RenderTarget` usage stores that plane through an optimal image of rt's and copies it back, counted (`rt-over-copies`; since metal2vulkan fc02896392, where its pass was refused before), and one of Metal's unknown usage is made with no storage on its planes. A pass without render usage, into such a texture of unknown usage, or into a texture whose index a later one took is refused as rt's `YCbCrPlanes` gap (`RenderTarget`, `LinearStorage` or `Displaced`). Metal's unknown usage includes render usage. A kernel's write at a slot of a 4:2:0 one (500, 505, 540 and 543) changes none of its texels and its command buffer completes, as Metal's (measured by metal2vulkan on an Apple M3 Max under macOS 27.0.1); of a 4:4:4 one (503, 523 and 542) it stores into both planes, as Metal's does, each code the device's conversion (rt's `DeviceColorConversion` note), through a counted copy where a plane's linear tiling lacks storage. rt's `StorageElement` gap are such a write of a texture of Metal's unknown usage where a plane lacks that, and of any of these textures an `access::read_write` slot and a write that `useResource:usage:` declares. For 505 metal2vulkan's docs record two bounds of that note: full range and BT.601, taken on an `'xf20'` surface with no matrix attached, up to 0.2735 over noise codes (0.2732 on lavapipe) and 0.0211 over a gradient; video range and BT.2020, taken on an `'x420'` surface whose `IOSurfaceYCbCrMatrix` is `ITU_R_2020`, up to 0.3320 over noise and 0.0248 over a gradient. Of a third pair, video range and BT.601 over an `'x420'` surface with no matrix attached, they record up to 0.3867 over noise codes and 0.4053 over a band of them. The other three pairs (video range with BT.709, full range with BT.709 or BT.2020) are not recorded; and `RGB10A8_2P_XR10` (550) over a surface of any OSType, its colour words over plane 0 and its alpha bytes over plane 1, each in place where the device's linear image lies there and otherwise copied, counted (`rt-over-copies` and its cause's code), with shader-write usage, Metal's unknown usage among it, refused as rt's gap (`rt-refused-gap`, `TextureOverBuffer`). A blit between two textures over two planes of a YCbCr format copies both planes since metal2vulkan cfa519aa9f, each chroma pair with the texels it colours, where Metal moves the chroma plane by the luma region's own bytes and rows, so that of some regions it leaves pairs or takes other texels' (measured by metal2vulkan on an Apple M3 Max under macOS 27.0.1); one of a region that covers a part of a chroma pair's texels is rt's `TextureBytes` gap, and its command buffer fails. Still nil: those formats over plane 1, the other two-plane YCbCr formats, 550's sRGB twin (551), which rt makes no texture of, and 500, 502, 503, 505, 506, 507 or a twin of theirs over a surface of another OSType or matrix (`crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs`, `ycbcr_conversion`) |
| `rt-unbuilt-heap` | sparse heaps: nil |
| `rt-unbuilt-render-command` | tile dispatches, and private settings other than Metal's default (a provoking vertex mode past 1, vertex amplification): nothing encoded |
| `rt-unbuilt-blit` | copies between a buffer and a texture with blit options other than one plane of depth and stencil: nothing encoded |
| `rt-unbuilt-render-pass` | imageblock and threadgroup memory lengths and tile sizes of a render pass, and its sample positions where rt takes none: the pass renders without them. rt's pass renders at the positions the guest's sets, each coordinate taken to Metal's sixteenth of a pixel (rt's `RenderPassDescriptor::sample_positions`), but for a set other than the default one in a pass that resolves its depth attachment, on a device without programmable positions, which answers the guest so (one without unified image layouts, `unifiedImageLayouts`, is such a device: a depth image's move to another layout there loses its contents unless it names the positions they were rendered at), or of more positions than the pass's samples, Metal's refusal: such a pass renders at the default positions and is counted, the process's first line of the code naming the set's count and each position (`rt_platform/descriptor.rs`). A draw into a pass of other positions whose fragment function interpolates at a sample (`interpolate_at_sample`, or a sample-qualified input read for each covered sample) is rt's gap (`Draw-SamplePositions`, `rt-refused-gap`): nothing drawn, where Metal draws it. A fragment function's `get_sample_position()` answers the positions its pass renders at. The one option of a store action, `MTLStoreActionOptionCustomSamplePositions`, is dropped and counts nothing: the bundle sends it in a pass's descriptor alone, not from the encoder's setters, and rt's passes take no options. It asks for a store that a pass of other positions can load, which nothing here needs: a stored image's contents depend on the positions it was rendered at in a depth attachment alone, and one that rt renders at other positions stays in one layout, its samples kept as they were stored |
| `rt-unbuilt-rate-map` | rasterization rate maps: a layer's creation answers nil. The device answers no layer count on rt and offers no `RATE_MAPS` (`rt_platform::answers`, `device_info::makes_rate_maps`), so a guest's map is nil in the guest and reaches no create |
| `rt-unbuilt-icb` | what of indirect command buffers is not built (`rt_platform/icb.rs`): a command's private getters, 0 or nil; a descriptor of a resource index, nil; and the reservation of their resource indices (type 5), nothing reserved. The buffers themselves, their commands the GPU or the CPU encodes, the pipeline states the CPU sets on commands that inherit none, the barriers and attribute strides it sets on any, executions, resets and blit copies are rt's. Of a command that sets its own state, a barrier or a primitive type other than triangles, one is rt's gap (`rt-refused-gap`): another for it while a command buffer that executes or copies it can't run yet, as it isn't committed or waits for an event's value nothing that can run sets, where Metal draws with what it has as the GPU reaches it (`IndirectCommandBuffers-StateAfterExecution`; of a dispatch, its threadgroup's size, its lengths and its strides too, but where the execution's range held a command with no dispatch yet: rt then records it at the commit, with what its commands hold there, as Metal runs them). An execution of draws whose pipeline states a function gave, or of which one may have encoded or copied an indexed strip, waits until the GPU has run what comes before it, where Metal draws on, as does one of dispatches whose threadgroup size or memory lengths a kernel found as it ran. That of draws is a gap in a pass one of whose draws read an attachment through a texture (`IndirectCommandBuffers-ChosenStates`). Of what a function encodes, these are gaps: copies of such commands, dispatches, draws of another type than triangles, or a draw's pipeline state, into a buffer its encoder declares no write of, where the app holds none of that kind (`IndirectCommandBuffers-UndeclaredCommands`). Where the app holds such buffers and its encoder declares none written, as where a residency set alone makes one resident, the encoder declares each of them and the command goes again (`rt-undeclared-commands-declared`). Where it declares one and leaves another to the set, nothing is refused, and a command the function encodes into the other may run nothing, or draw as another primitive type. A suspend keeps what no record of a draw or dispatch holds, its state, its strides and its barrier among it (`rt_platform/icb.rs`, `kept`) |
| `rt-unbuilt-dynamic-library` | dynamic libraries (`newDynamicLibrary:error:`): nil |
| `rt-unbuilt-resource-type` | a reservation of resource indices of a type other than 0, 1 and 5: nothing reserved |

A call of a built piece that rt refuses (a limit, Metal's own refusal, a gap of rt's, a failed
Vulkan call) answers the same way, counted under the error's kind, `rt-refused-<kind>`
(`RtRefusal::ALL`: `loader`, `below-floor`, `vulkan`, `metal`, `ours`, `limit`, `no-such-block`,
`thread`, `translation`, `gap`, `quiesced`, `no-device`, `other`), the first of each class of
rt's error with a line naming the call and the error. A texture rt makes none of for its pixel format is counted under its format's
code instead, `rt-refused-texture-format-<n>`; a pipeline state's imageblock length rt refuses,
`rt-refused-imageblock-length`; a heap texture rt refuses on its place in its block,
`rt-refused-heap-texture-place`; and a copy of whole slices and levels that pairs two levels of
different sizes, which Metal leaves undefined and rt refuses whole,
`rt-refused-copy-level-sizes`. Every compressed format of an Apple GPU is made, unpacked where
the host's GPU has it not ("The device's own answers"). Refused are a PVRTC texture that is not
square or whose sides are no power of two, for which Metal's own answer is not measured, and a view
of an ASTC HDR texture in an LDR or sRGB format, or the reverse.
rt's refusals (`Error::Refused`) are counted by the basis rt
declares for each (`Error::basis`, metal2vulkan-runtime's `error/basis.rs`;
`RtRefusal::of_basis`): `rt-refused-metal` counts those of Metal's own rules, documented or
measured, with the platform's own refusals of Metal's, and a heap texture's place that Metal's
own rule refuses too, as a pass attachment's slice past its texture's (`Refusal::AttachmentPlace`,
which Metal's validation layer refuses on an M3 Max, as metal2vulkan measured). No refusal of rt's
declares the device's basis, and rt's limits and gaps
keep their own codes whatever their basis. `rt-refused-ours` counts those rt declares its own
(a gap, cap or deadline of rt's, or the misuse of an extension of rt's): among them an indirect
argument offset without the arguments' bytes after it (`Refusal::IndirectArgumentsPastEnd`; an
offset off a multiple of 4 is Metal's documented refusal, `Refusal::IndirectOffset`, counted as
Metal's), a buffer offset set on an empty slot (`Refusal::NoBufferAtIndex`),
a Managed buffer's modified range past its end (`Refusal::ModifiedRange`), a wait in a
handler for what comes only once the handler has returned
(`Refusal::WaitOnOwnThread`), a sampler state placed at an index the guest did not reserve
(`Refusal::IndicesNotGranted`), a visible function table's set of entries past its size
(`Refusal::FunctionTableIndex`), which sets none of them, and a texture buffer not over a buffer
its consumer places (`Refusal::TextureBufferNotOverBuffer`): rt makes a texture buffer only over
a buffer. The
device's (`newTextureWithDescriptor:` of
`MTLTextureTypeTextureBuffer`) is made over a buffer of the host's own, of the texture's bytes
(its row rounded up to the device's `minimumTextureBufferAlignmentForPixelFormat:`) and the
descriptor's storage mode, which the texture holds and which the guest names by no object ID,
GPU address or resource index (`rt_platform/texture.rs`, `make_texture_buffer`), so it no longer
reaches the code. Nor does a heap's (`MTLHeap`'s `newTextureWithDescriptor:offset:` of that
type): it is made over a buffer of the heap's bytes at its offset, of the same bytes, answering
the heap's modes, and `heapTextureSizeAndAlignWithDescriptor:` answers those bytes at a heap
buffer's alignment, 256, or the texture-buffer alignment, the larger
(`rt_platform/heap.rs`, `new_texture_buffer`). Among rt's gaps (`rt-refused-gap`),
nothing encoded: a blit copy to or from a texture buffer (`Gap::TextureCopy`); on Windows, under
Intel's driver from version 101.2140, a blit copy between two multisampled textures of which one
is a view in another format than the other's (the same gap), as that driver loses the device at
such a copy. So is a copy between two buffers over the same memory, or of an indirect
command buffer's commands onto its own, whose ranges lie so few bytes apart that rt would record
more than 65,536 copies for it (`Limit::OverlappingCopy`, `rt-refused-limit`): a Mac makes it. A
guest's blit or compute command refused so, for any reason that is not Metal's (`Error::basis`),
fails its command buffer with `MTLCommandBufferErrorInternal`, but
for one that names what is not there: a buffer offset set on an empty slot, a copy past a
texture's levels, slices or bounds, an indirect dispatch whose arguments run past their buffer
(`rt_platform/blit.rs`, `Stop::answer`). Of the copies past a texture's bounds, one between two
textures that starts inside the destination and ends past its edge is made: the texels inside land
and no other changes, as on a Mac. A copy between regions of two textures over one buffer
whose bytes meet where rt cannot cut the copy into ordered slabs, and one of whole levels between
two textures of one heap whose memory meets, go through memory of rt's own, one copy more of their
bytes than a Mac makes. rt makes no texture over a buffer but a 2D texture of one
level, sample and slice, or a texture buffer (`Gap::TextureOverBuffer`), so a linear texture
(`newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:`) of any other shape, a 2D
array among them, answers nil without asking rt, counted nowhere (`rt_platform/buffer.rs`,
"Textures over a buffer"), and a `Managed` 2D array on unified memory is two copies
(`graphics/decode/managed.rs`).
A tiled texture
(`newTiledTextureWithDescriptor:offset:bytesPerRow:`, rt's `Buffer::new_tiled_texture`) of more than
one level is rt's tiled form, its levels past the first made at each take: a filterable format's by
rt's linear blits, an integer format's each the bottom-right texel of the 2x2 above it and
`RGB9E5Float`'s zero, where Metal's GPUs make those their own ways (rt's
`Buffer::TILED_LEVELS_NOTE`, counted under its code). A block-compressed, depth or stencil format is
nil at any level count, as Metal's validation ends the make (rt's `Refusal::BufferTextureFormat`),
counted `rt-refused-metal` and by its class (`rt-tiled-refused-compressed`,
`rt-tiled-refused-depth`, `rt-tiled-refused-stencil`). A format whose levels rt's blits do not make
on the device (`Gap::MipmapFilter`: an integer format whose blits the device does not take, a float
one it does not filter, or one held through a conversion that is not linear, as `BGR10_XR_sRGB` or
`BGRA10_XR_sRGB`), or
a shape rt makes none over a buffer of (`Gap::TextureOverBuffer`), is the platform's own take of
level 0 alone (`rt_platform/tiled.rs`), its later levels not made, where both x86 Macs make every
level, counted `rt-tiled-levels-gap` (`rt_platform/buffer.rs`, "Tiled textures"). Since metal2vulkan
3843afa217, rt makes the levels of `BGR10_XR` and `BGRA10_XR`, by its linear blits.
Mesh render pipelines are rt's, where the device has `VK_EXT_mesh_shader` with its task and mesh
stages. On a device without them the guest's `supportsMeshShaders` answers NO and each create an
`NSError`, though `supportsFamily:` still answers yes for Metal3, and on an arm64 guest for the Apple
families that hold mesh shading: an app that asks the family alone meets the `NSError`. A Mac that
answers Metal3 makes the pipelines.
On one with them, a mesh or object threadgroup is held to the Vulkan stage's limit, below Metal's
1024 threads on some: the state's `maxTotalThreadsPerObjectThreadgroup` and
`maxTotalThreadsPerMeshThreadgroup` answer it, and a draw past it draws nothing
(`Limit::MeshThreadgroupThreads`, `rt-refused-limit`), where a Mac draws it. A draw whose mesh
function chooses its layer (`[[render_target_array_index]]`), in a pass of more layers than the
device's `maxMeshOutputLayers` (8 on RADV, 2,048 on ANV and NVIDIA, metal2vulkan's figures),
draws nothing either (`Limit::MeshOutputLayers`, whose first line in the log names the pass's
layers and the limit): Vulkan leaves a layer past the limit undefined, and nothing but the limit
tells a GPU that draws it right (RDNA3) from one that puts layer 8 in layer 0 (RDNA2; both
metal2vulkan's reading). Drawing in groups of 8 layers would lift it; no app we ran asks for it. A
state whose mesh function's outputs pass the device's output memory (32,768 bytes and more) is the
translator's refusal (`Translation-MeshShading`). A Mac makes and draws both (read from code).
Among rt's gaps
(`rt-refused-gap`), where a Mac makes it: a state whose mesh function takes threadgroup memory as
an argument, an `NSError`. So is one whose `maxVertexAmplificationCount` is above 1, the
translator's refusal.
Mesh draws in an indirect command buffer, which rt runs since metal2vulkan afff7da761, are answered
no, as on the AMD and Intel Macs: they are Apple9's (`IndirectMeshDraws`, `device_info.rs`), and need
the guest's yes, the bundle's setters and draws, their wire records and decoding, and rt's calls.
A dispatch whose stage-in region is read from a buffer
(`setStageInRegionWithIndirectBuffer:indirectBufferOffset:`) reads it as its threads run, where
Metal reads it before the first one does: only a kernel that writes the region its own dispatch
reads sees the difference (read from the runtime's code). A `[[stage_in]]` attribute
the kernel reads by thread position through a layout of `MTLBufferLayoutStrideDynamic` is
fetched at the stride its buffer's bind gives; a bind without a stride binds rt's stride of 0,
as an M3 Max read it (measured: metal2vulkan's probe `dynamic_stride_plain_binds`), where Metal
documents no answer. An indexed step is fetched
at any step rate as an M3 Max reads it (measured: metal2vulkan's case `stage-in-region-clamps`).
A draw through a viewport of a negative width, or one larger or further off than Vulkan takes, runs a
twin of its state whose vertex function maps the position into a viewport Vulkan takes, so a
vertex can land in the last bit off Metal's place (rt's `VIEWPORT_NOTE`); under a mesh state, or a
vertex function that writes `[[viewport_array_index]]` while the viewports need different maps, it
is a gap (`Draw-Viewport`). So is one through a depth range past `[0, 1]` under those two, and under
the `Clamp` depth clip mode where the whole range lies past it and the fragment function may read
`[[position]]`'s z or w; every other runs such a twin (rt's
`RenderCommandEncoder::DEPTH_RANGE_NOTE`).
A render pipeline of a maximum vertex amplification count above one
is a gap too: nil and an `NSError`. The device answers `maxVertexAmplificationCount` 1
(`rt_platform::answers::VERTEX_AMPLIFICATION_COUNT`; Metal answers 2 on the M3 Max), so
`supportsVertexAmplificationCount:` answers no above one, and a guest that asks first reaches no
create. A compute encoder's `setImageblockWidth:height:` of a width or a height that is not a
power of two, 0 included, or of more than 1024 cells, is rt's refusal (`Refusal::ImageblockSize`),
counted as Metal's (`rt-refused-metal`), and the encoder's later dispatches run a kernel's
explicit imageblock at the size set before it: Metal's validation layer stops each such size at
the call (measured by metal2vulkan on the M3 Max), and what Metal runs after one without its
validation layer is not measured (`rt_platform/compute.rs`). A render pass that resolves into a texture made without
`RenderTarget` usage that rt can resolve into neither in place nor through a resolve image is
refused (`Gap::RenderPass`, `ResolveUsage`) and skipped whole (below), where Metal resolves into a
texture of any usage: a colour texture of a format the device's optimal image does not render, a
3D texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, a texture
in place over a dma-buf's import, and a view of another pixel format of a texture in place over a
buffer whose linear image takes no attachment usage. A resolve into a texture in place over a
buffer whose linear image takes no attachment usage (every format on the RTX 3090 and on the
Mac's KosmicKrisp, and on every device a buffer that ends at the texture's last texel with its
rows padded, measured by metal2vulkan), or into a view of the texture's own format, is made: the
pass resolves into the texture's resolve image, a one-sample image rt makes at the first such
pass and frees with the texture, and the pass's end copies the render area's texels into the
buffer at the texture's pitch, leaving the bytes past each row's texels as they were. That is a
copy Metal does not make, one a pass (1,440,000 bytes for a 600 x 600 `BGRA8Unorm_sRGB` pass),
counted `rt-resolve-copies` and `rt-resolve-copy-bytes`, with the images at their highest,
`rt-resolve-images-most` and `rt-resolve-image-bytes-most` (`rt_platform/device.rs`). So is a
resolve into a depth or stencil texture made without `RenderTarget` usage: its resolve image is of
the level, and the copy takes the aspects resolved. It is a copy, not a value difference: the
buffer's bytes after the pass are the resolve's, as in place. So is a blit copy between a buffer and
a texture at an offset that no Vulkan copy takes, where Metal copies once: the first column of a
16-bit depth at an offset off a multiple of 4, up to three of a stencil, and the whole region of a
compressed format at an offset or with rows of no whole number of its blocks go through a block of
rt's own, counted `rt-aside-copies` and `rt-aside-copy-bytes`.
The boot diagnostics (`rt_platform/diag.rs`, lines that start
`reims-vgpu: rt-diag`) add what the call asked of rt where its site names it. Their refusals
line counts the translator's refusals by the feature each refused, `Translation-<feature>`
(metal2vulkan's `Feature`'s variant, as `Translation-DivergentInterpolation`), or by its
error's variant where it refused none (`Translation-Cancelled`), all of them one code,
`rt-refused-translation`; the process's first of each has a line naming the feature, what it
needs and the attachment it is at, and no function's or symbol's name (`rt_platform/diag.rs`,
`refusal_name`; `rt_platform/unbuilt.rs`, `refusal_detail`). Their refusal-keys line, beside the
gaps and refusals lines, counts each refusal those two count by its kind and the functions its
site names, each by its role, its library's hash and its index, never its name, and a
`PartialThreadgroups` by its grid and threadgroup too, a `StorageElement` by its slot, pixel
format, case and backing: the 64 keys of the most refusals, and the rest in one tail
(`rt_platform/diag.rs`, `RefusalKeys`).

A render, compute or blit pass whose encoder the platform makes none of (on rt, a pass it
refuses, as a resolve it builds none of, counted as above) is skipped whole: the decoder drops
the pass's ops up to its end, and the command buffer runs the rest and completes as it would
have, as a Metal app's sends to a nil encoder do nothing and fail no command buffer
(`crates/reims-vgpu/src/graphics/decode/cmdbuf.rs`, `unmade`). The process's first such pass of
each kind has a line. The host's video landing does not: a picture's copy into its output's
device caches that rt makes no blit encoder for fails the picture's landing, and its command
buffer completes failed, since the caches never held the picture; an encode's copy of its source
out of the caches fails the frame (`crates/reims-vgpu/src/graphics/video_host.rs`,
`Stage::copy_with_caches`).

A memoryless texture (`MTLStorageModeMemoryless`), which only an arm64 guest sends (an x86-64
guest's bundle ends the process at one, as both x86 GPUs do: `docs/graphics-kext/dgpu-oracle.md`
Q5), is rt's image in device memory of its own, as a Private texture's is, where Metal's on an
Apple GPU holds no memory and keeps its contents on the chip for its pass. Each one alive holds
its image's bytes: 7.9 to 8.5 MiB at 1920 x 1080 for one sample of `BGRA8Unorm` (metal2vulkan's
measurement, in its docs). Since metal2vulkan 5ae769ceb9, on a device that offers a lazily
allocated memory type, one made alone (not in a heap) with `RenderTarget` usage alone, the default
swizzle and a one-plane format, as a depth or stencil target, or a colour target the device reads
in place, is a transient attachment in that memory instead, which holds bytes only as the device
backs it; elsewhere, or where that make fails, it is the Private image above (read from code).
None of the devices metal2vulkan's README names offers such a type (lavapipe, the RX 550, the
RX 7900 XTX, the Radeon 780M, the Iris Xe and the RTX 3090); the others are not measured. As an
attachment it is stored at every end of a rendering, so
its contents last the whole render encoder, as Metal's do, and a later encoder's `Load` of it reads
what it last held (but for a transient one of a pass that resolves each of its colours, on a device
without the attachment feedback loop: the pass's end drops its samples, and a depth or stencil's
beside them whose store is `DontCare`), where Metal leaves its contents undefined (`MTLResource.h`; an M3 Max reads
zeros, metal2vulkan's probe `memoryless_load_heap.m`). `heapTextureSizeAndAlignWithDescriptor:` of
a memoryless descriptor answers rt's device image's size and alignment, never 0, where an M3 Max
answers its own (16384 and 128 at 64 x 64 `RGBA8Unorm`, against 16512 and 128 for a Private one,
the same probe). A command buffer that uses one as Metal fails it ends as Metal's does, its status
an error and its error `MTLCommandBufferErrorInvalidResource` (9) (metal2vulkan's probes
`memoryless_uses.m`, `memoryless_more.m` and `memoryless_bind.m`, an M3 Max under macOS 27.0.1;
rt's `CommandBufferError::InvalidResource`): a blit that reads or writes one, or generates its
mipmaps past one level, a draw or a dispatch whose function uses a texture slot that holds one,
and a `useResource:` of one each encode nothing, and a render pass that resolves into one runs.
The rest of the command buffer runs, where Metal documents nothing of what a failed command buffer
ran. A view of one is nil on the device, as
Metal's is (`Refusal::MemorylessView`, counted `rt-refused-metal`), and the guest's bundle answers
it nil without asking the host. One placed in a heap is made as an Apple GPU makes one,
in a heap of either mode, at any offset, past the heap's end too, and the guest's bundle answers
for it what an M3 Max answers: a `heapOffset` and an `allocatedSize` of 0, and an automatic heap's
`usedSize` as it was (the same probe); it is rt's image of its own there too, in none of the heap's
memory, so it holds its image's bytes beside the heap's (`rt_platform/heap.rs`).

A fragment function that reads an interpolant at a sample or an offset (`interpolate_at_sample`,
`interpolate_at_offset`) outside its first block, or after a `discard_fragment` in it, where some
of the quad's invocations may have left the control flow, is made with the read moved to the
function's first block, before any instruction of its body, where every invocation of the quad
runs. A device's sample and offset reads may read the quad's other invocations, and RADV's read
values that are not the input's where some have left (measured by metal2vulkan on a Radeon RX
7900 XTX, RADV, Mesa 26.2.6: in full quads of an 8x8 target, a read in a branch or in a loop
whose trip count differs by column; in a 1x1 target, whose quad holds three helper invocations,
a read in a loop over `[[sample_mask]]` or in a branch the helpers skip). A read at a constant
sample or offset is made there and its value held. A read at a run-time sample index reads the
interpolant there at each of the pipeline's samples, and takes element `index & (n - 1)`, `n` the
pipeline's sample count. Every invocation makes those reads, whether or not it reaches the
function's own. Among the translator's refusals (`rt-refused-translation`), three forms of such a
read stay refused on every device, where Metal makes them (metal2vulkan's
`Feature::DivergentInterpolation`): a read at a run-time offset, a read in a function that loops
over its covered samples, and a read at a run-time sample index of an interpolant that is not a
whole variable. The render pipeline state's creator answers their `NSError`. The same reads in the
first block, before any discard, are made where they stand.

Among them too, a render pipeline state that fetches a colour attachment of
`RGB10A8_2P_XR10_sRGB`, one of the `_sRGB` twins of Apple's extended-range formats, or blends onto
one, is refused on every device, where Metal makes it (`Translation-Format`): Metal's tile holds
such an attachment as `half` through the pass, so a fetch, and a blend after an earlier draw of
the pass wrote it, read that draw's `half`, which the device's attachment, holding the format's
codes raw, does not keep. A write with blending off is made. Since metal2vulkan 01eca0e4ce, one
with a `BGR10_XR_sRGB` attachment is made with its fetch and its blend, as for `BGR10_XR` below, and
since metal2vulkan 1c5575f35c so is one with a `BGRA10_XR_sRGB` attachment, whose alpha is linear:
the fetch decodes the attachment's signed sRGB codes, and the function blends in linear light (one
by the blend colour since metal2vulkan ad56a54459, and one by a second output of the function's own
since metal2vulkan ad77001edc, refused before); since metal2vulkan f3f9a26e03 that blend first
clamps its source and the attachment's colour to `[-0.7529, 1.2510]`, as Metal does, and rounds at
each draw's store, where Metal keeps `half` through the pass. A pass that resolves into a texture of
either averages the linear values, by a draw of rt's behind the pass, within 3 codes of Metal's
(metal2vulkan's measurement against an M3 Max); on a device whose tables have no room for the draw's
texture it is refused (`RenderPassKind::Resolve`) and skipped whole (above).
Its mipmaps are rt's draws too, of the linear values. Of
`BGR10_XR`, `BGRA10_XR` and `RGB10A8_2P_XR10`, whose attachments hold the UNORM codes of their
bits, the fetch and the blend are made, each with a precision note (metal2vulkan 37c2dccc50, read
from code). A fetch decodes the codes and rounds the value to `half` at each draw, where Metal
rounds once at the store (`metal2vulkan-degrade-extended-range-fetch`). A blend is the device's
blend of the codes, with a source term the function corrects to Metal's blend of the values,
rounded to the field at each draw; `RGB10A8_2P_XR10`'s alpha plane blends its byte uncorrected
(`metal2vulkan-degrade-extended-range-blend`). Where the corrected source term, or a destination
factor read from a second output, can leave `[0, 1]`, Vulkan clamps it, so a source outside that
window stores a code up to 386 from Metal's (`metal2vulkan-degrade-extended-range-blend-window`).
Since metal2vulkan efc4922144, a `BGR10_XR` blend whose factors read the source's alpha takes it
from the first output's alpha lane, so it needs no second output, and its alpha factors of zero
write the format's two padding bits as zeros, the value Apple's documentation of the format gives,
where Metal's store on an M3 Max under macOS 27.0.1 writes ones (metal2vulkan's measurement): no
read of the format sees the bits, but the texture's bytes (`getBytes:`, a blit into a buffer) hold
0 there where Metal's hold 3 (`metal2vulkan-degrade-extended-range-documented-padding`; read from
code). Since metal2vulkan 2d78d33a4a, a `BGR10_XR` blend with a destination colour factor or a
reverse subtraction, refused before (`Translation-Format`), is made too: the function computes it
over a read of the attachment, as the next blend below, on the decoded values and with a destination
alpha of one (read from code).
Since metal2vulkan ad56a54459, three kinds of blend refused before are made (its measurements
against an M3 Max, and read from code). A blend by the encoder's blend colour or its alpha, on
`BGR10_XR`, `BGRA10_XR` and their `_sRGB` twins, is computed by the function, but for a fade (the
source times the colour and the destination times one minus it, or the other way round) on the two
linear formats, which is the device's own: Vulkan clamps the colour to `[0, 1]` there, where Metal
takes the format's whole range, so a fade by a colour outside it stores a code up to 439 from
Metal's (`metal2vulkan-degrade-extended-range-blend-window`). A blend of `BGR10_XR` or `BGRA10_XR`
that would need a second output, at an attachment other than 0 or beside another one the function
writes, is computed by the function too. So is the colour of a blend of `RGB10A8_2P_XR10` by the
destination's alpha, the saturated source alpha, the source's colour as the destination's factor,
the destination's colour outside a multiply, the blend colour or a reverse subtraction. The
function reads two planes for the destination's alpha, and overlapping fragments of one draw have no
order through the feedback loop, so such a blend can mix an older colour with a newer alpha. Since
metal2vulkan ad77001edc, a blend by a second output of the function's own, refused before, is the
function's on `BGR10_XR`, `BGRA10_XR` and their `_sRGB` twins, which takes that output as a value of
the blend; on `RGB10A8_2P_XR10` it stays refused (`Translation-Format`).

Since metal2vulkan ad77001edc, blends and reads of five more formats are made, where their pipeline
states were refused (`Translation-Format`) and their draws lost (its measurements against an M3 Max,
and read from code). Into `ARGB8Unorm`, `RGBX8Unorm` and `RGBX16Float`, whose images don't hold the
alpha where Vulkan's blend looks for it, the function computes a blend by the source's alpha at an
attachment other than 0 or beside another one it writes, and a blend no Vulkan state gives there: by
the destination's alpha, the saturated source alpha, the blend colour's channels, or with another
operation of the alpha than of the colour. It computes in the device's `float`, so a channel can be
a code from Metal's: of 32,768 bytes of random texels blended by the destination's alpha into
`ARGB8Unorm`, 1,376 were on a Radeon and 945 on an RTX 2080. Into `R10Unorm_X6` and `RG10Unorm_X12`,
whose images hold raw words, every blend is the function's: Metal rounds each step to `half`, so 4
to 12 of 100 words of random texels are a code off, and under a second output some are two. A
channel the write mask leaves out keeps its word's low six bits, which no read returns, where Metal
clears them. A fragment function's `[[color(n)]]` of an `ARGB8Unorm` attachment is Metal's value.
The function reads the attachment for all of these, so overlapping fragments of one draw have no
order through the feedback loop, and a device with neither the loop nor ordered attachment reads
refuses them (`Translation-FramebufferFetch`). Our test of them is
`a_function_blends_over_what_no_vulkan_blend_reads_on_vulkan`.

A fragment function's `[[stencil]]` output is the fragment's own stencil reference where the
driver lists `VK_EXT_shader_stencil_export`, as in Metal. NVIDIA's drivers don't list it, and the
runtime does without (metal2vulkan's docs and code; its measurements, on an RTX 2080): the draw
puts its values in an image of the runtime's own, and the runtime's draws behind it store them in
the stencil. Where fragments of one draw meet at a sample, the last one's value stays, as in Metal.
Since metal2vulkan 7ecb977178 that is so for a function that writes nothing but a stencil, or a
stencil and a depth, too. Before, it was drawn once for each bit, and such fragments left the OR of
their values. It runs again for a state that leaves a sample more than one value, and there, in
three kinds of state, fragments that meet can still leave a mix of their values
(`metal2vulkan-degrade-stencil-output-overlap`): a `Replace` where the stencil or the depth test
fails, a change other than `Zero` of the bits a `Replace` writes, and faces that replace other bits
under a depth test that writes. Refused there, at the draw, which the encoder skips (rt's `Draw` gap
of `StencilOutput`): a stencil compare that the output decides and, beside a colour or memory, faces
that replace other bits, a `Replace` where a test fails and any other change of the stencil beside a
`Replace`. Refused as the state is made (`Translation-StencilExport`), so that all its draws are
lost: one for indirect command buffers; one whose function reads all eight colours of its pass; and,
where the function writes a colour, one with eight colours, a blend of two sources or a logic
operation. The draws added are counted (`rt-stencil-bit-draws`).

Mesa's RADV shades a draw whose fragment function takes nothing that varies from fragment to
fragment two by two pixels at a time. On a Radeon of the RDNA 3 generation, such a draw without
blending between two blended ones over the same pixels, with no barrier between them, could be lost
at a few texels: the last blended over what lay there before it. metal2vulkan measured it with a
plain Vulkan program on an integrated one whose clock was low, and our test draws it through the
runtime (`on_vulkan_a_blended_draw_lies_over_the_opaque_draw_before_it`). Since metal2vulkan
0cc00d61a1, every fragment function is shaded pixel by pixel on every RADV device, and the draw
stays; its fragment functions' SPIR-V is new there, so the driver compiled every pipeline with one
once more after that update. RADV clears a small colour target of one sample by a draw of its own of
that kind, which nothing outside the driver can change, and it could be lost in the same way where a
pass that begins with a clear follows blended draws. Since metal2vulkan ad77001edc, the runtime
draws the clear of a target of one sample and at most 512 x 512 texels there itself, pixel by pixel,
and none was lost in 32,000 steps of metal2vulkan's program. Any other pass that begins with a clear
waits for the blended draws before it, and its clear can still be lost at a few texels where the
driver makes it by such a draw: in 2 of 32,000 steps, where nearly every step lost it without the
wait. Those are a pass of several layers, a larger target that the driver keeps no compression for,
and one past the 64 such clears a device keeps pipelines for. Metal keeps the order of all of them.

Since metal2vulkan 3369f2f19a, the runtime takes a device without Vulkan's `dualSrcBlend`.
There the function computes a `BGR10_XR` blend whose colour's destination factor is the source's
colour or one minus it, over a read of the attachment, which the attachment feedback loop orders
between draws alone; a device with neither the loop nor ordered attachment reads refuses that blend.
Every other render pipeline state that needs a second output is refused on such a device
(`Feature::DualSourceBlending`), where Metal makes it: one whose function writes `index(1)`, one
with a `Source1` factor that Vulkan's blend would read, and a source-over blend onto `ARGB8Unorm` or
`BGRA10_XR` (read from code).
rt makes textures of five of the six formats, each the UNORM codes of its bits, which a
function maps to Metal's values: `BGR10_XR` and, since metal2vulkan 7fcd1dd00c, `BGR10_XR_sRGB` as
`A2B10G10R10_UNORM` with red and blue exchanged in
its views, the same bits as Metal's (since metal2vulkan 01eca0e4ce, where it was
`A2R10G10B10_UNORM`), `BGRA10_XR` and, since metal2vulkan 1c5575f35c, `BGRA10_XR_sRGB` as
`R16G16B16A16_UNORM`, and `RGB10A8_2P_XR10` as
`A2R10G10B10_UNORM` of its colour words, with its alpha plane in an `R8_UNORM` image of its own
(metal2vulkan's `metal::format`, `second_plane`). It makes no texture of the third `_sRGB`
twin, `RGB10A8_2P_XR10_sRGB`, which it holds raw
(`metal::format::ExtendedRange::of`), a form its texture make leaves unmade: nil, counted as
`rt-refused-texture-format-551` (rt's `TextureFormat` gap of cause `Conversion`; read
from code, `texture.rs`'s `form`), so no pass renders one, whatever pipeline state the guest made
for it. A function that reads a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture is lowered again for it at the first draw
or dispatch that binds one, or that may reach one through a handle while one lives, and takes the
sRGB transfer. Three things differ from Metal (metal2vulkan's
measurements and its runtime's known gaps; read from code). Metal's linear sample filters the
decoded values, and since metal2vulkan a8aa262651 so does one of a 2D or 2D array texture bound at
a slot, in a function of at most sixteen samples that may filter it: equal to Metal's over one level,
within `1 / 8192` between two (its measurement against an M3 Max), at about five times the cost of
the device's own filter. Every other linear sample (through a handle, through an anisotropic
sampler, of a 1D, 3D or cube texture, or in a function of more) decodes the device's filter of the
codes, which lies up to 0.66 from Metal's between texels of unlike codes; a read, a gather and a
nearest sample mix no texels. Work encoded while no
such texture lived, which then reaches one through a handle (a heap's under `useHeap:`, or a
resource ID written before the commit), reads its raw UNORM fields. That first draw waits for its
second lowering, where Metal makes none. The padded 10-bit planes, `R10Unorm_X6` (576) and
`RG10Unorm_X12` (578), are read, sampled and written through a handle or an argument buffer since
metal2vulkan 9a44008f05, by a function lowered again while one that shaders may reach lives; the
handle's upper half names the format, which the guest's bundle writes (`RgfxManagedLayout.hpp`).
Work encoded while none lived, which then reaches one so, reads values Vulkan leaves undefined,
where Metal's reads the codes (read from code). A linear sample of a `BGRA10_XR` texture filters
its texels' alphas as they are and clamps the sum to `[0, 1]`, where Metal clamps each texel's
first: up to 0.36 apart in a texture of random bytes (metal2vulkan's measurement against an M3
Max). Only bytes the program wrote itself hold an alpha outside that range: a pass and a
function's write clamp it. Since metal2vulkan 37c2dccc50, a view of an `RGB10A8_2P_XR10` texture in
that format, over a texture that holds its alpha plane, is made too: it takes that plane of its
own levels and slices. Since metal2vulkan 37fb6b7e91, so is a view in that format of a texture over a surface's two planes: it takes both planes of the surface, and rt's copies of them where it copies them. Since metal2vulkan ea3ae5c095, a texture of it over plane 0 of a two-plane
IOSurface that is not a view of a shape's image of the surface's device cache is rt's texture over
both planes, its colour words over plane 0 and its alpha bytes over plane 1
(`Buffer::new_ycbcr_texture`, the `rt-unbuilt-iosurface-texture` row above). In a
surface's cache a texture for reading or rendering without storage takes that same path where the alpha
rows fit, and so does one of usage 0x8 alone, Apple's private usage, which the Vulkan platform
makes as `ShaderRead` (`rt_platform/descriptor.rs`). A shape's blits move the colour words
alone. A render over the buffer refreshes the
shapes over both planes at the encoder's end, a blit only those over its colour words
(`graphics::decode::surface_shapes`). A texture that needs storage keeps its shape. Still nil for
`RGB10A8_2P_XR10`: such a texture over plane 1 (`rt-unbuilt-iosurface-texture`,
`crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs`), and one over the two planes of shader-write
usage, Metal's unknown usage among it (rt's `TextureOverBuffer` gap); a view that shaders read or a pass renders in another pixel format, or of a texture that holds no
alpha plane (rt's `TextureView` gap of `SecondPlane`); and a texture or
view that shaders read through a swizzle other than each channel from itself (rt's `TwoPlaneUse`
gap of `Swizzle`). A draw whose fragment function reads the alpha of such a texture over a
surface's two planes as its colour attachment (`[[color(n)]]`) draws, on a device with the
attachment feedback loop, since metal2vulkan 89fcf9de58, for up to 256 such textures at once; past
them it is rt's `Draw` gap of `FetchedAttachment` (`rt-refused-gap`), nothing encoded. On a
device without the loop, since metal2vulkan cd956baac4, the function's state is made, reading the
alpha plane through a second input attachment where the pass takes both planes among the colours
the device reads in place (the least of its input attachment limits and 8), and a draw of it in a
pass that takes none is rt's `Draw` gap of `FetchedAttachment`
(read from code; before, the state was refused at its make). Since metal2vulkan
799414a307, a wide-colour texture made with `RenderTarget` usage alone (`BGR10_XR`,
`BGR10_XR_sRGB`, `BGRA10_XR`, `BGRA10_XR_sRGB` or `RGB10A8_2P_XR10`) is read as Metal reads it, its
colour and its
alpha both, at a texture slot, and through an argument buffer or a resource ID whose read the
encoder declares (`useResource:usage:`); a colour texture of one sample that the device holds in
its own format is since metal2vulkan a92ac70442 (metal2vulkan's measurements against an M3 Max).
Two differences stay (read from code). An `RGB10A8_2P_XR10` target over a surface whose planes rt
copies, on a device with the attachment feedback loop and without unified image layouts, is
refused at a slot (`Refusal::TextureUsageAtSlot`, counted as `rt-refused-metal`) and read as a
null texture through a handle, `rt-unread-texture-declarations` counting the declared reads of
one. And a wide-colour target read through a handle with no such declaration, as `useHeap:` or a
residency set alone leaves it, may be read as its raw codes, off Metal's scale and with alpha 1.
A fragment function whose SIMD-group operations
read, combine or count other lanes is made where the device reports `shaderQuadControl`
(`VK_KHR_shader_quad_control`), its quads run whole, helpers included, as Metal runs them, and
is refused elsewhere (`Translation-SubgroupOperations`): metal2vulkan measured KosmicKrisp on
the M3 Max and the UHD 630's Windows driver without it, and RADV, ANV, NVIDIA and lavapipe with
it.

A residency set, which only arm64 guests make, tells the host of what it holds that the host works
on only where a command buffer names it (read from code): its textures over an IOSurface, its
buffers over the app's own memory, and its Managed buffers as they join it and at each
`didModifyRange:` (`RgfxResidentChanges.hpp`). Each compute and render encoder declares its textures
over a buffer, whose texels the device may keep in an image of their own (rows it doesn't take, or
an app's own memory on a GPU with memory of its own). One that joins after the encoder began, by a
set the queue is given or a set's commit, is not declared there and may show old bytes, which the
guest's log says once; nor is one over a heap's buffer, as another of the heap's textures may lie
over the same bytes, and a write declared of the one would cost the other its contents. One that a
shader may write is declared written, so that what a kernel writes in it reaches the buffer. A write
of the buffer itself is lost there where a kernel whose code writes a texture through a handle, in
this run of it or not, writes the buffer by its address, while such a texture over the same bytes is
in a set: the runtime can't tell which of the two was written, and copies the texture's texels,
older than the write, back over the buffer (measured on an RTX 2080 in a macOS 27.3 guest,
`guest/bundle/tools/residency_probe.m`, which keeps the case as a known one). That one write arrived
before the encoders declared a set's textures. Since metal2vulkan 7ecb977178, a kernel that only
reads through a handle it may write through (`access::read_write`) keeps what it writes in the
buffer, and so does a command of an indirect command buffer whose kernel writes no texture
(metal2vulkan's measurements, on a Radeon 780M and an RTX 2080). `useResource:usage:` with write
usage meets the same limit (read from code). The rest needs no telling, as the GPU reaches it by
address, and its indirect command buffers are `rt-unbuilt-icb`'s. Three kinds of texture that a
shader reaches through a handle, with neither `useResource:usage:` nor `useHeap:`, differ from
Metal's, with nothing refused or counted. In a format the device has no storage images of (an sRGB,
a 5-bit or a shared-exponent one), a write is lost and a read answers zeros. A render target the
device keeps in a layout of its own is read in that layout, which Vulkan leaves undefined. And a
heap's texture placed over another resource's bytes, first reached so, may be read before the GPU
has made it ready.
Two textures over the same bytes of a heap that an encoder declares written both
(`useResource:usage:`) keep what was written last. But where shaders go from one to the other
through handles alone, the runtime can't tell when, so it makes no move of the image that Vulkan
asks for there, and nothing promises what the second then holds; on a Radeon 780M, an RTX 2080 and
an Iris Xe no texel was lost (metal2vulkan's measurements).

A compute pipeline state whose kernel calls through a visible function table is made, whether the
kernel takes its table at a buffer index or from an argument buffer, and its handles and tables are
rt's (`rt_platform/function_table.rs`). On a host whose Shared memory is not host-coherent, a
dispatch that reaches a table through an argument buffer alone can read entries from before the
last set, as nothing flushes them (read from code; every GPU this project tests on has coherent
Shared memory). A table's `allocatedSize` is its words' bytes, 4 for each of its two header words
and each entry, in pages of 4 KiB (4096 up to 1022 entries), where the AMD Radeon Pro 5300M and the
Intel UHD Graphics 630 count about 8 bytes an entry (`docs/graphics-kext/dgpu-oracle.md` Q29). Render pipelines take no tables: the device
answers `supportsFunctionPointersFromRender` NO, as the two Macs do. A render pipeline state's
`newRenderPipelineStateWithAdditionalBinaryFunctions:error:` answers nil, with Metal's unsupported
error; what the two Macs answer to that call is not measured.

A pipeline create whose driver's create fails after its reply is answered made, where Metal's
synchronous creator answers the failure as the create's error. rt's creators answer before the
driver's create of the state's main pipelines, which the state's finish (rt's `finish_pipeline`)
then makes on the device's compile thread, before the pipeline is stored
(`crates/reims-vgpu/src/graphics/compile.rs`, "Order"); Vulkan lets that create fail only for
exhausted host or device memory, or with `VK_ERROR_UNKNOWN` or `VK_ERROR_VALIDATION_FAILED`. The
failure is counted, `pipeline-finish-failed`, the process's first with a line at warn, and no
answer of the create's key is kept for the next runs; the pipeline is stored as made, a draw or
dispatch that needs the failed pipeline makes it again at its encode, and where that make fails
too the platform answers the encode as one it refuses.

Work of a command buffer that rt refuses for want of the device's or the host's memory (an encoder,
a draw, a dispatch, a copy) is dropped, the rest of the command buffer runs, and it ends with
`MTLCommandBufferErrorOutOfMemory` (8), as Metal ends one it has no memory for
(`crates/reims-vgpu-vulkan/src/rt_platform/command.rs`, `Kept::refused`). A blit or compute command
refused for a reason that is not Metal's is dropped too, and the command buffer ends with
`MTLCommandBufferErrorInternal` (1) once the rest ran (`rt_platform/blit.rs`, `Stop::answer`), and
so does one with an execution of an indirect command buffer's dispatches refused so as it is
recorded at the commit (`command.rs`, `refused_executions`). That is not Metal's answer, which runs
the command and completes: the guest is told because an app that waits for the command buffer would
take what the command was to write for written. Work refused for anything else is dropped and
counted alone, Metal's own refusals among it. So is an execution of an indirect command buffer's
draws whose pipeline states a function gave, refused once the GPU has given them, whole
(`rt-draw-execution-dropped`): where one of the states has other attachment formats or another sample
count than the pass, Metal leaves the draws of that state undefined and draws the others. A command buffer whose commit rt refuses, which is
where a driver reports a recording that ran out of memory, runs none of its work: a stand-in signals
its events, and it ends with 8 where the refusal was for want of memory, as Metal's, else with
`MTLCommandBufferErrorInternal` (1).

A create the guest's bundle answers before the host makes it (a buffer, heap, texture, view,
sampler, depth/stencil state, event, fence, video session, or a pipeline equal to one the device
accepted) and that the platform then refuses leaves the guest holding an object that names nothing
on the host, where Metal would have made it or answered nil at the call. A Private buffer or heap
the host gave no block for is not one of them, as its create asks and answers nil where refused;
nor is a texture or a no-copy buffer whose create asks, as the bundle's do where the host has
little memory left (`docs/graphics-kext/design.md`, "A texture the host has no memory for"). What
names it is dropped, each use counted `refused-object-named`, and the rest of the command buffer
runs. Where the platform
completes the buffer with no error of its own, the buffer fails with
`MTLCommandBufferErrorOutOfMemory` (8) where an object it named was refused for memory (rt out of
device or host memory, or refusing an import of the guest's memory), else with
`MTLCommandBufferErrorInvalidResource` (9), as rt fails a buffer that uses a memoryless texture
outside a pass; Metal documents nothing of what such a buffer ran. Where the platform's refusal
does not say why, its buffers fail with 9 even where memory was the cause: a buffer or heap over
pages, a resource placed in a heap, a texture over a buffer or an IOSurface, an event, fence,
sampler, depth/stencil state, video session or pipeline
(`crates/reims-vgpu/src/graphics/decode/refused.rs`).
The guest's bundle takes a completion with `RGFX_CB_INTERNAL` and code 8 as one whose signals the
host made, and notes the plain events it signalled at their values, so a later buffer that waits
on one is not held at its post, where it would otherwise be held, its accesses named only at its
scheduling. A buffer the platform itself failed with `MTLCommandBufferErrorOutOfMemory` carries the
same. Where it ran but for the work refused, its signals ran with it. Where its submission ran out
of memory twice, rt never runs it and withdraws its signals, so the platform makes them as it
completes, before the guest is told (`crates/reims-vgpu-vulkan/src/rt_platform/command.rs`, "The
signals of one ended out of memory"): what waited for them runs, over what the buffer did not
write.
A texture whose create was refused, named by its resource id inside an argument buffer, reads as
zeros, and such a sampler samples as rt's default sampler, the elements rt writes at every index
no object holds.

## Memory whose GPU writes Metal drops

| Entry | What runs instead of Metal's answer |
|---|---|
| `read-only-pages-written` | Memory whose GPU writes Metal drops (pages a guest process maps read-only, `RGFX_SURFACE_PAGES_READ_ONLY`, and a no-copy buffer or heap of `MTLResourceOptions` bit 24) is made over a copy of its pages, and the pages are never written, so the CPU and the command buffers committed after a GPU write read the pages' bytes, as Metal's GPU drops a kernel's and a blit's writes there (the M3 Max, the 5300M and the UHD 630, dgpu-oracle.md Q38). Documented Metal does not say what a GPU write into such memory does: no header of the macOS 27.2 SDK states it (`MTLDevice.h` says only that `newBufferWithBytesNoCopy:length:options:deallocator:` creates a buffer "by wrapping an existing part of the address space", and bit 24 is no public `MTLResourceOptions` value), so the answer is undefined, and the Macs' measured answers stand in for it (dgpu-oracle.md Q38). A GPU write into memory the guest mapped read-only stays visible until the next commit that uses the copy, where the Macs drop it at the write. A copy of pages that may change is written whole from the pages at each commit whose uses write it as metal2vulkan-runtime's recorded commands show (its `CommandBuffer::wrote_block` of the copy's block, or `writes_unbound`), and at each commit that uses it from then until the first one after the last such command buffer completed; any other commit writes the chunks its uses reach from the pages, as they are. So within a command buffer, and between command buffers in flight at once, a read after the GPU's write sees the write until the next commit that uses the copy. A copy of unchanging pages (`RGFX_SURFACE_PAGES_UNCHANGING`, a file's own on a volume mounted read-only, anonymous memory with a copy pending, or anonymous memory its process's mapping alone holds) is never copied in, and is written whole again from the pages at each completion of a command buffer that can write it, so a read after the write sees it until that completion (`crates/reims-vgpu-vulkan/src/rt_platform/copied.rs`, "Writes dropped" and "Unchanging pages"). Anonymous memory its mapping alone holds can still take a write another driver started before the app removed write for good, landing after the block was made: the GPU then reads the bytes the pages had as the copy was made, or at the last completion that wrote it again, where Metal's GPU reads the write. The bundle's reading of such memory was checked against the published kernel source through macOS 26.5; later releases are checked by test (`guest/bundle/tools/sole_holder_probe.c`, which the guests' boot checks run). A render pass with an attachment over such a copy completes, its stores and resolves there dropped with the copy's other writes, as over read-only pages on the 5300M and the UHD 630, where the M3 Max faults the command buffer of a pass that stores or resolves into it (`PageFault`): counted at the pass, `rt-copied-store-outs`. A no-copy buffer or heap of bit 24 pinned in a known block that is no such copy stays at the guest's address, where the GPU's writes reach its bytes, as the 5300M's and the UHD 630's reach a bit-24 buffer's writable pages (bit 24 does nothing on the x86 Macs, dgpu-oracle.md Q38) and the M3 Max's do not, counted `rt-no-copy-read-only`, the process's first with a line (`crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs`, "Read-only memory") |

## The guest's host-memory bound

| What runs instead of Metal's answer | Where |
|---|---|
| The guest's Shared pool, which holds every Shared buffer and heap the guest's processes make, is a range of guest physical addresses sized at the device's start to the GPU's memory heaps, every heap summed, at most the guest's RAM, the RAM the host's memory map holds (`PoolConfig::sized` in `crates/reims-vgpu/src/pool.rs`); where the host gives no map, the heaps alone. Every block the pool takes is rt's Shared memory, host-visible and host-cached, which is the host's RAM on every GPU, and a driver may hand such memory out past what the host can spare (on an RTX 2080 the driver gave an 8 GiB guest 23.7 GiB of host-visible memory with no refusal, until the host's OOM killer ended the VM), so the guest's RAM bounds it. A take of the pool the range holds no room for is refused: the guest's Metal bundle falls back as it does wherever the pool gives no block (its process's empty and cached slabs let go and the take asked again, then smaller slabs for a small buffer: `guest/bundle/src/RgfxSlabs.hpp`, "THE FALLBACKS"), then answers the create nil, as Metal's `newBuffer` does where the memory runs out; the refused bytes are counted, `pool-full-refused-bytes`, the pool's first refused take with a line at warn that states the range, the guest's RAM, the context and the bytes refused (`crates/reims-vgpu/src/pool/takes.rs`). A Mac pages its GPU's memory past what fits and answers such a create. So past the guest's RAM the guest gets nil where a Mac would page: a known gap, kept against a host run out of memory with the VM killed. The highest Shared total measured over 235 walks of the guests' desktops, browsers, video and benchmarks was 1.38 GiB, against an 8 GiB guest | Shared memory past the guest's RAM |
| The host memory rt holds for the guest's GPU memory, its Shared allocations (the pool's blocks) and the Private memory it spills to host memory where the GPU's own memory type is full, or on a GPU that shares the host's memory all of its Private memory and textures (metal2vulkan-runtime's `Gauges::host_bytes`), is at most the guest's RAM (the RAM the host's memory map holds), on top of that RAM itself: the platform opens rt's device with that limit (`DeviceOptions::host_memory_limit`, from `GraphicsConfig::memory_map` through `ApiPlatform::limit_host_memory`, `crates/reims-vgpu/src/graphics.rs`; `crates/reims-vgpu-vulkan/src/rt_platform/device.rs`, `open`), and where the host gives no map nothing bounds it. On a GPU that shares the host's memory (an integrated one, or a CPU's) all of the Private memory and the textures' own memory count too, memory set aside for the GPU at boot among it, and the limit leaves the host 2 GiB and a sixteenth of its RAM past the guest's, but is never under 3.25 GiB, or the guest's RAM where that is less (`limit_beside_the_guest`, `device.rs`): 5 GiB for an 8 GiB guest on a 16 GiB host, the guest's RAM from 19.2 GiB on. There `recommendedMaxWorkingSetSize` is at most that limit less 1 GiB, so an app that fills what it is told leaves the desktop room (`working_set`, `crates/reims-vgpu-vulkan/src/rt_platform/answers.rs`), and the surfaces' caches take their share of no more than the limit (`own_memory_budget`, `device.rs`). The device of the platform's stage helper takes no limit. rt refuses an allocation that would take the memory it holds past the limit before it asks the driver, after it frees its idle allocations (`Limit::HostMemory`): counted `rt-refused-limit`, the highest charge counted `rt-host-bytes-most` and logged as `host_bytes` in the gauges' line. A pool block refused so is a take of the pool refused, which the guest's Metal bundle meets as above, then answers nil (`crates/reims-vgpu/src/pool/rt_blocks.rs`). A refused Private block (a context's `PRIVATE_TAKE`) has the bundle fall back to its own context range (`guest/bundle/src/RgfxObjectModel.cpp`), where the host makes the buffer or heap at rt's address (`rt-gpu-address-unpinned`), or rt refuses it too: the bundle asks which as it makes one, and answers a refused one nil (`RgfxSerializer::atHostAddress`, `guest/bundle/src/RgfxSerializer.cpp`). A texture refused so is nil at its create where the bundle asked, as it does once its textures since its last ask come to more than half of what the limit leaves (`RgfxSerializer::asTold`); one it did not ask of is a refused object, and a command buffer that uses it fails with `MTLCommandBufferErrorOutOfMemory` (8) (`crates/reims-vgpu/src/graphics/decode/refused.rs`). A Mac pages its GPU's memory and runs either. A driver may spill Private memory to host memory past what the host can spare (on an RTX 2080 an 8 GiB guest's Private buffers spilled with no refusal until the process held 20.07 GiB, when the walk stopped it), so the limit bounds it: the process can hold about twice the guest's RAM for the VM. Outside the bound are rt's staging, its ring blocks, its imports of the guest's pages and the host's own memory. Without it an integrated GPU's driver may take the host's RAM whole: Mesa's Intel driver refuses such memory past its heap, three quarters of the host's RAM; its Radeon driver refuses none by the total, and the kernel moves idle buffers to the host's RAM and swap past half of that RAM, then allocates on (read from their code) | Shared memory, and Private memory spilled out of the GPU's own, past the guest's RAM; on a GPU that shares the host's memory, Shared and Private memory and textures past what the host can spare |

## Limits an arm64 guest has that an Apple silicon Mac does not

An arm64 guest's device answers these limits as they are here, so an app that asks is served. One
that takes a Mac's for granted meets the difference (the M3 Max's answers:
[dgpu-oracle.md](graphics-kext/dgpu-oracle.md), Q34 and the table of Q9).

| What runs instead of Metal's answer | Where |
|---|---|
| `maxBufferLength` is at most 2 GiB, and a longer buffer or heap is nil. An M3 Max answers 41,747,087,360 | `BUFFER_LENGTH_CAP`, `crates/reims-vgpu/src/graphics/device_info.rs` |
| `maxThreadgroupMemoryLength` is 32,752 on a GPU of 32,768 bytes of shared memory, where a Mac answers 32,768: a kernel that takes the last 16 bytes runs at whole threadgroups, and a dispatch of its with threadgroups cut at the grid's edge is refused | `crates/reims-vgpu-vulkan/src/rt_platform/answers.rs`, the module doc |
| A texture buffer's offset is a multiple of the host GPU's own alignment (`minimumTextureBufferAlignmentForPixelFormat:`), or it is refused. A Mac takes any multiple of 16, so it differs only on a GPU that answers more | `crates/reims-vgpu-vulkan/src/rt_platform/answers.rs`, the module doc |
| On a GPU with memory of its own, a Shared heap lies in that memory from the first commit that names it, where nobody asked for its bytes or an address in it by then, until the first such ask (`contents` of a buffer in it, a `gpuAddress`, a texture in it). That ask waits until the command buffers in flight that name the heap have ended, where a Mac answers at once, and the CPU and the GPU share the bytes from then on. A kernel that spins on a word of the heap until the CPU writes it, which Metal doesn't promise to work, so spins until the host ends the work as hung, and the ask answers then; one whose app asked before the first commit gets the word, as on a Mac | `guest/bundle/src/RgfxHeapHome.hpp` |

## The loss of the device

| What runs instead of Metal's answer | Where |
|---|---|
| The loss of rt's `VkDevice` is never recovered from, where Metal's device survives its GPU's recovery: rt makes its device once (`crates/reims-vgpu-vulkan/src/rt_platform/swapchain.rs`, "No device recovery"). Of the work the loss ends, the earliest submitted command buffer rt ends in flight fails as the hang, `Timeout` (2), once for the device, and every other as a victim, `Internal` (1), never `DeviceRemoved` (11) (`crates/reims-vgpu-vulkan/src/rt_platform/command.rs`). Every later commit ends at once, `Internal` (1), its handlers run (metal2vulkan-runtime's `CommandBuffer::commit`), and a wait for a shared event's value that lost work owed answers false (its `SharedEvent::wait_until_signaled_value`). rt checks for no loss where it makes an object: a new one is made where the driver's Vulkan calls make it, and any call rt refuses after the loss answers as Metal's call answers where it fails, a nil object or nothing, counted under `rt-refused-<kind>` (`crates/reims-vgpu-vulkan/src/rt_platform/unbuilt.rs`); none of its GPU work runs. The window presents no frame after the loss: a frame whose command buffer did not run is never presented (`RtSwapchain::present`), and a take the lost device fails ends its presenter's draws, a new presenter made at most 3 times in a row before the window stays as it is (`crates/reims-vgpu/src/graphics/rt_window.rs`, `crates/reims-vgpu-window/src/present.rs`). The guest's presents are still answered at the display's refreshes, a failed command buffer finishing as a completed one does (`crates/reims-vgpu/src/graphics.rs`, `Presented`; `crates/reims-vgpu/src/graphics/present.rs`). Nothing on the platform ends the process at the loss or after it: the guest runs on, every command buffer failing, until the VM ends or its machine is reset, where the process ends (`crates/reims-vgpu/src/graphics.rs`, `GraphicsDevice::reset`). The first command buffer that fails with the device lost writes one line on stderr, once for the device, naming the GPU (its name, PCI vendor and device IDs) and how many command buffers were committed and not complete then, and each command buffer that fails so is counted, `rt-device-lost` (`crates/reims-vgpu-vulkan/src/rt_platform/command.rs`, "A lost device's line"); rt itself writes nothing at a loss. The line right after it says how long before the loss rt's completion thread last saw the device's work complete, and how many command buffers were in flight then, or that it saw none complete (rt's `Device::loss_timing`). Lines of the driver's report of the fault follow, where rt read one (`VK_EXT_device_fault`): each address it names, placed among the decoders' live objects and the blocks the host sees, with the nearest below and above where none holds it (`crates/reims-vgpu-vulkan/src/rt_platform/fault.rs`); the guest sees none of it. Each command buffer rt ends as in flight then writes a line of its own, once however many of its parts it ends so, naming the guest's command buffer and the first compute and render pipeline states its encoders set, by their object ids, or that it is the host's own, with what its encoders render into and bind and what its blits read and write (a window swapchain's image, the scanout's import, a presented surface's texture, ...): the first 8, then one line that the rest are counted only, each counted, `rt-device-lost-in-flight`. On Windows a last line says why each Direct3D device the video holds on the lost device's adapter was removed, as its `GetDeviceRemovedReason` answers, or that the video holds none there (`crates/reims-vgpu/src/graphics/d3d_removed.rs`). What the guest's apps and compositor do with these codes is not measured. Two rt walks lost their device while the platform answered 11 (`DeviceRemoved`) for every command buffer the loss ended: job 53777 on an RTX 3090 and 54078 on an RX 7900 XTX. In each, the guest's running app logged nothing for its last ~3 minutes until the walk stopped it | device loss |

## What a host cannot tell the device

| What runs instead | Where |
|---|---|
| A failed command buffer's error names its encoders where its descriptor asked for their execution status (`MTLCommandBufferErrorOptionEncoderExecutionStatus`), but not which of several failed: a completion carries one status for the buffer, so each is `MTLCommandEncoderErrorStateUnknown`, where Metal says which completed, faulted or never ran. A buffer's only encoder is `Affected`, as the x86 Macs answer ([dgpu-oracle.md](graphics-kext/dgpu-oracle.md), Q8) | the guest's Metal bundle, `guest/bundle/src/RgfxCommandObjects.mm`, `rgfxNamingEncoders:` |
| A display's window draws the guest's scanout again at a refresh only where the host's dirty log says the guest wrote it since the scanout last drew (`scanout_written`, docs/api.md, "The scanout's watch"), and at most 60 times a second whatever the refresh rate (`SCANOUT_REDRAWS_A_SECOND`, `crates/reims-vgpu-graphics/src/device.rs`). QEMU under WHPX has Hyper-V track the guest's writes to the scanout's BAR (`whpx_set_tracking`, `accel/whpx/whpx-common.c`), and where Hyper-V does not (no `DirtyPageTracking`, as before Windows 10 version 1809, or a refusal) or takes too long to say what it tracked (two answers of 8 ms or more within 10 s) its log marks every page written: on such a host the boot scanout is redrawn at every refresh up to that cap while the window shows it, as on a host built before the callback: at boot until the guest's accelerator first presents, and for the whole session where WindowServer composites in software (x86-64 Recovery and the installer). On a discrete GPU each redraw copies the whole scanout into the card's memory, 33,177,600 bytes at 3840 x 2160: about 2 GB a second at the cap, where a user's RTX 3080 at 240 Hz copied about 7.6 GB a second before it (issue 262). A host whose log does track them also shows the guest's unpresented scanout at most 60 times a second where the guest writes it faster, on a screen above 60 Hz (an installer or Recovery composited in software). The guest sees nothing of it: its frames and `VBLANK`s are the same | a Windows host whose Hyper-V tracks no writes, or says too slowly what it tracked |
